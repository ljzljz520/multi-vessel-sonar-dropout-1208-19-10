"""HTTP console: manual boat drop-out controls and per-step map replay."""

import base64
import gzip
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from .consult import (
    ConsultAssistant,
    ConsultLake,
    ConsultWorkflowError,
)
from .engine import Simulation
from .lake import Lake
from .parallel import WorkerPool
from .verify import rotating_schedule

STATIC_DIR = Path(__file__).parent / "static"

# Distinct, color-vision-safe class palette (RGB).
PALETTE = np.array(
    [
        [56, 108, 176],
        [217, 125, 49],
        [82, 163, 74],
        [180, 70, 90],
        [130, 105, 180],
        [60, 170, 180],
        [200, 170, 50],
        [120, 120, 120],
    ],
    dtype=np.uint8,
)


class Session:
    def __init__(self, n_workers=4):
        self.n_workers = n_workers
        self.lake = Lake()
        self.pool = WorkerPool(self.lake, n_workers=n_workers)
        self.sim = Simulation(self.lake, self.pool)
        self.ref_stats = self.sim.centralized_stats()
        self.ref_proba = self.sim.predict_grid(self.ref_stats)
        self.ref_scores = self.sim.region_class_scores(self.ref_proba)
        # 地貌会诊助手懒加载（80 万格场景构建约百毫秒，首次打开会诊面板时才建）。
        self._consult = None
        self._consult_lock = threading.Lock()

    def frame_gap(self, frame):
        diff = np.abs(frame["region_scores"] - self.ref_scores)
        diff[~self.lake.region_held] = 0.0
        return float(diff.max())

    def state_payload(self):
        lake, sim = self.lake, self.sim
        frames = []
        for f in sim.frames:
            frames.append(
                {
                    "step": f["step"],
                    "events": f["events"],
                    "boat_online": f["boat_online"],
                    "boat_queued": f["boat_queued"],
                    "boat_samples": f["boat_samples"],
                    "held_accuracy": f["held_accuracy"],
                    "max_gap": self.frame_gap(f),
                    "global_counts": f["global_counts"].tolist(),
                    "region_scores": f["region_scores"].tolist(),
                }
            )
        return {
            "height": lake.height,
            "width": lake.width,
            "n_classes": lake.n_classes,
            "n_regions": lake.n_regions,
            "region_rows": lake.region_rows,
            "region_cols": lake.region_cols,
            "region_held": lake.region_held.tolist(),
            "held_regions": lake.held_regions.tolist(),
            "boat_names": lake.boat_names,
            "n_steps": lake.n_steps,
            "current_step": sim.step,
            "total_frames": len(sim.frames),
            "frames": frames,
            "palette": PALETTE[: lake.n_classes].tolist(),
            "ref_region_scores": self.ref_scores.tolist(),
        }

    def map_payload(self, frame_idx):
        lake, sim = self.lake, self.sim
        frame = sim.frames[frame_idx]
        rgb = PALETTE[frame["pred"]]
        held = lake.held_mask
        rgb[held] = (rgb[held].astype(np.uint16) * 0.55 + 114).astype(
            np.uint8
        )
        region_id = lake.region_of_cell
        changed = np.ones(lake.n_cells, dtype=bool)
        if frame_idx > 0:
            changed = sim.frames[frame_idx - 1]["pred"] != frame["pred"]
        region_diff = np.abs(frame["region_scores"] - self.ref_scores)
        region_diff[~lake.region_held] = 0.0
        return {
            "step": frame["step"],
            "rgb": base64.b64encode(rgb.tobytes()).decode("ascii"),
            "entropy": base64.b64encode(
                frame["entropy"].astype(np.float32).tobytes()
            ).decode("ascii"),
            "changed": base64.b64encode(
                np.packbits(changed).tobytes()
            ).decode("ascii"),
            "region_id": base64.b64encode(
                region_id.astype(np.uint8).tobytes()
            ).decode("ascii"),
            "region_diff": region_diff.tolist(),
            "max_gap": self.frame_gap(frame),
        }

    def auto_rotate(self):
        if self.sim.step >= self.lake.n_steps:
            raise RuntimeError("6 步已推进完毕，请重置")
        schedule = rotating_schedule(self.sim.step, self.lake.n_boats)
        return self.sim.advance(schedule)

    def reset(self):
        self.sim = Simulation(self.lake, self.pool)

    # -- 地貌会诊助手 -------------------------------------------------------

    def get_consult(self) -> ConsultAssistant:
        """惰性构建会诊场景与助手，并预热一次“四核筛选 vs 逐带独推”对拍。"""
        if self._consult is None:
            with self._consult_lock:
                if self._consult is None:
                    assistant = ConsultAssistant(
                        ConsultLake(),
                        workers=self.n_workers,
                        backend="threads",
                        auto_build=True,
                    )
                    assistant.compare_with_standalone()
                    self._consult = assistant
        return self._consult

    def consult_state_payload(self):
        assistant = self.get_consult()
        with self._consult_lock:
            return assistant.state_dict()

    def consult_action(self, action, body):
        """执行会诊流程动作并返回最新状态载荷。

        动作：push（重新梳理批推）/ accept（专家接受）/
        schedule（接受后约实物复核）/ reset（清空流程重新推送）。
        """
        assistant = self.get_consult()
        with self._consult_lock:
            if action == "push":
                assistant.push_to_experts()
            elif action == "reset":
                assistant.reset_workflow()
            elif action == "accept":
                assistant.accept_case(
                    str(body.get("case_id") or ""),
                    expert=str(body.get("expert") or "值班地貌专家"),
                    note=body.get("note"),
                )
            elif action == "schedule":
                assistant.schedule_field_review(
                    str(body.get("case_id") or ""),
                    scheduled_at=body.get("scheduled_at"),
                    reviewer=str(body.get("reviewer") or "地貌实物复核组"),
                    site=body.get("site"),
                )
            else:
                raise ConsultWorkflowError(f"未知会诊动作：{action}")
            return assistant.state_dict()

    def close(self):
        self.pool.close()
        if self._consult is not None:
            self._consult.close()
            self._consult = None


def make_handler(session):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send(self, obj, status=200):
            raw = gzip.compress(
                json.dumps(
                    obj, ensure_ascii=False, default=str
                ).encode("utf-8"),
                compresslevel=4,
            )
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            path = urlparse(self.path).path
            try:
                if path == "/api/state":
                    return self._send(session.state_payload())
                if path == "/api/consult/state":
                    return self._send(session.consult_state_payload())
                if path.startswith("/api/map"):
                    qs = urlparse(self.path).query
                    idx = int(dict(p.split("=") for p in qs.split("&"))["frame"])
                    idx = max(0, min(idx, len(session.sim.frames) - 1))
                    return self._send(session.map_payload(idx))
                if path == "/":
                    path = "/index.html"
                f = (STATIC_DIR / path.lstrip("/")).resolve()
                if not str(f).startswith(str(STATIC_DIR.resolve())) or not f.is_file():
                    self.send_error(404)
                    return
                ctype = (
                    "text/html; charset=utf-8"
                    if f.suffix == ".html"
                    else "application/javascript; charset=utf-8"
                )
                data = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except Exception as exc:  # pragma: no cover - console surface
                self._send({"error": str(exc)}, status=500)

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                sim = session.sim
                if path == "/api/step":
                    sim.advance()
                elif path == "/api/auto-rotate":
                    session.auto_rotate()
                elif path == "/api/restore":
                    sim.restore_all()
                elif path == "/api/reset":
                    session.reset()
                elif path == "/api/boat":
                    msg = sim.set_online(
                        int(body["boat"]), bool(body["online"])
                    )
                    return self._send({"message": msg, **session.state_payload()})
                elif path in (
                    "/api/consult/push",
                    "/api/consult/accept",
                    "/api/consult/schedule",
                    "/api/consult/reset",
                ):
                    action = path.rsplit("/", 1)[-1]
                    return self._send(session.consult_action(action, body))
                else:
                    self.send_error(404)
                    return
                self._send(session.state_payload())
            except Exception as exc:
                self._send({"error": str(exc)}, status=400)

    return Handler


def serve(host="127.0.0.1", port=8765, n_workers=4, open_browser=False):
    session = Session(n_workers=n_workers)
    httpd = ThreadingHTTPServer(
        (host, port), make_handler(session)
    )
    print(f"多船联合分类控制台: http://{host}:{port}")
    if open_browser:
        import webbrowser

        webbrowser.open(f"http://{host}:{port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        session.close()
