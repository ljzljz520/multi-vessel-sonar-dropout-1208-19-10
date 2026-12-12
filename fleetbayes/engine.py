"""Federated multi-boat GNB engine with manual drop-out and catch-up.

A boat toggled offline keeps collecting its fixed global batches locally but
contributes nothing while absent. Toggled back online, it flushes the
backlog in one additive merge, so the global state converges to the same
sufficient statistics as an always-online fleet.
"""

import numpy as np

from . import gnb


def _copy_stats(stats):
    count, sum_, sumsq = stats
    return (count.copy(), sum_.copy(), sumsq.copy())


class Boat:
    def __init__(self, boat_id, lake):
        self.boat_id = boat_id
        self.lake = lake
        self.online = True
        self.queued_steps = []          # steps accumulated while offline
        self.local_stats = gnb.empty_stats(lake.n_classes, lake.n_features)
        self.contributed_counts = []    # samples merged per executed step

    def ingest(self, step):
        x, y, _ = self.lake.batch(step, self.boat_id)
        gnb.accumulate(self.local_stats, x, y, self.lake.n_classes)
        if self.online:
            self.queued_steps = []
            return _copy_stats(self.local_stats), len(y)
        self.queued_steps.append(step)
        return None, 0

    def flush(self):
        """Return accumulated stats and clear the offline backlog."""
        n_queued = len(self.queued_steps)
        payload = (
            _copy_stats(self.local_stats)
            if n_queued
            else None
        )
        self.queued_steps = []
        return payload, n_queued


class Simulation:
    def __init__(self, lake, pool=None):
        self.lake = lake
        self.pool = pool
        self.boats = [Boat(b, lake) for b in range(lake.n_boats)]
        self.global_stats = gnb.empty_stats(lake.n_classes, lake.n_features)
        self.step = 0
        self.frames = [self._snapshot(events=["初始参数先验"]) ]

    # -- manual controls ---------------------------------------------------

    def set_online(self, boat_id, online):
        boat = self.boats[boat_id]
        if boat.online and not online:
            boat.online = False
            return f"{self.lake.boat_names[boat_id]} 本轮起空席（样本保留在本地）"
        if not boat.online and online:
            boat.online = True
            return f"{self.lake.boat_names[boat_id]} 已恢复，待下一步补传 {len(boat.queued_steps)} 批"
        return f"{self.lake.boat_names[boat_id]} 状态未变"

    # -- execution ---------------------------------------------------------

    def advance(self, schedule=None):
        """Advance one global step.

        schedule: optional per-boat online flags applied before ingestion,
                  used by the automated rotating-dropout verification.
        """
        if self.step >= self.lake.n_steps:
            raise RuntimeError("所有全局批次已推进完毕")
        if schedule is not None:
            for b, flag in enumerate(schedule):
                self.boats[b].online = bool(flag)

        events = []
        for boat in self.boats:
            had_backlog = len(boat.queued_steps) > 0
            payload, n_new = boat.ingest(self.step)
            boat.contributed_counts.append(n_new)
            if payload is not None:
                gnb.merge(self.global_stats, payload)
                boat.local_stats = gnb.empty_stats(
                    self.lake.n_classes, self.lake.n_features
                )
                state = "恢复补传" if had_backlog else "在线"
                events.append(
                    f"{self.lake.boat_names[boat.boat_id]} {state}，"
                    f"合并 {int(payload[0].sum())} 个样本统计量"
                )
            else:
                events.append(
                    f"{self.lake.boat_names[boat.boat_id]} 空席，"
                    f"本地累积第 {self.step + 1} 批"
                )
        self.step += 1
        self.frames.append(self._snapshot(events=events))
        return self.frames[-1]

    def restore_all(self):
        """Bring every boat back and flush offline backlogs (final catch-up)."""
        events = []
        for boat in self.boats:
            boat.online = True
            payload, n_queued = boat.flush()
            if payload is not None:
                gnb.merge(self.global_stats, payload)
                boat.local_stats = gnb.empty_stats(
                    self.lake.n_classes, self.lake.n_features
                )
                events.append(
                    f"{self.lake.boat_names[boat.boat_id]} 恢复，补传 "
                    f"{n_queued} 批共 {int(payload[0].sum())} 个样本统计量"
                )
        if not events:
            events.append("所有船只均在线，无需补传")
        self.frames.append(self._snapshot(events=events))
        return self.frames[-1]

    # -- scoring -----------------------------------------------------------

    def model_params(self, stats=None):
        stats = self.global_stats if stats is None else stats
        return gnb.params(
            stats, self.lake.n_classes, self.lake.n_features
        )

    def predict_grid(self, stats=None):
        mean, var, prior = self.model_params(stats)
        if self.pool is not None:
            return self.pool.predict_proba(
                self.lake.n_cells, mean, var, prior
            )
        return gnb.predict_proba(self.lake.x, mean, var, prior)

    def region_class_scores(self, proba):
        """Mean per-class posterior over each of the 18 held-out regions."""
        out = np.zeros(
            (self.lake.n_regions, self.lake.n_classes), dtype=np.float64
        )
        for rid in self.lake.held_regions:
            cells = self.lake.held_region_cells(rid)
            out[rid] = proba[cells].mean(axis=0)
        return out

    def _snapshot(self, events):
        proba = self.predict_grid()
        pred = proba.argmax(axis=1)
        entropy = -(proba * np.log(np.clip(proba, 1e-12, 1.0))).sum(axis=1)
        held = self.lake.held_mask
        frame = {
            "step": self.step,
            "events": events,
            "pred": pred.astype(np.uint8),
            "entropy": entropy.astype(np.float32),
            "proba_held": proba[held],
            "region_scores": self.region_class_scores(proba),
            "global_counts": self.global_stats[0].copy(),
            "boat_online": [b.online for b in self.boats],
            "boat_queued": [len(b.queued_steps) for b in self.boats],
            "boat_samples": [
                int(b.local_stats[0].sum()) for b in self.boats
            ],
            "held_accuracy": float(
                (pred[held] == self.lake.labels[held]).mean()
            ),
        }
        return frame

    # -- centralized reference --------------------------------------------

    def centralized_stats(self):
        batches = []
        for s in range(self.lake.n_steps):
            for b in range(self.lake.n_boats):
                batches.append(self.lake.batch(s, b)[:2])
        return gnb.stats_from_batches(
            batches, self.lake.n_classes, self.lake.n_features
        )

    def max_score_gap(self, frame=None, ref_stats=None):
        """Max |region class score - centralized| over the 18 held regions."""
        ref_stats = (
            self.centralized_stats() if ref_stats is None else ref_stats
        )
        frame = self.frames[-1] if frame is None else frame
        ref_proba = self.predict_grid(ref_stats)
        ref_scores = self.region_class_scores(ref_proba)
        diff = np.abs(frame["region_scores"] - ref_scores)
        for rid in range(self.lake.n_regions):
            if not self.lake.region_held[rid]:
                diff[rid] = 0.0
        return float(diff.max())
