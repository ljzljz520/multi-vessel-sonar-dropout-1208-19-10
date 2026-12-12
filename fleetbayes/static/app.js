"use strict";

const $ = (id) => document.getElementById(id);
const canvas = $("lake");
const ctx = canvas.getContext("2d");

let state = null;
let currentFrame = 0;
let mode = "pred";
let mapCache = {};

function toast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.style.display = "block";
  clearTimeout(el._t);
  el._t = setTimeout(() => (el.style.display = "none"), 2600);
}

async function api(path, opts = {}) {
  const res = await fetch(path, {
    method: opts.method || "GET",
    headers: { "Content-Type": "application/json" },
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  const data = await res.json();
  if (data.error) throw new Error(data.error);
  return data;
}

function b64ToBytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

async function loadMap(frameIdx) {
  if (mapCache[frameIdx]) return mapCache[frameIdx];
  const data = await api(`/api/map?frame=${frameIdx}`);
  const n = state.height * state.width;
  data.rgbBytes = new Uint8Array(b64ToBytes(data.rgb).buffer);
  const entRaw = b64ToBytes(data.entropy);
  data.entropyF32 = new Float32Array(entRaw.buffer);
  data.changedPacked = b64ToBytes(data.changed);
  data.regionId = b64ToBytes(data.region_id);
  data.changedBits = new Uint8Array(Math.ceil(n / 8));
  for (let i = 0; i < data.changedPacked.length; i++) data.changedBits[i] = data.changedPacked[i];
  mapCache = { [frameIdx]: data };
  return data;
}

function renderBoats() {
  const wrap = $("boats");
  wrap.innerHTML = "";
  state.boat_names.forEach((name, b) => {
    const f = state.frames[currentFrame];
    const online = f.boat_online[b];
    const card = document.createElement("div");
    card.className = "boat" + (online ? "" : " offline");
    card.innerHTML = `
      <div class="name"><span class="dot"></span>${name}${online ? " · 在线" : " · 空席"}</div>
      <div class="meta">本地待补传批次：${f.boat_queued[b]}<br/>本地累积样本：${f.boat_samples[b]}</div>
      <button class="${online ? "danger" : "good"}">${online ? "清空本轮样本（掉线）" : "恢复接入"}</button>`;
    card.querySelector("button").onclick = async () => {
      try {
        const next = await api("/api/boat", {
          method: "POST",
          body: { boat: b, online: !online },
        });
        toast(next.message);
        applyState(next);
      } catch (e) { toast(e.message); }
    };
    wrap.appendChild(card);
  });
}

function renderLegend() {
  const el = $("legend");
  if (mode === "pred") {
    el.innerHTML = state.palette
      .map((c, i) => `<span><i class="swatch" style="background:rgb(${c.join(",")})"></i>类别 ${i}</span>`)
      .join("") + `<span><i class="swatch" style="background:rgb(150,150,150)"></i>半透明 = 留出区</span>`;
  } else if (mode === "entropy") {
    el.innerHTML = `<span><i class="swatch" style="background:#1a2a6c"></i>低熵</span>
      <span><i class="swatch" style="background:#b21f1f"></i>高熵</span>`;
  } else if (mode === "changed") {
    el.innerHTML = `<span><i class="swatch" style="background:#ffd23f"></i>本轮预测发生变化</span>
      <span><i class="swatch" style="background:#222"></i>未变化</span>`;
  } else {
    el.innerHTML = `<span>颜色越亮，该留出区类别得分与集中参考差越大（阈值 0.0005）</span>`;
  }
}

async function renderMap() {
  const data = await loadMap(currentFrame);
  const n = state.height * state.width;
  const img = ctx.createImageData(state.width, state.height);
  const px = img.data;

  if (mode === "pred") {
    for (let i = 0; i < n; i++) {
      px[i * 4] = data.rgbBytes[i * 3];
      px[i * 4 + 1] = data.rgbBytes[i * 3 + 1];
      px[i * 4 + 2] = data.rgbBytes[i * 3 + 2];
      px[i * 4 + 3] = 255;
    }
  } else if (mode === "entropy") {
    const maxEnt = Math.log(state.n_classes);
    for (let i = 0; i < n; i++) {
      const t = Math.min(1, data.entropyF32[i] / maxEnt);
      const r = Math.round(26 + t * (178 - 26));
      const g = Math.round(42 + t * (31 - 42));
      const bl = Math.round(108 + t * (31 - 108));
      px[i * 4] = r; px[i * 4 + 1] = g; px[i * 4 + 2] = bl; px[i * 4 + 3] = 255;
    }
  } else if (mode === "changed") {
    for (let i = 0; i < n; i++) {
      const on = (data.changedBits[i >> 3] >> (i & 7)) & 1;
      px[i * 4] = on ? 255 : 34;
      px[i * 4 + 1] = on ? 210 : 34;
      px[i * 4 + 2] = on ? 63 : 34;
      px[i * 4 + 3] = 255;
    }
  } else {
    const held = new Set(state.held_regions);
    const maxGap = Math.max(5e-4, data.max_gap);
    for (let i = 0; i < n; i++) {
      const rid = data.regionId[i];
      if (held.has(rid)) {
        const t = Math.min(1, data.region_diff[rid] / maxGap);
        px[i * 4] = Math.round(40 + t * 215);
        px[i * 4 + 1] = Math.round(60 + t * 120);
        px[i * 4 + 2] = Math.round(120 - t * 90);
      } else {
        px[i * 4] = 28; px[i * 4 + 1] = 34; px[i * 4 + 2] = 48;
      }
      px[i * 4 + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  drawRegionGrid();
}

function drawRegionGrid() {
  ctx.save();
  ctx.strokeStyle = "rgba(255,255,255,0.35)";
  ctx.lineWidth = 1;
  const cw = state.width / state.region_cols;
  const ch = state.height / state.region_rows;
  for (let c = 1; c < state.region_cols; c++) {
    ctx.beginPath(); ctx.moveTo(c * cw, 0); ctx.lineTo(c * cw, state.height); ctx.stroke();
  }
  for (let r = 1; r < state.region_rows; r++) {
    ctx.beginPath(); ctx.moveTo(0, r * ch); ctx.lineTo(state.width, r * ch); ctx.stroke();
  }
  ctx.restore();
}

function renderOverview(mapData) {
  const f = state.frames[currentFrame];
  const ok = f.max_gap <= 5e-4;
  $("overview").innerHTML = `
    <span class="k">全局步数</span><span>${f.step} / ${state.n_steps}</span>
    <span class="k">留出区预测准确率</span><span>${(f.held_accuracy * 100).toFixed(2)}%</span>
    <span class="k">18 区 × ${state.n_classes} 类最大得分差</span>
    <span class="badge ${ok ? "good" : "warn"}">${f.max_gap.toExponential(2)}</span>
    <span class="k">阈值</span><span>5.00e-4（${ok ? "达标" : "超出"}）</span>
    <span class="k">全局各类样本数</span><span>[${f.global_counts.map((v) => Math.round(v)).join(", ")}]</span>`;
}

function renderEvents() {
  const f = state.frames[currentFrame];
  $("events").innerHTML = f.events.map((e) => `<li>· ${e}</li>`).join("");
}

function renderTable() {
  const f = state.frames[currentFrame];
  const head = $("region-table").querySelector("thead");
  const body = $("region-table").querySelector("tbody");
  head.innerHTML = "<tr><th>留出区</th>" +
    Array.from({ length: state.n_classes }, (_, c) => `<th>类${c} 当前/参考 (Δ)</th>`).join("") + "</tr>";
  body.innerHTML = state.held_regions.map((rid) => {
    const cells = Array.from({ length: state.n_classes }, (_, c) => {
      const cur = f.region_scores[rid][c];
      const ref = state.ref_region_scores[rid][c];
      const d = Math.abs(cur - ref);
      const style = d > 5e-4 ? "color:var(--warn)" : "";
      return `<td style="${style}">${cur.toFixed(4)}<br/><span style="color:var(--muted)">${ref.toFixed(4)} (${d.toExponential(1)})</span></td>`;
    }).join("");
    return `<tr><td>区 ${rid}</td>${cells}</tr>`;
  }).join("");
}

async function renderAll() {
  $("frame-slider").max = state.total_frames - 1;
  $("frame-slider").value = currentFrame;
  $("frame-label").textContent = `帧 ${currentFrame} / ${state.total_frames - 1}`;
  renderBoats();
  renderLegend();
  renderEvents();
  renderTable();
  const mapData = await loadMap(currentFrame);
  renderOverview(mapData);
  await renderMap();
  $("btn-step").disabled = state.current_step >= state.n_steps;
  $("btn-rotate").disabled = state.current_step >= state.n_steps;
}

function applyState(next) {
  state = next;
  currentFrame = state.total_frames - 1;
  renderAll();
}

async function simplePost(path) {
  try {
    applyState(await api(path, { method: "POST" }));
  } catch (e) { toast(e.message); }
}

$("btn-step").onclick = () => simplePost("/api/step");
$("btn-rotate").onclick = () => simplePost("/api/auto-rotate");
$("btn-restore").onclick = () => simplePost("/api/restore");
$("btn-reset").onclick = () => simplePost("/api/reset");
$("btn-prev").onclick = () => {
  if (currentFrame > 0) { currentFrame--; renderAll(); }
};
$("btn-next").onclick = () => {
  if (currentFrame < state.total_frames - 1) { currentFrame++; renderAll(); }
};
$("frame-slider").oninput = (e) => {
  currentFrame = Number(e.target.value);
  renderAll();
};
document.querySelectorAll(".modes button").forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll(".modes button").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    mode = btn.dataset.mode;
    renderLegend();
    renderMap();
  };
});

(async function init() {
  try {
    state = await api("/api/state");
    currentFrame = 0;
    await renderAll();
  } catch (e) {
    toast("初始化失败：" + e.message);
  }
})();
