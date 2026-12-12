"use strict";

/* 地貌会诊助手面板：状态渲染 + 专家接受/实物复核流程操作。
   复用 app.js 提供的全局 api() / toast() / $()。 */

(function () {
  let consultState = null;

  function esc(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtInt(value) {
    return Number(value || 0).toLocaleString("en-US");
  }

  function statusPill(c) {
    return `<span class="status-pill ${esc(c.status)}">${esc(c.status_label)}</span>`;
  }

  function reviewCell(c) {
    const parts = [];
    if (c.expert) parts.push(`专家：${esc(c.expert)}`);
    if (c.review && c.review.review_id) {
      parts.push(
        `<div class="review-meta">${esc(c.review.review_id)}<br/>` +
          `${esc(c.review.scheduled_at || "")} · ${esc(c.review.reviewer || "")}</div>`
      );
    }
    return parts.length ? parts.join("<br/>") : '<span class="review-meta">—</span>';
  }

  function actionButton(c) {
    if (c.status === "pushed") {
      return `<button class="good" data-consult-act="accept" data-case="${esc(c.case_id)}">专家接受</button>`;
    }
    if (c.status === "accepted") {
      return `<button class="primary" data-consult-act="schedule" data-case="${esc(c.case_id)}">约实物复核</button>`;
    }
    if (c.status === "review_scheduled") {
      return `<button disabled>已约复核</button>`;
    }
    return '<span class="review-meta">流程异常</span>';
  }

  function renderChips(s) {
    const c = s.constants || {};
    const lake = s.lake || {};
    const dedup = lake.dedup || {};
    const eq = s.equivalence || {};
    const screenMs = (Number(s.screen_seconds) || 0) * 1000;
    const gap = Number(eq.posterior_gap || 0);
    const gapOk = eq.within_tolerance !== false;
    const orderOk = eq.order_match !== false;
    const timeOk = screenMs < 1000;

    const chips = [
      { k: "图格总数（四核筛选规模）", v: `${fmtInt(c.n_cells)} <small>格</small>` },
      { k: "封样区域（4 × 7）", v: `${c.n_sealed_regions || lake.n_regions} <small>区</small>` },
      { k: "有效湖格（有观测证据）", v: `${fmtInt(lake.n_valid_cells)} <small>格</small>` },
      {
        k: "测船掉线离线空区（独立专席）",
        v: `${fmtInt(lake.n_gap_cells)} <small>格</small>`,
        cls: "bad",
      },
      {
        k: "重复测带去重",
        v: `${dedup.scan_region_records || 56} → ${dedup.cases_after_dedup || 28} <small>扫描记录→区域案</small>`,
        sub: `重复扫描记录 ${dedup.duplicate_scan_records || 28} 条，每区仅一案`,
      },
      {
        k: "后验最大偏差（vs 逐带独推）",
        v: `${gap.toExponential(2)}`,
        sub: `阈值 ${Number(eq.tolerance || c.posterior_tolerance || 3e-4).toExponential(0)}`,
        cls: gapOk ? "good" : "bad",
      },
      {
        k: "首批 12 案顺序与独推一致",
        v: orderOk ? "完全一致" : "不一致",
        cls: orderOk ? "good" : "bad",
      },
      {
        k: "四核筛选首批 12 案耗时",
        v: `${screenMs.toFixed(0)} <small>ms</small>`,
        sub: `预算 1000ms · ${esc(c.backend || "threads")} × ${c.n_workers || 4}`,
        cls: timeOk ? "good" : "warn",
      },
    ];

    $("consult-chips").innerHTML = chips
      .map(
        (ch) => `
        <div class="chip ${ch.cls || ""}">
          <div class="chip-k">${esc(ch.k)}</div>
          <div class="chip-v">${ch.v}</div>
          ${ch.sub ? `<div class="chip-k">${esc(ch.sub)}</div>` : ""}
        </div>`
      )
      .join("");

    $("consult-route").textContent =
      `筛选路线：${c.backend || "threads"} / ${c.n_workers || 4} 路 · ` +
      `筛选 ${screenMs.toFixed(0)}ms`;
  }

  function renderRanking(s) {
    const ranking = s.ranking || [];
    const topN = (s.constants && s.constants.first_batch_size) || 12;
    $("consult-ranking").innerHTML = ranking
      .map((r, i) => {
        const p = Number(r.unknown_prob || 0);
        const top = i < topN;
        const novel = p >= 0.5;
        const width = Math.max(p * 100, p > 0 ? 1.2 : 0.4);
        return `
          <div class="ranking-row ${top ? "top" : ""} ${novel ? "novel" : ""}"
               title="测带：${esc((r.band_ids || []).join("、"))}｜船只：${esc((r.boat_names || []).join("、"))}">
            <span class="rk">${i + 1}</span>
            <span class="rgid">封样区 ${r.region_id}</span>
            <span class="ranking-bar"><i style="width:${width.toFixed(2)}%"></i></span>
            <span class="rp">${p.toFixed(4)}</span>
            <span class="rc">${fmtInt(r.n_valid_cells)}</span>
          </div>`;
      })
      .join("");
  }

  function renderOffline(s) {
    const o = s.offline_case;
    const wrap = $("consult-offline");
    if (!o) {
      wrap.innerHTML = '<div class="hint">尚未生成离线空区批推专席。</div>';
      return;
    }
    const tags = (o.region_ids || [])
      .map((rid) => `<span class="region-tag">区 ${rid}</span>`)
      .join("");
    wrap.innerHTML = `
      <div class="offline-seat">
        <div class="seat-title">${esc(o.case_id)} · 离线空区塞满一整席（slots=${o.slots}）</div>
        <div class="kv">
          <span class="k">离线空区格点</span><span><strong>${fmtInt(o.n_gap_cells)}</strong> 格（无任何观测）</span>
          <span class="k">涉及封样区域</span><span class="region-tags" style="margin:0">${tags}</span>
          <span class="k">掉线船只</span><span>${esc((o.boat_names || []).join("、"))}</span>
          <span class="k">缺失的计划测带</span><span>${esc((o.band_ids || []).join("、"))}</span>
          <span class="k">批推状态</span><span>${statusPill(o)}</span>
          <span class="k">流程记录</span><span>${reviewCell(o)}</span>
          <span class="k">原因说明</span><span>${esc(o.reason || "测船掉线，计划测带无观测回传")}</span>
        </div>
        <div style="margin-top:12px">${actionButton(o)}</div>
      </div>`;
  }

  function renderTable(s) {
    const body = $("consult-table").querySelector("tbody");
    body.innerHTML = (s.cases || [])
      .map((c) => {
        return `
        <tr>
          <td>${c.rank}</td>
          <td><span class="case-id">${esc(c.case_id)}</span>
            <br><span class="review-meta">${esc(c.title || "")}</span></td>
          <td>区 ${c.region_id}</td>
          <td class="num">${Number(c.unknown_prob || 0).toFixed(4)}</td>
          <td class="num">${fmtInt(c.n_valid_cells)}</td>
          <td><span class="bands">${esc((c.band_ids || []).join("、"))}<br/>${esc((c.boat_names || []).join("、"))}</span></td>
          <td>${statusPill(c)}</td>
          <td>${reviewCell(c)}</td>
          <td>${actionButton(c)}</td>
        </tr>`;
      })
      .join("");
  }

  function renderConsult() {
    if (!consultState) return;
    renderChips(consultState);
    renderRanking(consultState);
    renderOffline(consultState);
    renderTable(consultState);
  }

  async function loadConsult() {
    try {
      consultState = await api("/api/consult/state");
      renderConsult();
    } catch (e) {
      toast("会诊助手加载失败：" + e.message);
    }
  }

  async function postConsult(path, body, okMessage) {
    try {
      consultState = await api(path, { method: "POST", body: body || {} });
      renderConsult();
      if (okMessage) toast(okMessage);
    } catch (e) {
      toast(e.message);
      throw e;
    }
  }

  $("btn-consult-push").onclick = () =>
    postConsult(
      "/api/consult/push",
      {},
      "已按未知类概率梳理并推送首批 12 份会诊案 + 离线整席专席"
    ).catch(() => {});

  $("btn-consult-reset").onclick = () =>
    postConsult(
      "/api/consult/reset",
      {},
      "会诊流程已重置：候选与排序不变，全部案件回到待接受"
    ).catch(() => {});

  $("consult-section").addEventListener("click", async (ev) => {
    const btn = ev.target.closest("[data-consult-act]");
    if (!btn) return;
    const act = btn.dataset.consultAct;
    const caseId = btn.dataset.case;
    btn.disabled = true;
    try {
      if (act === "accept") {
        await postConsult(
          "/api/consult/accept",
          { case_id: caseId },
          `专家已接受 ${caseId}，现在可以预约实物复核`
        );
      } else if (act === "schedule") {
        await postConsult(
          "/api/consult/schedule",
          { case_id: caseId },
          `实物复核已预约：${caseId}`
        );
      }
    } catch (_) {
      btn.disabled = false;
    }
  });

  loadConsult();
})();
