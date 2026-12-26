/* Drone Security Analyst Agent Dashboard
 * Dual-mode: talks to FastAPI (/api/*) when running live, OR gracefully serves
 * real exported JSON artifacts (data/export/*.json) when deployed as a static site.
 * Zero hardcoded fake data anywhere.
 */

const state = {
  liveApi: false,
  snapshot: null,
  experiments: null,
  tests: null,
  rules: null,
  scenarioId: null,
  currentScenario: null,
  analyzedFrames: [],
  viewMode: "annotated",
};

const $ = (id) => document.getElementById(id);

function assetUrl(relPath) {
  if (!relPath) return "";
  return relPath.startsWith("/") ? relPath : `/${relPath}`;
}

function esc(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

async function fetchJson(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url} -> ${res.status}`);
  return res.json();
}

async function init() {
  // Detect live FastAPI vs static snapshot mode (skip /api/health probe on static deploys)
  const modeMeta = document.querySelector('meta[name="app-mode"]')?.getAttribute("content");
  if (modeMeta === "static") {
    state.liveApi = false;
  } else {
    try {
      const h = await fetchJson("/api/health");
      state.liveApi = Boolean(h && h.status === "ok");
    } catch {
      state.liveApi = false;
    }
  }

  const badge = $("modeBadge");
  if (state.liveApi) {
    badge.textContent = "Live API";
    badge.className = "badge badge-ok";
  } else {
    badge.textContent = "Snapshot Index";
    badge.className = "badge badge-info";
  }

  // Load real exported artifacts
  const [snap, exps, tests, rules] = await Promise.all([
    fetchJson("/data/export/snapshot.json"),
    fetchJson("/data/export/experiments.json").catch(() => null),
    fetchJson("/data/export/test_results.json").catch(() => null),
    (state.liveApi ? fetchJson("/api/rules") : fetchJson("/configs/rules.json")).catch(() => null),
  ]);

  state.snapshot = snap;
  state.experiments = exps;
  state.tests = tests;
  state.rules = rules;

  const sel = $("scenarioSelect");
  sel.innerHTML = snap.scenarios
    .map((sc) => `<option value="${esc(sc.id)}">${esc(sc.title)} (${esc(sc.drone_id)})</option>`)
    .join("");
  sel.addEventListener("change", () => selectScenario(sel.value));

  bindEvents();
  if (snap.scenarios.length) {
    await selectScenario(snap.scenarios[0].id);
  }
  renderExperiments();
  renderScaleEstimate();
  renderTests();
  populateRulesForm();
}

async function selectScenario(id) {
  state.scenarioId = id;
  let sc = state.snapshot.scenarios.find((x) => x.id === id);
  if (state.liveApi) {
    try {
      sc = await fetchJson(`/api/scenarios/${encodeURIComponent(id)}`);
    } catch {
      /* keep snapshot copy */
    }
  }
  state.currentScenario = sc;
  state.analyzedFrames = (sc.frames || []).filter((f) => f.was_analyzed);

  // Populate zone and object/color dropdowns dynamically from real scenario data
  const zOpts = (sc.zones || []).map((z) => `<option value="${esc(z.id)}">${esc(z.label)}</option>`).join("");
  $("filterZone").innerHTML = `<option value="">All zones</option>${zOpts}`;
  $("injZone").innerHTML = zOpts;

  const dynLabels = new Set();
  const dynAttrs = new Set();
  state.analyzedFrames.forEach((f) => {
    (f.detections || []).forEach((d) => {
      if (d.label) dynLabels.add(d.label);
      if (d.color_attr) dynAttrs.add(d.color_attr);
    });
  });
  const objOpts = [...dynLabels].sort().map((l) => `<option value="${esc(l)}">${esc(l)}</option>`).join("");
  const attrOpts = [...dynAttrs].sort().map((a) => `<option value="${esc(a)}">${esc(a)}</option>`).join("");
  $("filterObject").innerHTML = `<option value="">All objects &amp; colors</option>${objOpts}${attrOpts ? `<optgroup label="Attributes">${attrOpts}</optgroup>` : ""}`;

  renderHeaderKpis();
  renderOverview();
  renderFrameGrid(state.analyzedFrames);
  renderTracks();
  renderScaleEstimate();

  $("qaMessages").innerHTML = "";
  appendQaBot(
    `Loaded "${sc.title}". Ask me about detected objects, alerts, re-entries, or specific frames. Every answer cites real frame IDs from the SQLite index.`,
    []
  );
}

function renderHeaderKpis() {
  const sc = state.currentScenario;
  const meta = sc.metadata || {};
  const skipPct = sc.sampled_frames ? Math.round((sc.skipped_frames / sc.sampled_frames) * 100) : 0;
  const rawDets = state.analyzedFrames.reduce((acc, f) => acc + (f.detections || []).length, 0);
  const realAlerts = (sc.alerts || []).filter((a) => !a.is_injected);
  const hiCrit = realAlerts.filter((a) => a.severity === "CRITICAL" || a.severity === "HIGH").length;
  const avgPipeMs = Math.round((meta.avg_detector_ms || 0) + (meta.avg_clip_ms || 0) + (meta.avg_blip_ms || 0));

  $("summaryText").textContent = sc.summary_sentence || "No summary available.";
  $("kpiFrames").textContent = `${sc.analyzed_frames} / ${sc.sampled_frames}`;
  $("kpiFramesSub").textContent = `${sc.skipped_frames} static skipped (${skipPct}% saved)`;
  $("kpiTracks").textContent = `${(sc.tracks || []).length}`;
  $("kpiTracksSub").textContent = `From ${rawDets} raw frame detections`;
  $("kpiAlerts").textContent = `${(sc.alerts || []).length}`;
  $("kpiAlertsSub").textContent = `${hiCrit} high/critical (live run)`;
  $("kpiLatency").textContent = `${avgPipeMs} ms`;
  $("kpiLatencySub").textContent = `Det ${meta.avg_detector_ms || 0} · CLIP ${meta.avg_clip_ms || 0} · BLIP ${meta.avg_blip_ms || 0}`;
}

function renderOverview() {
  const sc = state.currentScenario;
  $("scTitle").textContent = `${sc.title} — ${sc.drone_id}`;
  $("scDesc").textContent = sc.description;

  const video = $("stageVideo");
  video.src = assetUrl(sc.video_path);

  const scrubber = $("frameScrubber");
  scrubber.max = Math.max(0, state.analyzedFrames.length - 1);
  // Start on first frame that actually has a detection if available
  const firstHit = state.analyzedFrames.findIndex((f) => f.detections && f.detections.length > 0);
  scrubber.value = firstHit >= 0 ? firstHit : 0;
  showFrameAtIndex(Number(scrubber.value));

  // Alerts
  const alerts = sc.alerts || [];
  $("alertCountChip").textContent = `${alerts.length}`;
  $("alertsList").innerHTML = alerts.length
    ? alerts
        .map((a) => {
          const evBtns = (a.frame_ids || [])
            .slice(0, 4)
            .map((fid) => `<button class="chip" data-frame-id="${fid}">Frame #${fid}</button>`)
            .join("");
          return `
            <div class="alert-item sev-${esc(a.severity)}">
              <div class="alert-head">
                <span class="alert-title">${esc(a.title)}</span>
                <span class="badge badge-${esc(a.severity)}">${esc(a.severity)}</span>
              </div>
              <div class="small muted">${esc(a.wall_time_hms)} · ${esc(a.zone_label || "")} · Rule: <code>${esc(a.rule_id)}</code></div>
              <div class="small" style="margin-top:4px">${esc(a.explanation)}</div>
              <div class="alert-rec"><strong>Action:</strong> ${esc(a.recommendation)}</div>
              ${evBtns ? `<div class="alert-ev">${evBtns}</div>` : ""}
            </div>
          `;
        })
        .join("")
    : `<div class="muted small">No alerts raised under the current rule thresholds.</div>`;

  // Deduplicated Events
  const events = sc.events || [];
  $("eventsList").innerHTML = events.length
    ? events
        .map(
          (ev) => `
          <div class="event-item">
            <span class="event-time">${esc(ev.wall_time_hms)}</span>
            <div>
              <div>${esc(ev.summary)}</div>
              ${ev.frame_id ? `<button class="chip" style="margin-top:4px" data-frame-id="${ev.frame_id}">View evidence</button>` : ""}
            </div>
          </div>`
        )
        .join("")
    : `<div class="muted small">No tracked activity events in this clip.</div>`;

  document.querySelectorAll("[data-frame-id]").forEach((btn) => {
    btn.addEventListener("click", () => openFrameModal(Number(btn.dataset.frameId)));
  });
}

function showFrameAtIndex(i) {
  const f = state.analyzedFrames[i];
  if (!f) return;
  $("stageImg").src = assetUrl(f.annotated_path || f.image_path);
  $("scrubberTime").textContent = `${f.timestamp_sec.toFixed(1)}s (${f.wall_time_hms})`;
  $("stageCaption").textContent = f.caption || "(no caption)";

  const t = f.telemetry || {};
  $("telemetryStrip").innerHTML = `
    <span class="telem-pill">Frame <strong>#${f.frame_idx}</strong></span>
    <span class="telem-pill">Gate <strong>${esc(f.gate_reason)}</strong></span>
    <span class="telem-pill">Alt <strong>${t.altitude_m ?? "—"}m</strong></span>
    <span class="telem-pill">Bat <strong>${t.battery_pct ?? "—"}%</strong></span>
    <span class="telem-pill">Skew <strong>${t.clock_skew_ms ?? "—"}ms</strong></span>
    <span class="telem-pill">GPS <strong>${t.lat ?? "—"}, ${t.lon ?? "—"}</strong></span>
    <span class="telem-pill">Motion <strong>${f.motion_score}</strong></span>
  `;

  const tags = (f.scene_tags || []).map((tg) => `<span class="badge badge-neutral">CLIP: ${esc(tg.tag)} (${tg.score})</span>`).join("");
  const dets = (f.detections || [])
    .map((d) => `<span class="badge badge-info">${esc(d.track_id || "")} ${esc(d.color_attr || "")} ${esc(d.label)} ${(d.confidence * 100).toFixed(0)}%</span>`)
    .join("");
  $("stageTags").innerHTML = dets + tags;
}

function renderFrameGrid(frames) {
  $("indexResultCount").textContent = `${frames.length} indexed frame(s)`;
  $("frameGrid").innerHTML = frames.length
    ? frames
        .map((f) => {
          const objs = (f.detections || []).map((d) => `${d.color_attr || ""} ${d.label}`.trim()).join(", ") || "no detections";
          return `
            <div class="frame-card" data-open-frame="${f.frame_id}">
              <img src="${assetUrl(f.annotated_path || f.image_path)}" loading="lazy" alt="Frame ${f.frame_idx}" />
              <div class="frame-card-body">
                <div class="frame-meta"><span>F#${f.frame_idx} · ${f.timestamp_sec.toFixed(1)}s</span><span>${esc(f.wall_time_hms)}</span></div>
                <div class="frame-cap">${esc(f.caption || "(static heartbeat)")}</div>
                <div class="frame-objs">${esc(objs)} · ${esc(f.gate_reason)}</div>
              </div>
            </div>
          `;
        })
        .join("")
    : `<div class="muted small">No frames matched your filters.</div>`;

  $("frameGrid").querySelectorAll("[data-open-frame]").forEach((card) => {
    card.addEventListener("click", () => openFrameModal(Number(card.dataset.openFrame)));
  });
}

function renderTracks() {
  const tracks = state.currentScenario.tracks || [];
  $("tracksGrid").innerHTML = tracks.length
    ? tracks
        .map(
          (t) => `
        <div class="track-card">
          ${t.representative_image ? `<img src="${assetUrl(t.representative_image)}" alt="${esc(t.track_id)}" />` : ""}
          <div class="track-body">
            <div class="track-title">
              <span>${esc(t.track_id)} · ${esc(((t.dominant_attr || "") + " " + t.label).trim())}</span>
              ${t.re_entry_of ? `<span class="badge badge-MEDIUM">Re-entry?</span>` : `<span class="badge badge-ok">Unique</span>`}
            </div>
            <div class="track-stats">
              <div>Window: <strong>${esc(t.first_wall_time)}–${esc(t.last_wall_time)}</strong></div>
              <div>Dwell: <strong>${t.dwell_seconds}s</strong></div>
              <div>Displacement: <strong>${t.displacement_px} px</strong></div>
              <div>Frames: <strong>${t.frame_count}</strong></div>
              <div>Avg Conf: <strong>${(t.avg_confidence * 100).toFixed(0)}%</strong></div>
              <div style="grid-column:1 / -1">Zones: <strong>${esc((t.zones || []).join(", "))}</strong></div>
            </div>
            ${
              t.re_entry_of
                ? `<div class="small" style="margin-top:8px;color:#b45309">CLIP crop cosine similarity <strong>${t.re_entry_similarity}</strong> with <code>${esc(t.re_entry_of)}</code> (candidate repeat visit).</div>`
                : ""
            }
          </div>
        </div>`
        )
        .join("")
    : `<div class="muted small">No tracks found in this scenario.</div>`;
}

async function runFrameSearch() {
  const q = $("filterQuery").value.trim();
  const obj = $("filterObject").value;
  const zone = $("filterZone").value;
  const t0 = $("filterStart").value !== "" ? Number($("filterStart").value) : null;
  const t1 = $("filterEnd").value !== "" ? Number($("filterEnd").value) : null;
  const semantic = $("filterSemantic").checked;

  if (state.liveApi) {
    const params = new URLSearchParams({ scenario_id: state.scenarioId, analyzed_only: "true", limit: "60" });
    if (q) params.set("q", q);
    if (obj) params.set("object", obj);
    if (zone) params.set("zone", zone);
    if (t0 !== null) params.set("time_start", String(t0));
    if (t1 !== null) params.set("time_end", String(t1));
    if (semantic) params.set("semantic", "true");
    const res = await fetchJson(`/api/frames?${params.toString()}`);
    renderFrameGrid(res.frames || []);
    $("indexResultCount").textContent = `${(res.frames || []).length} indexed frame(s) · ${res.mode || "filter"}`;
    return;
  }

  const ql = q.toLowerCase();

  // Client-side filter over exact exported snapshot
  const filtered = state.analyzedFrames.filter((f) => {
    if (t0 !== null && f.timestamp_sec < t0) return false;
    if (t1 !== null && f.timestamp_sec > t1) return false;
    if (zone && !(f.detections || []).some((d) => d.zone_id === zone)) return false;
    if (obj) {
      const hitObj =
        (f.detections || []).some((d) => (d.label || "").toLowerCase().includes(obj) || (d.color_attr || "").toLowerCase().includes(obj)) ||
        (f.caption || "").toLowerCase().includes(obj);
      if (!hitObj) return false;
    }
    if (ql) {
      const hay = [
        f.caption,
        ...(f.scene_tags || []).map((t) => t.tag),
        ...(f.detections || []).map((d) => `${d.color_attr || ""} ${d.label} ${d.zone_label || ""}`),
      ]
        .join(" ")
        .toLowerCase();
      if (!ql.split(/\s+/).every((tok) => hay.includes(tok))) return false;
    }
    return true;
  });
  renderFrameGrid(filtered);
  if (semantic && q) {
    $("indexResultCount").textContent = `${filtered.length} frame(s) · lexical (live CLIP vector encoding runs on FastAPI)`;
  }
}

function appendQaUser(text) {
  const el = document.createElement("div");
  el.className = "qa-msg qa-user";
  el.textContent = text;
  $("qaMessages").appendChild(el);
  $("qaMessages").scrollTop = $("qaMessages").scrollHeight;
}

function appendQaBot(text, citations, method = "") {
  const el = document.createElement("div");
  el.className = "qa-msg qa-bot";
  const body = document.createElement("div");
  body.textContent = text;
  el.appendChild(body);
  if (method) {
    const m = document.createElement("div");
    m.className = "small muted";
    m.style.marginTop = "4px";
    m.textContent = `Retrieval method: ${method}`;
    el.appendChild(m);
  }
  if (citations && citations.length) {
    const row = document.createElement("div");
    row.className = "qa-cites";
    citations.forEach((c) => {
      const b = document.createElement("button");
      b.className = "chip";
      b.textContent = `Frame #${c.frame_idx} @ ${c.wall_time_hms}`;
      b.addEventListener("click", () => openFrameModal(c.frame_id));
      row.appendChild(b);
    });
    el.appendChild(row);
  }
  $("qaMessages").appendChild(el);
  $("qaMessages").scrollTop = $("qaMessages").scrollHeight;
}

function localGroundedQa(question) {
  const sc = state.currentScenario;
  const ql = question.toLowerCase();
  const tracks = sc.tracks || [];
  const alerts = sc.alerts || [];
  const citeByFrameId = (fid) => {
    const f = (sc.frames || []).find((x) => x.frame_id === fid);
    return f ? { frame_id: f.frame_id, frame_idx: f.frame_idx, wall_time_hms: f.wall_time_hms } : null;
  };

  if (/summary|summarize|overview|what happened/.test(ql)) {
    return { answer: sc.summary_sentence, citations: tracks.slice(0, 4).map((t) => citeByFrameId(t.representative_frame_id)).filter(Boolean), method: "snapshot_summary" };
  }
  if (/alert|warning|loiter|battery|skew|safety|incident|midnight/.test(ql)) {
    if (!alerts.length) return { answer: "No alerts were triggered in this scenario.", citations: [], method: "snapshot_alerts" };
    return {
      answer: [`Found ${alerts.length} alert(s):`, ...alerts.map((a) => `- [${a.severity}] ${a.title} at ${a.wall_time_hms} — ${a.explanation}`)].join("\n"),
      citations: alerts.flatMap((a) => (a.frame_ids || []).slice(0, 1).map(citeByFrameId)).filter(Boolean),
      method: "snapshot_alerts",
    };
  }
  if (/twice|repeat|again|re-entry|reentry|return/.test(ql)) {
    const re = tracks.filter((t) => t.re_entry_of);
    if (!re.length) return { answer: "No tracked object exceeded the visual re-entry threshold.", citations: [], method: "snapshot_reentry" };
    return {
      answer: re.map((t) => `- ${t.track_id} resembles ${t.re_entry_of} (CLIP similarity ${t.re_entry_similarity}). Verify visually.`).join("\n"),
      citations: re.map((t) => citeByFrameId(t.representative_frame_id)).filter(Boolean),
      method: "snapshot_reentry",
    };
  }
  if (/what objects|how many|list objects|vehicles|cars|person|people|bicycle|truck|bus|buses/.test(ql)) {
    const lines = tracks.map((t) => `- ${t.track_id}: ${(t.dominant_attr || "")} ${t.label} (${t.first_wall_time}–${t.last_wall_time}, ${t.frame_count} ${t.frame_count === 1 ? "frame" : "frames"}, dwell ${t.dwell_seconds}s).`);
    return {
      answer: lines.length ? `Tracked ${tracks.length} unique object visit(s):\n${lines.join("\n")}` : "No objects detected above threshold.",
      citations: tracks.slice(0, 12).map((t) => citeByFrameId(t.representative_frame_id)).filter(Boolean),
      method: "snapshot_tracks",
    };
  }
  const stop = new Set(["a", "an", "the", "on", "in", "at", "of", "to", "for", "with", "and", "or", "show", "me", "find", "frames", "frame", "video", "clip"]);
  const toks = ql.replace(/[^a-z0-9\s]/g, " ").split(/\s+/).filter((t) => t.length >= 2 && !stop.has(t));
  const scored = state.analyzedFrames
    .map((f) => {
      const hay = [f.caption, ...(f.detections || []).map((d) => `${d.color_attr || ""} ${d.label}`)].join(" ").toLowerCase();
      const score = toks.reduce((s, tok) => s + (new RegExp(`\\b${tok}\\b`).test(hay) ? 1 : 0), 0);
      return { f, score };
    })
    .filter((x) => x.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, 4);
  if (!scored.length) {
    return { answer: `No indexed keyframe matched "${question}". Try asking about objects, alerts, re-entries, or colors.`, citations: [], method: "snapshot_lexical" };
  }
  return {
    answer: scored.map((x) => `- Frame #${x.f.frame_idx} (${x.f.wall_time_hms}): "${x.f.caption}"`).join("\n"),
    citations: scored.map((x) => ({ frame_id: x.f.frame_id, frame_idx: x.f.frame_idx, wall_time_hms: x.f.wall_time_hms })),
    method: "snapshot_lexical",
  };
}

async function handleAsk(question) {
  appendQaUser(question);
  let res;
  if (state.liveApi) {
    try {
      res = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, scenario_id: state.scenarioId }),
      }).then((r) => r.json());
    } catch {
      res = localGroundedQa(question);
    }
  } else {
    res = localGroundedQa(question);
  }
  appendQaBot(res.answer, res.citations || [], res.method || "");
}

function renderExperiments() {
  const c = $("experimentsContainer");
  const e = state.experiments;
  if (!e) {
    c.innerHTML = `<div class="card muted">experiments.json not found yet. Run <code>src/experiments.py</code>.</div>`;
    return;
  }

  const d = e.detector_comparison;
  const ssd = d.ssdlite;
  const frc = d.fasterrcnn_v2;
  const maxMs = Math.max(ssd.avg_ms_per_frame, frc.avg_ms_per_frame, 1);

  const fmtClasses = (obj) => Object.entries(obj || {}).map(([k, v]) => `${k}: ${v}`).join(", ");
  const ablationRows = e.gating_and_dedup_ablation.per_scenario
    .map(
      (r) => `
      <tr>
        <td>${esc(r.title)}</td>
        <td>${r.sampled_frames}</td>
        <td>${r.analyzed_frames}</td>
        <td><strong>${r.skip_rate_pct}%</strong></td>
        <td>${r.naive_compute_sec_est}s → <strong>${r.smart_compute_sec}s</strong></td>
        <td>${r.raw_frame_detections} → <strong>${r.deduplicated_tracks}</strong> (${r.log_noise_reduction_pct}% less noise)</td>
      </tr>`
    )
    .join("");

  const cb = e.clip_vs_blip;
  const probeRows = cb.semantic_search_probes
    .map(
      (p) => `
      <tr>
        <td>"${esc(p.query)}"</td>
        <td>${esc(p.top_scenario)} F#${p.top_frame_idx}</td>
        <td>${p.similarity}</td>
        <td>${esc(p.detected_objects.join(", ") || "empty")}</td>
        <td class="small muted">${esc(p.blip_caption)}</td>
      </tr>`
    )
    .join("");

  c.innerHTML = `
    <div class="card">
      <div class="card-head">
        <div>
          <h2>Experiment 1: Edge Detector (SSDLite320) vs Server Detector (Faster R-CNN v2)</h2>
          <p class="muted small">Measured on ${ssd.total_frames_tested} identical overhead parking-lot frames (CPU inference).</p>
        </div>
      </div>
      <table class="data-table">
        <thead><tr><th>Model</th><th>Avg Latency</th><th>P95 Latency</th><th>Total Detections</th><th>Avg Conf</th><th>Classes Found</th></tr></thead>
        <tbody>
          <tr>
            <td><strong>SSDLite320 MobileNetV3</strong></td>
            <td><div class="bar-wrap"><span>${ssd.avg_ms_per_frame} ms</span><div class="bar-bg"><div class="bar-fill" style="width:${(ssd.avg_ms_per_frame / maxMs) * 100}%"></div></div></div></td>
            <td>${ssd.p95_ms_per_frame} ms</td>
            <td>${ssd.total_detections}</td>
            <td>${ssd.avg_confidence}</td>
            <td>${esc(fmtClasses(ssd.class_counts))}</td>
          </tr>
          <tr>
            <td><strong>Faster R-CNN ResNet50-FPN v2</strong></td>
            <td><div class="bar-wrap"><span>${frc.avg_ms_per_frame} ms</span><div class="bar-bg"><div class="bar-fill" style="width:${(frc.avg_ms_per_frame / maxMs) * 100}%;background:#f97316"></div></div></div></td>
            <td>${frc.p95_ms_per_frame} ms</td>
            <td>${frc.total_detections}</td>
            <td>${frc.avg_confidence}</td>
            <td>${esc(fmtClasses(frc.class_counts))}</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="card">
      <div class="card-head"><h2>Experiment 2: Naive Per-Frame vs Motion-Gated + Tracked Pipeline</h2></div>
      <table class="data-table">
        <thead><tr><th>Scenario</th><th>Sampled</th><th>Analyzed</th><th>Skip Rate</th><th>Est Compute Saved</th><th>Log Noise Reduction</th></tr></thead>
        <tbody>${ablationRows}</tbody>
      </table>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <h2>Experiment 3: CLIP ViT-B/32 vs BLIP-base (Measured on ${cb.analyzed_keyframes_count} Keyframes)</h2>
          <p class="muted small">CLIP avg: <strong>${cb.clip_avg_ms} ms</strong> vs BLIP avg: <strong>${cb.blip_avg_ms} ms</strong> (CLIP is <strong>${cb.clip_speedup_factor}x faster</strong> and powers vector search + ReID; BLIP produces natural prose captions).</p>
        </div>
      </div>
      <table class="data-table">
        <thead><tr><th>Natural Query</th><th>Top-1 Frame</th><th>CLIP Sim</th><th>Detected Objects</th><th>BLIP Caption on That Frame</th></tr></thead>
        <tbody>${probeRows}</tbody>
      </table>
    </div>
  `;
}

function renderScaleEstimate() {
  const docks = Number($("dockSlider").value);
  $("dockCountLabel").textContent = String(docks);
  const sc = state.currentScenario;
  const skipFrac = sc && sc.sampled_frames ? sc.skipped_frames / sc.sampled_frames : 0.0;
  const refUsd = Math.max(0.0001, Number($("vlmPriceInput").value) || 0.0015);
  const trigPerDock = Math.max(1, Number($("triggersInput").value) || 400);
  const naiveDay = 30 * 86400 * refUsd * docks;
  const sampled2fpsDay = 2 * 86400 * refUsd * docks;
  const gatedDay = 2 * 86400 * (1 - skipFrac) * refUsd * docks;
  const triggeredDay = trigPerDock * refUsd * docks;

  $("scaleEstimateOut").innerHTML = `
    <div class="kpi-card"><span class="kpi-label">Naive 30 fps VLM</span><strong class="kpi-value">\$${Math.round(naiveDay).toLocaleString()}/day</strong><span class="kpi-sub">\$${refUsd}/image (editable)</span></div>
    <div class="kpi-card"><span class="kpi-label">Sampled 2 fps</span><strong class="kpi-value">\$${Math.round(sampled2fpsDay).toLocaleString()}/day</strong><span class="kpi-sub">15x fewer frames</span></div>
    <div class="kpi-card"><span class="kpi-label">Gated 2 fps (${Math.round(skipFrac * 100)}% skip)</span><strong class="kpi-value">\$${Math.round(gatedDay).toLocaleString()}/day</strong><span class="kpi-sub">Uses real clip skip rate</span></div>
    <div class="kpi-card"><span class="kpi-label">Edge-Triggered VLM</span><strong class="kpi-value" style="color:#15803d">\$${Math.round(triggeredDay).toLocaleString()}/day</strong><span class="kpi-sub">${trigPerDock} triggers/dock/day (editable)</span></div>
  `;
}

function renderTests() {
  const t = state.tests;
  if (!t) {
    $("testSummaryText").textContent = "No test_results.json found yet.";
    return;
  }
  $("testSummaryText").textContent = `${t.passed}/${t.total} passed · ${t.failed} failed · runtime ${t.duration_sec}s`;
  $("testResultsList").innerHTML = (t.tests || [])
    .map(
      (item) => `
      <div class="test-row">
        <span class="mono">${esc(item.name)}</span>
        <span class="badge ${item.status === "PASSED" ? "badge-ok" : "badge-CRITICAL"}">${esc(item.status)}</span>
      </div>`
    )
    .join("");
}

function populateRulesForm() {
  const r = state.rules;
  if (!r) return;
  $("ruleLoiterDwell").value = r.loitering.min_dwell_seconds;
  $("ruleLoiterDisp").value = r.loitering.max_displacement_px;
  $("ruleNightStart").value = r.night_window.start_hour;
  $("ruleNightEnd").value = r.night_window.end_hour;
  $("ruleReentrySim").value = r.vehicle_reentry.similarity_threshold;
  $("ruleMinBat").value = r.telemetry_safety.min_battery_pct;
}

function openFrameModal(frameId) {
  const f = (state.currentScenario.frames || []).find((x) => x.frame_id === frameId);
  if (!f) return;
  $("modalTitle").textContent = `Frame #${f.frame_idx} — ${f.wall_time_hms} (t=${f.timestamp_sec.toFixed(1)}s)`;
  $("modalImg").src = assetUrl(f.annotated_path || f.image_path);
  const t = f.telemetry || {};
  const dets = (f.detections || [])
    .map((d) => `<li><code>${esc(d.track_id || "")}</code> ${esc(d.color_attr || "")} <strong>${esc(d.label)}</strong> (${(d.confidence * 100).toFixed(1)}%) in ${esc(d.zone_label || "")}</li>`)
    .join("");
  $("modalBody").innerHTML = `
    <div><strong>BLIP Caption:</strong> ${esc(f.caption || "(none)")}</div>
    <div><strong>Gate:</strong> ${esc(f.gate_reason)} · Motion score: ${f.motion_score}</div>
    <div><strong>Telemetry (sim):</strong> Alt ${t.altitude_m}m · Bat ${t.battery_pct}% · Skew ${t.clock_skew_ms}ms · GPS (${t.lat}, ${t.lon})</div>
    <div><strong>Detections:</strong> ${dets ? `<ul style="margin-left:18px;margin-top:4px">${dets}</ul>` : "none above threshold"}</div>
  `;
  $("frameModal").hidden = false;
}

function bindEvents() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  $("btnViewAnnotated").addEventListener("click", () => {
    $("btnViewAnnotated").classList.add("active");
    $("btnViewVideo").classList.remove("active");
    $("stageImg").style.display = "block";
    $("stageVideo").style.display = "none";
  });
  $("btnViewVideo").addEventListener("click", () => {
    $("btnViewVideo").classList.add("active");
    $("btnViewAnnotated").classList.remove("active");
    $("stageImg").style.display = "none";
    $("stageVideo").style.display = "block";
  });

  $("frameScrubber").addEventListener("input", (e) => showFrameAtIndex(Number(e.target.value)));
  $("btnRunSearch").addEventListener("click", runFrameSearch);
  $("btnResetSearch").addEventListener("click", () => {
    $("filterQuery").value = "";
    $("filterObject").value = "";
    $("filterZone").value = "";
    $("filterStart").value = "";
    $("filterEnd").value = "";
    $("filterSemantic").checked = false;
    renderFrameGrid(state.analyzedFrames);
  });

  document.querySelectorAll(".quick-prompts .chip").forEach((c) => {
    c.addEventListener("click", () => handleAsk(c.dataset.q));
  });
  $("qaForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = $("qaInput").value.trim();
    if (!q) return;
    $("qaInput").value = "";
    handleAsk(q);
  });

  $("dockSlider").addEventListener("input", renderScaleEstimate);
  $("vlmPriceInput").addEventListener("input", renderScaleEstimate);
  $("triggersInput").addEventListener("input", renderScaleEstimate);

  $("modalClose").addEventListener("click", () => ($("frameModal").hidden = true));
  $("modalBackdrop").addEventListener("click", () => ($("frameModal").hidden = true));

  $("injectForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.liveApi) {
      $("injectResult").textContent = "Live event injection requires the FastAPI server (`uvicorn api.app:app`).";
      return;
    }
    const payload = {
      scenario_id: state.scenarioId,
      object_label: $("injObject").value,
      attribute: $("injAttr").value.trim(),
      zone_id: $("injZone").value,
      wall_time_hms: $("injTime").value.trim(),
      dwell_seconds: Number($("injDwell").value),
      displacement_px: Number($("injDisp").value),
      battery_pct: Number($("injBattery").value),
      altitude_m: Number($("injAlt").value),
    };
    const res = await fetch("/api/inject", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then((r) => r.json());
    $("injectResult").textContent = `Injected! Rule engine fired ${res.count} alert(s). Check Monitor & Alerts tab.`;
    await selectScenario(state.scenarioId);
  });

  $("btnClearInjected").addEventListener("click", async () => {
    if (!state.liveApi) return;
    await fetch(`/api/inject/${encodeURIComponent(state.scenarioId)}`, { method: "DELETE" });
    $("injectResult").textContent = "Cleared simulated test alerts.";
    await selectScenario(state.scenarioId);
  });

  $("rulesForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.liveApi) {
      $("rulesStatus").textContent = "Saving rules requires the Live API server.";
      return;
    }
    const updated = structuredClone(state.rules);
    updated.loitering.min_dwell_seconds = Number($("ruleLoiterDwell").value);
    updated.loitering.max_displacement_px = Number($("ruleLoiterDisp").value);
    updated.night_window.start_hour = Number($("ruleNightStart").value);
    updated.night_window.end_hour = Number($("ruleNightEnd").value);
    updated.vehicle_reentry.similarity_threshold = Number($("ruleReentrySim").value);
    updated.telemetry_safety.min_battery_pct = Number($("ruleMinBat").value);
    const res = await fetch("/api/rules", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(updated),
    }).then((r) => r.json());
    state.rules = updated;
    $("rulesStatus").textContent = `Rules saved & re-evaluated! Total alerts across scenarios: ${res.total_alerts}.`;
    await selectScenario(state.scenarioId);
  });

  $("btnRunTests").addEventListener("click", async () => {
    if (!state.liveApi) {
      $("testSummaryText").textContent = "Showing saved pytest results (live re-run requires FastAPI server).";
      return;
    }
    $("testSummaryText").textContent = "Running pytest live…";
    const res = await fetch("/api/tests/run", { method: "POST" }).then((r) => r.json());
    state.tests = res;
    renderTests();
  });
}

init().catch((err) => {
  console.error(err);
  $("summaryText").textContent = `Failed to load dashboard data: ${err.message}`;
});

