/* Valorant Coach AI – Frontend (ohne Build-Schritt, ohne Abhängigkeiten).
 * Alle Texte aus der API (auch KI-Ausgaben) werden per textContent eingefügt, nie als HTML. */
"use strict";

const CATEGORY = {
  crosshair_placement: "Crosshair Placement",
  aim_mechanics: "Aim & Mechanik",
  movement: "Movement & Peeking",
  positioning: "Positionierung",
  utility: "Utility",
  game_sense: "Game Sense",
  teamplay: "Teamplay & Trades",
  economy: "Economy",
};
const SITUATION = {
  opening_duel: "Eröffnungsduell", entry: "Entry", trade: "Trade", site_hold: "Site halten",
  retake: "Retake", post_plant: "Post-Plant", clutch: "Clutch", lurk: "Lurk", rotation: "Rotation",
  utility_execute: "Utility/Execute", eco_or_force: "Eco/Force", buy_phase: "Kaufphase",
  deathmatch_duel: "Deathmatch-Duell", other: "Sonstiges",
};
const OUTCOME = {
  kill: ["Kill", "good"], multi_kill: ["Multi-Kill", "good"], death: ["Tod", "bad"],
  kill_then_death: ["Kill, dann Tod", "warn"], survived: ["Überlebt", "good"],
  no_engagement: ["Kein Kontakt", ""], unclear: ["Unklar", ""],
};
const SIDE = { attack: "Angriff", defense: "Verteidigung", unknown: "Seite ?" };
const SEVERITY = { high: ["hoch", "bad"], medium: ["mittel", "warn"], low: ["gering", ""] };
const SHOT_MOTION_STATE = { high: "starke Bildbewegung", low: "geringe Bildbewegung", unknown: "unklar" };
const SHOT_MOTION_STATUS = {
  no_audio: "Das Video enthält keine Tonspur.",
  no_candidates: "In der Tonspur wurden keine Schusskandidaten gefunden.",
  unmeasurable: "Für die Schusskandidaten war keine Bildmessung möglich.",
};

const state = { config: null, poll: null, currentJob: null };

/* ---------------------------------------------------------------- Helfer */
function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style") el.setAttribute("style", v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}
const $ = (sel) => document.querySelector(sel);
const fmtTime = (s) => {
  s = Math.max(0, s || 0);
  const m = Math.floor(s / 60);
  const sec = (s % 60).toFixed(1).padStart(4, "0");
  return `${m}:${sec}`;
};
const fmtDate = (ts) => new Date(ts * 1000).toLocaleString("de-DE", { dateStyle: "short", timeStyle: "short" });
const scoreColor = (v, max = 10) => {
  const r = v / max;
  return r >= 0.7 ? "var(--teal)" : r >= 0.5 ? "var(--amber)" : "var(--red)";
};

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try { const j = await res.json(); if (j.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch (_) {}
    throw new Error(msg);
  }
  return res.status === 204 ? null : res.json();
}

function upload(path, formData, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", path);
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () => {
      let body = null;
      try { body = JSON.parse(xhr.responseText); } catch (_) {}
      if (xhr.status >= 200 && xhr.status < 300) resolve(body);
      else reject(new Error((body && body.detail) || `Upload fehlgeschlagen (${xhr.status})`));
    };
    xhr.onerror = () => reject(new Error("Netzwerkfehler beim Upload"));
    xhr.send(formData);
  });
}

function stopPolling() { if (state.poll) { clearTimeout(state.poll); state.poll = null; } }

function openLightbox(src, caption) {
  const lb = $("#lightbox");
  lb.querySelector("img").src = src;
  lb.querySelector(".lightbox-caption").textContent = caption || "";
  lb.hidden = false;
}
$("#lightbox").addEventListener("click", () => { $("#lightbox").hidden = true; });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("#lightbox").hidden = true; });

/* ---------------------------------------------------------------- Routing */
function route() {
  stopPolling();
  const hash = location.hash || "#/new";
  const [, page, id] = hash.split("/");
  document.querySelectorAll(".tabs a").forEach((a) =>
    a.classList.toggle("active", (page === "pro") === (a.dataset.tab === "pro")));
  document.querySelector(".layout").classList.toggle("no-sidebar", page === "pro");
  if (page === "analysis" && id) return showAnalysis(id);
  if (page === "pro") return showPro();
  return showNew();
}
window.addEventListener("hashchange", route);

/* ---------------------------------------------------------------- Sidebar */
async function refreshHistory() {
  let jobs = [];
  try { jobs = await api("/api/analyses"); } catch (_) { return; }
  const ul = $("#history");
  ul.replaceChildren();
  if (!jobs.length) { ul.append(h("li", { class: "muted small" }, "Noch keine Analysen.")); return; }
  const current = (location.hash.split("/")[2]) || "";
  for (const j of jobs) {
    const s = j.summary || {};
    const title = [s.map || j.hints?.map, s.agent || j.hints?.agent].filter(Boolean).join(" · ") || j.filename;
    let right = "";
    if (j.status === "done" && s.overall_score != null) right = h("span", { class: "h-score" }, s.overall_score);
    else if (j.status === "error") right = h("span", { class: "chip bad" }, "Fehler");
    else if (j.status !== "done") right = h("span", { class: "chip warn" }, `${Math.round((j.progress || 0) * 100)} %`);
    ul.append(h("li", {}, h("a", { href: `#/analysis/${j.id}`, class: j.id === current ? "active" : "" },
      h("div", { class: "h-top" }, h("span", {}, title), right),
      h("div", { class: "h-sub" }, `${fmtDate(j.created_at)} · ${j.filename}`))));
  }
}

/* ---------------------------------------------------------------- Neue Analyse */
function optionList(values, placeholder) {
  return [h("option", { value: "" }, placeholder), ...values.map((v) => h("option", { value: v }, v))];
}

function showNew() {
  const cfg = state.config || { maps: [], agents: [], ranks: [], extensions: [] };
  const demo = cfg.backend === "mock";
  let file = null;
  const fileInput = h("input", { type: "file", accept: cfg.extensions.join(",") + ",video/*", hidden: true });
  const fileName = h("div", { class: "file-name" });
  const drop = h("div", { class: "dropzone", onclick: () => fileInput.click() },
    h("div", { class: "big" }, "Gameplay-Video hierher ziehen"),
    h("div", { class: "muted small" }, "oder klicken zum Auswählen · " + cfg.extensions.join(" ")),
    fileName);
  const setFile = (f) => { file = f; fileName.textContent = f ? `${f.name} (${(f.size / 1e6).toFixed(0)} MB)` : ""; submit.disabled = !f; };
  fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("drag"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("drag"); if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]); });

  const agentInput = h("input", { type: "text", name: "agent", list: "agent-list", placeholder: "z.B. Jett" });
  const form = h("form", { class: "card" },
    h("h2", {}, "Neue Analyse"),
    drop, fileInput,
    h("div", { class: "form-grid" },
      h("div", { class: "field" }, h("label", {}, "Karte (optional)"), h("select", { name: "map" }, optionList(cfg.maps, "keine Angabe"))),
      h("div", { class: "field" }, h("label", {}, "Agent (optional)"), agentInput,
        h("datalist", { id: "agent-list" }, cfg.agents.map((a) => h("option", { value: a })))),
      demo ? h("div", { class: "field" }, h("label", {}, "Dein Rang (optional)"), h("select", { name: "rank" }, optionList(cfg.ranks, "keine Angabe"))) : null,
      demo ? h("div", { class: "field" }, h("label", {}, "Ton"),
        h("div", { class: "segmented" },
          h("label", {}, h("input", { type: "radio", name: "tone", value: "direkt", checked: true }), h("span", {}, "Brutal ehrlich")),
          h("label", {}, h("input", { type: "radio", name: "tone", value: "konstruktiv" }), h("span", {}, "Konstruktiv")))) : null,
      demo ? h("div", { class: "field full" }, h("label", {}, "Worauf soll der Coach achten? (optional)"),
        h("textarea", { name: "notes", placeholder: "z.B. Ich verliere ständig Eröffnungsduelle auf Angriff…" })) : null),
    h("div", { class: "row", style: "margin-top:18px" }));
  const submit = h("button", { class: "btn btn-primary", type: "submit", disabled: true }, "Analyse starten");
  const status = h("div", { class: "muted small" });
  const prog = h("div", { class: "progress", style: "flex:1; display:none" }, h("div", { style: "width:0%" }));
  form.lastChild.append(submit, prog, status);

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!file) return;
    const fd = new FormData(form);
    fd.append("file", file);
    submit.disabled = true; prog.style.display = ""; status.textContent = "Lade hoch …";
    try {
      const job = await upload("/api/analyses", fd, (f) => { prog.firstChild.style.width = `${(f * 100).toFixed(1)}%`; status.textContent = `Lade hoch … ${(f * 100).toFixed(0)} %`; });
      location.hash = `#/analysis/${job.id}`;
      refreshHistory();
    } catch (err) {
      status.textContent = ""; prog.style.display = "none"; submit.disabled = false;
      form.append(h("div", { class: "notice error", style: "margin-top:12px" }, err.message));
    }
  });

  const how = h("div", { class: "card" },
    h("h2", {}, "Dein VOD-Review"),
    h("p", {}, "Lade ein ganzes Match, einen Clip oder die Videoaufnahme eines im Spiel abgespielten Replays hoch."),
    h("p", {}, "Der lokale Report markiert Schlüsselszenen und schätzt die Bildbewegung kurz vor Schusskandidaten aus der Tonspur."),
    demo ? h("div", { class: "notice", style: "margin-top:16px" }, "Demo-Modus aktiv. Die Bewertungen sind Platzhalter.") : null);

  $("#main").replaceChildren(h("div", { class: "upload-hero" }, form, how));
  refreshHistory();
}

/* ---------------------------------------------------------------- Analyse anzeigen */
async function showAnalysis(id) {
  let data;
  try { data = await api(`/api/analyses/${id}`); }
  catch (err) { $("#main").replaceChildren(h("div", { class: "empty" }, err.message)); return; }
  refreshHistory();
  const { job, result } = data;
  state.currentJob = job;
  if (job.status === "queued" || job.status === "processing") {
    renderProgress(job);
    state.poll = setTimeout(() => showAnalysis(id), 1500);
    return;
  }
  if (job.status === "error") return renderError(job);
  renderReport(job, result);
}

function renderProgress(job) {
  const pct = Math.round((job.progress || 0) * 100);
  $("#main").replaceChildren(h("div", { class: "progress-wrap card" },
    h("div", { class: "spinner" }),
    h("h2", {}, job.status === "queued" ? "In der Warteschlange" : `Analyse läuft – ${pct} %`),
    h("div", { class: "progress" }, h("div", { style: `width:${pct}%` })),
    h("div", { class: "stage" }, job.stage || ""),
    h("p", { class: "muted small", style: "margin-top:18px" }, "Du kannst die Seite offen lassen – sie aktualisiert sich automatisch. Ein ganzes Match dauert je nach Länge einige Minuten.")));
}

function renderError(job) {
  $("#main").replaceChildren(h("div", { class: "card" },
    h("h2", {}, "Analyse fehlgeschlagen"),
    h("div", { class: "notice error" }, job.error || "Unbekannter Fehler"),
    h("div", { class: "row", style: "margin-top:16px" },
      h("button", { class: "btn btn-primary", onclick: () => retry(job.id) }, "Erneut versuchen"),
      h("button", { class: "btn btn-danger", onclick: () => removeJob(job.id) }, "Löschen"))));
}

async function retry(id) {
  try { await api(`/api/analyses/${id}/retry`, { method: "POST" }); showAnalysis(id); }
  catch (err) { alert(err.message); }
}
async function removeJob(id) {
  if (!confirm("Analyse inklusive Video löschen?")) return;
  try { await api(`/api/analyses/${id}`, { method: "DELETE" }); location.hash = "#/new"; refreshHistory(); }
  catch (err) { alert(err.message); }
}

function scoreRing(score) {
  const r = 70, c = 2 * Math.PI * r, frac = Math.max(0, Math.min(100, score || 0)) / 100;
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("width", "170"); svg.setAttribute("height", "170");
  const mk = (stroke, dash) => {
    const el = document.createElementNS(ns, "circle");
    el.setAttribute("cx", "85"); el.setAttribute("cy", "85"); el.setAttribute("r", String(r));
    el.setAttribute("fill", "none"); el.setAttribute("stroke", stroke); el.setAttribute("stroke-width", "12");
    if (dash) { el.setAttribute("stroke-dasharray", `${c * frac} ${c}`); el.setAttribute("stroke-linecap", "round"); }
    return el;
  };
  svg.append(mk("#2a3240"), mk(scoreColor(score, 100), true));
  return h("div", { class: "ring" }, svg, h("div", { class: "val" }, h("div", {}, h("b", {}, score ?? "–"), h("span", {}, "von 100"))));
}

function bar(score, max = 10) {
  return h("div", { class: "bar-track" }, h("div", { class: "bar-fill", style: `width:${(score / max) * 100}%; background:${scoreColor(score, max)}` }));
}

function renderShotMotion(metric, seek) {
  if (!metric) return null;
  const ratio = Number.isFinite(metric.high_ratio)
    ? new Intl.NumberFormat("de-DE", { style: "percent", maximumFractionDigits: 1 }).format(metric.high_ratio)
    : null;
  const events = metric.events || [];
  return h("section", { class: "card section" },
    h("h2", {}, "Bildbewegung vor Schusskandidaten"),
    h("p", { class: "muted small" }, "Die Zeitpunkte stammen aus der Tonspur. Auch andere laute Geräusche können als Kandidaten auftauchen. Optischer Fluss schätzt, wie stark sich das Bild kurz davor verändert. Kameraschwenks und Animationen können das Signal beeinflussen."),
    SHOT_MOTION_STATUS[metric.status] ? h("p", {}, SHOT_MOTION_STATUS[metric.status]) : null,
    h("p", {}, `${metric.measured} von ${metric.candidates} Schusskandidaten eindeutig eingestuft · ${metric.unknown} unklar`),
    metric.measured > 0
      ? h("p", {}, `${metric.high} mit starker und ${metric.low} mit geringer Bildbewegung`,
        ratio ? ` · ${ratio} der eindeutig eingestuften Kandidaten mit starker Bildbewegung` : null)
      : null,
    events.length
      ? h("details", { class: "motion-events" },
        h("summary", {}, "Zeitpunkte im Video"),
        h("div", { class: "row" }, events.map((e) => h("button", {
          class: "btn btn-ghost", type: "button", onclick: () => seek(e.time),
        }, `${fmtTime(e.time)} · ${SHOT_MOTION_STATE[e.state] || SHOT_MOTION_STATE.unknown}`))))
      : null);
}

const SHOT_MOVEMENT = { moving: ["in Bewegung", "bad"], still: ["im Stillstand", "good"], unclear: ["unklar", ""] };
const SHOTS_STATUS = {
  no_audio: "Das Video enthält keine Tonspur – ohne Schussgeräusche keine Messung.",
  no_candidates: "In der Tonspur wurden keine Schussgeräusche gefunden.",
  no_own_shots: "Kein eigener Schuss erkennbar. Wahrscheinlich passen Waffen- oder Munitionsbereich nicht zu deinem HUD – prüfe das mit `python -m coach hud-check video.mp4`.",
  unmeasurable: "Bei keinem eigenen Schuss ließ sich die Bewegung davor sicher messen.",
};
const fmtPct = (v) => new Intl.NumberFormat("de-DE", { style: "percent", maximumFractionDigits: 0 }).format(v);

function renderShots(metric, seek) {
  if (!metric) return null;
  const hasRatio = Number.isFinite(metric.moving_ratio);
  let tone = "";
  if (hasRatio && metric.calibrated) tone = metric.moving_ratio >= 0.2 ? "bad" : metric.moving_ratio <= 0.1 ? "good" : "warn";
  const stat = (label, value) => h("div", { class: "stat" }, h("b", {}, value ?? 0), h("span", {}, label));
  const events = metric.events || [];
  return h("section", { class: "card section shots-card" },
    h("h2", {}, "Schüsse in Bewegung"),
    h("div", { class: "shots-hero" },
      h("div", { class: `big-stat ${tone}` }, h("b", {}, hasRatio ? fmtPct(metric.moving_ratio) : "–"),
        h("span", {}, "der gemessenen eigenen Schüsse fielen in Bewegung")),
      h("div", { class: "stat-grid" },
        stat("Eigene Schüsse", metric.own_shots), stat("Gemessen", metric.measured), stat("In Bewegung", metric.moving),
        stat("Im Stillstand", metric.still), stat("Unklar", metric.unclear), stat("Nach Flick", metric.flicks))),
    SHOTS_STATUS[metric.status] ? h("div", { class: "notice", style: "margin-top:14px" }, SHOTS_STATUS[metric.status]) : null,
    metric.calibrated
      ? h("p", { class: "small", style: "margin-top:12px" }, h("span", { class: "chip good" }, "kalibriert"), " Schwellen stammen aus deinen Range-Clips.")
      : h("div", { class: "notice", style: "margin-top:14px" },
        "Noch nicht kalibriert – die Zahlen sind nur grob. Nimm vier kurze Range-Clips auf (stehend, laufend, Counter-Strafe, Flick) und führe ",
        h("code", {}, "python -m coach calibrate"), " aus. Anleitung im README."),
    h("p", { class: "muted small", style: "margin-top:12px" },
      "Eigene Schüsse werden am Rückstoß und an der Munitionsanzeige erkannt, Gegner- und Utility-Geräusche fallen raus. ",
      "Gemessen wird die Körperbewegung in den 0,2 s vor dem Schuss – Mausbewegung (Flicks, Tracking) zählt nicht als Fehler."),
    events.length
      ? h("details", { class: "motion-events" },
        h("summary", {}, `Alle eigenen Schüsse (${events.length})`),
        h("div", { class: "row" }, events.map((e) => {
          const [label, cls] = SHOT_MOVEMENT[e.movement] || SHOT_MOVEMENT.unclear;
          return h("button", { class: `btn btn-ghost shot-btn ${cls}`, type: "button", title: "1 s vor dem Schuss abspielen",
            onclick: () => seek(Math.max(0, e.time - 1)) }, `${fmtTime(e.time)} · ${label}${e.flick ? " · Flick" : ""}`);
        })))
      : null);
}

function renderReport(job, res) {
  const rep = res.report || {};
  const local = res.backend === "local";
  const shots = res.metrics?.shots;
  const showFindings = !local || Boolean(shots);
  const ov = res.overview || {};
  const tone = res.tone || job.tone;
  const moments = res.moments || [];
  const byIdx = Object.fromEntries(moments.map((m) => [m.index, m]));
  const frameUrl = (name) => `/api/analyses/${job.id}/frames/${encodeURIComponent(name)}`;
  let video = null;

  const jumpTo = (idx) => {
    const m = byIdx[idx];
    if (!m) return;
    const el = document.getElementById(`moment-${idx}`);
    if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
  };
  const seek = (t) => { if (video) { video.currentTime = Math.max(0, t); video.play().catch(() => {}); video.scrollIntoView({ behavior: "smooth", block: "center" }); } };
  const evidence = (list) => (list || []).filter((i) => byIdx[i]).map((i) =>
    h("span", { class: "chip link", onclick: () => jumpTo(i), title: "Zum Moment springen" }, `#${i} · ${fmtTime(byIdx[i].peak)}`));

  // Hero
  const meta = [ov.map && ov.map !== "unbekannt" ? `Karte: ${ov.map}` : null, ov.agent && ov.agent !== "unbekannt" ? `Agent: ${ov.agent}` : null,
    ov.game_mode && ov.game_mode !== "unbekannt" ? ov.game_mode : null, ov.final_score && ov.final_score !== "unbekannt" ? `Endstand ${ov.final_score}` : null,
    `${moments.length} Momente`].filter(Boolean);
  const hasScore = Number.isFinite(rep.overall_score);
  const hero = h("section", { class: hasScore ? "card hero" : "card" },
    hasScore ? scoreRing(rep.overall_score) : null,
    h("div", {},
      h("div", { class: "headline" }, rep.headline || "Analyse"),
      h("div", { class: "meta-row" },
        rep.estimated_level ? h("span", { class: "chip warn" }, `Niveau: ${rep.estimated_level}`) : null,
        meta.map((m) => h("span", { class: "chip" }, m)),
        res.backend === "mock" ? h("span", { class: "chip bad" }, "DEMO – keine echte Analyse") : null),
      h("p", {}, rep.summary || ""),
      h("div", { class: "row" },
        h("a", { class: "btn", href: `/api/analyses/${job.id}/report.md` }, "Als Markdown exportieren"),
        h("button", { class: "btn btn-ghost", onclick: () => retry(job.id) }, "Neu analysieren"),
        h("button", { class: "btn btn-ghost btn-danger", onclick: () => removeJob(job.id) }, "Löschen"))));

  // Kategorien
  const cats = !local && rep.category_scores?.length ? h("section", { class: "card section" }, h("h2", {}, "Kategorien"),
    h("div", { class: "bars" }, (rep.category_scores || []).map((c) => h("div", { class: "bar-row" },
      h("div", { class: "bar-head" }, h("span", {}, CATEGORY[c.category] || c.category), h("span", { style: `color:${scoreColor(c.score)}` }, `${c.score}/10`)),
      bar(c.score), h("div", { class: "verdict" }, c.verdict))))) : null;

  // Stärken / Schwächen
  const good = showFindings && rep.strengths?.length ? h("div", { class: "card col-good" }, h("h2", {}, "Was du gut machst"),
    (rep.strengths || []).map((s) => h("div", { class: "finding" }, h("h4", {}, s.title), h("div", { class: "small" }, s.detail),
      h("div", { class: "row", style: "margin-top:8px" }, evidence(s.evidence_moments))))) : null;
  const badTitle = tone === "direkt" ? "Was du kacke machst" : "Woran du arbeiten musst";
  const bad = showFindings && rep.weaknesses?.length ? h("div", { class: "card col-bad" }, h("h2", {}, badTitle),
    (rep.weaknesses || []).map((w) => h("div", { class: "finding" },
      h("h4", {}, h("span", { class: "prio" }, `#${w.priority}`), w.title, h("span", { class: "chip" }, CATEGORY[w.category] || w.category)),
      h("div", { class: "small" }, w.detail),
      h("dl", {}, h("dt", {}, "Warum wichtig"), h("dd", {}, w.why_it_matters), h("dt", {}, "So machen’s Pros"), h("dd", {}, w.how_pros_do_it),
        h("dt", {}, "Fix"), h("dd", { class: "fix" }, w.fix)),
      h("div", { class: "row", style: "margin-top:8px" }, evidence(w.evidence_moments))))) : null;

  // Fokus
  const focus = showFindings && rep.next_match_focus?.length ? h("section", { class: "section" }, h("h2", {}, "Fokus fürs nächste Match"),
    h("div", { class: "focus-list" }, rep.next_match_focus.map((f, i) => h("div", { class: "focus-item" }, h("span", {}, `${i + 1}`), f)))) : null;

  // Video + Timeline
  video = h("video", { controls: true, preload: "metadata", src: `/api/analyses/${job.id}/video` });
  const duration = res.video?.duration || 1;
  const markerColor = (m) => {
    if (local) return m.model_match ? "var(--teal)" : "#6b7280";
    const o = m.analysis?.outcome;
    if (!m.analysis) return "#4b5563";
    if (o === "death") return "var(--red)";
    if (o === "kill" || o === "multi_kill" || o === "survived") return "var(--teal)";
    if (o === "kill_then_death") return "var(--amber)";
    return "#6b7280";
  };
  const timeline = h("div", { class: "timeline" }, moments.map((m) => h("div", {
    class: "marker", title: `#${m.index} ${local ? "" : m.analysis?.title || ""} (${fmtTime(m.start)})`,
    style: `left:${(m.start / duration) * 100}%; width:${Math.max(0.6, ((m.end - m.start) / duration) * 100)}%; background:${markerColor(m)}`,
    onclick: () => { seek(m.start); },
  })), (shots?.events || []).map((e) => h("div", {
    class: `tick ${(SHOT_MOVEMENT[e.movement] || SHOT_MOVEMENT.unclear)[1]}`,
    title: `${fmtTime(e.time)} · Schuss ${(SHOT_MOVEMENT[e.movement] || SHOT_MOVEMENT.unclear)[0]}`,
    style: `left:${(e.time / duration) * 100}%`,
    onclick: () => seek(Math.max(0, e.time - 1)),
  })));
  const videoCard = h("section", { class: "card section video-card" }, h("h2", {}, "Video & Timeline"), video, timeline,
    local && shots
      ? h("div", { class: "legend" }, h("span", {}, h("i", { style: "background:#6b7280" }), "Schlüsselmoment"),
        h("span", {}, h("i", { style: "background:var(--red)" }), "Schuss in Bewegung"),
        h("span", {}, h("i", { style: "background:var(--teal)" }), "Schuss im Stillstand"))
      : local
      ? (moments.some((m) => m.model_match)
        ? h("div", { class: "legend" }, h("span", {}, h("i", { style: "background:var(--teal)" }), "Mit Referenz"),
          h("span", {}, h("i", { style: "background:#6b7280" }), "Schlüsselmoment"))
        : null)
      : h("div", { class: "legend" }, h("span", {}, h("i", { style: "background:var(--teal)" }), "Kill/überlebt"),
        h("span", {}, h("i", { style: "background:var(--red)" }), "Tod"), h("span", {}, h("i", { style: "background:var(--amber)" }), "Kill, dann Tod"),
        h("span", {}, h("i", { style: "background:#6b7280" }), "Sonstiges")),
    h("p", { class: "muted small", style: "margin-top:8px" }, "Klick auf einen Marker springt zur Stelle. MKV/AVI spielen manche Browser nicht ab – der Report funktioniert trotzdem."));

  // Momente
  const momentCards = moments.map((m) => renderMoment(m, frameUrl, seek, local));

  // Trainingsplan
  const drills = showFindings && rep.training_plan?.length ? h("section", { class: "card section" }, h("h2", {}, "Trainingsplan"),
    h("div", { class: "drills" }, (rep.training_plan || []).map((d) => h("div", { class: "drill" },
      h("h3", {}, d.name),
      h("div", { class: "drill-meta" }, h("span", { class: "chip" }, d.where), h("span", { class: "chip" }, `${d.duration_min} min`),
        h("span", { class: "chip warn" }, CATEGORY[d.focus] || d.focus)),
      h("div", { class: "small" }, d.instructions))))) : null;

  const progressNote = rep.progress_note ? h("section", { class: "card section" }, h("h2", {}, "Fortschritt"), h("p", {}, rep.progress_note)) : null;
  const u = res.usage || {};
  const usage = local ? h("div", { class: "usage" }, `Lokale Analyse · Dauer ${Math.round(res.elapsed_s || 0)} s`) : h("div", { class: "usage" },
    `${u.calls || 0} KI-Aufrufe · ${((u.input_tokens || 0) + (u.cache_read_input_tokens || 0) + (u.cache_creation_input_tokens || 0)).toLocaleString("de-DE")} Input-Tokens · `
    + `${(u.output_tokens || 0).toLocaleString("de-DE")} Output-Tokens · geschätzte Kosten ca. $${(u.estimated_cost_usd || 0).toFixed(2)}`
    + ` · ${res.model || res.backend} · Dauer ${Math.round(res.elapsed_s || 0)} s`);

  const findings = good && bad ? h("section", { class: "grid-2 section" }, good, bad) : good || bad;
  const shotCard = renderShots(shots, seek);
  $("#main").replaceChildren(...[hero, shotCard, cats, findings, focus, videoCard,
    shotCard ? null : renderShotMotion(res.metrics?.shot_motion, seek),
    h("section", { class: "section" }, h("h2", {}, "Schlüsselmomente"),
      res.reference_error ? h("p", { class: "notice" }, res.reference_error) : null,
      momentCards), drills, progressNote, usage].filter(Boolean));
  window.scrollTo(0, 0);
}

function renderMoment(m, frameUrl, seek, local) {
  const a = m.analysis;
  const frames = m.frames || [];
  const keyIdx = a && !local ? (a.key_frame_index || 1) - 1 : Math.floor(frames.length / 2);
  const key = frames[keyIdx] || frames[0];
  const keyImg = key ? h("img", { class: "keyframe", src: frameUrl(key.file), alt: "Schlüsselframe", loading: "lazy" }) : h("div");
  if (key) keyImg.addEventListener("click", () => openLightbox(keyImg.src, `Frame ${keyIdx + 1} · ${fmtTime(key.t)}`));
  const strip = h("div", { class: "filmstrip", style: `--filmstrip-columns:${Math.max(1, Math.min(8, frames.length))}` }, frames.map((f, i) => {
    const img = h("img", { src: frameUrl(f.file), loading: "lazy", class: i === keyIdx ? "key" : "", alt: `Frame ${i + 1}`, title: `Frame ${i + 1} · ${fmtTime(f.t)}` });
    img.addEventListener("click", () => openLightbox(img.src, `Frame ${i + 1} · ${fmtTime(f.t)}`));
    return img;
  }));
  const left = h("div", {}, keyImg, strip);
  const head = h("div", { class: "moment-head" },
    h("h3", {}, local ? `#${m.index} · ${fmtTime(m.start)}–${fmtTime(m.end)}` : `#${m.index} · ${a ? a.title : "Nicht analysiert"}`),
    h("button", { class: "btn btn-ghost", onclick: () => seek(m.start) }, `▶ ${fmtTime(m.start)}`));
  if (local) {
    const ref = m.model_match?.reference || a;
    return h("article", { class: "card moment", id: `moment-${m.index}` }, left,
      h("div", {}, head, m.model_match && ref ? renderReference(m.model_match, ref) : null,
        m.error ? h("p", { class: "muted small" }, m.error) : null));
  }
  if (!a) {
    return h("article", { class: "card moment", id: `moment-${m.index}` }, left,
      h("div", {}, head, h("div", { class: "notice error", style: "margin-top:10px" }, m.error || "Keine Analyse verfügbar")));
  }
  const [oText, oCls] = OUTCOME[a.outcome] || [a.outcome, ""];
  const chips = h("div", { class: "chips" },
    h("span", { class: "chip" }, `${fmtTime(m.start)}–${fmtTime(m.end)}`),
    h("span", { class: "chip" }, SITUATION[a.situation_type] || a.situation_type),
    h("span", { class: `chip ${oCls}` }, oText),
    h("span", { class: "chip" }, SIDE[a.side] || a.side),
    a.pov_is_player === false ? h("span", { class: "chip warn" }, "Spectator-Ansicht") : null,
    h("span", { class: `chip ${a.confidence === "low" ? "warn" : ""}` }, `Konfidenz: ${a.confidence}`),
    (a.tags || []).slice(0, 3).map((t) => h("span", { class: "chip" }, t)));
  const ratings = h("div", { class: "ratings" }, (a.ratings || []).filter((r) => r.score).map((r) =>
    h("div", { class: "rating", title: r.comment },
      h("div", { class: "bar-head" }, h("span", {}, CATEGORY[r.category] || r.category), h("b", {}, ` ${r.score}`)), bar(r.score))));
  const list = h("ul", { class: "list" },
    (a.mistakes || []).map((mk) => {
      const [sev, cls] = SEVERITY[mk.severity] || [mk.severity, ""];
      return h("li", { class: "bad" }, h("span", { class: "ico" }, "✕"), h("div", {},
        h("span", { class: `chip ${cls}` }, sev), " ", mk.description,
        mk.frame_index ? h("span", { class: "muted small" }, ` (Frame ${mk.frame_index})`) : null,
        h("div", { class: "fix small" }, `→ ${mk.fix}`)));
    }),
    (a.good_points || []).map((g) => h("li", { class: "good" }, h("span", { class: "ico" }, "✓"), h("div", {}, g))));
  const right = h("div", {}, head, chips,
    h("p", { class: "small" }, a.what_happened), ratings, list,
    a.pro_comparison ? h("div", { class: "pro-box" }, h("b", {}, "So spielt’s ein Pro: "), a.pro_comparison) : null);
  return h("article", { class: "card moment", id: `moment-${m.index}` }, left, right);
}

function renderReference(match, annotation) {
  return h("section", { class: "pro-box", "aria-label": "Trainingsreferenz" },
    h("h4", {}, "Ähnliche Trainingsszene"),
    h("p", { class: "muted small" }, match.source),
    h("p", {}, annotation.title),
    h("p", {}, annotation.what_happened?.replace(/^Ähnliche Trainingsszene:\s*/, "")),
    annotation.pro_comparison ? h("p", {}, h("b", {}, "Coaching-Notiz zur Referenz. "), annotation.pro_comparison) : null,
    h("ul", {},
      (annotation.good_points || []).map((point) => h("li", {}, point)),
      (annotation.mistakes || []).map((mistake) => h("li", {}, mistake.description, mistake.fix ? ` · ${mistake.fix}` : ""))));
}

/* ---------------------------------------------------------------- Pro-Bibliothek */
async function showPro() {
  const cfg = state.config || { maps: [], agents: [], extensions: [] };
  if (cfg.backend === "local") {
    const refsBox = h("div", { class: "refs" });
    const library = h("section", { class: "section", hidden: true }, h("h2", {}, "Gespeicherte Pro-Referenzen"), refsBox);
    $("#main").replaceChildren(
      h("div", { class: "card" }, h("h2", {}, "Referenzmodell trainieren"),
        h("p", {}, "Das optionale Modell ergänzt den Report um visuell ähnliche, annotierte Szenen."),
        h("p", {}, "Erfasse pro Trainingsszene den Clip, Start- und Endzeit, die Herkunft und eine menschliche Coaching-Annotation in einer JSON-Datei."),
        h("p", {}, "Führe den Trainingsbefehl im Projektordner aus und lade die Seite danach neu."),
        h("pre", {}, h("code", {}, "python -m coach train manifest.json")),
        cfg.has_model ? null : h("p", { class: "muted small" }, "Aktuell ist kein Referenzmodell eingerichtet.")),
      library);
    if (await loadRefs(refsBox)) library.hidden = false;
    return;
  }
  let file = null;
  const fileInput = h("input", { type: "file", accept: cfg.extensions.join(",") + ",video/*", hidden: true });
  const fileName = h("div", { class: "file-name" });
  const drop = h("div", { class: "dropzone", onclick: () => fileInput.click() },
    h("div", { class: "big" }, "Pro-VOD hierher ziehen"), h("div", { class: "muted small" }, "z.B. eine VCT-Spieler-POV oder ein Pro-Ranked-VOD"), fileName);
  const submit = h("button", { class: "btn btn-primary", type: "submit", disabled: true }, "In Bibliothek aufnehmen");
  const setFile = (f) => { file = f; fileName.textContent = f ? f.name : ""; submit.disabled = !f; };
  fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("drag"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("drag"); if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]); });
  const status = h("div", { class: "muted small" });
  const form = h("form", { class: "card" },
    h("h2", {}, "Pro-VOD hinzufügen"),
    h("p", { class: "muted small" }, "Im Demo-Modus werden Schlüsselmomente extrahiert und mit Platzhaltertext als Referenz gespeichert."),
    drop, fileInput,
    h("div", { class: "form-grid" },
      h("div", { class: "field" }, h("label", {}, "Spieler"), h("input", { type: "text", name: "player", placeholder: "Name des Pros" })),
      h("div", { class: "field" }, h("label", {}, "Team"), h("input", { type: "text", name: "team" })),
      h("div", { class: "field" }, h("label", {}, "Karte"), h("select", { name: "map" }, optionList(cfg.maps, "unbekannt"))),
      h("div", { class: "field" }, h("label", {}, "Agent"), h("input", { type: "text", name: "agent", list: "agent-list-pro" }),
        h("datalist", { id: "agent-list-pro" }, cfg.agents.map((a) => h("option", { value: a })))),
      h("div", { class: "field" }, h("label", {}, "Event"), h("input", { type: "text", name: "event", placeholder: "z.B. VCT Masters" })),
      h("div", { class: "field" }, h("label", {}, "Max. Momente"), h("input", { type: "number", name: "max_moments", value: "12", min: "1", max: "40" }))),
    h("div", { class: "row", style: "margin-top:16px" }, submit, status));
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!file) return;
    const fd = new FormData(form); fd.append("file", file);
    submit.disabled = true;
    try {
      await upload("/api/pro/ingest", fd, (f) => { status.textContent = `Lade hoch … ${(f * 100).toFixed(0)} %`; });
      status.textContent = "Wird verarbeitet …"; setFile(null); form.reset();
      loadProJobs(jobsBox);
    } catch (err) { status.textContent = err.message; submit.disabled = false; }
  });

  const jobsBox = h("div", { class: "jobs-mini" });
  const refsBox = h("div", { class: "refs" });
  $("#main").replaceChildren(
    h("div", { class: "grid-2" }, form, h("div", { class: "card" }, h("h2", {}, "Verarbeitung"), jobsBox)),
    h("section", { class: "section" }, h("h2", {}, "Pro-Referenzen"), refsBox));
  loadProJobs(jobsBox);
  loadRefs(refsBox);
}

async function loadProJobs(box) {
  let jobs = [];
  try { jobs = await api("/api/pro/jobs"); } catch (_) {}
  box.replaceChildren();
  if (!jobs.length) box.append(h("div", { class: "muted small" }, "Noch keine Pro-VODs verarbeitet."));
  let active = false;
  for (const j of jobs.slice(0, 8)) {
    const pct = Math.round((j.progress || 0) * 100);
    let right;
    if (j.status === "done") right = h("span", { class: "chip good" }, `${j.summary?.added ?? 0} Referenzen`);
    else if (j.status === "error") right = h("span", { class: "chip bad", title: j.error }, "Fehler");
    else { active = true; right = h("div", { class: "progress" }, h("div", { style: `width:${pct}%` })); }
    box.append(h("div", { class: "job-mini" }, h("div", {}, h("b", {}, j.meta?.player || j.filename), h("div", { class: "muted small" }, j.status === "error" ? j.error : (j.stage || ""))), right));
  }
  if (active && location.hash.startsWith("#/pro")) {
    state.poll = setTimeout(() => { loadProJobs(box); loadRefs(document.querySelector(".refs")); }, 2000);
  }
}

async function loadRefs(box) {
  if (!box) return;
  let refs = [];
  try { refs = await api("/api/pro/refs"); } catch (_) {}
  box.replaceChildren();
  if (!refs.length) { box.append(h("div", { class: "empty card" }, "Die Pro-Bibliothek ist leer.")); return 0; }
  for (const r of refs) {
    const a = r.annotation || {}, m = r.meta || {};
    const img = r.frame ? h("img", { src: `/api/pro/refs/${r.id}/frame`, loading: "lazy", alt: "Pro-Frame" }) : null;
    if (img) img.addEventListener("click", () => openLightbox(img.src, a.title));
    box.append(h("div", { class: "card ref" }, img,
      h("h3", {}, a.title || "Pro-Moment"),
      h("div", { class: "row" }, [m.player, m.team, m.map, m.agent].filter(Boolean).map((x) => h("span", { class: "chip" }, x)),
        h("span", { class: "chip warn" }, SITUATION[a.situation_type] || a.situation_type)),
      h("p", { class: "small", style: "margin-top:8px" }, a.description || ""),
      h("ul", {}, (a.key_principles || []).map((p) => h("li", {}, p))),
      h("div", { class: "row", style: "margin-top:10px" }, h("button", { class: "btn btn-ghost btn-danger", onclick: async () => {
        if (!confirm("Referenz löschen?")) return;
        await api(`/api/pro/refs/${r.id}`, { method: "DELETE" }); loadRefs(box);
      } }, "Löschen"))));
  }
  return refs.length;
}

/* ---------------------------------------------------------------- Start */
(async function init() {
  try {
    state.config = await api("/api/config");
    const pill = $("#backend-pill");
    if (state.config.backend === "local") $("#pro-tab").textContent = "Referenzmodell";
    if (state.config.backend === "mock") { pill.textContent = "Demo-Modus (ohne KI)"; pill.className = "pill warn"; }
    else { pill.textContent = "Lokale Analyse"; pill.className = "pill ok"; }
  } catch (err) {
    $("#backend-pill").textContent = "Server nicht erreichbar";
  }
  route();
})();
