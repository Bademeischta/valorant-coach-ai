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
  const tab = page === "pro" || page === "calibration" ? page : "analysis";
  document.querySelectorAll(".tabs a").forEach((a) => a.classList.toggle("active", a.dataset.tab === tab));
  document.querySelector(".layout").classList.toggle("no-sidebar", tab !== "analysis");
  if (page === "calibration") return showCalibration();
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
    demo ? h("div", { class: "notice", style: "margin-top:16px" }, "Demo-Modus aktiv. Die Bewertungen sind Platzhalter.") : null,
    !demo && cfg.calibrated === false ? h("div", { class: "notice", style: "margin-top:16px" },
      "Tipp: Einmal mit vier kurzen Range-Clips kalibrieren, dann bekommst du ein echtes Urteil statt nur Zahlen. ",
      h("a", { href: "#/calibration" }, "Zur Kalibrierung →")) : null);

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
  no_own_shots: "Bei keinem Schussgeräusch ist die Munition gesunken – kein eigener Schuss bestätigt. Prüfe unter „Erkannte Bildbereiche“, ob die Munitionsanzeige gelesen wird.",
  ammo_unreadable: "Die Munitionsanzeige war nicht lesbar. Ohne sie lassen sich eigene Schüsse nicht von Gegnerschüssen und Nachladen unterscheiden – deshalb wird nichts gezählt. Siehe „Erkannte Bildbereiche“ unten.",
  unmeasurable: "Bei keinem eigenen Schuss ließ sich die Bewegung davor sicher messen.",
};
const fmtPct = (v) => new Intl.NumberFormat("de-DE", { style: "percent", maximumFractionDigits: 0 }).format(v);

const DIRECTION = { lateral: "seitlich", forward: "vor/zurück", diagonal: "diagonal", vertical: "im Sprung" };
const SHOT_TYPE = { tap: "Tap", burst: "Burst", spray: "Spray" };

function trendChart(history, currentId) {
  const ns = "http://www.w3.org/2000/svg";
  const W = 640, H = 150, padL = 36, padR = 12, padT = 12, padB = 28;
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("class", "trend");
  const el = (tag, attrs, text) => {
    const n = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (text) n.textContent = text;
    svg.append(n);
    return n;
  };
  const x = (i) => padL + (history.length === 1 ? 0.5 : i / (history.length - 1)) * (W - padL - padR);
  const y = (v) => padT + (1 - Math.min(1, v)) * (H - padT - padB);
  for (const [v, label, cls] of [[0.2, "20 %", "bad"], [0.1, "10 %", "good"]]) {
    el("line", { x1: padL, x2: W - padR, y1: y(v), y2: y(v), class: `ref ${cls}` });
    el("text", { x: 4, y: y(v) + 4, class: "axis" }, label);
  }
  el("polyline", { points: history.map((h, i) => `${x(i)},${y(h.moving_ratio)}`).join(" "), class: "line" });
  history.forEach((h, i) => {
    const c = el("circle", { cx: x(i), cy: y(h.moving_ratio), r: h.id === currentId ? 6 : 4, class: h.id === currentId ? "dot current" : "dot" });
    const t = document.createElementNS(ns, "title");
    t.textContent = `${h.date}: ${fmtPct(h.moving_ratio)} in Bewegung (${h.measured} Schüsse)${h.calibrated ? "" : ", unkalibriert"}`;
    c.append(t);
    if (history.length <= 8 || i === 0 || i === history.length - 1 || h.id === currentId) {
      el("text", { x: x(i), y: H - 8, class: "axis", "text-anchor": "middle" }, h.date.slice(0, 5));
    }
  });
  return svg;
}

function renderShots(metric, seek, frameUrl, jobId) {
  if (!metric) return null;
  const hasRatio = Number.isFinite(metric.moving_ratio);
  const validated = Boolean(metric.validated);
  let tone = "";
  if (hasRatio && validated) tone = metric.moving_ratio >= 0.2 ? "bad" : metric.moving_ratio <= 0.1 ? "good" : "warn";
  const stat = (label, value) => h("div", { class: "stat" }, h("b", {}, value ?? 0), h("span", {}, label));
  const events = metric.events || [];
  const dirs = metric.directions || {};
  const groups = metric.shot_groups || {};
  const setup = metric.setup || null;

  // Verlauf über mehrere Matches (wird nachgeladen)
  const trendBox = h("div", { class: "trend-box" });
  api("/api/progress").then((history) => {
    if (history.length >= 2) {
      trendBox.append(h("h3", {}, "Dein Verlauf"), trendChart(history, jobId),
        h("p", { class: "muted small" }, "Anteil der Schüsse in Bewegung pro analysiertem Match. Unter 10 % ist sauber, über 20 % eine Baustelle."));
    }
  }).catch(() => {});

  // Galerie: jedes Bild = Moment kurz vor dem Schuss
  const gallery = h("div", { class: "shot-gallery" });
  let filter = "all";
  const renderGallery = () => {
    gallery.replaceChildren(...events.filter((e) => filter === "all" || e.movement === filter).map((e) => {
      const [label, cls] = SHOT_MOVEMENT[e.movement] || SHOT_MOVEMENT.unclear;
      const ammo = e.ammo && e.ammo[0] != null && e.ammo[1] != null ? `Munition ${e.ammo[0]}→${e.ammo[1]}` : null;
      const caption = [fmtTime(e.time), label, e.direction ? DIRECTION[e.direction] : null, SHOT_TYPE[e.shot_type],
        e.flick ? "Flick" : null, ammo].filter(Boolean).join(" · ");
      return h("button", { class: `shot-tile ${cls}`, type: "button", title: `${caption} – 1 s davor abspielen`, onclick: () => seek(Math.max(0, e.time - 1)) },
        e.thumb ? h("img", { src: frameUrl(e.thumb), loading: "lazy", alt: caption }) : h("div", { class: "no-thumb" }, "kein Bild"),
        h("span", {}, caption));
    }));
  };
  renderGallery();
  const filterBtn = (key, text, count) => {
    const b = h("button", { class: `btn btn-ghost filter${key === filter ? " active" : ""}`, type: "button", onclick: () => {
      filter = key; renderGallery();
      b.parentElement.querySelectorAll(".filter").forEach((x) => x.classList.toggle("active", x === b));
    } }, `${text} (${count})`);
    return b;
  };

  const chips = [];
  for (const [k, text] of Object.entries(DIRECTION)) if (dirs[k]) chips.push(h("span", { class: "chip bad" }, `${dirs[k]}× ${text}`));
  for (const [k, text] of Object.entries(SHOT_TYPE)) if (groups[k]) chips.push(h("span", { class: "chip" }, `${groups[k]}× ${text}`));

  return h("section", { class: "card section shots-card" },
    h("h2", {}, "Schüsse in Bewegung ", validated ? null : h("span", { class: "chip warn" }, "experimentell")),
    h("div", { class: "shots-hero" },
      h("div", { class: `big-stat ${tone}` }, h("b", {}, hasRatio ? fmtPct(metric.moving_ratio) : "–"),
        h("span", {}, "der gemessenen eigenen Schüsse fielen in Bewegung")),
      h("div", { class: "stat-grid" },
        stat("Eigene Schüsse", metric.own_shots), stat("Gemessen", metric.measured), stat("In Bewegung", metric.moving),
        stat("Im Stillstand", metric.still),
        stat("Erster Schuss in Bewegung", Number.isFinite(metric.first_moving_ratio) ? fmtPct(metric.first_moving_ratio) : "–"),
        stat("Nachladen erkannt", metric.reload_sounds))),
    chips.length ? h("div", { class: "row", style: "margin-top:12px" }, h("span", { class: "muted small" }, "Richtung / Schussart:"), chips) : null,
    SHOTS_STATUS[metric.status] ? h("div", { class: "notice", style: "margin-top:14px" }, SHOTS_STATUS[metric.status]) : null,
    validated
      ? h("p", { class: "small", style: "margin-top:12px" }, h("span", { class: "chip good" }, "geprüft"),
        " Kalibriert und an separaten Aufnahmen bestätigt – die Einschätzung unten ist freigeschaltet.")
      : h("div", { class: "notice", style: "margin-top:14px" },
        "Experimentell – diese Zahlen sind noch nicht an deinen Aufnahmen bestätigt, deshalb gibt es kein Urteil. ",
        metric.calibration_note ? `${metric.calibration_note} ` : "",
        h("a", { href: "#/calibration" }, metric.calibrated ? "Jetzt mit neuen Aufnahmen prüfen →" : "Jetzt kalibrieren →")),
    Number.isFinite(metric.median_stop_ms)
      ? h("p", { class: "small", style: "margin-top:10px" }, `Bei gestoppten Schüssen lag der Stopp im Mittel ${metric.median_stop_ms} ms vor dem Schuss.`)
      : null,
    trendBox,
    events.length
      ? h("details", { class: "motion-events", open: events.length <= 40 },
        h("summary", {}, `Alle eigenen Schüsse (${events.length})`),
        h("div", { class: "row", style: "margin-bottom:10px" },
          filterBtn("all", "Alle", events.length),
          filterBtn("moving", "In Bewegung", events.filter((e) => e.movement === "moving").length),
          filterBtn("still", "Im Stillstand", events.filter((e) => e.movement === "still").length),
          filterBtn("unclear", "Unklar", events.filter((e) => e.movement === "unclear").length)),
        gallery)
      : null,
    setup ? h("details", { class: "motion-events" },
      h("summary", {}, "Erkannte Bildbereiche ansehen"),
      setupInfo(metric, setup),
      setup.preview ? h("img", { class: "hud-preview", src: frameUrl(setup.preview), loading: "lazy", alt: "Erkannte Bildbereiche" }) : null) : null,
    h("p", { class: "muted small", style: "margin-top:12px" },
      "Ein Geräusch zählt nur als eigener Schuss, wenn die Munition direkt danach sinkt – Nachladen, Gegner- und Utility-Geräusche fallen raus. ",
      "Gemessen wird die Körperbewegung unmittelbar vor dem Schuss – Mausbewegung (Flicks, Tracking) zählt nicht als Fehler."));
}

const SOURCE = { auto: "automatisch erkannt", valorant: "Valorant-Wert für dieses Format", video: "aus dem Video geschätzt", calibration: "aus der Kalibrierung", config: "Einstellung" };

function setupInfo(metric, setup) {
  const geo = setup.geometry;
  const [x0, y0, x1, y1] = geo.content;
  const ammo = metric.ammo || {};
  return h("ul", { class: "setup-list small" },
    h("li", {}, `Spielbild ${x1 - x0}×${y1 - y0} (${geo.aspect.toFixed(2)}:1)`, geo.letterboxed ? " – schwarze Balken abgeschnitten" : ""),
    h("li", {}, `Sichtfeld ${setup.hfov_deg}° (${SOURCE[setup.sources.hfov] || setup.sources.hfov})`),
    h("li", {}, `Munitionsanzeige: ${SOURCE[setup.sources.ammo] || setup.sources.ammo}, lesbar bei ${fmtPct(ammo.readable_ratio || 0)} der Schussgeräusche`),
    h("li", {}, `Waffe: ${SOURCE[setup.sources.weapon] || setup.sources.weapon}`),
    setup.av_offset_ms ? h("li", {}, `Ton ${setup.av_offset_ms > 0 ? "+" : ""}${setup.av_offset_ms} ms gegenüber dem Bild versetzt – automatisch ausgeglichen`) : null,
    setup.sources.static_overlay ? h("li", {}, "Statische Einblendungen (z.B. Wasserzeichen) ausgeblendet") : null,
    h("li", { class: "muted" }, "Rot = reagiert auf Schüsse, Grün = Bereich für die Bewegungsmessung. Im Bild steht die gelesene Munition."));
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
  const shotCard = renderShots(shots, seek, frameUrl, job.id);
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

/* ---------------------------------------------------------------- Kalibrierung */
const CAL_LABELS = {
  still: ["Stehend", "Stillstehen (keine Taste) und schießen"],
  moving: ["Im Laufen", "In EINE Richtung durchlaufen (nur A oder nur D halten) und dabei schießen – nicht hin und her wechseln"],
  counter_strafe: ["Counter-Strafe", "Laufen, Gegentaste antippen, im Stillstand schießen, weiterlaufen – wird nicht bewertet, zeigt dir, wie sauber du stoppst"],
  flick: ["Flick", "Stillstehen, Maus schnell zu einem Ziel reißen, schießen"],
};
// Kalibrierung: abgerundet, damit 84,6 % nicht als "85 %" neben einer 85-%-Grenze steht
const pctOrDash = (v) => (Number.isFinite(v) ? `${Math.floor(v * 100 + 1e-9)} %` : "–");

function labelTable(perLabel) {
  const tone = (v, good, warn) => v == null ? "" : v >= good ? "good-text" : v >= warn ? "warn-text" : "bad-text";
  const rows = Object.entries(perLabel || {}).map(([label, r]) => h("tr", {},
    h("td", {}, (CAL_LABELS[label] || [label])[0]),
    h("td", {}, r.bullets ?? r.shots),
    h("td", { class: tone(r.own_detected, 0.85, 0.6) }, pctOrDash(r.own_detected)),
    h("td", {}, r.moving), h("td", {}, r.still), h("td", {}, r.unclear),
    r.skill ? h("td", { class: "muted" }, "Übung") : h("td", { class: tone(r.correct, 0.85, 0.7) }, pctOrDash(r.correct))));
  const cs = (perLabel || {}).counter_strafe;
  const csTotal = cs ? cs.still + cs.moving + cs.unclear : 0;
  return h("div", {},
    h("table", { class: "cal-table" },
      h("thead", {}, h("tr", {}, ["Clip-Art", "Kugeln", "davon gefunden", "bewegt", "still", "unklar", "richtig"].map((t) => h("th", {}, t)))),
      h("tbody", {}, rows)),
    csTotal ? h("p", {}, h("b", {}, "Deine Counter-Strafes: "),
      `${cs.still} von ${csTotal} ersten Schüssen im Stillstand (${Math.round(100 * cs.still / csTotal)} %), `,
      `${cs.moving} noch in Bewegung, ${cs.unclear} unklar. `,
      h("span", { class: "muted small" }, "Das ist dein Ergebnis, keine Bedingung für die Kalibrierung.")) : null,
    h("p", { class: "muted small" }, "Kugeln = laut Munitionsanzeige abgegeben, gefunden = davon einem Schussgeräusch zugeordnet. ",
      "Bewegt/still/richtig gelten für Einzelschüsse und den ersten Schuss jeder Salve – Folgeschüsse sind vom Rückstoß beeinflusst."));
}

function clipDiagnostics(clips) {
  const items = (clips || []).filter((c) => c.ammo).map((c) => {
    const a = c.ammo;
    return h("li", {},
      h("b", {}, `${(CAL_LABELS[c.label] || [c.label])[0]}: `),
      `Munition lesbar ${fmtPct(a.readable || 0)}, ${a.bullets} Kugeln, ${a.matched} gefunden, ${a.sounds} Geräusche, `,
      `Anzeige ${a.source === "auto" ? "automatisch gefunden" : "Standardbereich (nicht gefunden)"}`,
      a.av_offset_ms ? `, Ton ${a.av_offset_ms > 0 ? "+" : ""}${a.av_offset_ms} ms versetzt (ausgeglichen)` : "");
  });
  return items.length ? h("details", { class: "small" }, h("summary", {}, "Details pro Clip"), h("ul", { class: "setup-list" }, items)) : null;
}

function failureList(failures) {
  return (failures || []).length
    ? h("ul", { class: "fail-list" }, failures.map((f) => h("li", {}, f)))
    : null;
}

function calibrationResult(result) {
  const rep = result.report, thr = result.thresholds;
  return h("div", {},
    h("p", { class: "small" },
      result.passed ? h("span", { class: "chip good" }, "bestanden") : h("span", { class: "chip bad" }, "nicht bestanden"),
      ` erstellt am ${new Date(result.created_at).toLocaleString("de-DE")} aus ${result.clips.length} Clips.`,
      result.passed ? "" : " Diese Schwellen werden nicht verwendet."),
    failureList(result.failures),
    h("div", { class: "stat-grid cal-stats" },
      h("div", { class: "stat" }, h("b", {}, Number.isFinite(rep.translation.accuracy) ? `${(rep.translation.accuracy * 100).toFixed(1).replace(".", ",")} %` : "–"), h("span", {}, "Trennschärfe Laufen/Stehen (nötig 90 %)")),
      h("div", { class: "stat" }, h("b", {}, result.hfov_deg ? `${result.hfov_deg}°` : "–"), h("span", {}, "Sichtfeld")),
      h("div", { class: "stat" }, h("b", {}, rep.viewmodel.used ? "ja" : "nein"), h("span", {}, "Waffen-Wippen genutzt"))),
    labelTable(rep.per_label),
    clipDiagnostics(result.clips),
    h("p", { class: "muted small" },
      `Schwellen: still ≤ ${thr.still_translation_dps.toFixed(1)} °/s, bewegt ≥ ${thr.moving_translation_dps.toFixed(1)} °/s, `,
      `Flick ab ${Math.round(thr.flick_dps)} °/s`,
      thr.rotation_leak ? `, Drehausgleich ${(thr.rotation_leak * 100).toFixed(1)} %.` : ".",
      result.aspect ? ` Gilt für Aufnahmen im Format ${result.aspect.toFixed(2)}:1 – bei anderer Auflösung neu kalibrieren.` : ""));
}

function clipForm({ title, intro, buttonText, endpoint, onDone }) {
  const inputs = {};
  const slots = Object.entries(CAL_LABELS).map(([key, [label, text]]) => {
    const input = h("input", { type: "file", multiple: true, accept: (state.config?.extensions || []).join(",") + ",video/*", name: key });
    const names = h("div", { class: "file-name small" });
    input.addEventListener("change", () => { names.textContent = [...input.files].map((f) => f.name).join(", "); });
    inputs[key] = input;
    const required = key === "still" || key === "moving";
    return h("label", { class: "cal-slot" }, h("b", {}, label, required ? " *" : " (empfohlen)"), h("span", { class: "muted small" }, text), input, names);
  });
  const progress = h("div", { class: "progress", style: "display:none; margin-top:14px" }, h("div", { style: "width:0%" }));
  const statusText = h("div", { class: "muted small", style: "margin-top:8px" });
  const button = h("button", { class: "btn btn-primary", type: "submit" }, buttonText);
  const form = h("form", { class: "card" }, h("h2", {}, title), h("p", { class: "small" }, intro),
    h("div", { class: "cal-slots" }, slots),
    h("div", { class: "row", style: "margin-top:14px" }, button, h("span", { class: "muted small" }, "* Pflicht. Die Clips werden nach der Auswertung gelöscht.")),
    progress, statusText);
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!inputs.still.files.length || !inputs.moving.files.length) { statusText.textContent = "Bitte mindestens „Stehend“ und „Im Laufen“ auswählen."; return; }
    const fd = new FormData();
    for (const [key, input] of Object.entries(inputs)) for (const f of input.files) fd.append(key, f);
    button.disabled = true; progress.style.display = "";
    try {
      const job = await upload(endpoint, fd, (f) => { progress.firstChild.style.width = `${(f * 50).toFixed(0)}%`; statusText.textContent = `Lade hoch … ${(f * 100).toFixed(0)} %`; });
      const poll = async () => {
        const data = await api(`/api/calibration/jobs/${job.id}`);
        const j = data.job;
        progress.firstChild.style.width = `${(50 + 50 * (j.progress || 0)).toFixed(0)}%`;
        statusText.textContent = j.stage || "";
        if (j.status === "done") { onDone(); return; }
        if (j.status === "error") { statusText.textContent = j.error; button.disabled = false; return; }
        state.poll = setTimeout(poll, 1000);
      };
      poll();
    } catch (err) { statusText.textContent = err.message; button.disabled = false; }
  });
  return form;
}

async function refreshConfig() {
  try { state.config = await api("/api/config"); } catch (_) {}
  updatePill();
}

async function showCalibration() {
  let current = { calibrated: false, validated: false, result: null, reason: null };
  try { current = await api("/api/calibration"); } catch (_) {}
  const result = current.result;
  const validation = result?.validation;
  const done = async () => { await refreshConfig(); showCalibration(); };

  const steps = h("div", { class: "card" }, h("h2", {}, "So wird der Coach zuverlässig"),
    h("ol", { class: "steps small" },
      h("li", { class: result?.passed ? "done" : "" }, h("b", {}, "Kalibrieren: "), "Range-Clips mit bekannter Bewegung hochladen. Muss die Qualitätsgrenze bestehen."),
      h("li", { class: current.validated ? "done" : "" }, h("b", {}, "Prüfen: "), "NEUE Range-Clips (andere Aufnahmen) hochladen. Erst wenn das besteht, gibt der Report Urteile und Drills."),
      h("li", {}, h("b", {}, "Matches analysieren: "), "Vorher sind alle Zahlen als experimentell markiert.")),
    current.reason ? h("div", { class: "notice", style: "margin-top:10px" }, current.reason) : null);

  const status = h("div", { class: "card" }, h("h2", {}, "1. Kalibrierung"),
    result ? calibrationResult(result) : h("p", {}, "Noch nicht kalibriert."),
    result ? h("button", { class: "btn btn-ghost btn-danger", style: "margin-top:12px", onclick: async () => {
      if (!confirm("Kalibrierung inklusive Prüfung zurücksetzen?")) return;
      await api("/api/calibration", { method: "DELETE" }); done();
    } }, "Zurücksetzen") : null);

  const validationCard = h("div", { class: "card" }, h("h2", {}, "2. Prüfung an separaten Aufnahmen"),
    validation
      ? h("div", {},
        h("p", { class: "small" }, validation.passed ? h("span", { class: "chip good" }, "bestanden") : h("span", { class: "chip bad" }, "nicht bestanden"),
          ` am ${new Date(validation.created_at).toLocaleString("de-DE")} mit ${validation.clips.length} neuen Clips.`),
        failureList(validation.failures), labelTable(validation.per_label), clipDiagnostics(validation.clips))
      : h("p", { class: "muted" }, result?.passed ? "Noch nicht geprüft." : "Erst möglich, wenn die Kalibrierung bestanden ist."));

  const forms = [clipForm({
    title: result?.passed ? "Neu kalibrieren" : "Range-Clips zum Kalibrieren",
    intro: "Je ein Clip von 30–60 Sekunden mit deinen normalen Aufnahme-Einstellungen, Blick auf eine Szene mit Struktur (keine leere Wand), mindestens 10 einzelne Schüsse. Jede Clip-Art braucht eine eigene Aufnahme.",
    buttonText: "Kalibrieren", endpoint: "/api/calibration", onDone: done,
  })];
  if (result?.passed) {
    forms.unshift(clipForm({
      title: "Neue Clips zur Prüfung",
      intro: "Nimm die gleichen vier Übungen NEU auf – nicht die Kalibrier-Clips wiederverwenden. So zeigt sich, ob die Schwellen auch bei anderen Aufnahmen stimmen.",
      buttonText: "Prüfen", endpoint: "/api/calibration/validate", onDone: done,
    }));
  }
  $("#main").replaceChildren(steps, h("div", { class: "grid-2 section" }, status, validationCard),
    h("div", { class: "grid-2 section" }, ...forms));
}

/* ---------------------------------------------------------------- Start */
(async function init() {
  try {
    state.config = await api("/api/config");
    if (state.config.backend === "local") $("#pro-tab").textContent = "Referenzmodell";
    updatePill();
  } catch (err) {
    $("#backend-pill").textContent = "Server nicht erreichbar";
  }
  route();
})();

function updatePill() {
  const pill = $("#backend-pill");
  if (!state.config) return;
  if (state.config.backend === "mock") { pill.textContent = "Demo-Modus (ohne KI)"; pill.className = "pill warn"; }
  else if (state.config.calibration_validated) { pill.textContent = "Lokale Analyse · geprüft"; pill.className = "pill ok"; }
  else if (state.config.calibrated) { pill.textContent = "Lokale Analyse · kalibriert, nicht geprüft"; pill.className = "pill warn"; }
  else { pill.textContent = "Lokale Analyse · experimentell"; pill.className = "pill warn"; }
}
