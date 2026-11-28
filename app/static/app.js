/* ExplainMed Viewer — frontend logic (no framework, no build step) */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const pct = (v, d = 0) => (v == null || Number.isNaN(v) ? "—" : `${(v * 100).toFixed(d)}%`);
  const f3 = (v) => (v == null ? "—" : v.toFixed(3));
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const state = {
    card: null, result: null, worklist: [], activeId: null,
    layer: "gradcam", lungs: true, peakOn: true, invert: false,
    opacity: 0.7, bright: 1, contrast: 1, view: "UNK", viewFromDicom: false,
    zoom: { s: 1, x: 0, y: 0, fit: 1 },
  };

  /* ------------------------------ theme ------------------------------ */
  const root = document.documentElement;
  try {
    const saved = localStorage.getItem("em-theme");
    if (saved) root.dataset.theme = saved;
    else if (window.matchMedia("(prefers-color-scheme: light)").matches) root.dataset.theme = "light";
  } catch (e) { /* storage unavailable */ }
  $("btnTheme").onclick = () => {
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    try { localStorage.setItem("em-theme", root.dataset.theme); } catch (e) { /* ignore */ }
  };

  /* ------------------------------ toast ------------------------------ */
  let toastTimer;
  function toast(msg, isError = false) {
    const t = $("toast");
    t.textContent = msg; t.className = "toast show" + (isError ? " error" : "");
    clearTimeout(toastTimer); toastTimer = setTimeout(() => (t.className = "toast"), 4200);
  }

  /* ------------------------------ model info ------------------------------ */
  async function loadInfo() {
    try {
      const r = await fetch("/api/info"); state.card = await r.json();
      const c = state.card;
      $("modelChip").classList.add("ready");
      $("modelChipText").textContent = `${c.architecture} · v${c.version}`;
      renderStats(); renderModelCard(); renderView();
      if (c.threshold != null) placeThreshold(c.threshold);
    } catch (e) {
      $("modelChip").classList.add("error"); $("modelChipText").textContent = "Model offline";
    }
  }

  function renderStats() {
    const c = state.card; if (!c || !c.test) return;
    const t = c.test;
    const stat = (label, d, cls = "") =>
      `<div class="stat ${cls}"><span>${label}</span><strong>${f3(d.value)}</strong><small>95% CI ${f3(d.lo)}–${f3(d.hi)}</small></div>`;
    let html = stat("Test AUROC", t.auroc) + stat("AUPRC", t.auprc) + stat("Sensitivity", t.sensitivity) + stat("Specificity", t.specificity);
    if (c.external) html += stat("External AUROC", c.external.auroc) + stat("External sensitivity", c.external.sensitivity, "warn");
    $("stats").innerHTML = html;
    $("statsNote").innerHTML = `Held-out RSNA test set (n = ${c.n_test.toLocaleString()}). External: ${esc(c.external?.dataset || "")}, same threshold. Sensitivity collapses under domain shift, so interpret paediatric or non-RSNA images with care.`;
  }

  function renderModelCard() {
    const c = state.card;
    const row = (k, v) => `<tr><th>${k}</th><td>${v}</td></tr>`;
    $("modelCardBody").innerHTML = `
      <table class="mc-table">
        ${row("Model", `${esc(c.architecture)} (ImageNet-pretrained), single logit`)}
        ${row("Input", esc(c.input))}
        ${row("Training data", esc(c.training_data))}
        ${row("Decision threshold", `${f3(c.threshold)} (Youden's J on validation)`)}
        ${row("Test AUROC", `${f3(c.test.auroc.value)} [${f3(c.test.auroc.lo)}, ${f3(c.test.auroc.hi)}]`)}
        ${c.external ? row("External AUROC", `${f3(c.external.auroc.value)} (${esc(c.external.dataset)})`) : ""}
        ${c.localisation ? row("Grad-CAM pointing game (true positives)", pct(c.localisation.pointing_game_tp, 1)) : ""}
        ${c.lungs_occluded_auroc != null ? row("AUROC with lungs occluded", `${f3(c.lungs_occluded_auroc)} (should be 0.5 if lungs were the only signal)`) : ""}
        ${row("Checkpoint", `<code>${esc(c.checkpoint)}</code>`)}
      </table>
      <div class="mc-h">Known limitations (from the audit)</div>
      <ul class="mc-list">
        <li>The score encodes acquisition view: specificity is ${c.by_view?.AP ? f3(c.by_view.AP.specificity) : "lower"} on AP films vs ${c.by_view?.PA ? f3(c.by_view.PA.specificity) : "higher"} on PA films.</li>
        <li>Under domain shift (paediatric data), sensitivity at this threshold falls to ${c.external ? f3(c.external.sensitivity.value) : "a much lower value"}, and attention often moves to laterality markers.</li>
        <li>Grad-CAM is coarse (7×7). It shows <em>where</em> the evidence is, not lesion boundaries.</li>
        <li>Research prototype; not validated for clinical use.</li>
      </ul>`;
  }
  $("btnModelCard").onclick = () => state.card && $("modelCard").showModal();

  /* ------------------------------ samples ------------------------------ */
  async function loadSamples() {
    try {
      const list = await (await fetch("/api/samples")).json();
      $("samples").innerHTML = list.map((s, i) => `
        <li><button class="sample" data-i="${i}">
          <img class="thumb" src="/static/samples/${esc(s.file)}" alt="">
          <span class="item-text"><strong>${esc(s.title)}</strong><span>Ground truth: ${esc(s.label)}</span></span>
        </button></li>`).join("");
      $("samples").querySelectorAll(".sample").forEach((b) => (b.onclick = async () => {
        const s = list[+b.dataset.i];
        const blob = await (await fetch(`/static/samples/${s.file}`)).blob();
        analyze(blob, `${s.title}.jpg`, s.label);
      }));
    } catch (e) { $("samples").innerHTML = '<li class="empty-list">No samples available.</li>'; }
  }

  /* ------------------------------ upload ------------------------------ */
  const fileInput = $("fileInput");
  fileInput.onchange = () => fileInput.files[0] && analyze(fileInput.files[0], fileInput.files[0].name);
  $("dropzone").addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } });
  let dragDepth = 0;
  window.addEventListener("dragenter", (e) => { e.preventDefault(); dragDepth++; $("viewport").classList.add("drag"); $("dropzone").classList.add("drag"); });
  window.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; $("viewport").classList.remove("drag"); $("dropzone").classList.remove("drag"); } });
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => {
    e.preventDefault(); dragDepth = 0; $("viewport").classList.remove("drag"); $("dropzone").classList.remove("drag");
    const f = e.dataTransfer.files[0]; if (f) analyze(f, f.name);
  });

  /* ------------------------------ analysis ------------------------------ */
  let stepTimer;
  function showLoading(on) {
    $("loading").hidden = !on;
    const items = [...$("steps").children];
    clearInterval(stepTimer);
    if (!on) return;
    let i = 0;
    items.forEach((li) => (li.className = ""));
    items[0].className = "active";
    stepTimer = setInterval(() => {
      if (i < items.length - 1) { items[i].className = "done"; i++; items[i].className = "active"; }
    }, 650);
  }

  async function analyze(fileOrBlob, name, groundTruth) {
    const fd = new FormData(); fd.append("file", fileOrBlob, name);
    showLoading(true);
    try {
      const r = await fetch("/api/analyze", { method: "POST", body: fd });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || "Analysis failed");
      data.id = Date.now();
      data.time = new Date();
      data.groundTruth = groundTruth || null;
      state.worklist.unshift(data);
      renderWorklist();
      show(data);
    } catch (e) {
      toast(e.message || "Analysis failed", true);
    } finally {
      showLoading(false); fileInput.value = "";
    }
  }

  function renderWorklist() {
    $("worklistCount").textContent = state.worklist.length;
    if (!state.worklist.length) return;
    $("worklist").innerHTML = state.worklist.map((d) => `
      <li><button class="wl-item ${d.id === state.activeId ? "active" : ""}" data-id="${d.id}">
        <img class="thumb" src="${d.images.base}" alt="">
        <span class="item-text"><strong>${esc(d.filename)}</strong><span>${d.time.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}${d.meta.view ? " · " + esc(d.meta.view) : ""}</span></span>
        <span class="pill ${d.positive ? "pos" : "neg"}">${pct(d.probability)}</span>
      </button></li>`).join("");
    $("worklist").querySelectorAll(".wl-item").forEach((b) => (b.onclick = () => show(state.worklist.find((d) => d.id === +b.dataset.id))));
  }

  /* ------------------------------ render a result ------------------------------ */
  function show(d) {
    state.result = d; state.activeId = d.id;
    renderWorklist();
    $("emptyState").hidden = true; $("stage").hidden = false; $("legend").hidden = false; $("cornerTL").hidden = false; $("zoombar").hidden = false;
    const base = $("imgBase");
    base.onload = () => { fit(); };
    base.src = d.images.base;
    $("imgLungs").src = d.images.lungs;
    applyLayers();

    // corner + status bar
    $("cornerTL").innerHTML = `${esc(d.filename)}<br>P(pneumonia) ${d.probability.toFixed(3)} · thr ${d.threshold.toFixed(2)}`;
    $("sbFile").textContent = d.filename;
    $("sbDims").textContent = `${d.meta.width}×${d.meta.height} · ${d.meta.source.toUpperCase()}${d.meta.view ? " · " + d.meta.view : ""}`;
    $("sbTiming").textContent = `${d.timing_ms.total} ms (cls ${d.timing_ms.classify} · xai ${d.timing_ms.explain} · seg ${d.timing_ms.segment})`;

    // result card
    const rc = $("resultCard");
    rc.dataset.state = d.positive ? "pos" : "neg";
    const rs = $("resultState");
    if (d.groundTruth) {
      const match = (d.groundTruth.toLowerCase() === "pneumonia") === d.positive;
      rs.textContent = `${match ? "✓ Agrees" : "✕ Disagrees"} with ground truth (${d.groundTruth})`;
      rs.className = "badge badge-muted " + (match ? "badge-match" : "badge-mismatch");
    } else { rs.textContent = "Analysed"; rs.className = "badge badge-muted"; }
    $("verdictLabel").textContent = d.positive ? "Pneumonia suspected" : "No pneumonia flagged";
    $("probValue").textContent = pct(d.probability, 1);
    $("probFill").style.width = `${Math.max(1, d.probability * 100)}%`;
    placeThreshold(d.threshold);
    const m = d.margin;
    const conf = Math.abs(m) < 0.05 ? "Borderline: close to the decision threshold." :
      Math.abs(m) < 0.2 ? "Moderate margin from the threshold." : "Clear margin from the threshold.";
    $("marginText").textContent = `${conf} (${m >= 0 ? "+" : ""}${(m * 100).toFixed(1)} points vs threshold ${pct(d.threshold, 1)}.)`;

    // explanation quality
    const p = d.plausibility;
    $("plausCallout").dataset.level = p.level;
    $("plausTitle").textContent = p.title; $("plausDetail").textContent = p.detail;
    const g = d.saliency.gradcam, gp = d.saliency.gradcampp || d.saliency["gradcam++"];
    $("mLung").textContent = g.empty ? "no positive evidence" : pct(g.energy_in_lungs);
    $("mLungFill").style.width = `${(g.energy_in_lungs || 0) * 100}%`;
    $("mLungFill").style.background = !d.positive ? "var(--muted)" : g.energy_in_lungs >= 0.5 ? "var(--ok)" : "var(--warn)";
    const mk = $("mLungChance"); mk.style.display = "block"; mk.style.left = `calc(${d.lung_area * 100}% - 1px)`;
    $("mLungChanceText").textContent = `Marker = chance level (${pct(d.lung_area)} of the image is lung)`;
    $("mPeak").innerHTML = g.empty ? "—" : g.peak_in_lungs ? '<span class="good">Inside lungs</span>' : '<span class="bad">Outside lungs</span>';
    $("mLungPP").textContent = gp.empty ? "—" : pct(gp.energy_in_lungs);
    const dx = (g.peak_xy[0] - gp.peak_xy[0]) * d.meta.width, dy = (g.peak_xy[1] - gp.peak_xy[1]) * d.meta.height;
    const agree = Math.hypot(dx, dy) / Math.max(d.meta.width, d.meta.height) < 0.12;
    $("mAgree").innerHTML = g.empty || gp.empty ? "—" : agree ? '<span class="good">Yes</span>' : '<span class="bad">No: interpret with care</span>';

    // view
    if (d.meta.view === "AP" || d.meta.view === "PA") { state.view = d.meta.view; state.viewFromDicom = true; }
    else { state.view = "UNK"; state.viewFromDicom = false; }
    renderView();

    $("btnReport").disabled = false; $("btnPng").disabled = false;
  }

  function placeThreshold(t) { $("probThr").style.left = `calc(${t * 100}% - 1px)`; }

  /* ------------------------------ view-specific operating point ------------------------------ */
  $("viewSeg").querySelectorAll(".seg-btn").forEach((b) => (b.onclick = () => { state.view = b.dataset.view; state.viewFromDicom = false; renderView(); }));
  function renderView() {
    $("viewSeg").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === state.view));
    $("viewSource").textContent = state.viewFromDicom ? "from DICOM header" : "manual";
    const bv = state.card?.by_view;
    if (!bv) return;
    const v = bv[state.view];
    if (!v) {
      $("viewText").innerHTML = `View unknown. The audit found strongly view-dependent behaviour: specificity <strong>${f3(bv.AP.specificity)}</strong> on AP vs <strong>${f3(bv.PA.specificity)}</strong> on PA films. Select the view if you know it.`;
      return;
    }
    const note = state.view === "AP"
      ? "Portable AP films are over-called: expect more <strong>false positives</strong>."
      : "On PA films the model is conservative: expect more <strong>missed cases</strong>.";
    $("viewText").innerHTML = `On ${state.view} films in the test set (n = ${v.n.toLocaleString()}): sensitivity <strong>${f3(v.sensitivity)}</strong>, specificity <strong>${f3(v.specificity)}</strong>, AUROC ${f3(v.auroc)}. ${note}`;
  }

  /* ------------------------------ layers & image controls ------------------------------ */
  function applyLayers() {
    const d = state.result; if (!d) return;
    const heat = $("imgHeat");
    if (state.layer === "none") heat.style.opacity = 0;
    else { heat.src = state.layer === "gradcam" ? d.images.gradcam : d.images.gradcampp; heat.style.opacity = state.opacity; }
    $("legend").hidden = state.layer === "none";
    $("imgLungs").style.opacity = state.lungs ? 0.9 : 0;
    const key = state.layer === "gradcampp" ? "gradcampp" : "gradcam";
    const s = d.saliency[key] || d.saliency["gradcam++"];
    const pk = $("peak");
    pk.hidden = !(state.peakOn && state.layer !== "none" && s && !s.empty);
    if (s) { pk.style.left = `${s.peak_xy[0] * 100}%`; pk.style.top = `${s.peak_xy[1] * 100}%`; }
    $("imgBase").style.filter = `brightness(${state.bright}) contrast(${state.contrast})${state.invert ? " invert(1)" : ""}`;
  }
  document.querySelectorAll(".toolbar .seg-btn").forEach((b) => (b.onclick = () => setLayer(b.dataset.layer)));
  function setLayer(l) {
    state.layer = l;
    document.querySelectorAll(".toolbar .seg-btn").forEach((x) => { x.classList.toggle("active", x.dataset.layer === l); x.setAttribute("aria-checked", x.dataset.layer === l); });
    applyLayers();
  }
  function bindToggle(id, key) {
    const el = $(id);
    el.onclick = () => { state[key] = !state[key]; el.classList.toggle("on", state[key]); el.setAttribute("aria-pressed", state[key]); applyLayers(); };
    return el;
  }
  const tL = bindToggle("tLungs", "lungs"), tP = bindToggle("tPeak", "peakOn"), tI = bindToggle("tInvert", "invert");
  $("sOpacity").oninput = (e) => { state.opacity = e.target.value / 100; applyLayers(); };
  $("sBright").oninput = (e) => { state.bright = e.target.value / 100; applyLayers(); };
  $("sContrast").oninput = (e) => { state.contrast = e.target.value / 100; applyLayers(); };

  /* ------------------------------ zoom & pan ------------------------------ */
  const stage = $("stage"), stack = $("stack");
  function setTransform() {
    const z = state.zoom;
    stack.style.transform = `translate(${z.x}px, ${z.y}px) scale(${z.s})`;
    $("zoomLabel").textContent = Math.abs(z.s - z.fit) < 1e-3 ? "Fit" : `${Math.round((z.s / z.fit) * 100)}%`;
  }
  function fit() {
    const img = $("imgBase"); if (!img.naturalWidth) return;
    stack.style.width = img.naturalWidth + "px"; stack.style.height = img.naturalHeight + "px";
    const vw = stage.clientWidth, vh = stage.clientHeight;
    const s = Math.min(vw / img.naturalWidth, vh / img.naturalHeight) * 0.96;
    state.zoom = { s, fit: s, x: (vw - img.naturalWidth * s) / 2, y: (vh - img.naturalHeight * s) / 2 };
    setTransform();
  }
  function zoomAt(factor, cx, cy) {
    const z = state.zoom;
    const ns = Math.min(Math.max(z.s * factor, z.fit * 0.5), z.fit * 8);
    z.x = cx - (cx - z.x) * (ns / z.s); z.y = cy - (cy - z.y) * (ns / z.s); z.s = ns; setTransform();
  }
  stage.addEventListener("wheel", (e) => {
    e.preventDefault(); const r = stage.getBoundingClientRect();
    zoomAt(e.deltaY < 0 ? 1.12 : 1 / 1.12, e.clientX - r.left, e.clientY - r.top);
  }, { passive: false });
  let pan = null;
  stage.addEventListener("pointerdown", (e) => { pan = { x: e.clientX, y: e.clientY, ox: state.zoom.x, oy: state.zoom.y }; stage.classList.add("panning"); stage.setPointerCapture(e.pointerId); });
  stage.addEventListener("pointermove", (e) => { if (!pan) return; state.zoom.x = pan.ox + e.clientX - pan.x; state.zoom.y = pan.oy + e.clientY - pan.y; setTransform(); });
  const endPan = () => { pan = null; stage.classList.remove("panning"); };
  stage.addEventListener("pointerup", endPan); stage.addEventListener("pointercancel", endPan);
  stage.addEventListener("dblclick", fit);
  const center = () => [stage.clientWidth / 2, stage.clientHeight / 2];
  $("zIn").onclick = () => zoomAt(1.25, ...center());
  $("zOut").onclick = () => zoomAt(1 / 1.25, ...center());
  $("zFit").onclick = fit;
  window.addEventListener("resize", () => state.result && fit());

  /* ------------------------------ keyboard ------------------------------ */
  window.addEventListener("keydown", (e) => {
    if (e.target.closest("input, textarea, dialog") || e.ctrlKey || e.metaKey || !state.result) return;
    const k = e.key.toLowerCase();
    if (k === "1") setLayer("none"); else if (k === "2") setLayer("gradcam"); else if (k === "3") setLayer("gradcampp");
    else if (k === "l") tL.click(); else if (k === "p") tP.click(); else if (k === "i") tI.click();
    else if (k === "+" || k === "=") $("zIn").click(); else if (k === "-") $("zOut").click(); else if (k === "0") fit();
  });

  /* ------------------------------ composite image ------------------------------ */
  function loadImg(src) { return new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; }); }
  async function composite(withOverlay = true) {
    const d = state.result;
    const base = await loadImg(d.images.base);
    const c = document.createElement("canvas"); c.width = base.naturalWidth; c.height = base.naturalHeight;
    const ctx = c.getContext("2d");
    ctx.filter = `brightness(${state.bright}) contrast(${state.contrast})${state.invert ? " invert(1)" : ""}`;
    ctx.drawImage(base, 0, 0); ctx.filter = "none";
    if (withOverlay) {
      if (state.layer !== "none") {
        ctx.globalAlpha = state.opacity;
        ctx.drawImage(await loadImg(state.layer === "gradcam" ? d.images.gradcam : d.images.gradcampp), 0, 0);
        ctx.globalAlpha = 1;
      }
      if (state.lungs) ctx.drawImage(await loadImg(d.images.lungs), 0, 0);
    }
    return c.toDataURL("image/png");
  }
  $("btnPng").onclick = async () => {
    const a = document.createElement("a");
    a.href = await composite(); a.download = `explainmed_${(state.result.filename || "study").replace(/\.[^.]+$/, "")}.png`; a.click();
  };

  /* ------------------------------ printable report ------------------------------ */
  $("btnReport").onclick = async () => {
    const d = state.result, c = state.card || {};
    const g = d.saliency.gradcam;
    const [plain, overlay] = await Promise.all([composite(false), composite(true)]);
    const v = c.by_view?.[state.view];
    $("report").innerHTML = `
      <div class="rp-head">
        <div><h1>ExplainMed: AI analysis report</h1>
          <div>${esc(d.filename)} · generated ${new Date().toLocaleString()}</div></div>
        <span class="rp-ruo">RESEARCH USE ONLY: NOT FOR DIAGNOSIS</span>
      </div>
      <div class="rp-finding">Finding: ${d.positive ? "Pneumonia suspected" : "No pneumonia flagged"} (P = ${d.probability.toFixed(3)}, threshold ${d.threshold.toFixed(3)})</div>
      <div class="rp-imgs">
        <figure><img src="${plain}" alt="Radiograph"><figcaption>Radiograph</figcaption></figure>
        <figure><img src="${overlay}" alt="Overlay"><figcaption>${state.layer === "none" ? "Lung outline" : (state.layer === "gradcam" ? "Grad-CAM" : "Grad-CAM++") + " with lung outline (red = strongest evidence for pneumonia)"}</figcaption></figure>
      </div>
      <table class="rp-table">
        <tr><th>Probability of pneumonia</th><td>${d.probability.toFixed(3)}</td></tr>
        <tr><th>Margin from threshold</th><td>${(d.margin * 100).toFixed(1)} percentage points</td></tr>
        <tr><th>Explanation check</th><td>${esc(d.plausibility.title)}. ${esc(d.plausibility.detail)}</td></tr>
        <tr><th>Grad-CAM attention inside lungs</th><td>${pct(g.energy_in_lungs)} (chance ${pct(d.lung_area)}); peak ${g.peak_in_lungs ? "inside" : "outside"} lungs</td></tr>
        <tr><th>Acquisition view</th><td>${state.view === "UNK" ? "Unknown" : state.view}${v ? `; test-set sensitivity ${f3(v.sensitivity)}, specificity ${f3(v.specificity)} for this view` : ""}</td></tr>
        <tr><th>Input</th><td>${d.meta.width}×${d.meta.height} ${esc(d.meta.source)}${d.meta.sex ? ", sex " + esc(d.meta.sex) : ""}${d.meta.age ? ", age " + esc(d.meta.age) : ""}</td></tr>
        <tr><th>Model</th><td>${esc(c.architecture || "")} v${esc(c.version || "")}; test AUROC ${c.test ? f3(c.test.auroc.value) : "—"}, external AUROC ${c.external ? f3(c.external.auroc.value) : "—"}</td></tr>
      </table>
      <div class="rp-note">This report was generated automatically by a research prototype trained on the RSNA Pneumonia Detection Challenge dataset. Saliency maps indicate image regions that increased the model's pneumonia score; they are not lesion segmentations. The model's behaviour depends on acquisition view and degrades under domain shift (see the audit report). It must not be used for diagnosis or patient management.</div>`;
    setTimeout(() => window.print(), 50);
  };

  loadInfo();
  loadSamples();
})();
