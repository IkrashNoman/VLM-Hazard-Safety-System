(function () {
  const D = window.CEP_DATA;

  // --- Tabs ---
  function activateTab(name) {
    const targetBtn = document.querySelector(`.tab-btn[data-tab="${name}"]`);
    const targetPanel = document.getElementById("tab-" + name);
    if (!targetBtn || !targetPanel) return;
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    targetBtn.classList.add("active");
    targetPanel.classList.add("active");
  }
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  });
  const initialTab = new URLSearchParams(window.location.search).get("tab");
  if (initialTab) activateTab(initialTab);

  // --- Lightbox ---
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightbox-img");
  function openLightbox(src) {
    lightboxImg.src = src;
    lightbox.hidden = false;
  }
  document.body.addEventListener("click", (e) => {
    if (e.target.matches("img.zoomable, .demo-card img, .blur-item img")) {
      openLightbox(e.target.src);
    }
  });
  document.getElementById("lightbox-close").addEventListener("click", () => {
    lightbox.hidden = true;
  });
  lightbox.addEventListener("click", (e) => {
    if (e.target === lightbox) lightbox.hidden = true;
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") lightbox.hidden = true;
  });

  // --- Overview: GA weights & hardware ---
  const weightColors = { yolo: "#1d4ed8", symbolic: "#15803d", vlm: "#6d28d9" };
  const weightLabels = {
    yolo: "YOLOv8s Detector",
    symbolic: "Symbolic IF-THEN Rules",
    vlm: "BLIP Pretrained VLM"
  };
  document.getElementById("ga-weights-bars").innerHTML = Object.entries(D.gaWeights)
    .map(([k, v]) => `
      <div class="weight-row">
        <div class="weight-head"><span>${weightLabels[k]}</span><span>${(v * 100).toFixed(2)}%</span></div>
        <div class="bar-track"><div class="bar-fill" style="width:${(v * 100).toFixed(1)}%;background:${weightColors[k]}"></div></div>
      </div>
    `)
    .join("");

  const gp = D.gaParams;
  document.getElementById("ga-param-chips").innerHTML = [
    `Decision Thresh: ${gp.decision_thresh}`,
    `Low-Light Boost: +${gp.low_light_boost}`,
    `Abstain Margin: ±${gp.abstain_margin}`,
    `GA YOLO Thresh: ${gp.yolo_thresh}`
  ].map((t) => `<span class="chip">${t}</span>`).join("");

  document.getElementById("hardware-list").innerHTML = Object.entries(D.hardware)
    .map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`)
    .join("");

  // --- Demo Predictions ---
  const demoGrid = document.getElementById("demo-grid");
  function renderDemos(filter) {
    const items = filter === "ALL" ? D.demoCases : D.demoCases.filter((c) => c.decision === filter);
    demoGrid.innerHTML = items.map((c) => `
      <article class="demo-card">
        <img src="${c.img}" alt="Annotated detection for ${c.image_id}" />
        <div class="demo-body">
          <div class="demo-head">
            <strong>${c.image_id}</strong>
            <span class="status-badge status-${c.decision}">${c.decision.replaceAll("_", " ")}</span>
          </div>
          <div class="demo-meta">
            <span class="chip">${c.condition}</span>
            <span class="chip">Brightness: ${c.brightness}</span>
            <span class="chip">Score: ${c.ensemble_score.toFixed(3)}</span>
            <span class="chip">${Math.round(c.latency_ms)} ms</span>
          </div>
          <div class="caption-box">"${c.vlm_caption}"</div>
          <div><strong>Detections:</strong> ${c.detections.join(", ")}</div>
          <div><strong>Rules:</strong> <code>${c.triggered_rules.join(", ")}</code></div>
          <div class="muted">${c.recommendation}</div>
        </div>
      </article>
    `).join("");
  }
  renderDemos("ALL");

  document.querySelectorAll(".filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderDemos(btn.dataset.filter);
    });
  });

  // --- Tables ---
  document.querySelector("#detector-table tbody").innerHTML = D.detectorComparison
    .map((r) => `
      <tr class="${r.winner ? "highlight" : ""}">
        <td>${r.model}</td>
        <td>${r.params_M.toFixed(2)}</td>
        <td>${r.precision.toFixed(4)}</td>
        <td>${r.recall.toFixed(4)}</td>
        <td>${r.f1.toFixed(4)}</td>
        <td>${r.mAP50.toFixed(4)}</td>
        <td>${r.mAP50_95.toFixed(4)}</td>
        <td>${r.inference_ms.toFixed(2)}</td>
      </tr>
    `).join("");

  document.querySelector("#paradigm-table tbody").innerHTML = D.paradigmComparison
    .map((r) => `
      <tr class="${r.winner ? "highlight" : ""}">
        <td>${r.system}</td>
        <td>${r.precision.toFixed(4)}</td>
        <td>${r.recall.toFixed(4)}</td>
        <td>${r.f1.toFixed(4)}</td>
        <td>${r.accuracy.toFixed(4)}</td>
        <td>${(r.abstain_rate * 100).toFixed(2)}%</td>
        <td>${(r.hallucination_rate * 100).toFixed(2)}%</td>
        <td>${r.avg_latency_ms.toFixed(2)}</td>
      </tr>
    `).join("");

  // --- Ethics & Privacy ---
  document.getElementById("privacy-list").innerHTML = `
    <dt>Manifest Images</dt><dd>${D.privacy.manifest_total}</dd>
    <dt>Contain Person</dt><dd>${D.privacy.images_with_person} (${D.privacy.pct_person}, ${D.privacy.person_boxes} boxes)</dd>
    <dt>Anonymization</dt><dd>${D.privacy.method}</dd>
    <dt>Retention Policy</dt><dd>${D.privacy.retention}</dd>
  `;
  document.getElementById("blur-grid").innerHTML = D.privacy.samples
    .map((s) => `
      <div class="blur-item">
        <img src="${s.img}" alt="Anonymized preview ${s.id}" />
        <span>${s.id} (${s.count} blurred)</span>
      </div>
    `).join("");

  document.querySelector("#failure-table tbody").innerHTML = D.failureCases
    .map((f) => `
      <tr>
        <td>${f.image_id}</td>
        <td>${f.error_type}</td>
        <td>${f.condition}</td>
        <td>${f.hazard}</td>
        <td>${f.score.toFixed(4)}</td>
        <td>"${f.caption}"</td>
      </tr>
    `).join("");

  document.getElementById("limitations-list").innerHTML = D.limitations
    .map((l) => `<li>${l}</li>`).join("");

  // --- Interactive GA Ensemble Simulator ---
  const slY = document.getElementById("sl-yolo");
  const slV = document.getElementById("sl-vlm");
  const slS = document.getElementById("sl-sym");
  const slB = document.getElementById("sl-bright");
  const pill = document.getElementById("sim-decision-pill");
  const scoreEl = document.getElementById("sim-score");
  const fillEl = document.getElementById("sim-meter-fill");
  const markerEl = document.getElementById("sim-thresh-marker");
  const reasonEl = document.getElementById("sim-reason");
  const recEl = document.getElementById("sim-rec");
  document.getElementById("sim-thresh-text").textContent = gp.decision_thresh.toFixed(3);
  markerEl.style.left = `${gp.decision_thresh * 100}%`;

  function updateSim() {
    const ys = parseFloat(slY.value);
    const vs = parseFloat(slV.value);
    const ss = parseFloat(slS.value);
    const br = parseInt(slB.value, 10);

    document.getElementById("val-yolo").textContent = ys.toFixed(2);
    document.getElementById("val-vlm").textContent = vs.toFixed(2);
    document.getElementById("val-sym").textContent = ss.toFixed(2);
    document.getElementById("val-bright").textContent = br;

    const wSum = gp.w_yolo + gp.w_vlm + gp.w_symbolic;
    const raw = (gp.w_yolo * ys + gp.w_vlm * vs + gp.w_symbolic * ss) / wSum;
    const isLL = br < 85;
    const finalScore = Math.min(1, Math.max(0, raw + (isLL && raw > 0.15 ? gp.low_light_boost : 0)));
    const conflict = Math.abs(ys - vs) >= 0.55;
    const uncertain = Math.abs(finalScore - gp.decision_thresh) < gp.abstain_margin;

    let decision, cls, color, reason, rec;
    if (uncertain || (isLL && conflict)) {
      decision = "ABSTAIN_HUMAN_REVIEW";
      cls = "status-ABSTAIN_HUMAN_REVIEW";
      color = "#ea580c";
      reason = uncertain
        ? `Borderline score (${finalScore.toFixed(3)}) within ±${gp.abstain_margin} of threshold ${gp.decision_thresh.toFixed(3)}.`
        : `Low-light scene (${br} < 85) AND large YOLO–BLIP conflict (|${ys.toFixed(2)} - ${vs.toFixed(2)}| = ${Math.abs(ys - vs).toFixed(2)} ≥ 0.55).`;
      rec = "Insufficient or conflicting evidence. Do NOT act automatically — escalate to Safety Officer for manual review.";
    } else if (finalScore >= gp.decision_thresh) {
      decision = "FLAG_HAZARD_HUMAN_CONFIRM";
      cls = "status-FLAG_HAZARD_HUMAN_CONFIRM";
      color = "#dc2626";
      reason = `Score ${finalScore.toFixed(3)} ≥ threshold ${gp.decision_thresh.toFixed(3)}${isLL && raw > 0.15 ? ` (includes +${gp.low_light_boost} low-light boost)` : ""}.`;
      rec = "Potential hazard detected. Recommend human verification before any intervention or alert.";
    } else {
      decision = "NO_HAZARD_DETECTED";
      cls = "status-NO_HAZARD_DETECTED";
      color = "#16a34a";
      reason = `Score ${finalScore.toFixed(3)} < threshold ${gp.decision_thresh.toFixed(3)}.`;
      rec = "No prominent safety hazard detected under current evidence. Continue routine monitoring.";
    }

    pill.textContent = decision.replaceAll("_", " ");
    pill.className = `decision-banner ${cls}`;
    scoreEl.textContent = finalScore.toFixed(3);
    fillEl.style.width = `${finalScore * 100}%`;
    fillEl.style.background = color;
    reasonEl.textContent = reason;
    recEl.textContent = rec;
  }

  [slY, slV, slS, slB].forEach((el) => el.addEventListener("input", updateSim));
  const presets = {
    img19258: [0.0, 0.8, 0.0, 21],
    hazard: [0.92, 0.45, 0.7, 130],
    safe: [0.0, 0.0, 0.2, 128]
  };
  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const [y, v, s, b] = presets[btn.dataset.preset];
      slY.value = y; slV.value = v; slS.value = s; slB.value = b;
      updateSim();
    });
  });
  updateSim();

  // --- Real-World Live Camera + Curated Demo Images (via web/server.py) ---
  const statusBadge = document.getElementById("backend-status");
  const demoStrip = document.getElementById("live-demo-strip");
  const video = document.getElementById("live-video");
  const canvas = document.getElementById("live-canvas");
  const camPlaceholder = document.getElementById("camera-placeholder");
  const btnStart = document.getElementById("btn-cam-start");
  const btnCapture = document.getElementById("btn-cam-capture");
  const btnAuto = document.getElementById("btn-cam-auto");
  const btnStop = document.getElementById("btn-cam-stop");
  const inputUpload = document.getElementById("input-upload");
  const chkBlur = document.getElementById("chk-blur-persons");
  const liveAnnotated = document.getElementById("live-annotated");
  const liveEmpty = document.getElementById("live-annotated-empty");
  const liveMeta = document.getElementById("live-meta");

  let camStream = null;
  let autoTimer = null;
  let serverOnline = false;

  async function initLiveBackend() {
    try {
      const res = await fetch("/api/status");
      if (!res.ok) throw new Error("offline");
      const info = await res.json();
      serverOnline = true;
      statusBadge.textContent = `Live GPU Ready (${info.gpu_name})`;
      statusBadge.style.background = "#dcfce7";
      statusBadge.style.color = "#15803d";
      statusBadge.style.borderColor = "#86efac";

      const demos = await (await fetch("/api/demo-images")).json();
      demoStrip.innerHTML = demos.map((d) => `
        <button class="live-demo-tile" data-path="${d.file_path}" data-id="${d.image_id}">
          <img src="${d.url}" alt="${d.image_id}" />
          <div class="tile-info">
            <strong>${d.image_id}</strong>
            <span>${d.split} &bull; ${d.condition}</span>
          </div>
        </button>
      `).join("");

      demoStrip.querySelectorAll(".live-demo-tile").forEach((tile) => {
        tile.addEventListener("click", () => {
          demoStrip.querySelectorAll(".live-demo-tile").forEach((t) => t.classList.remove("active"));
          tile.classList.add("active");
          runAnalyze({ file_path: tile.dataset.path, skip_vlm: false }, tile.dataset.id);
        });
      });
    } catch {
      serverOnline = false;
      statusBadge.textContent = "Run web/server.py for live AI";
      statusBadge.style.background = "#ffedd5";
      statusBadge.style.color = "#c2410c";
      statusBadge.style.borderColor = "#fdba74";
      demoStrip.innerHTML = `<p class="muted" style="grid-column:1/-1;margin:4px 0;">Start the live backend with <code>.\\venv\\Scripts\\python.exe web\\server.py</code> and open <code>http://localhost:8000/web/index.html</code> to enable live webcam, upload, and real-time demo inference. The sliders below still work offline!</p>`;
    }
  }

  async function runAnalyze(payload, label) {
    if (!serverOnline) {
      liveMeta.innerHTML = `<div class="callout">Backend offline. Run <code>.\\venv\\Scripts\\python.exe web\\server.py</code> to run real GPU inference.</div>`;
      return;
    }
    liveEmpty.textContent = `Analyzing ${label}...`;
    liveEmpty.hidden = false;
    try {
      const res = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...payload, blur_persons: chkBlur ? chkBlur.checked : true })
      });
      const out = await res.json();
      if (out.error) throw new Error(out.error);

      liveAnnotated.src = out.annotated_image;
      liveAnnotated.hidden = false;
      liveEmpty.hidden = true;

      // Sync sliders to exact real prediction so the simulator updates live!
      slY.value = out.yolo_score;
      slV.value = out.vlm_score;
      slS.value = out.symbolic_score;
      slB.value = Math.round(out.brightness);
      updateSim();

      liveMeta.innerHTML = `
        <div class="demo-meta">
          <span class="status-badge status-${out.decision}">${out.decision.replaceAll("_", " ")}</span>
          <span class="chip">${out.latency_ms} ms</span>
          <span class="chip">Brightness: ${out.brightness}</span>
        </div>
        <div class="caption-box">"${out.vlm_caption}"</div>
        <div><strong>Detections:</strong> ${out.detections.length ? out.detections.join(", ") : "None"}</div>
        <div><strong>Rules:</strong> <code>${out.triggered_rules.join(", ")}</code></div>
      `;
    } catch (err) {
      liveEmpty.textContent = "Error: " + err.message;
      liveEmpty.hidden = false;
    }
  }

  function grabFrameDataUrl() {
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", 0.85);
  }

  btnStart.addEventListener("click", async () => {
    try {
      camStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      video.srcObject = camStream;
      camPlaceholder.hidden = true;
      btnStart.disabled = true;
      btnCapture.disabled = false;
      btnAuto.disabled = false;
      btnStop.disabled = false;
    } catch (err) {
      camPlaceholder.textContent = "Camera blocked or unavailable: " + err.message;
      camPlaceholder.hidden = false;
    }
  });

  btnCapture.addEventListener("click", () => {
    runAnalyze({ image_data_url: grabFrameDataUrl(), skip_vlm: false, label: "webcam" }, "webcam snapshot");
  });

  btnAuto.addEventListener("click", () => {
    if (autoTimer) {
      clearInterval(autoTimer);
      autoTimer = null;
      btnAuto.textContent = "Auto-Scan (Fast)";
      return;
    }
    btnAuto.textContent = "Pause Auto-Scan";
    autoTimer = setInterval(() => {
      if (camStream && video.readyState >= 2) {
        runAnalyze({ image_data_url: grabFrameDataUrl(), skip_vlm: true, label: "webcam_fast" }, "webcam frame");
      }
    }, 1800);
  });

  btnStop.addEventListener("click", () => {
    if (autoTimer) { clearInterval(autoTimer); autoTimer = null; btnAuto.textContent = "Auto-Scan (Fast)"; }
    if (camStream) { camStream.getTracks().forEach((t) => t.stop()); camStream = null; }
    video.srcObject = null;
    camPlaceholder.hidden = false;
    btnStart.disabled = false;
    btnCapture.disabled = true;
    btnAuto.disabled = true;
    btnStop.disabled = true;
  });

  inputUpload.addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      runAnalyze({ image_data_url: reader.result, skip_vlm: false, label: file.name }, file.name);
    };
    reader.readAsDataURL(file);
  });

  initLiveBackend();
})();
