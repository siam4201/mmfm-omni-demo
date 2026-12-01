/**
 * app.js
 * ------
 * Client-Side Interactive Engine for MMFM-Omni Foundation Model Demo.
 * Supports:
 *   - Any-Modality Toggle (2D CXR, 3D Volumetric CT, Longitudinal EHR).
 *   - Continuous 3D-RoPE Coordinate Geometry & CT Slice Scrubber.
 *   - Continuous Longitudinal Temporal Decay Dynamics with Live Signal Retention.
 *   - Dirichlet Evidential Uncertainty & Calibrated Safe Clinical Abstention.
 *   - Universal Promptable Causal Mamba Decoder Console.
 */

// ── Global Application State ────────────────────────────────────────────────
let appState = {
  metadata: null,
  presets: [],
  activeModality: {
    cxr: true,
    ct: false,
    ehr: true
  },
  isCorrupted: false,
  selectedImageB64: null,
  ctSliceIdx: 14,
  ctVolumeId: "thoracic_nodule_case",
  ctSpacings: [2.5, 0.8, 0.8],
  vitalsDeltaT: 0.25, // hours
  labsDeltaT: 1.0,    // hours
  currentFeatures: {},
  taskPrompt: "[TASK: CXR_DIAG]",
  tauAbstain: 0.8881,
  activeSliderTab: "vitals",
  experimentMode: "mode_a", // "mode_a" (Prospective baseline) or "mode_b" (Tri-Modal Synthesis)
  classifierHead: "linear", // "linear" (Default AUROC 0.8032) or "rbf" (Deep Evidential RBF Prototype Head)
  symptomCases: {},
  lastSymptomIdx: {},
};

// ── DOM Element Cache ───────────────────────────────────────────────────────
const elements = {
  // Navigation & Symptoms
  quickSymptomsSection: document.getElementById("quickSymptomsSection"),
  symptomCaseBanner: document.getElementById("symptomCaseBanner"),
  scBannerIcon: document.getElementById("scBannerIcon"),
  scBannerTitle: document.getElementById("scBannerTitle"),
  scBannerSub: document.getElementById("scBannerSub"),
  scPillCxr: document.getElementById("scPillCxr"),
  scPillEhr: document.getElementById("scPillEhr"),
  scPillText: document.getElementById("scPillText"),
  btnRandomAnyCase: document.getElementById("btnRandomAnyCase"),
  
  // Experiment Paradigm & Radiologist Notes
  btnModeA: document.getElementById("btnModeA"),
  btnModeB: document.getElementById("btnModeB"),
  paradigmBadge: document.getElementById("paradigmBadge"),
  reportStatusPill: document.getElementById("reportStatusPill"),
  tokenCounter: document.getElementById("tokenCounter"),
  btnClearReport: document.getElementById("btnClearReport"),
  clinicalTextInput: document.getElementById("clinicalTextInput"),

  // Modality Toggles
  pillCxr: document.getElementById("pillCxr"),
  pillCt: document.getElementById("pillCt"),
  pillEhr: document.getElementById("pillEhr"),
  checkCxr: document.getElementById("checkCxr"),
  checkCt: document.getElementById("checkCt"),
  checkEhr: document.getElementById("checkEhr"),
  cardCxr: document.getElementById("cardCxr"),
  cardCt: document.getElementById("cardCt"),
  cardTemporal: document.getElementById("cardTemporal"),
  cardSliders: document.getElementById("cardSliders"),
  cardAdvancedTelemetry: document.getElementById("cardAdvancedTelemetry"),
  btnToggleAdvTelemetry: document.getElementById("btnToggleAdvTelemetry"),
  advancedTelemetryBody: document.getElementById("advancedTelemetryBody"),
  badgeAdvTelemetry: document.getElementById("badgeAdvTelemetry"),
  btnAdvExpandText: document.getElementById("btnAdvExpandText"),

  // 2D CXR
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("fileInput"),
  dropzoneEmpty: document.getElementById("dropzoneEmpty"),
  dropzonePreview: document.getElementById("dropzonePreview"),
  previewImg: document.getElementById("previewImg"),
  btnChangeImg: document.getElementById("btnChangeImg"),
  btnSimulateNoise: document.getElementById("btnSimulateNoise"),
  noiseBadge: document.getElementById("noiseBadge"),

  // 3D Volumetric CT & 3D-RoPE
  ctSliceImg: document.getElementById("ctSliceImg"),
  sliceSlider: document.getElementById("sliceSlider"),
  sliceSliderVal: document.getElementById("sliceSliderVal"),
  sliceIdxVal: document.getElementById("sliceIdxVal"),
  ropeSz: document.getElementById("ropeSz"),
  ropeSy: document.getElementById("ropeSy"),
  ropeSx: document.getElementById("ropeSx"),

  // Continuous Temporal Decay
  vitalsDelaySlider: document.getElementById("vitalsDelaySlider"),
  vitalsDelayVal: document.getElementById("vitalsDelayVal"),
  vitalsRetentionBar: document.getElementById("vitalsRetentionBar"),
  vitalsRetentionText: document.getElementById("vitalsRetentionText"),
  labsDelaySlider: document.getElementById("labsDelaySlider"),
  labsDelayVal: document.getElementById("labsDelayVal"),
  labsRetentionBar: document.getElementById("labsRetentionBar"),
  labsRetentionText: document.getElementById("labsRetentionText"),

  // Tabular Sliders
  vitalsGroup: document.getElementById("vitalsGroup"),
  labsGroup: document.getElementById("labsGroup"),
  btnResetSliders: document.getElementById("btnResetSliders"),

  // Action & Head Selection
  btnAnalyze: document.getElementById("btnAnalyze"),
  cardHeadSelection: document.getElementById("cardHeadSelection"),
  headBadge: document.getElementById("headBadge"),
  optionHeadLinear: document.getElementById("optionHeadLinear"),
  optionHeadRbf: document.getElementById("optionHeadRbf"),
  classifierHeadRadios: document.querySelectorAll('input[name="classifierHead"]'),

  // Alert & Decision Badge
  cardAlert: document.getElementById("cardAlert"),
  alertIcon: document.getElementById("alertIcon"),
  badgeDecision: document.getElementById("badgeDecision"),
  badgeCoverage: document.getElementById("badgeCoverage"),
  alertReason: document.getElementById("alertReason"),

  // Primary Diagnosis
  diagTitle: document.getElementById("diagTitle"),
  diagMeta: document.getElementById("diagMeta"),
  confidenceVal: document.getElementById("confidenceVal"),

  // Evidential Meter
  vacuityFill: document.getElementById("vacuityFill"),
  thresholdMarker: document.getElementById("thresholdMarker"),
  vacuityVal: document.getElementById("vacuityVal"),
  tauCutoffVal: document.getElementById("tauCutoffVal"),
  strengthVal: document.getElementById("strengthVal"),
  entropyVal: document.getElementById("entropyVal"),
  tauSlider: document.getElementById("tauSlider"),
  tauDisplay: document.getElementById("tauDisplay"),
  coverageButtons: document.querySelectorAll(".btn-cov"),
  btnToggleThreshold: document.getElementById("btnToggleThreshold"),
  advancedThresholdBody: document.getElementById("advancedThresholdBody"),
  advThresholdSummary: document.getElementById("advThresholdSummary"),
  advThresholdArrow: document.getElementById("advThresholdArrow"),

  // Probabilities & Belief Masses
  probList: document.getElementById("probList"),

  // Clinical Triage & Safety Dial
  cardTriage: document.getElementById("cardTriage"),
  triageNeedle: document.getElementById("triageNeedle"),
  triageNeedlePivot: document.getElementById("triageNeedlePivot"),
  dialVacNum: document.getElementById("dialVacNum"),
  triageDecisionPill: document.getElementById("triageDecisionPill"),
  triageBadgeIcon: document.getElementById("triageBadgeIcon"),
  triageBadgeText: document.getElementById("triageBadgeText"),
  triageRiskVal: document.getElementById("triageRiskVal"),
  triageZoneVal: document.getElementById("triageZoneVal"),
  triageAucVal: document.getElementById("triageAucVal"),
  triageExplanation: document.getElementById("triageExplanation"),

  // GMU-V2 / Tri-Modal Dynamic Modality Allocation
  gmuStatusTag: document.getElementById("gmuStatusTag"),
  gmuBarVis: document.getElementById("gmuBarVis"),
  gmuBarEhr: document.getElementById("gmuBarEhr"),
  gmuBarText: document.getElementById("gmuBarText"),
  gmuVisPctText: document.getElementById("gmuVisPctText"),
  gmuEhrPctText: document.getElementById("gmuEhrPctText"),
  gmuTextPctText: document.getElementById("gmuTextPctText"),
  gmuRationale: document.getElementById("gmuRationale"),

  // Promptable Mamba
  taskPromptSelect: document.getElementById("taskPromptSelect"),
  reportBox: document.getElementById("reportBox"),
};

// ── Mobile Segmented Tab Navigation ──────────────────────────────────────────
window.switchMobileTab = function(tabName) {
  const btnInputs = document.getElementById("tabBtnInputs");
  const btnResults = document.getElementById("tabBtnResults");
  
  if (tabName === "results") {
    document.body.classList.remove("mobile-view-inputs");
    document.body.classList.add("mobile-view-results");
    if (btnInputs) btnInputs.classList.remove("active");
    if (btnResults) btnResults.classList.add("active");
    window.scrollTo({ top: 0, behavior: "smooth" });
  } else {
    document.body.classList.remove("mobile-view-results");
    document.body.classList.add("mobile-view-inputs");
    if (btnResults) btnResults.classList.remove("active");
    if (btnInputs) btnInputs.classList.add("active");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }
};

// ── Initialization ───────────────────────────────────────────────────────────
window.addEventListener("DOMContentLoaded", () => {
  if (window.innerWidth <= 1024) {
    document.body.classList.add("mobile-view-inputs");
  }

  // 1. Synchronously Hydrate from Server-Side Injected State (0ms startup latency)
  const serverDataEl = document.getElementById("initialServerData");
  if (serverDataEl) {
    try {
      const serverData = JSON.parse(serverDataEl.textContent);
      if (serverData.features) {
        appState.metadata = { features: serverData.features };
        Object.entries(serverData.features).forEach(([key, meta]) => {
          appState.currentFeatures[key] = meta.default;
        });
      }
      if (elements.previewImg && elements.previewImg.src && elements.previewImg.src.startsWith("data:")) {
        appState.selectedImageB64 = elements.previewImg.src;
      }
    } catch (e) {
      console.warn("Could not parse initialServerData:", e);
    }
  }

  // 2. Setup All Interactive Event Listeners (EHR sliders, toggles, inference)
  setupEventListeners();

  // 3. Non-blocking asynchronous background loading
  loadSymptomCases();
  loadCtSlice(appState.ctSliceIdx);
});

function setupEventListeners() {
  // Paradigm Toggle Buttons
  if (elements.btnModeA) {
    elements.btnModeA.addEventListener("click", () => setExperimentMode("mode_a"));
  }
  if (elements.btnModeB) {
    elements.btnModeB.addEventListener("click", () => setExperimentMode("mode_b"));
  }

  // Classifier Head Selection Radios
  if (elements.classifierHeadRadios) {
    elements.classifierHeadRadios.forEach(radio => {
      radio.addEventListener("change", (e) => {
        appState.classifierHead = e.target.value;
        const isRbf = (appState.classifierHead === "rbf");
        if (elements.optionHeadLinear) elements.optionHeadLinear.classList.toggle("active", !isRbf);
        if (elements.optionHeadRbf) elements.optionHeadRbf.classList.toggle("active", isRbf);
        if (elements.headBadge) {
          elements.headBadge.textContent = isRbf ? "0.1398 Brier" : "AUROC 0.8032";
          elements.headBadge.style.color = isRbf ? "#c084fc" : "#00f0ff";
        }
      });
    });
  }

  // Snippet Quick Insert Buttons
  document.querySelectorAll(".btn-snippet[data-snippet]").forEach(btn => {
    btn.addEventListener("click", () => {
      if (elements.clinicalTextInput) {
        elements.clinicalTextInput.value = btn.getAttribute("data-snippet");
        setExperimentMode("mode_b");
      }
    });
  });

  if (elements.btnClearReport) {
    elements.btnClearReport.addEventListener("click", () => {
      if (elements.clinicalTextInput) {
        elements.clinicalTextInput.value = "";
        updateTokenCounter();
      }
    });
  }

  if (elements.clinicalTextInput) {
    elements.clinicalTextInput.addEventListener("input", () => {
      updateTokenCounter();
      if (appState.experimentMode === "mode_a" && elements.clinicalTextInput.value.trim().length > 0) {
        setExperimentMode("mode_b");
      }
    });
  }

  // Global Tooltip Click & Hover Handlers (Ensure tooltips stay above all cards)
  document.querySelectorAll(".info-tooltip-wrap").forEach(wrap => {
    wrap.addEventListener("mouseenter", () => {
      const card = wrap.closest(".card");
      if (card) card.classList.add("card-has-active-tooltip");
    });
    wrap.addEventListener("mouseleave", () => {
      if (!wrap.classList.contains("active")) {
        const card = wrap.closest(".card");
        if (card) card.classList.remove("card-has-active-tooltip");
      }
    });
  });

  document.querySelectorAll(".info-icon-btn").forEach(btn => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const wrap = btn.closest(".info-tooltip-wrap");
      if (!wrap) return;
      const wasActive = wrap.classList.contains("active");
      document.querySelectorAll(".info-tooltip-wrap.active").forEach(w => {
        w.classList.remove("active");
        const c = w.closest(".card");
        if (c) c.classList.remove("card-has-active-tooltip");
      });
      if (!wasActive) {
        wrap.classList.add("active");
        const card = wrap.closest(".card");
        if (card) card.classList.add("card-has-active-tooltip");
      }
    });
  });

  document.addEventListener("click", () => {
    document.querySelectorAll(".info-tooltip-wrap.active").forEach(w => {
      w.classList.remove("active");
      const c = w.closest(".card");
      if (c) c.classList.remove("card-has-active-tooltip");
    });
  });

  // Initial State
  setExperimentMode("mode_a");

  // Quick Symptom Pathology Buttons (Multi-Case Randomizer)
  document.querySelectorAll(".btn-symptom-test[data-symptom]").forEach(btn => {
    btn.addEventListener("click", () => {
      const sym = btn.getAttribute("data-symptom");
      applySymptomCase(sym);
      document.querySelectorAll(".btn-symptom-test").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
    });
  });

  if (elements.btnRandomAnyCase) {
    elements.btnRandomAnyCase.addEventListener("click", () => {
      applyRandomSymptomCase();
      document.querySelectorAll(".btn-symptom-test").forEach(b => b.classList.remove("active"));
      elements.btnRandomAnyCase.classList.add("active");
    });
  }

  // Modality Checkboxes
  elements.checkCxr.addEventListener("change", (e) => {
    appState.activeModality.cxr = e.target.checked;
    elements.pillCxr.classList.toggle("active", e.target.checked);
    elements.cardCxr.style.display = e.target.checked ? "block" : "none";
    updateBannerPills();
  });

  elements.checkCt.addEventListener("change", (e) => {
    appState.activeModality.ct = e.target.checked;
    elements.pillCt.classList.toggle("active", e.target.checked);
    elements.cardCt.style.display = e.target.checked ? "block" : "none";
    if (e.target.checked && !elements.ctSliceImg.src) {
      loadCtSlice(appState.ctSliceIdx);
    }
    updateBannerPills();
  });

  elements.checkEhr.addEventListener("change", (e) => {
    appState.activeModality.ehr = e.target.checked;
    elements.pillEhr.classList.toggle("active", e.target.checked);
    if (elements.cardAdvancedTelemetry) {
      elements.cardAdvancedTelemetry.style.display = e.target.checked ? "block" : "none";
    }
    updateBannerPills();
  });

  // Collapsible Advanced Telemetry Settings (Left Column)
  if (elements.btnToggleAdvTelemetry && elements.advancedTelemetryBody) {
    elements.btnToggleAdvTelemetry.addEventListener("click", () => {
      const isHidden = (elements.advancedTelemetryBody.style.display === "none");
      elements.advancedTelemetryBody.style.display = isHidden ? "block" : "none";
      if (elements.btnAdvExpandText) {
        elements.btnAdvExpandText.textContent = isHidden ? "▲ Hide Sliders" : "▼ Show Sliders";
      }
      if (elements.badgeAdvTelemetry) {
        elements.badgeAdvTelemetry.textContent = isHidden ? "Sliders Active" : "Sliders Collapsed";
        elements.badgeAdvTelemetry.classList.toggle("active", isHidden);
      }
    });
  }

  // Collapsible Advanced Threshold Settings (Right Column)
  if (elements.btnToggleThreshold && elements.advancedThresholdBody) {
    elements.btnToggleThreshold.addEventListener("click", () => {
      const isHidden = (elements.advancedThresholdBody.style.display === "none");
      elements.advancedThresholdBody.style.display = isHidden ? "block" : "none";
      if (elements.advThresholdArrow) {
        elements.advThresholdArrow.textContent = isHidden ? "▲ Close" : "▼ Adjust Slider";
      }
    });
  }

  // Dropzone CXR Image Upload
  elements.dropzone.addEventListener("click", (e) => {
    if (e.target !== elements.btnChangeImg) {
      elements.fileInput.click();
    }
  });

  elements.fileInput.addEventListener("change", handleFileSelect);
  elements.dropzone.addEventListener("dragover", (e) => { e.preventDefault(); elements.dropzone.classList.add("dragover"); });
  elements.dropzone.addEventListener("dragleave", () => elements.dropzone.classList.remove("dragover"));
  elements.dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    elements.dropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length) handleImageFile(e.dataTransfer.files[0]);
  });

  elements.btnChangeImg.addEventListener("click", (e) => {
    e.stopPropagation();
    resetCxrImage();
  });

  // Simulate Noise Toggle
  elements.btnSimulateNoise.addEventListener("click", () => {
    appState.isCorrupted = !appState.isCorrupted;
    elements.btnSimulateNoise.classList.toggle("active", appState.isCorrupted);
    elements.noiseBadge.style.display = appState.isCorrupted ? "block" : "none";
  });

  // 3D CT Slice Slider
  elements.sliceSlider.addEventListener("input", (e) => {
    const idx = parseInt(e.target.value);
    appState.ctSliceIdx = idx;
    elements.sliceSliderVal.textContent = idx;
    elements.sliceIdxVal.textContent = idx;
    loadCtSlice(idx);
  });

  // 3D-RoPE Spacings
  [elements.ropeSz, elements.ropeSy, elements.ropeSx].forEach(input => {
    input.addEventListener("change", () => {
      appState.ctSpacings = [
        parseFloat(elements.ropeSz.value) || 2.5,
        parseFloat(elements.ropeSy.value) || 0.8,
        parseFloat(elements.ropeSx.value) || 0.8
      ];
    });
  });

  // Temporal Decay Sliders
  elements.vitalsDelaySlider.addEventListener("input", (e) => {
    const dt = parseFloat(e.target.value);
    appState.vitalsDeltaT = dt;
    updateTemporalDisplay("vitals", dt);
  });

  elements.labsDelaySlider.addEventListener("input", (e) => {
    const dt = parseFloat(e.target.value);
    appState.labsDeltaT = dt;
    updateTemporalDisplay("labs", dt);
  });

  // Category Tabs (Vitals vs Labs)
  document.querySelectorAll(".slider-tabs .tab-btn").forEach(btn => {
    btn.addEventListener("click", (e) => {
      document.querySelectorAll(".slider-tabs .tab-btn").forEach(b => b.classList.remove("active"));
      e.target.classList.add("active");
      const tab = e.target.dataset.tab;
      appState.activeSliderTab = tab;
      if (tab === "vitals") {
        elements.vitalsGroup.style.display = "grid";
        elements.labsGroup.style.display = "none";
      } else {
        elements.vitalsGroup.style.display = "none";
        elements.labsGroup.style.display = "grid";
      }
    });
  });

  // Pre-rendered Continuous EHR Sliders (Instant 60fps input response)
  document.querySelectorAll(".slider-row input[type='range']").forEach(slider => {
    const key = slider.dataset.key;
    const unit = slider.dataset.unit || "";
    if (key) {
      if (!(key in appState.currentFeatures)) {
        appState.currentFeatures[key] = parseFloat(slider.value);
      }
      slider.addEventListener("input", (e) => {
        const val = parseFloat(e.target.value);
        appState.currentFeatures[key] = val;
        const valSpan = document.getElementById(`val_${key}`);
        if (valSpan) {
          valSpan.innerHTML = `${val.toFixed(1)} <small>${unit}</small>`;
        }
      });
    }
  });

  // Reset Sliders
  elements.btnResetSliders.addEventListener("click", resetSlidersToDefault);

  // Task Prompt Select
  elements.taskPromptSelect.addEventListener("change", (e) => {
    appState.taskPrompt = e.target.value;
  });

  // Abstention Threshold Slider
  elements.tauSlider.addEventListener("input", (e) => {
    const val = parseFloat(e.target.value);
    appState.tauAbstain = val;
    elements.tauDisplay.textContent = `${val.toFixed(4)} (Custom Threshold)`;
    updateTauDisplay(val, "Custom");
  });

  // Coverage Preset Buttons
  elements.coverageButtons.forEach(btn => {
    btn.addEventListener("click", (e) => {
      elements.coverageButtons.forEach(b => b.classList.remove("active"));
      e.target.classList.add("active");
      const tau = parseFloat(e.target.dataset.tau);
      const cov = e.target.dataset.cov;
      appState.tauAbstain = tau;
      elements.tauSlider.value = tau;
      elements.tauDisplay.textContent = `${tau.toFixed(4)} (${cov} Target Coverage)`;
      updateTauDisplay(tau, `${cov} Coverage`);
    });
  });

  // Main Analyze Button
  elements.btnAnalyze.addEventListener("click", runInference);
}

// ── Temporal Calculations & Display ──────────────────────────────────────────
function updateTemporalDisplay(type, dt) {
  const gamma = 0.7442;
  const retention = Math.exp(-gamma * dt) * 100.0;
  
  if (type === "vitals") {
    const mins = Math.round(dt * 60);
    elements.vitalsDelayVal.textContent = `${dt.toFixed(2)} hrs (${mins} min)`;
    elements.vitalsRetentionBar.style.width = `${Math.max(4, retention)}%`;
    elements.vitalsRetentionText.textContent = `${retention.toFixed(1)}% Retained`;
  } else {
    const mins = Math.round(dt * 60);
    elements.labsDelayVal.textContent = `${dt.toFixed(1)} hrs (${mins} min)`;
    elements.labsRetentionBar.style.width = `${Math.max(4, retention)}%`;
    elements.labsRetentionText.textContent = `${retention.toFixed(1)}% Retained`;
  }
}

function updateTauDisplay(tau, covText) {
  elements.tauCutoffVal.textContent = tau.toFixed(4);
  const leftPct = Math.min(100, Math.max(0, tau * 100));
  elements.thresholdMarker.style.left = `${leftPct}%`;
  elements.badgeCoverage.textContent = `Threshold: ${tau.toFixed(4)}`;
  if (elements.advThresholdSummary) {
    elements.advThresholdSummary.textContent = covText ? `${tau.toFixed(4)} (${covText})` : `${tau.toFixed(4)}`;
  }
}

// ── Image Handling ───────────────────────────────────────────────────────────
function handleFileSelect(e) {
  if (e.target.files.length) handleImageFile(e.target.files[0]);
}

function handleImageFile(file) {
  const reader = new FileReader();
  reader.onload = (e) => {
    appState.selectedImageB64 = e.target.result;
    elements.previewImg.src = e.target.result;
    elements.dropzoneEmpty.style.display = "none";
    elements.dropzonePreview.style.display = "block";
  };
  reader.readAsDataURL(file);
}

function resetCxrImage() {
  appState.selectedImageB64 = null;
  elements.fileInput.value = "";
  elements.previewImg.src = "";
  elements.dropzoneEmpty.style.display = "flex";
  elements.dropzonePreview.style.display = "none";
  appState.isCorrupted = false;
  elements.btnSimulateNoise.classList.remove("active");
  elements.noiseBadge.style.display = "none";
}

// ── API Communication ────────────────────────────────────────────────────────
async function loadMetadata() {
  if (appState.metadata && appState.metadata.features) return;
  try {
    const res = await fetch("/api/metadata");
    const data = await res.json();
    appState.metadata = data;
  } catch (err) {
    console.error("Error loading metadata:", err);
  }
}

async function loadSymptomCases() {
  try {
    const res = await fetch("/api/symptoms");
    const data = await res.json();
    appState.symptomCases = data.symptoms || {};
  } catch (err) {
    console.error("Error loading symptom cases:", err);
  }
}

function applySymptomCase(symptomKey) {
  const cases = appState.symptomCases[symptomKey];
  if (!cases || cases.length === 0) return;

  // Randomize among available 2-3 cases without immediate repetition
  let lastIdx = appState.lastSymptomIdx[symptomKey];
  let pickIdx = 0;
  if (cases.length > 1) {
    do {
      pickIdx = Math.floor(Math.random() * cases.length);
    } while (pickIdx === lastIdx && cases.length > 1);
  }
  appState.lastSymptomIdx[symptomKey] = pickIdx;
  const testCase = cases[pickIdx];

  // Respect Modality Toggles: Skip ignored modalities, fill active ones!
  const isCxrActive = elements.checkCxr.checked;
  const isEhrActive = elements.checkEhr.checked;
  const isCtActive = elements.checkCt.checked;
  const isModeB = (appState.experimentMode === "mode_b");

  // 1. CXR Modality (Loaded instantly from cache or fetched on-demand)
  if (isCxrActive) {
    if (testCase.image_b64) {
      appState.selectedImageB64 = testCase.image_b64;
      elements.previewImg.src = testCase.image_b64;
      elements.dropzoneEmpty.style.display = "none";
      elements.dropzonePreview.style.display = "block";
    } else if (testCase.has_image && testCase.uid) {
      fetch(`/api/symptom_case/${testCase.uid}`)
        .then(res => res.json())
        .then(data => {
          if (data && data.image_b64) {
            testCase.image_b64 = data.image_b64;
            appState.selectedImageB64 = data.image_b64;
            elements.previewImg.src = data.image_b64;
            elements.dropzoneEmpty.style.display = "none";
            elements.dropzonePreview.style.display = "block";
          }
        })
        .catch(err => {
          console.error("Error loading case image:", err);
        });
    }
    appState.isCorrupted = false;
    elements.btnSimulateNoise.classList.remove("active");
    elements.noiseBadge.style.display = "none";
  }

  // 2. EHR Modality
  if (isEhrActive && testCase.features) {
    appState.currentFeatures = { ...testCase.features };
    Object.keys(testCase.features).forEach(key => {
      const slider = document.getElementById(`slider_${key}`);
      const valDisp = document.getElementById(`val_${key}`);
      const unit = (appState.metadata && appState.metadata.features && appState.metadata.features[key])
        ? appState.metadata.features[key].unit
        : (slider ? slider.dataset.unit || "" : "");
      if (slider && valDisp) {
        slider.value = testCase.features[key];
        valDisp.innerHTML = `${Number(testCase.features[key]).toFixed(1)} <small>${unit}</small>`;
      }
    });

    // Fresh acute presentation
    appState.vitalsDeltaT = 0.25;
    elements.vitalsDelaySlider.value = 0.25;
    updateTemporalDisplay("vitals", 0.25);
    appState.labsDeltaT = 1.0;
    elements.labsDelaySlider.value = 1.0;
    updateTemporalDisplay("labs", 1.0);
  }

  // 3. Clinical Text Modality
  if (elements.clinicalTextInput && testCase.clinical_text) {
    elements.clinicalTextInput.value = testCase.clinical_text;
    updateTokenCounter();
  }

  // 4. Render Live Patient Banner
  renderSymptomCaseBanner(testCase, pickIdx + 1, cases.length, isCxrActive, isEhrActive, isModeB);
}

function applyRandomSymptomCase() {
  const keys = Object.keys(appState.symptomCases);
  if (keys.length === 0) return;
  const randKey = keys[Math.floor(Math.random() * keys.length)];
  applySymptomCase(randKey);
  
  // Highlight active button
  document.querySelectorAll(".btn-symptom-test").forEach(b => {
    b.classList.toggle("active", b.getAttribute("data-symptom") === randKey);
  });
}

function renderSymptomCaseBanner(testCase, caseNum, totalCases, isCxrActive, isEhrActive, isModeB) {
  if (!elements.symptomCaseBanner) return;

  const iconMap = {
    "Pneumonia": "🦠",
    "Cardiomegaly": "❤️",
    "Pleural_Effusion": "💧",
    "Pulmonary_Edema": "💨",
    "COPD_Emphysema": "🫁",
    "Atelectasis": "📉",
    "Normal": "🩺"
  };

  const icon = iconMap[testCase.symptom] || "🔬";
  if (elements.scBannerIcon) elements.scBannerIcon.textContent = icon;
  if (elements.scBannerTitle) {
    elements.scBannerTitle.textContent = `${testCase.symptom_label || testCase.title} — Case ${caseNum} of ${totalCases} (UID ${testCase.uid})`;
  }
  if (elements.scBannerSub) {
    elements.scBannerSub.textContent = testCase.subtitle || "Heterogeneous patient profile from held-out cohort";
  }

  updateBannerPills();
  elements.symptomCaseBanner.style.display = "block";
}

function updateBannerPills() {
  if (!elements.symptomCaseBanner || elements.symptomCaseBanner.style.display === "none") return;
  const isCxr = elements.checkCxr.checked;
  const isEhr = elements.checkEhr.checked;
  const isModeB = (appState.experimentMode === "mode_b");

  if (elements.scPillCxr) {
    elements.scPillCxr.className = isCxr ? "mod-pill mod-active" : "mod-pill mod-skipped";
    elements.scPillCxr.textContent = isCxr ? "✓ CXR Loaded" : "✕ CXR Skipped";
  }
  if (elements.scPillEhr) {
    elements.scPillEhr.className = isEhr ? "mod-pill mod-active" : "mod-pill mod-skipped";
    elements.scPillEhr.textContent = isEhr ? "✓ EHR Loaded" : "✕ EHR Skipped";
  }
  if (elements.scPillText) {
    elements.scPillText.className = isModeB ? "mod-pill mod-active" : "mod-pill mod-bypassed";
    elements.scPillText.textContent = isModeB ? "✓ Notes Loaded (Mode B)" : "⚡ Text Bypassed (Mode A)";
  }
}

async function loadCtSlice(sliceIdx) {
  try {
    const res = await fetch(`/api/ct_slice?volume_id=${appState.ctVolumeId}&slice_idx=${sliceIdx}`);
    const data = await res.json();
    elements.ctSliceImg.src = data.slice_b64;
  } catch (err) {
    console.error("Error fetching CT slice:", err);
  }
}

// ── Experiment Paradigm Mode Switcher ───────────────────────────────────────
function setExperimentMode(mode) {
  appState.experimentMode = mode;
  const isB = (mode === "mode_b");

  if (elements.btnModeA && elements.btnModeB) {
    elements.btnModeA.classList.toggle("active", !isB);
    elements.btnModeB.classList.toggle("active", isB);

    if (isB) {
      elements.btnModeB.style.border = "1px solid rgba(168, 85, 247, 0.7)";
      elements.btnModeB.style.background = "rgba(168, 85, 247, 0.2)";
      elements.btnModeB.style.color = "#e9d5ff";
      elements.btnModeA.style.border = "1px solid rgba(255, 255, 255, 0.12)";
      elements.btnModeA.style.background = "rgba(17, 24, 39, 0.6)";
      elements.btnModeA.style.color = "#94a3b8";
    } else {
      elements.btnModeA.style.border = "1px solid rgba(99, 102, 241, 0.7)";
      elements.btnModeA.style.background = "rgba(99, 102, 241, 0.2)";
      elements.btnModeA.style.color = "#c7d2fe";
      elements.btnModeB.style.border = "1px solid rgba(255, 255, 255, 0.12)";
      elements.btnModeB.style.background = "rgba(17, 24, 39, 0.6)";
      elements.btnModeB.style.color = "#94a3b8";
    }
  }

  if (elements.paradigmBadge) {
    elements.paradigmBadge.textContent = isB ? "Exp B (Tri-Modal)" : "Exp A (Triage)";
    elements.paradigmBadge.style.color = isB ? "#c084fc" : "#818cf8";
  }

  if (elements.reportStatusPill) {
    elements.reportStatusPill.textContent = isB ? "🟢 Active in Mode B" : "Bypassed in Mode A";
    elements.reportStatusPill.className = isB ? "report-status-pill active-pill" : "report-status-pill bypassed-pill";
  }

  if (elements.clinicalTextInput) {
    elements.clinicalTextInput.classList.toggle("disabled-mode", !isB);
  }
  updateTokenCounter();
  updateBannerPills();
}

function updateTokenCounter() {
  if (!elements.clinicalTextInput || !elements.tokenCounter) return;
  const text = elements.clinicalTextInput.value.trim();
  if (appState.experimentMode === "mode_a" || !text) {
    elements.tokenCounter.textContent = "0 / 64 Tokens";
    elements.tokenCounter.style.color = "#64748b";
  } else {
    const words = text.split(/\s+/).filter(Boolean).length;
    const estTokens = Math.min(64, Math.round(words * 1.25));
    elements.tokenCounter.textContent = `${estTokens} / 64 Tokens`;
    elements.tokenCounter.style.color = "#38bdf8";
  }
}

// ── Slider Management ────────────────────────────────────────────────────────
function resetSlidersToDefault() {
  document.querySelectorAll(".slider-row input[type='range']").forEach(slider => {
    const key = slider.dataset.key;
    const unit = slider.dataset.unit || "";
    if (appState.metadata && appState.metadata.features && appState.metadata.features[key]) {
      const def = appState.metadata.features[key].default;
      slider.value = def;
      appState.currentFeatures[key] = def;
      const valDisp = document.getElementById(`val_${key}`);
      if (valDisp) {
        valDisp.innerHTML = `${def.toFixed(1)} <small>${unit}</small>`;
      }
    }
  });
}

// ── Main Multimodal Inference Execution ──────────────────────────────────────
async function runInference() {
  elements.btnAnalyze.disabled = true;
  elements.btnAnalyze.innerHTML = `
    <div class="loading-spinner-small"></div>
    <span>Running Foundation Model Forward Pass...</span>
  `;

  const payload = {
    experiment_mode: appState.experimentMode,
    head_type: appState.classifierHead,
    has_cxr: appState.activeModality.cxr,
    has_ct: appState.activeModality.ct,
    has_ehr: appState.activeModality.ehr,
    has_text: (appState.experimentMode === "mode_b"),
    clinical_text: elements.clinicalTextInput ? elements.clinicalTextInput.value : "",
    image_b64: appState.selectedImageB64,
    is_corrupted: appState.isCorrupted,
    ct_volume_id: appState.ctVolumeId,
    ct_slice_idx: appState.ctSliceIdx,
    ct_spacings: appState.ctSpacings,
    vitals_delta_t: appState.vitalsDeltaT,
    labs_delta_t: appState.labsDeltaT,
    features: appState.currentFeatures,
    task_prompt: appState.taskPrompt,
    tau_abstain: appState.tauAbstain,
  };

  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!res.ok) {
      throw new Error(`Inference error: HTTP ${res.status}`);
    }

    const data = await res.json();
    renderResults(data);
  } catch (err) {
    console.error("Inference failed:", err);
    alert(`Inference failed: ${err.message}`);
  } finally {
    elements.btnAnalyze.disabled = false;
    elements.btnAnalyze.innerHTML = `
      <svg class="btn-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        <polygon points="5 3 19 12 5 21 5 3"/>
      </svg>
      <span>Run MMFM-Omni Foundation Inference</span>
    `;
  }
}

// ── Results Rendering ────────────────────────────────────────────────────────
function renderResults(data) {
  const pred = data.prediction;
  const evi = data.evidential;
  const promptable = data.promptable_mamba;

  // On mobile/tablets, auto-switch to Results tab to immediately present findings
  if (window.innerWidth <= 1024 && typeof window.switchMobileTab === "function") {
    window.switchMobileTab("results");
  }

  // 1. Primary Diagnosis & Confidence
  const formattedClass = pred.class.replace(/_/g, " ");
  elements.diagTitle.textContent = formattedClass;
  elements.confidenceVal.textContent = `${pred.confidence.toFixed(1)}%`;
  
  if (pred.secondary_conditions && pred.secondary_conditions.length > 0) {
    const secList = pred.secondary_conditions.map(c => c.replace(/_/g, " ")).join(", ");
    elements.diagMeta.innerHTML = `<span style="color: #38bdf8; font-weight: 600;">Primary Finding</span> &bull; Co-occurring: <span style="color: #cbd5e1;">${secList}</span><br><span style="color: #64748b; font-size: 0.7rem;">Task: ${promptable.task_prompt} | Entropy: ${pred.entropy.toFixed(3)} | Dirichlet S: ${evi.total_strength.toFixed(1)}</span>`;
  } else {
    elements.diagMeta.innerHTML = `<span style="color: #38bdf8; font-weight: 600;">Dominant Pathology</span><br><span style="color: #64748b; font-size: 0.7rem;">Task: ${promptable.task_prompt} | Entropy: ${pred.entropy.toFixed(3)} | Dirichlet S: ${evi.total_strength.toFixed(1)}</span>`;
  }

  // 2. Alert & Decision Badge
  elements.badgeDecision.textContent = evi.decision_badge;
  elements.cardAlert.classList.toggle("alert-referral", evi.is_abstained);
  elements.badgeDecision.classList.toggle("badge-decision-referral", evi.is_abstained);
  elements.badgeDecision.classList.toggle("badge-decision-confident", !evi.is_abstained);
  elements.alertIcon.textContent = evi.is_abstained ? "🚨" : "🛡️";
  elements.alertReason.textContent = evi.abstention_reason;
  elements.badgeCoverage.textContent = `Cutoff \u03c4: ${evi.tau_threshold.toFixed(4)}`;

  // 3. Clinical Triage Dial & Risk Safety
  if (data.clinical_triage) {
    const tr = data.clinical_triage;
    const vac = evi.vacuity;
    if (elements.dialVacNum) elements.dialVacNum.textContent = vac.toFixed(3);

    // Angle: 0.0 -> -90deg, 0.50 -> 0deg, 1.0 -> +90deg
    const angle = (vac - 0.50) * 180;
    const clampedAngle = Math.max(-90, Math.min(90, angle));
    if (elements.triageNeedle) {
      elements.triageNeedle.style.transform = `rotate(${clampedAngle}deg)`;
    }

    if (elements.triageNeedlePivot) {
      const pivotColor = tr.vacuity_zone === "SAFE" ? "#10b981" : (tr.vacuity_zone === "EQUIVOCAL" ? "#f59e0b" : "#ef4444");
      elements.triageNeedlePivot.setAttribute("fill", pivotColor);
    }

    if (elements.triageBadgeText) elements.triageBadgeText.textContent = tr.badge_text.replace(/^[^\w]+/, '');
    if (elements.triageBadgeIcon) elements.triageBadgeIcon.textContent = tr.overall_status === "MANDATORY_REVIEW" ? "🚨" : (tr.vacuity_zone === "EQUIVOCAL" ? "⚠️" : "🛡️");
    if (elements.triageRiskVal) elements.triageRiskVal.textContent = `< ${tr.error_risk_pct}%`;
    if (elements.triageAucVal) elements.triageAucVal.textContent = `${tr.historical_error_auc}%`;
    if (elements.triageExplanation) elements.triageExplanation.textContent = tr.recommendation;

    if (elements.triageZoneVal && elements.triageDecisionPill) {
      if (tr.vacuity_zone === "SAFE") {
        elements.triageZoneVal.textContent = "GREEN (Safe)";
        elements.triageZoneVal.className = "tm-val text-green";
        elements.triageDecisionPill.className = "triage-decision-pill pill-green";
      } else if (tr.vacuity_zone === "EQUIVOCAL") {
        elements.triageZoneVal.textContent = "AMBER (Borderline)";
        elements.triageZoneVal.className = "tm-val text-amber";
        elements.triageDecisionPill.className = "triage-decision-pill pill-amber";
      } else {
        elements.triageZoneVal.textContent = "RED (Mandatory Review)";
        elements.triageZoneVal.className = "tm-val text-red";
        elements.triageDecisionPill.className = "triage-decision-pill pill-red";
      }
    }
  }

  // 4. GMU Dynamic Modality Allocation
  if (data.gmu_v2_gating || data.modality_allocation) {
    const gmu = data.gmu_v2_gating || {};
    const visPct = gmu.visual_weight_pct !== undefined ? gmu.visual_weight_pct : (data.modality_allocation ? data.modality_allocation.visual_pct : 50);
    const ehrPct = gmu.ehr_weight_pct !== undefined ? gmu.ehr_weight_pct : (data.modality_allocation ? data.modality_allocation.ehr_pct : 50);
    const textPct = gmu.text_weight_pct !== undefined ? gmu.text_weight_pct : (data.modality_allocation ? data.modality_allocation.text_pct : 0);

    if (elements.gmuBarVis) elements.gmuBarVis.style.width = `${visPct}%`;
    if (elements.gmuBarEhr) elements.gmuBarEhr.style.width = `${ehrPct}%`;
    if (elements.gmuBarText) elements.gmuBarText.style.width = `${textPct}%`;

    if (elements.gmuVisPctText) elements.gmuVisPctText.textContent = `${visPct}%`;
    if (elements.gmuEhrPctText) elements.gmuEhrPctText.textContent = `${ehrPct}%`;
    if (elements.gmuTextPctText) elements.gmuTextPctText.textContent = `${textPct}%`;

    if (elements.gmuStatusTag) {
      if (textPct > 0) {
        elements.gmuStatusTag.textContent = "Tri-Modal Synergy Active (CXR + EHR + Text)";
        elements.gmuStatusTag.className = "gmu-status-tag tag-synergy";
      } else if (visPct >= 75) {
        elements.gmuStatusTag.textContent = "Vision Prioritized (Shielding Active)";
        elements.gmuStatusTag.className = "gmu-status-tag tag-shield";
      } else {
        elements.gmuStatusTag.textContent = "Bimodal Synergy Active (CXR + EHR)";
        elements.gmuStatusTag.className = "gmu-status-tag tag-synergy";
      }
    }
    if (elements.gmuRationale) {
      elements.gmuRationale.textContent = gmu.rationale || `GMU allocated ${visPct}% CXR, ${ehrPct}% EHR, ${textPct}% Text.`;
      elements.gmuRationale.style.display = "block";
    }
  }

  // 5. Evidential Vacuity Gauge
  elements.vacuityVal.textContent = evi.vacuity.toFixed(4);
  elements.strengthVal.textContent = evi.total_strength.toFixed(2);
  elements.entropyVal.textContent = pred.entropy.toFixed(2);
  const vacWidth = Math.min(100, Math.max(0, evi.vacuity * 100));
  elements.vacuityFill.style.width = `${vacWidth}%`;

  // 6. Probabilities & Multi-Label Condition Badges
  const findingsMap = {};
  if (data.multilabel && data.multilabel.findings) {
    data.multilabel.findings.forEach(f => {
      findingsMap[f.condition] = f;
    });
  }
  if (data.multilabel && data.multilabel.prototype_telemetry && data.multilabel.prototype_telemetry.per_class_metrics) {
    findingsMap.__prototype_telemetry = data.multilabel.prototype_telemetry.per_class_metrics;
  }
  renderProbabilities(pred.probabilities, evi.belief_masses, pred.class, findingsMap);

  // 7. Autoregressive Mamba Report
  elements.reportBox.innerHTML = `
    <div class="report-content">
      <pre style="white-space: pre-wrap; font-family: var(--font-sans); font-size: 0.85rem; line-height: 1.6; color: var(--text-primary);">${escapeHtml(promptable.generated_report)}</pre>
      <div style="margin-top: 0.75rem; font-size: 0.7rem; color: var(--text-muted); font-family: var(--font-mono);">
        &bull; Architecture: Causal S6 Mamba Decoder (${promptable.memory_footprint})
      </div>
    </div>
  `;
}

function renderProbabilities(probs, beliefs, topClass, findingsMap) {
  elements.probList.innerHTML = "";
  
  // Sort classes by probability descending
  const sorted = Object.entries(probs).sort((a, b) => b[1] - a[1]);

  sorted.forEach(([clsName, probVal]) => {
    const isTop = clsName === topClass;
    const beliefVal = beliefs ? (beliefs[clsName] || 0.0) : 0.0;
    const item = document.createElement("div");
    item.className = `prob-item ${isTop ? "highlight" : ""}`;
    
    let tagHtml = "";
    let thText = "";
    if (findingsMap && findingsMap[clsName]) {
      const f = findingsMap[clsName];
      thText = ` | &tau;*: ${f.threshold_pct}% | u: ${f.vacuity}`;
      if (f.triage_badge === "MANDATORY REVIEW") {
        tagHtml = `<span class="badge-tag tag-review">⚠️ DEFERRED</span>`;
      } else if (f.triage_badge === "CONFIRMED POSITIVE") {
        tagHtml = `<span class="badge-tag tag-positive">🚨 DETECTED</span>`;
      } else {
        tagHtml = `<span class="badge-tag tag-clear">✅ CLEAR</span>`;
      }
    }

    let protoHtml = "";
    if (findingsMap && findingsMap.__prototype_telemetry && findingsMap.__prototype_telemetry[clsName]) {
      const pt = findingsMap.__prototype_telemetry[clsName];
      const alignClass = pt.prototype_alignment === "PRESENCE_PROTOTYPE" ? "text-amber" : "text-green";
      const alignText = pt.prototype_alignment === "PRESENCE_PROTOTYPE" ? "Aligned to Condition Prototype (M₁)" : "Aligned to Normal/Absence Prototype (M₀)";
      protoHtml = `
        <div style="font-size: 0.68rem; color: #94a3b8; margin-top: 0.25rem; font-family: var(--font-mono); display: flex; justify-content: space-between;">
          <span>Centroid Dist: d(M₁)=${pt.min_dist_presence} | d(M₀)=${pt.min_dist_absence}</span>
          <span class="${alignClass}">${alignText}</span>
        </div>
      `;
    }

    item.innerHTML = `
      <div class="prob-header">
        <div style="display: flex; gap: 0.5rem; align-items: center;">
          <span class="prob-name">${clsName.replace("_", " ")}</span>
          ${tagHtml}
        </div>
        <div style="display: flex; gap: 0.6rem; align-items: center;">
          <span style="font-size: 0.68rem; color: #94a3b8; font-family: var(--font-mono);">${thText}</span>
          <span style="font-size: 0.68rem; color: #c084fc; font-family: var(--font-mono);" title="Subjective Logic Belief Mass">b: ${beliefVal.toFixed(3)}</span>
          <span class="prob-val">${probVal.toFixed(1)}%</span>
        </div>
      </div>
      <div class="prob-dual-bars">
        <div class="prob-bar-container">
          <div class="prob-bar-fill ${isTop ? "fill-top" : ""}" style="width: ${Math.max(2, probVal)}%;"></div>
        </div>
      </div>
      ${protoHtml}
    `;
    elements.probList.appendChild(item);
  });
}

function escapeHtml(text) {
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}
