const backendStatus = document.getElementById("backendStatus");
const brandSub = document.getElementById("brandSub");
const navTabs = document.querySelectorAll(".nav-tab");
const upscaleView = document.getElementById("upscaleView");
const pixeliseView = document.getElementById("pixeliseView");
const compareView = document.getElementById("compareView");

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const dropzonePlaceholder = document.getElementById("dropzonePlaceholder");
const inputPreviewWrapper = document.getElementById("inputPreviewWrapper");
const inputPreview = document.getElementById("inputPreview");
const inputMeta = document.getElementById("inputMeta");
const replaceBtn = document.getElementById("replaceBtn");
const clearBtn = document.getElementById("clearBtn");
const refFileInput = document.getElementById("refFileInput");
const addRefBtn = document.getElementById("addRefBtn");
const refBadge = document.getElementById("refBadge");
const refBadgeText = document.getElementById("refBadgeText");
const clearRefBtn = document.getElementById("clearRefBtn");

const modelSelect = document.getElementById("modelSelect");
const scaleSelect = document.getElementById("scaleSelect");
const convertBtn = document.getElementById("convertBtn");

const outputEmpty = document.getElementById("outputEmpty");
const outputLoading = document.getElementById("outputLoading");
const loadingSub = document.getElementById("loadingSub");
const progressBar = document.getElementById("progressBar");
const loadingEta = document.getElementById("loadingEta");
const outputPreviewWrapper = document.getElementById("outputPreviewWrapper");
const outputPreview = document.getElementById("outputPreview");
const outputMeta = document.getElementById("outputMeta");
const downloadBtn = document.getElementById("downloadBtn");

const upscaleMetricsPanel = document.getElementById("upscaleMetricsPanel");
const upscaleMetricsSub = document.getElementById("upscaleMetricsSub");
const upscaleMetricsModeTag = document.getElementById("upscaleMetricsModeTag");
const upscaleKpiGrid = document.getElementById("upscaleKpiGrid");

const zoomLensInput = document.getElementById("zoomLensInput");
const zoomLensOutput = document.getElementById("zoomLensOutput");
const zoomCompare = document.getElementById("zoomCompare");
const zoomPanelInput = document.getElementById("zoomPanelInput");
const zoomPanelOutput = document.getElementById("zoomPanelOutput");

const chartLightbox = document.getElementById("chartLightbox");
const lightboxImg = document.getElementById("lightboxImg");
const lightboxClose = document.getElementById("lightboxClose");

const API_BASE =
  window.location.protocol === "file:" ? "http://localhost:8000" : "";

let currentFile = null;
let currentReferenceFile = null;
let currentScale = 2;
let isProcessing = false;
let currentInputUrl = null;
let currentOutputUrl = null;

// --- Vérification de la connexion au backend Python ---
async function checkBackend() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (res.ok) {
      const info = await res.json();
      const dev = (info.device || "cpu").toUpperCase();
      backendStatus.textContent = `Backend connecté (${dev})`;
      backendStatus.classList.add("online");
      backendStatus.title = `Serveur Python actif · Modèles : ${(info.models || []).join(", ")}`;
      return;
    }
  } catch {
    // serveur non démarré
  }
  backendStatus.textContent = "Backend hors ligne";
  backendStatus.classList.remove("online");
  backendStatus.title = "Lancez : uvicorn src.server:app --reload";
}
checkBackend();

// --- Navigation entre Upscaling, Pixélisation et Comparaison ---
let activePage = "upscale";
const PAGE_SUBTITLES = {
  upscale: "Amélioration de résolution d'image",
  pixelise: "Réduction de résolution (Average Pooling)",
  compare: "Évaluation quantitative & benchmark multi-axes",
};

function switchPage(targetPage) {
  activePage = targetPage;
  hideZoom();

  upscaleView.classList.toggle("hidden", targetPage !== "upscale");
  pixeliseView.classList.toggle("hidden", targetPage !== "pixelise");
  compareView.classList.toggle("hidden", targetPage !== "compare");
  brandSub.textContent = PAGE_SUBTITLES[targetPage] || PAGE_SUBTITLES.upscale;

  navTabs.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.page === targetPage);
  });

  if (targetPage === "compare") {
    loadBenchmarkSummary();
  }
}

navTabs.forEach((btn) => {
  btn.addEventListener("click", () => switchPage(btn.dataset.page));
});

// --- Lightbox pour agrandir les graphiques / images comparées ---
function openLightbox(src, alt) {
  lightboxImg.src = src;
  lightboxImg.alt = alt || "Aperçu agrandi";
  chartLightbox.classList.remove("hidden");
}
lightboxClose.addEventListener("click", () => chartLightbox.classList.add("hidden"));
chartLightbox.addEventListener("click", (e) => {
  if (e.target === chartLightbox) chartLightbox.classList.add("hidden");
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") chartLightbox.classList.add("hidden");
});

// --- Sélection de l'échelle ---
scaleSelect.addEventListener("change", () => {
  currentScale = Number(scaleSelect.value);
});

// --- Gestion image de référence HR (optionnelle pour PSNR / SSIM en direct) ---
function setReferenceFile(file, label) {
  currentReferenceFile = file;
  if (file) {
    refBadgeText.textContent = label || `Réf. HR : ${file.name}`;
    refBadge.classList.remove("hidden");
    addRefBtn.classList.add("hidden");
  } else {
    refBadge.classList.add("hidden");
    if (currentFile) addRefBtn.classList.remove("hidden");
  }
}

addRefBtn.addEventListener("click", () => refFileInput.click());
clearRefBtn.addEventListener("click", () => setReferenceFile(null));
refFileInput.addEventListener("change", (e) => {
  const f = e.target.files?.[0];
  if (f) setReferenceFile(f);
  refFileInput.value = "";
});

// --- Import d'image (clic + drag & drop) ---
dropzone.addEventListener("click", () => {
  if (!currentFile) fileInput.click();
});

dropzone.addEventListener("keydown", (e) => {
  if (!currentFile && (e.key === "Enter" || e.key === " ")) {
    e.preventDefault();
    fileInput.click();
  }
});

replaceBtn.addEventListener("click", () => fileInput.click());
clearBtn.addEventListener("click", resetAll);

fileInput.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (file) handleFile(file, null);
  fileInput.value = "";
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  const file = e.dataTransfer?.files?.[0];
  if (file) handleFile(file, null);
});

function handleFile(file, linkedRef = null) {
  if (!file.type.startsWith("image/")) {
    alert("Veuillez sélectionner un fichier image (PNG, JPG ou WebP).");
    return;
  }

  if (currentInputUrl) URL.revokeObjectURL(currentInputUrl);
  currentFile = file;
  currentInputUrl = URL.createObjectURL(file);

  inputPreview.onload = () => {
    inputMeta.textContent = `${inputPreview.naturalWidth} × ${inputPreview.naturalHeight} px`;
  };
  inputPreview.src = currentInputUrl;

  dropzonePlaceholder.classList.add("hidden");
  inputPreviewWrapper.classList.remove("hidden");
  dropzone.classList.add("has-image");
  replaceBtn.classList.remove("hidden");
  clearBtn.classList.remove("hidden");

  setReferenceFile(linkedRef, linkedRef ? `Réf. HR liée (${linkedRef.name})` : null);

  resetOutput();
  convertBtn.disabled = false;
}

function resetOutput() {
  if (currentOutputUrl) {
    URL.revokeObjectURL(currentOutputUrl);
    currentOutputUrl = null;
  }
  outputPreview.removeAttribute("src");
  outputMeta.textContent = "";
  outputEmpty.classList.remove("hidden");
  outputLoading.classList.add("hidden");
  outputPreviewWrapper.classList.add("hidden");
  downloadBtn.classList.add("hidden");
  upscaleMetricsPanel.classList.add("hidden");
  upscaleKpiGrid.innerHTML = "";
  progressBar.style.width = "0%";
}

function resetAll() {
  if (isProcessing) return;
  if (currentInputUrl) {
    URL.revokeObjectURL(currentInputUrl);
    currentInputUrl = null;
  }
  currentFile = null;
  currentReferenceFile = null;
  inputPreview.removeAttribute("src");
  inputMeta.textContent = "";
  dropzonePlaceholder.classList.remove("hidden");
  inputPreviewWrapper.classList.add("hidden");
  dropzone.classList.remove("has-image");
  replaceBtn.classList.add("hidden");
  clearBtn.classList.add("hidden");
  addRefBtn.classList.add("hidden");
  refBadge.classList.add("hidden");
  convertBtn.disabled = true;
  resetOutput();
}

// --- Rendu des métriques quantitatives (Page 1) ---
function renderUpscaleMetrics(m, modelLabel) {
  if (!m) return;
  upscaleMetricsSub.textContent = `${modelLabel} · ${m.input_w}×${m.input_h} → ${m.output_w}×${m.output_h} px · bloc = ${m.block_size} px`;
  upscaleMetricsModeTag.textContent = m.has_reference
    ? "Avec référence HR (PSNR / SSIM)"
    : "Métriques sans référence";
  upscaleMetricsModeTag.classList.toggle("has-ref", Boolean(m.has_reference));

  const cards = [
    {
      label: "Temps d'exécution ↓",
      value: `${m.elapsed_ms.toFixed(1)} ms`,
      hint: `Débit : ${m.output_mpix_s.toFixed(2)} Mpx/s`,
      isRef: false,
    },
    {
      label: "Indice de flou (Crete) ↓",
      value: m.blur_score.toFixed(3),
      hint:
        m.blur_reduction !== undefined
          ? `vs bicubique : ${m.blur_reduction >= 0 ? "−" : "+"}${Math.abs(m.blur_reduction).toFixed(3)}`
          : "0 = très net · 1 = flou",
      good: m.blur_reduction > 0,
      isRef: false,
    },
    {
      label: "Netteté (Tenengrad) ↑",
      value: Math.round(m.tenengrad).toLocaleString("fr-FR"),
      hint:
        m.tenengrad_gain !== undefined
          ? `×${m.tenengrad_gain.toFixed(2)} vs bicubique`
          : "Énergie de gradient Sobel",
      good: m.tenengrad_gain > 1.05,
      isRef: false,
    },
    {
      label: "Blockiness (pixélisation) ↓",
      value: m.blockiness.toFixed(3),
      hint:
        m.input_blockiness !== undefined
          ? `Entrée : ${m.input_blockiness > 50 ? "> 50 (blocs purs)" : m.input_blockiness.toFixed(2)} (1.0 = idéal)`
          : "1.0 = aucun effet de blocs",
      good: m.blockiness_reduction > 0,
      isRef: false,
    },
    {
      label: "Hautes fréquences (FFT) ↑",
      value: `${(m.high_freq_ratio * 100).toFixed(2)} %`,
      hint: `Laplacien : ${Math.round(m.laplacian_var).toLocaleString("fr-FR")}`,
      isRef: false,
    },
  ];

  if (m.has_reference) {
    cards.push(
      {
        label: "PSNR (Fidélité pixel) ↑",
        value: `${m.psnr.toFixed(2)} dB`,
        hint: `MAE (L1) : ${m.mae.toFixed(4)}`,
        isRef: true,
      },
      {
        label: "SSIM (Structure) ↑",
        value: m.ssim.toFixed(4),
        hint: "1.0000 = identique à la HR",
        isRef: true,
      },
      {
        label: "Similarité contours ↑",
        value: `${(m.gradient_similarity * 100).toFixed(1)} %`,
        hint: `Ratio netteté : ${m.sharpness_ratio.toFixed(2)}× (cible 1.0)`,
        isRef: true,
      }
    );
  }

  upscaleKpiGrid.innerHTML = cards
    .map(
      (c) => `
      <div class="kpi-card ${c.isRef ? "ref-card" : ""}">
        <span class="kpi-label">${c.label}</span>
        <span class="kpi-value">${c.value}</span>
        <span class="kpi-hint ${c.good ? "kpi-delta-good" : ""}">${c.hint}</span>
      </div>`
    )
    .join("");

  upscaleMetricsPanel.classList.remove("hidden");
}

// --- Conversion / Upscaling ---
convertBtn.addEventListener("click", async () => {
  if (!currentFile || isProcessing) return;

  setProcessing(true);

  const selectedModel = modelSelect.value;
  const selectedModelLabel = modelSelect.options[modelSelect.selectedIndex].text;

  try {
    const { blob: resultBlob, metrics } = await upscaleImage(
      currentFile,
      currentScale,
      selectedModel,
      currentReferenceFile,
      (update) => updateLoadingProgress(update)
    );

    if (currentOutputUrl) URL.revokeObjectURL(currentOutputUrl);
    currentOutputUrl = URL.createObjectURL(resultBlob);

    outputPreview.onload = () => {
      const msStr = metrics ? ` · ${metrics.elapsed_ms.toFixed(0)} ms` : "";
      outputMeta.textContent = `${outputPreview.naturalWidth} × ${outputPreview.naturalHeight} px (×${currentScale} · ${selectedModelLabel}${msStr})`;
    };
    outputPreview.src = currentOutputUrl;

    const baseName = currentFile.name.replace(/\.[^.]+$/, "");
    downloadBtn.href = currentOutputUrl;
    downloadBtn.download = `${baseName}_${selectedModel}_x${currentScale}.png`;

    outputLoading.classList.add("hidden");
    outputPreviewWrapper.classList.remove("hidden");
    downloadBtn.classList.remove("hidden");

    renderUpscaleMetrics(metrics, selectedModelLabel);
  } catch (err) {
    console.error(err);
    alert(err.message || "Une erreur est survenue pendant le traitement de l'image.");
    resetOutput();
  } finally {
    setProcessing(false);
  }
});

function setProcessing(state) {
  isProcessing = state;
  convertBtn.disabled = state || !currentFile;
  modelSelect.disabled = state;
  scaleSelect.disabled = state;
  replaceBtn.disabled = state;
  clearBtn.disabled = state;

  if (state) {
    const modelLabel = modelSelect.options[modelSelect.selectedIndex].text;
    loadingSub.textContent = `Agrandissement ×${currentScale} · ${modelLabel}`;
    progressBar.style.width = "0%";
    loadingEta.textContent = "Démarrage…";
    outputEmpty.classList.add("hidden");
    outputPreviewWrapper.classList.add("hidden");
    downloadBtn.classList.add("hidden");
    upscaleMetricsPanel.classList.add("hidden");
    outputLoading.classList.remove("hidden");
  }
}

function formatDuration(seconds) {
  if (seconds < 1) return "< 1 s";
  const rounded = Math.ceil(seconds);
  if (rounded < 60) return `${rounded} s`;
  const mins = Math.floor(rounded / 60);
  const secs = rounded % 60;
  return `${mins} min ${String(secs).padStart(2, "0")} s`;
}

function updateLoadingProgress(update) {
  if (update.status === "loading_model") {
    progressBar.style.width = "0%";
    loadingEta.textContent = "Chargement du modèle en mémoire…";
    return;
  }

  const pct = Math.max(0, Math.min(100, update.progress ?? 0));
  progressBar.style.width = `${pct}%`;

  if (update.status === "done") {
    loadingEta.textContent = "100 % · Finalisation…";
    return;
  }

  if (update.eta_s === null || update.eta_s === undefined) {
    const tileInfo =
      update.total_tiles > 1 ? ` (tuile 1/${update.total_tiles})` : "";
    loadingEta.textContent = `Calcul du temps restant…${tileInfo}`;
    return;
  }

  const tileInfo =
    update.total_tiles > 1 ? ` · ${update.done_tiles}/${update.total_tiles}` : "";
  loadingEta.textContent = `${pct} %${tileInfo} · Restant : ~${formatDuration(update.eta_s)}`;
}

async function upscaleImage(file, scale, model, referenceFile, onUpdate) {
  const formData = new FormData();
  formData.append("image", file);
  formData.append("scale", String(scale));
  formData.append("model", model);
  if (referenceFile) {
    formData.append("reference", referenceFile);
  }

  let startRes;
  try {
    startRes = await fetch(`${API_BASE}/upscale/start`, {
      method: "POST",
      body: formData,
    });
  } catch {
    throw new Error(
      "Impossible de joindre le backend Python. Lancez : uvicorn src.server:app --reload"
    );
  }

  if (!startRes.ok) {
    let detail = `Erreur serveur (${startRes.status})`;
    try {
      const data = await startRes.json();
      if (data.detail) detail = data.detail;
    } catch {
      // réponse non JSON
    }
    throw new Error(detail);
  }

  const { job_id: jobId } = await startRes.json();

  const finalMetrics = await new Promise((resolve, reject) => {
    const es = new EventSource(`${API_BASE}/upscale/progress/${jobId}`);

    es.onmessage = (event) => {
      const data = JSON.parse(event.data);
      onUpdate(data);

      if (data.status === "done") {
        es.close();
        resolve(data.metrics || null);
      } else if (data.status === "error") {
        es.close();
        reject(new Error(data.error || "Erreur pendant le traitement."));
      }
    };

    es.onerror = () => {
      es.close();
      reject(new Error("Connexion interrompue avec le backend Python."));
    };
  });

  const resultRes = await fetch(`${API_BASE}/upscale/result/${jobId}`);
  if (!resultRes.ok) {
    throw new Error(`Impossible de récupérer le résultat (${resultRes.status}).`);
  }
  const blob = await resultRes.blob();
  return { blob, metrics: finalMetrics };
}

// --- Loupe de zoom synchronisée au survol ---
const ZOOM_FACTOR = 5;
const ZOOM_PANEL_SIZE = 310;
const ZOOM_GAP = 10;

function hasLoadedImage(imgEl) {
  return Boolean(imgEl.src && imgEl.naturalWidth > 0 && !imgEl.closest(".hidden"));
}

function updateZoomView(panelEl, lensEl, imgEl, u, v) {
  const rect = imgEl.getBoundingClientRect();
  if (rect.width === 0 || rect.height === 0) return;

  const lensW = Math.min(rect.width, ZOOM_PANEL_SIZE / ZOOM_FACTOR);
  const lensH = Math.min(rect.height, ZOOM_PANEL_SIZE / ZOOM_FACTOR);

  const relX = Math.max(lensW / 2, Math.min(rect.width - lensW / 2, u * rect.width));
  const relY = Math.max(lensH / 2, Math.min(rect.height - lensH / 2, v * rect.height));

  lensEl.style.width = `${lensW}px`;
  lensEl.style.height = `${lensH}px`;
  lensEl.style.left = `${rect.left + relX - lensW / 2}px`;
  lensEl.style.top = `${rect.top + relY - lensH / 2}px`;
  lensEl.classList.remove("hidden");

  const bgW = rect.width * ZOOM_FACTOR;
  const bgH = rect.height * ZOOM_FACTOR;
  const bgX = -(relX * ZOOM_FACTOR - ZOOM_PANEL_SIZE / 2);
  const bgY = -(relY * ZOOM_FACTOR - ZOOM_PANEL_SIZE / 2);

  panelEl.style.backgroundImage = `url("${imgEl.src}")`;
  panelEl.style.backgroundSize = `${bgW}px ${bgH}px`;
  panelEl.style.backgroundPosition = `${bgX}px ${bgY}px`;
}

function hideZoom() {
  zoomLensInput.classList.add("hidden");
  zoomLensOutput.classList.add("hidden");
  zoomCompare.classList.add("hidden");
}

function attachHoverZoom(sourceImg) {
  sourceImg.addEventListener("mousemove", (e) => {
    if (!hasLoadedImage(sourceImg)) return;

    const srcRect = sourceImg.getBoundingClientRect();
    if (srcRect.width === 0 || srcRect.height === 0) return;

    const u = Math.max(0, Math.min(1, (e.clientX - srcRect.left) / srcRect.width));
    const v = Math.max(0, Math.min(1, (e.clientY - srcRect.top) / srcRect.height));

    const showInput = hasLoadedImage(inputPreview);
    const showOutput = hasLoadedImage(outputPreview);

    if (showInput) {
      zoomPanelInput.classList.remove("hidden");
      updateZoomView(zoomPanelInput, zoomLensInput, inputPreview, u, v);
    } else {
      zoomPanelInput.classList.add("hidden");
      zoomLensInput.classList.add("hidden");
    }

    if (showOutput) {
      zoomPanelOutput.classList.remove("hidden");
      updateZoomView(zoomPanelOutput, zoomLensOutput, outputPreview, u, v);
    } else {
      zoomPanelOutput.classList.add("hidden");
      zoomLensOutput.classList.add("hidden");
    }

    const panelCount = (showInput ? 1 : 0) + (showOutput ? 1 : 0);
    const totalW = panelCount * ZOOM_PANEL_SIZE + (panelCount > 1 ? ZOOM_GAP : 0);

    let left = (window.innerWidth - totalW) / 2;
    left = Math.max(12, Math.min(window.innerWidth - totalW - 12, left));

    const margin = 18;
    const top =
      e.clientY < window.innerHeight / 2
        ? window.innerHeight - ZOOM_PANEL_SIZE - margin
        : margin;

    zoomCompare.style.left = `${left}px`;
    zoomCompare.style.top = `${top}px`;
    zoomCompare.classList.remove("hidden");
  });

  sourceImg.addEventListener("mouseleave", hideZoom);
}

attachHoverZoom(inputPreview);
attachHoverZoom(outputPreview);

// =========================================================================
// PAGE 2 : PIXÉLISATION
// =========================================================================
const pxDropzone = document.getElementById("pxDropzone");
const pxFileInput = document.getElementById("pxFileInput");
const pxDropzonePlaceholder = document.getElementById("pxDropzonePlaceholder");
const pxInputPreviewWrapper = document.getElementById("pxInputPreviewWrapper");
const pxInputPreview = document.getElementById("pxInputPreview");
const pxInputMeta = document.getElementById("pxInputMeta");
const pxReplaceBtn = document.getElementById("pxReplaceBtn");
const pxClearBtn = document.getElementById("pxClearBtn");

const pxFactorSelect = document.getElementById("pxFactorSelect");
const pxConvertBtn = document.getElementById("pxConvertBtn");

const pxOutputEmpty = document.getElementById("pxOutputEmpty");
const pxOutputLoading = document.getElementById("pxOutputLoading");
const pxOutputPreviewWrapper = document.getElementById("pxOutputPreviewWrapper");
const pxOutputPreview = document.getElementById("pxOutputPreview");
const pxOutputMeta = document.getElementById("pxOutputMeta");
const pxDownloadBtn = document.getElementById("pxDownloadBtn");
const useForUpscaleBtn = document.getElementById("useForUpscaleBtn");

let pxCurrentFile = null;
let pxInputUrl = null;
let pxOutputUrl = null;
let pxResultBlob = null;
let pxLastFactor = 2;
let pxIsProcessing = false;

pxDropzone.addEventListener("click", () => {
  if (!pxCurrentFile) pxFileInput.click();
});

pxDropzone.addEventListener("keydown", (e) => {
  if (!pxCurrentFile && (e.key === "Enter" || e.key === " ")) {
    e.preventDefault();
    pxFileInput.click();
  }
});

pxReplaceBtn.addEventListener("click", () => pxFileInput.click());
pxClearBtn.addEventListener("click", pxResetAll);

pxFileInput.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (file) pxHandleFile(file);
  pxFileInput.value = "";
});

pxDropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  pxDropzone.classList.add("dragover");
});

pxDropzone.addEventListener("dragleave", () => {
  pxDropzone.classList.remove("dragover");
});

pxDropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  pxDropzone.classList.remove("dragover");
  const file = e.dataTransfer?.files?.[0];
  if (file) pxHandleFile(file);
});

function pxHandleFile(file) {
  if (!file.type.startsWith("image/")) {
    alert("Veuillez sélectionner un fichier image (PNG, JPG ou WebP).");
    return;
  }

  if (pxInputUrl) URL.revokeObjectURL(pxInputUrl);
  pxCurrentFile = file;
  pxInputUrl = URL.createObjectURL(file);

  pxInputPreview.onload = () => {
    pxInputMeta.textContent = `${pxInputPreview.naturalWidth} × ${pxInputPreview.naturalHeight} px`;
  };
  pxInputPreview.src = pxInputUrl;

  pxDropzonePlaceholder.classList.add("hidden");
  pxInputPreviewWrapper.classList.remove("hidden");
  pxDropzone.classList.add("has-image");
  pxReplaceBtn.classList.remove("hidden");
  pxClearBtn.classList.remove("hidden");

  pxResetOutput();
  pxConvertBtn.disabled = false;
}

function pxResetOutput() {
  if (pxOutputUrl) {
    URL.revokeObjectURL(pxOutputUrl);
    pxOutputUrl = null;
  }
  pxResultBlob = null;
  pxOutputPreview.removeAttribute("src");
  pxOutputMeta.textContent = "";
  pxOutputEmpty.classList.remove("hidden");
  pxOutputLoading.classList.add("hidden");
  pxOutputPreviewWrapper.classList.add("hidden");
  pxDownloadBtn.classList.add("hidden");
  useForUpscaleBtn.classList.add("hidden");
}

function pxResetAll() {
  if (pxIsProcessing) return;
  if (pxInputUrl) {
    URL.revokeObjectURL(pxInputUrl);
    pxInputUrl = null;
  }
  pxCurrentFile = null;
  pxInputPreview.removeAttribute("src");
  pxInputMeta.textContent = "";
  pxDropzonePlaceholder.classList.remove("hidden");
  pxInputPreviewWrapper.classList.add("hidden");
  pxDropzone.classList.remove("has-image");
  pxReplaceBtn.classList.add("hidden");
  pxClearBtn.classList.add("hidden");
  pxConvertBtn.disabled = true;
  pxResetOutput();
}

pxConvertBtn.addEventListener("click", async () => {
  if (!pxCurrentFile || pxIsProcessing) return;

  pxIsProcessing = true;
  pxConvertBtn.disabled = true;
  pxFactorSelect.disabled = true;
  pxOutputEmpty.classList.add("hidden");
  pxOutputPreviewWrapper.classList.add("hidden");
  pxDownloadBtn.classList.add("hidden");
  useForUpscaleBtn.classList.add("hidden");
  pxOutputLoading.classList.remove("hidden");

  const factor = Number(pxFactorSelect.value);
  pxLastFactor = factor;

  try {
    const formData = new FormData();
    formData.append("image", pxCurrentFile);
    formData.append("factor", String(factor));

    const res = await fetch(`${API_BASE}/pixelise`, {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      let detail = `Erreur serveur (${res.status})`;
      try {
        const data = await res.json();
        if (data.detail) detail = data.detail;
      } catch {
        // réponse non JSON
      }
      throw new Error(detail);
    }

    pxResultBlob = await res.blob();
    if (pxOutputUrl) URL.revokeObjectURL(pxOutputUrl);
    pxOutputUrl = URL.createObjectURL(pxResultBlob);

    pxOutputPreview.onload = () => {
      pxOutputMeta.textContent = `${pxOutputPreview.naturalWidth} × ${pxOutputPreview.naturalHeight} px (÷${factor})`;
    };
    pxOutputPreview.src = pxOutputUrl;

    const baseName = pxCurrentFile.name.replace(/\.[^.]+$/, "");
    pxDownloadBtn.href = pxOutputUrl;
    pxDownloadBtn.download = `${baseName}_pxl_d${factor}.png`;

    pxOutputLoading.classList.add("hidden");
    pxOutputPreviewWrapper.classList.remove("hidden");
    pxDownloadBtn.classList.remove("hidden");
    useForUpscaleBtn.classList.remove("hidden");
  } catch (err) {
    console.error(err);
    alert(err.message || "Erreur pendant la pixélisation.");
    pxResetOutput();
  } finally {
    pxIsProcessing = false;
    pxConvertBtn.disabled = !pxCurrentFile;
    pxFactorSelect.disabled = false;
  }
});

useForUpscaleBtn.addEventListener("click", () => {
  if (!pxResultBlob || !pxCurrentFile) return;

  const baseName = pxCurrentFile.name.replace(/\.[^.]+$/, "");
  const fileForUpscale = new File([pxResultBlob], `${baseName}_pxl_d${pxLastFactor}.png`, {
    type: "image/png",
  });

  // On transfère aussi pxCurrentFile comme référence HR pour calculer PSNR/SSIM automatiquement !
  handleFile(fileForUpscale, pxCurrentFile);
  scaleSelect.value = String(pxLastFactor);
  currentScale = pxLastFactor;
  switchPage("upscale");
});

// =========================================================================
// PAGE 3 : COMPARAISON QUANTITATIVE MULTI-MODÈLES & BENCHMARK
// =========================================================================
const cmpFileInput = document.getElementById("cmpFileInput");
const cmpUploadBtn = document.getElementById("cmpUploadBtn");
const cmpFileName = document.getElementById("cmpFileName");
const cmpModeSelect = document.getElementById("cmpModeSelect");
const cmpScaleSelect = document.getElementById("cmpScaleSelect");
const cmpSigmaGroup = document.getElementById("cmpSigmaGroup");
const cmpSigmaInput = document.getElementById("cmpSigmaInput");
const cmpModelChecks = document.getElementById("cmpModelChecks");
const cmpRunBtn = document.getElementById("cmpRunBtn");
const cmpProgressBox = document.getElementById("cmpProgressBox");
const cmpProgressLabel = document.getElementById("cmpProgressLabel");
const cmpProgressCount = document.getElementById("cmpProgressCount");
const cmpProgressBar = document.getElementById("cmpProgressBar");
const cmpTableWrap = document.getElementById("cmpTableWrap");
const cmpTableHead = document.getElementById("cmpTableHead");
const cmpTableBody = document.getElementById("cmpTableBody");
const cmpGallery = document.getElementById("cmpGallery");

const refreshBenchBtn = document.getElementById("refreshBenchBtn");
const benchMeta = document.getElementById("benchMeta");
const benchEmpty = document.getElementById("benchEmpty");
const benchSummaryWrap = document.getElementById("benchSummaryWrap");
const benchSummaryBody = document.getElementById("benchSummaryBody");
const benchChartsGrid = document.getElementById("benchChartsGrid");

let cmpSelectedFile = null;
let cmpIsRunning = false;

cmpUploadBtn.addEventListener("click", () => cmpFileInput.click());
cmpFileInput.addEventListener("change", (e) => {
  const f = e.target.files?.[0];
  if (!f) return;
  cmpSelectedFile = f;
  cmpFileName.textContent = f.name;
  cmpRunBtn.disabled = false;
  cmpFileInput.value = "";
});

cmpModeSelect.addEventListener("change", () => {
  cmpSigmaGroup.classList.toggle("hidden", cmpModeSelect.value !== "blur");
});

function getSelectedCompareModels() {
  return Array.from(cmpModelChecks.querySelectorAll("input[type='checkbox']:checked")).map(
    (cb) => cb.value
  );
}

cmpRunBtn.addEventListener("click", async () => {
  if (!cmpSelectedFile || cmpIsRunning) return;
  const models = getSelectedCompareModels();
  if (models.length === 0) {
    alert("Sélectionnez au moins un modèle à comparer.");
    return;
  }

  cmpIsRunning = true;
  cmpRunBtn.disabled = true;
  cmpProgressBox.classList.remove("hidden");
  cmpProgressLabel.textContent = "Démarrage de la comparaison…";
  cmpProgressCount.textContent = `0/${models.length}`;
  cmpProgressBar.style.width = "0%";
  cmpTableWrap.classList.add("hidden");
  cmpGallery.classList.add("hidden");

  try {
    const fd = new FormData();
    fd.append("image", cmpSelectedFile);
    fd.append("models", models.join(","));
    fd.append("mode", cmpModeSelect.value);
    fd.append("scale", cmpScaleSelect.value);
    fd.append("blur_sigma", cmpSigmaInput.value || "1.5");

    const startRes = await fetch(`${API_BASE}/compare/start`, {
      method: "POST",
      body: fd,
    });
    if (!startRes.ok) {
      let detail = `Erreur (${startRes.status})`;
      try {
        const d = await startRes.json();
        if (d.detail) detail = d.detail;
      } catch {
        // ignore
      }
      throw new Error(detail);
    }

    const { job_id: jobId } = await startRes.json();

    const finalPayload = await new Promise((resolve, reject) => {
      const es = new EventSource(`${API_BASE}/compare/progress/${jobId}`);
      es.onmessage = (ev) => {
        const data = JSON.parse(ev.data);
        const doneCount = (data.results || []).length;
        const total = data.total_models || models.length;
        const globalPct = Math.round(
          ((doneCount + (data.status === "done" ? 0 : (data.model_progress || 0) / 100)) /
            total) *
            100
        );
        cmpProgressBar.style.width = `${Math.min(100, globalPct)}%`;
        cmpProgressCount.textContent = `${doneCount}/${total}`;
        cmpProgressLabel.textContent =
          data.status === "done"
            ? "Comparaison terminée !"
            : `Traitement en cours : ${data.current_label} (${data.model_progress || 0} %)`;

        if (doneCount > 0) {
          renderCompareTable(data.results, data.has_reference);
        }

        if (data.status === "done") {
          es.close();
          resolve(data);
        } else if (data.status === "error") {
          es.close();
          reject(new Error(data.error || "Erreur pendant la comparaison."));
        }
      };
      es.onerror = () => {
        es.close();
        reject(new Error("Connexion interrompue pendant la comparaison."));
      };
    });

    renderCompareTable(finalPayload.results, finalPayload.has_reference);
    renderCompareGallery(jobId, finalPayload);
  } catch (err) {
    console.error(err);
    alert(err.message || "Erreur pendant la comparaison.");
  } finally {
    cmpIsRunning = false;
    cmpRunBtn.disabled = !cmpSelectedFile;
  }
});

function renderCompareTable(results, hasRef) {
  if (!results || results.length === 0) return;

  const cols = hasRef
    ? [
        { key: "psnr", label: "PSNR (dB) ↑", dir: "max", fmt: (v) => v.toFixed(2) },
        { key: "ssim", label: "SSIM ↑", dir: "max", fmt: (v) => v.toFixed(4) },
        { key: "mae", label: "MAE ↓", dir: "min", fmt: (v) => v.toFixed(4) },
        { key: "gradient_similarity", label: "Contours ↑", dir: "max", fmt: (v) => `${(v * 100).toFixed(1)}%` },
        { key: "sharpness_ratio", label: "Ratio netteté (≈1)", dir: "near1", fmt: (v) => `${v.toFixed(2)}×` },
        { key: "blur_score", label: "Flou Crete ↓", dir: "min", fmt: (v) => v.toFixed(3) },
        { key: "blockiness", label: "Blockiness ↓", dir: "min", fmt: (v) => v.toFixed(3) },
        { key: "elapsed_ms", label: "Temps (ms) ↓", dir: "min", fmt: (v) => v.toFixed(1) },
        { key: "output_mpix_s", label: "Débit (Mpx/s) ↑", dir: "max", fmt: (v) => v.toFixed(2) },
      ]
    : [
        { key: "blur_score", label: "Flou Crete ↓", dir: "min", fmt: (v) => v.toFixed(3) },
        { key: "tenengrad", label: "Netteté Tenengrad ↑", dir: "max", fmt: (v) => Math.round(v).toLocaleString("fr-FR") },
        { key: "laplacian_var", label: "Laplacien ↑", dir: "max", fmt: (v) => Math.round(v).toLocaleString("fr-FR") },
        { key: "high_freq_ratio", label: "Hautes fréq. ↑", dir: "max", fmt: (v) => `${(v * 100).toFixed(2)}%` },
        { key: "blockiness", label: "Blockiness ↓", dir: "min", fmt: (v) => v.toFixed(3) },
        { key: "elapsed_ms", label: "Temps (ms) ↓", dir: "min", fmt: (v) => v.toFixed(1) },
        { key: "output_mpix_s", label: "Débit (Mpx/s) ↑", dir: "max", fmt: (v) => v.toFixed(2) },
      ];

  // Détermine la meilleure valeur sur chaque colonne
  const bestByCol = {};
  for (const col of cols) {
    const vals = results.map((r) => r.metrics[col.key]).filter((v) => typeof v === "number");
    if (vals.length < 2) continue;
    if (col.dir === "max") bestByCol[col.key] = Math.max(...vals);
    else if (col.dir === "min") bestByCol[col.key] = Math.min(...vals);
    else if (col.dir === "near1") {
      bestByCol[col.key] = vals.reduce((a, b) => (Math.abs(a - 1) <= Math.abs(b - 1) ? a : b));
    }
  }

  cmpTableHead.innerHTML = `<tr><th>Modèle</th>${cols.map((c) => `<th>${c.label}</th>`).join("")}</tr>`;
  cmpTableBody.innerHTML = results
    .map((r) => {
      const tds = cols
        .map((c) => {
          const val = r.metrics[c.key];
          const isBest = bestByCol[c.key] !== undefined && val === bestByCol[c.key];
          return `<td class="${isBest ? "cell-best" : ""}">${typeof val === "number" ? c.fmt(val) : "—"}</td>`;
        })
        .join("");
      return `<tr><td><strong>${r.label}</strong></td>${tds}</tr>`;
    })
    .join("");

  cmpTableWrap.classList.remove("hidden");
}

function renderCompareGallery(jobId, payload) {
  const cards = [];
  if (payload.has_reference) {
    cards.push({
      title: "Originale (Référence HR)",
      tag: "Vérité terrain",
      src: `${API_BASE}/compare/image/${jobId}/reference`,
      stats: ["Image de référence nette"],
    });
  }
  cards.push({
    title:
      payload.mode === "blur"
        ? `Entrée (Flou σ=${payload.blur_sigma} + ÷${payload.scale})`
        : payload.mode === "pixelise"
        ? `Entrée pixélisée (÷${payload.scale})`
        : "Image d'entrée",
    tag: "Entrée",
    src: `${API_BASE}/compare/image/${jobId}/input`,
    stats: ["Base de comparaison"],
  });

  for (const r of payload.results) {
    const m = r.metrics;
    const stats = payload.has_reference
      ? [
          `PSNR ${m.psnr.toFixed(2)} dB`,
          `SSIM ${m.ssim.toFixed(3)}`,
          `Flou ${m.blur_score.toFixed(3)}`,
          `Bloc ${m.blockiness.toFixed(2)}`,
        ]
      : [
          `Flou ${m.blur_score.toFixed(3)}`,
          `Tenengrad ${Math.round(m.tenengrad)}`,
          `Bloc ${m.blockiness.toFixed(2)}`,
        ];
    cards.push({
      title: r.label,
      tag: `${m.elapsed_ms.toFixed(0)} ms`,
      src: `${API_BASE}/compare/image/${jobId}/${r.model}`,
      stats,
    });
  }

  cmpGallery.innerHTML = cards
    .map(
      (c) => `
      <div class="cmp-card">
        <div class="cmp-card-head">
          <span>${c.title}</span>
          <span class="panel-meta">${c.tag}</span>
        </div>
        <div class="cmp-card-img-wrap">
          <img src="${c.src}" alt="${c.title}" />
        </div>
        <div class="cmp-card-stats">
          ${c.stats.map((s) => `<span>${s}</span>`).join("")}
        </div>
      </div>`
    )
    .join("");

  cmpGallery.querySelectorAll("img").forEach((img) => {
    img.addEventListener("click", () => openLightbox(img.src, img.alt));
  });
  cmpGallery.classList.remove("hidden");
}

// --- Chargement du rapport de benchmark complet (outputs/benchmark) ---
const CHART_TITLES = {
  "01_pixelisation_quality.png": "1. Qualité vs Taux de pixélisation",
  "02_blur_robustness.png": "2. Robustesse au flou & Netteté",
  "03_speed_vs_size.png": "3. Latence & Débit vs Taille d'entrée",
  "04_pareto_quality_speed.png": "4. Front de Pareto Qualité / Vitesse",
  "05_radar_models.png": "5. Radar multi-critères normalisé (0–100)",
  "06_visual_comparison.png": "6. Planche visuelle & Zoom annoté",
};

async function loadBenchmarkSummary() {
  try {
    const res = await fetch(`${API_BASE}/benchmark/summary`);
    if (!res.ok) return;
    const data = await res.json();

    if (!data.available) {
      benchEmpty.classList.remove("hidden");
      benchSummaryWrap.classList.add("hidden");
      benchChartsGrid.classList.add("hidden");
      return;
    }

    benchEmpty.classList.add("hidden");
    const cfg = data.config || {};
    benchMeta.textContent = `Généré le ${data.generated_at} · Images : ${(cfg.images || []).join(", ")} · Facteurs : ${(cfg.factors || []).map((f) => "÷" + f).join(", ")} · Flous σ : ${(cfg.blurs || []).join(", ")}`;

    const rows = data.summary || [];
    const bestPsnr = Math.max(...rows.map((r) => r.pix_psnr));
    const bestSsim = Math.max(...rows.map((r) => r.pix_ssim));
    const bestBlock = Math.min(...rows.map((r) => r.pix_blockiness));
    const bestBlurPsnr = Math.max(...rows.map((r) => r.blur_psnr));
    const bestBlurScore = Math.min(...rows.map((r) => r.blur_score_mean));
    const bestSpeed = Math.min(...rows.map((r) => r.speed_mean_ms));
    const bestGlobal = Math.max(...rows.map((r) => r.score_global));

    benchSummaryBody.innerHTML = rows
      .map(
        (r) => `
      <tr>
        <td><strong>${r.label}</strong></td>
        <td>${r.architecture}</td>
        <td>${Number(r.params_m).toFixed(2)}</td>
        <td>${Number(r.weights_mb).toFixed(1)}</td>
        <td class="${r.pix_psnr === bestPsnr ? "cell-best" : ""}">${Number(r.pix_psnr).toFixed(2)}</td>
        <td class="${r.pix_ssim === bestSsim ? "cell-best" : ""}">${Number(r.pix_ssim).toFixed(4)}</td>
        <td class="${r.pix_blockiness === bestBlock ? "cell-best" : ""}">${Number(r.pix_blockiness).toFixed(3)}</td>
        <td class="${r.blur_psnr === bestBlurPsnr ? "cell-best" : ""}">${Number(r.blur_psnr).toFixed(2)}</td>
        <td class="${r.blur_score_mean === bestBlurScore ? "cell-best" : ""}">${Number(r.blur_score_mean).toFixed(3)}</td>
        <td>${Number(r.blur_sharpness_ratio).toFixed(2)}×</td>
        <td class="${r.speed_mean_ms === bestSpeed ? "cell-best" : ""}">${Number(r.speed_mean_ms).toFixed(1)}</td>
        <td class="${r.score_global === bestGlobal ? "cell-best" : ""}"><span class="score-pill">${Number(r.score_global).toFixed(1)}</span></td>
      </tr>`
      )
      .join("");
    benchSummaryWrap.classList.remove("hidden");

    const ts = Date.now();
    const charts = data.charts || [];
    benchChartsGrid.innerHTML = charts
      .map((fname) => {
        const title = CHART_TITLES[fname] || fname;
        const url = `${API_BASE}/benchmark/charts/${encodeURIComponent(fname)}?t=${ts}`;
        return `
        <div class="chart-card">
          <div class="chart-card-head">
            <span>${title}</span>
            <a class="btn-ghost btn-xs" href="${url}" download="${fname}">PNG</a>
          </div>
          <img src="${url}" alt="${title}" loading="lazy" />
        </div>`;
      })
      .join("");

    benchChartsGrid.querySelectorAll("img").forEach((img) => {
      img.addEventListener("click", () => openLightbox(img.src, img.alt));
    });
    benchChartsGrid.classList.remove("hidden");
  } catch (err) {
    console.error("Erreur chargement benchmark:", err);
  }
}

refreshBenchBtn.addEventListener("click", loadBenchmarkSummary);
