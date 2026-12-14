const backendStatus = document.getElementById("backendStatus");
const brandSub = document.getElementById("brandSub");
const switchPageBtn = document.getElementById("switchPageBtn");
const upscaleView = document.getElementById("upscaleView");
const pixeliseView = document.getElementById("pixeliseView");

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const dropzonePlaceholder = document.getElementById("dropzonePlaceholder");
const inputPreviewWrapper = document.getElementById("inputPreviewWrapper");
const inputPreview = document.getElementById("inputPreview");
const inputMeta = document.getElementById("inputMeta");
const inputMetrics = document.getElementById("inputMetrics");
const replaceBtn = document.getElementById("replaceBtn");
const clearBtn = document.getElementById("clearBtn");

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
const outputMetrics = document.getElementById("outputMetrics");
const downloadBtn = document.getElementById("downloadBtn");

const zoomLensInput = document.getElementById("zoomLensInput");
const zoomLensOutput = document.getElementById("zoomLensOutput");
const zoomCompare = document.getElementById("zoomCompare");
const zoomPanelInput = document.getElementById("zoomPanelInput");
const zoomPanelOutput = document.getElementById("zoomPanelOutput");

const API_BASE =
  window.location.protocol === "file:" ? "http://localhost:8000" : "";

let currentFile = null;
let currentScale = 2;
let isProcessing = false;
let currentInputUrl = null;
let currentOutputUrl = null;

// --- Vérification de la connexion au backend Python ---
async function checkBackend() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (res.ok) {
      backendStatus.textContent = "Backend connecté";
      backendStatus.title = "Serveur Python actif";
      return;
    }
  } catch {
    // serveur non démarré
  }
  backendStatus.textContent = "Backend hors ligne";
  backendStatus.title = "Lancez : uvicorn src.server:app --reload";
}
checkBackend();

// --- Navigation entre Upscaling et Pixélisation ---
let activePage = "upscale";

function switchPage(targetPage) {
  activePage = targetPage;
  hideZoom();
  if (activePage === "pixelise") {
    upscaleView.classList.add("hidden");
    pixeliseView.classList.remove("hidden");
    switchPageBtn.textContent = "Retour à l'upscaling";
    brandSub.textContent = "Réduction de résolution (Average Pooling)";
  } else {
    pixeliseView.classList.add("hidden");
    upscaleView.classList.remove("hidden");
    switchPageBtn.textContent = "Pixéliser une image";
    brandSub.textContent = "Amélioration de résolution d'image";
  }
}

switchPageBtn.addEventListener("click", () => {
  switchPage(activePage === "upscale" ? "pixelise" : "upscale");
});

// --- Sélection de l'échelle ---
scaleSelect.addEventListener("change", () => {
  currentScale = Number(scaleSelect.value);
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
  if (file) handleFile(file);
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
  if (file) handleFile(file);
});

function handleFile(file) {
  if (!file.type.startsWith("image/")) {
    alert("Veuillez sélectionner un fichier image (PNG, JPG ou WebP).");
    return;
  }

  if (currentInputUrl) URL.revokeObjectURL(currentInputUrl);
  currentFile = file;
  currentInputUrl = URL.createObjectURL(file);
  inputMetrics.textContent = "";
  inputMetrics.classList.add("hidden");

  inputPreview.onload = () => {
    inputMeta.textContent = `${inputPreview.naturalWidth} × ${inputPreview.naturalHeight} px`;
  };
  inputPreview.src = currentInputUrl;

  dropzonePlaceholder.classList.add("hidden");
  inputPreviewWrapper.classList.remove("hidden");
  dropzone.classList.add("has-image");
  replaceBtn.classList.remove("hidden");
  clearBtn.classList.remove("hidden");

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
  outputMetrics.textContent = "";
  outputMetrics.classList.add("hidden");
  outputEmpty.classList.remove("hidden");
  outputLoading.classList.add("hidden");
  outputPreviewWrapper.classList.add("hidden");
  downloadBtn.classList.add("hidden");
  progressBar.style.width = "0%";
}

function resetAll() {
  if (isProcessing) return;
  if (currentInputUrl) {
    URL.revokeObjectURL(currentInputUrl);
    currentInputUrl = null;
  }
  currentFile = null;
  inputPreview.removeAttribute("src");
  inputMeta.textContent = "";
  inputMetrics.textContent = "";
  inputMetrics.classList.add("hidden");
  dropzonePlaceholder.classList.remove("hidden");
  inputPreviewWrapper.classList.add("hidden");
  dropzone.classList.remove("has-image");
  replaceBtn.classList.add("hidden");
  clearBtn.classList.add("hidden");
  convertBtn.disabled = true;
  resetOutput();
}

// --- Conversion / Upscaling ---
convertBtn.addEventListener("click", async () => {
  if (!currentFile || isProcessing) return;

  setProcessing(true);

  const selectedModel = modelSelect.value;
  const selectedModelLabel = modelSelect.options[modelSelect.selectedIndex].text;

  try {
    const { blob: resultBlob, metrics, metricsError } = await upscaleImage(currentFile, currentScale, selectedModel, (update) => {
      updateLoadingProgress(update);
    });
    displayMetrics(metrics, metricsError);

    if (currentOutputUrl) URL.revokeObjectURL(currentOutputUrl);
    currentOutputUrl = URL.createObjectURL(resultBlob);

    outputPreview.onload = () => {
      outputMeta.textContent = `${outputPreview.naturalWidth} × ${outputPreview.naturalHeight} px (×${currentScale} · ${selectedModelLabel})`;
    };
    outputPreview.src = currentOutputUrl;

    const baseName = currentFile.name.replace(/\.[^.]+$/, "");
    downloadBtn.href = currentOutputUrl;
    downloadBtn.download = `${baseName}_${selectedModel}_x${currentScale}.png`;

    outputLoading.classList.add("hidden");
    outputPreviewWrapper.classList.remove("hidden");
    downloadBtn.classList.remove("hidden");
  } catch (err) {
    console.error(err);
    alert(err.message || "Une erreur est survenue pendant le traitement de l'image.");
    resetOutput();
  } finally {
    setProcessing(false);
  }
});

function displayMetrics(metrics, metricsError) {
  const sourceBlockiness = metrics?.source?.blockiness;
  if (Number.isFinite(sourceBlockiness)) {
    inputMetrics.textContent = `Blockiness de l’image d’origine : ${sourceBlockiness.toFixed(3)} (proche de 1 = peu de blocs).`;
    inputMetrics.classList.remove("hidden");
  }

  const resultMetrics = metrics?.result;
  if (resultMetrics) {
    const values = [];
    if (Number.isFinite(resultMetrics.blockiness)) values.push(`Blockiness : ${resultMetrics.blockiness.toFixed(3)}`);
    if (Number.isFinite(resultMetrics.psnr)) values.push(`PSNR : ${resultMetrics.psnr.toFixed(2)} dB`);
    if (Number.isFinite(resultMetrics.ssim)) values.push(`SSIM : ${resultMetrics.ssim.toFixed(4)}`);
    const comparison = Number.isFinite(resultMetrics.psnr) || Number.isFinite(resultMetrics.ssim)
      ? " (PSNR/SSIM comparés à l’image d’origine)."
      : "";
    const unavailable = metricsError ? ` PSNR/SSIM indisponibles : ${metricsError}` : "";
    outputMetrics.textContent = `${values.join(" · ")}${comparison}${unavailable}`;
  } else {
    outputMetrics.textContent = `Métriques indisponibles : ${metricsError || "le backend n’a pas renvoyé de métriques."}`;
  }
  outputMetrics.classList.remove("hidden");
}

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
    inputMetrics.textContent = "";
    inputMetrics.classList.add("hidden");
    outputMetrics.textContent = "";
    outputMetrics.classList.add("hidden");
    progressBar.style.width = "0%";
    loadingEta.textContent = "Démarrage…";
    outputEmpty.classList.add("hidden");
    outputPreviewWrapper.classList.add("hidden");
    downloadBtn.classList.add("hidden");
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

/**
 * Lance l'upscaling sur le backend Python via POST /upscale/start,
 * suit la progression réelle via SSE (/upscale/progress/{job_id}),
 * puis récupère l'image finale (/upscale/result/{job_id}).
 */
async function upscaleImage(file, scale, model, onUpdate) {
  const formData = new FormData();
  formData.append("image", file);
  formData.append("scale", String(scale));
  formData.append("model", model);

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

  let metrics = null;
  let metricsError = null;
  await new Promise((resolve, reject) => {
    const es = new EventSource(`${API_BASE}/upscale/progress/${jobId}`);

    es.onmessage = (event) => {
      const data = JSON.parse(event.data);
      onUpdate(data);

      if (data.status === "done") {
        metrics = data.metrics;
        metricsError = data.metrics_error;
        es.close();
        resolve();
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
  return {
    blob: await resultRes.blob(),
    metrics,
    metricsError,
  };
}

// --- Loupe de zoom synchronisée au survol (Origine + Résultat côte à côte) ---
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

    // Centre le comparateur horizontalement (ou le décale pour ne pas masquer la souris)
    let left = (window.innerWidth - totalW) / 2;
    left = Math.max(12, Math.min(window.innerWidth - totalW - 12, left));

    // Place le comparateur en bas si la souris est en haut, et en haut si la souris est en bas
    const margin = 18;
    const top =
      e.clientY < window.innerHeight / 2
        ? Math.min(window.innerHeight - ZOOM_PANEL_SIZE - margin, window.innerHeight - ZOOM_PANEL_SIZE - margin)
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
// PAGE 2 : PIXÉLISATION (src/Tartiflette_5/pixelisation/pixelisation.py)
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

  handleFile(fileForUpscale);
  scaleSelect.value = String(pxLastFactor);
  currentScale = pxLastFactor;
  switchPage("upscale");
});
