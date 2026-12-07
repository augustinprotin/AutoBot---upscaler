const backendStatus = document.getElementById("backendStatus");
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const dropzonePlaceholder = document.getElementById("dropzonePlaceholder");
const inputPreviewWrapper = document.getElementById("inputPreviewWrapper");
const inputPreview = document.getElementById("inputPreview");
const inputMeta = document.getElementById("inputMeta");
const replaceBtn = document.getElementById("replaceBtn");
const clearBtn = document.getElementById("clearBtn");

const modelSelect = document.getElementById("modelSelect");
const scaleButtons = document.querySelectorAll(".seg-btn");
const convertBtn = document.getElementById("convertBtn");

const outputEmpty = document.getElementById("outputEmpty");
const outputLoading = document.getElementById("outputLoading");
const loadingSub = document.getElementById("loadingSub");
const progressBar = document.getElementById("progressBar");
const outputPreviewWrapper = document.getElementById("outputPreviewWrapper");
const outputPreview = document.getElementById("outputPreview");
const outputMeta = document.getElementById("outputMeta");
const downloadBtn = document.getElementById("downloadBtn");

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

// --- Sélection de l'échelle ---
scaleButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    if (isProcessing) return;
    scaleButtons.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    currentScale = Number(btn.dataset.scale);
  });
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
    const resultBlob = await upscaleImage(currentFile, currentScale, selectedModel, (progress) => {
      progressBar.style.width = `${progress}%`;
    });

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

function setProcessing(state) {
  isProcessing = state;
  convertBtn.disabled = state || !currentFile;
  modelSelect.disabled = state;
  replaceBtn.disabled = state;
  clearBtn.disabled = state;

  if (state) {
    const modelLabel = modelSelect.options[modelSelect.selectedIndex].text;
    loadingSub.textContent = `Agrandissement ×${currentScale} · ${modelLabel}`;
    progressBar.style.width = "10%";
    outputEmpty.classList.add("hidden");
    outputPreviewWrapper.classList.add("hidden");
    downloadBtn.classList.add("hidden");
    outputLoading.classList.remove("hidden");
  }
}

/**
 * Appelle le backend Python (FastAPI) sur POST /upscale.
 */
async function upscaleImage(file, scale, model, onProgress) {
  const formData = new FormData();
  formData.append("image", file);
  formData.append("scale", String(scale));
  formData.append("model", model);

  onProgress(35);

  let response;
  try {
    response = await fetch(`${API_BASE}/upscale`, {
      method: "POST",
      body: formData,
    });
  } catch {
    throw new Error(
      "Impossible de joindre le backend Python. Lancez : uvicorn src.server:app --reload"
    );
  }

  onProgress(80);

  if (!response.ok) {
    let detail = `Erreur serveur (${response.status})`;
    try {
      const data = await response.json();
      if (data.detail) detail = data.detail;
    } catch {
      // réponse non JSON
    }
    throw new Error(detail);
  }

  const blob = await response.blob();
  onProgress(100);
  return blob;
}
