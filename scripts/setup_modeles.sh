#!/usr/bin/env bash
set -euo pipefail

if ! command -v curl >/dev/null 2>&1; then
  echo "Erreur : curl est requis pour télécharger les poids." >&2
  exit 1
fi

ROOT_DIR="$(pwd)"
THIRD_PARTY_DIR="$ROOT_DIR/third_party"
mkdir -p "$THIRD_PARTY_DIR"

download_weight() {
  local url="$1"
  local dest="$2"
  local tmp="${dest}.part"

  if [ -s "$dest" ]; then
    echo "Déjà présent : $dest"
    return 0
  fi

  mkdir -p "$(dirname "$dest")"
  echo "Téléchargement de $(basename "$dest")..."
  curl -fL --progress-bar "$url" -o "$tmp"
  mv "$tmp" "$dest"
}

# 1. Real-ESRGAN
if [ ! -d "$THIRD_PARTY_DIR/Real-ESRGAN/.git" ]; then
  git clone https://github.com/xinntao/Real-ESRGAN.git "$THIRD_PARTY_DIR/Real-ESRGAN"
fi
download_weight \
  "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth" \
  "$THIRD_PARTY_DIR/Real-ESRGAN/weights/RealESRGAN_x4plus.pth"

# 2. SwinIR
if [ ! -d "$THIRD_PARTY_DIR/SwinIR/.git" ]; then
  git clone https://github.com/jingyunliang/SwinIR.git "$THIRD_PARTY_DIR/SwinIR"
fi
download_weight \
  "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth" \
  "$THIRD_PARTY_DIR/SwinIR/model_zoo/swinir/001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth"

echo "Baselines installées dans $THIRD_PARTY_DIR !"