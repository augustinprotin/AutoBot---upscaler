#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY="$ROOT_DIR/third_party"

for cmd in git curl; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "Erreur : '$cmd' est introuvable. Installez-le avant de lancer ce script." >&2
    exit 1
  fi
done

mkdir -p "$THIRD_PARTY"

# 1. Real-ESRGAN
REALESRGAN_DIR="$THIRD_PARTY/Real-ESRGAN"
REALESRGAN_WEIGHT="$REALESRGAN_DIR/weights/RealESRGAN_x4plus.pth"
if [ ! -d "$REALESRGAN_DIR" ]; then
  git clone --depth 1 https://github.com/xinntao/Real-ESRGAN.git "$REALESRGAN_DIR"
fi
mkdir -p "$(dirname "$REALESRGAN_WEIGHT")"
if [ ! -f "$REALESRGAN_WEIGHT" ]; then
  curl -fL -o "$REALESRGAN_WEIGHT" \
    https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
fi

# 2. SwinIR
SWINIR_DIR="$THIRD_PARTY/SwinIR"
SWINIR_WEIGHT="$SWINIR_DIR/model_zoo/swinir/001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth"
if [ ! -d "$SWINIR_DIR" ]; then
  git clone --depth 1 https://github.com/jingyunliang/SwinIR.git "$SWINIR_DIR"
fi
mkdir -p "$(dirname "$SWINIR_WEIGHT")"
if [ ! -f "$SWINIR_WEIGHT" ]; then
  curl -fL -o "$SWINIR_WEIGHT" \
    https://github.com/JingyunLiang/SwinIR/releases/download/v0.0.1/001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth
fi

echo "Installation des baselines terminée dans $THIRD_PARTY."