#!/usr/bin/env bash
set -euo pipefail

mkdir -p third_party
cd third_party

# 1. Real-ESRGAN
if [ ! -d "Real-ESRGAN" ]; then
  git clone --depth 1 https://github.com/xinntao/Real-ESRGAN.git
fi
mkdir -p Real-ESRGAN/weights
if [ ! -s "Real-ESRGAN/weights/RealESRGAN_x4plus.pth" ]; then
  curl -fL -o Real-ESRGAN/weights/RealESRGAN_x4plus.pth \
    https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
fi

# 2. SwinIR
if [ ! -d "SwinIR" ]; then
  git clone --depth 1 https://github.com/jingyunliang/SwinIR.git
fi
mkdir -p SwinIR/model_zoo/swinir
if [ ! -s "SwinIR/model_zoo/swinir/001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth" ]; then
  curl -fL -o SwinIR/model_zoo/swinir/001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth \
    https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth
fi

echo "Baselines installées dans third_party/ !"