"""
Benchmark quantitatif multi-axes pour comparer objectivement les modèles d'upscaling :
  - bicubic
  - tartiflette5
  - swinir
  - realesrgan

Axes évalués :
  1. Profil statique (paramètres, taille poids, temps de chargement à froid)
  2. Taux de pixélisation (average pooling ÷2, ÷4, ÷8, ...)
  3. Qualité & robustesse au flou (flou gaussien sigma croissant + flou de mouvement)
  4. Rapidité d'exécution, débit (Mpx/s), tuilage & empreinte mémoire selon la taille d'entrée
  5. Synthèse quantitative multi-critères + génération de 6 graphiques 300 DPI

Exemples d'utilisation :
    python -m src.benchmark --quick
    python -m src.benchmark --factors 2 4 8 --blurs 0 1 2 3 --sizes 64 128 256 384
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch
from PIL import Image

from src.bicubic import upscale_image_bicubic
from src.realesrgan_model import (
    DEFAULT_WEIGHTS as REALESRGAN_WEIGHTS,
    _get_model as _get_realesrgan_model,
    upscale_image_realesrgan,
)
from src.swinir_model import (
    DEFAULT_WEIGHTS as SWINIR_WEIGHTS,
    _get_model as _get_swinir_model,
    upscale_image_swinir,
)
from src.tartiflette5_model import (
    _find_weights as _find_tartiflette_weights,
    _get_model as _get_tartiflette_model,
    upscale_image_tartiflette5,
)
from src.Tartiflette_5.metrics import (
    apply_gaussian_blur,
    apply_motion_blur,
    evaluate_prediction,
)
from src.Tartiflette_5.pixelisation.pixelisation import pixelise_image

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = ROOT_DIR / "third_party" / "SwinIR" / "testsets" / "Set5" / "HR"
FALLBACK_DATASET_DIR = ROOT_DIR / "src" / "Tartiflette_5" / "pixelisation" / "image_input"
DEFAULT_OUT_DIR = ROOT_DIR / "outputs" / "benchmark"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

MODEL_META: Dict[str, Dict[str, Any]] = {
    "bicubic": {
        "label": "Bicubic",
        "color": "#64748b",
        "marker": "o",
        "native_scale": "Any",
        "type": "Interpolation classique",
    },
    "tartiflette5": {
        "label": "Tartiflette 5",
        "color": "#2563eb",
        "marker": "s",
        "native_scale": 2,
        "type": "CNN Résiduel (SRNet)",
    },
    "swinir": {
        "label": "SwinIR",
        "color": "#059669",
        "marker": "^",
        "native_scale": 4,
        "type": "Vision Transformer",
    },
    "realesrgan": {
        "label": "Real-ESRGAN",
        "color": "#dc2626",
        "marker": "D",
        "native_scale": 4,
        "type": "GAN (RRDBNet)",
    },
}

ALL_MODELS = ("bicubic", "tartiflette5", "swinir", "realesrgan")


def _sync_device() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_model_once(
    model_name: str,
    img: Image.Image,
    scale: int,
) -> Tuple[Image.Image, float, int]:
    """Exécute un modèle et retourne (image_sortie, elapsed_ms, total_tiles)."""
    tile_info = {"total": 1}

    def cb(phase: str, done_tiles: int, total_tiles: int, elapsed_s: float) -> None:
        if total_tiles > 0:
            tile_info["total"] = total_tiles

    _sync_device()
    t0 = time.perf_counter()
    if model_name == "bicubic":
        out = upscale_image_bicubic(img, scale=scale)
    elif model_name == "tartiflette5":
        out = upscale_image_tartiflette5(img, scale=scale, progress_cb=cb)
    elif model_name == "swinir":
        out = upscale_image_swinir(img, scale=scale, progress_cb=cb)
    elif model_name == "realesrgan":
        out = upscale_image_realesrgan(img, scale=scale, progress_cb=cb)
    else:
        raise ValueError(f"Modèle inconnu : {model_name}")
    _sync_device()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, elapsed_ms, tile_info["total"]


def profile_models(models: Sequence[str]) -> pd.DataFrame:
    """Mesure les caractéristiques statiques et le temps de chargement à froid."""
    device_str = "CUDA (" + torch.cuda.get_device_name(0) + ")" if torch.cuda.is_available() else "CPU"
    rows: List[Dict[str, Any]] = []

    for m in models:
        meta = MODEL_META[m]
        params_count = 0
        weights_mb = 0.0

        t0 = time.perf_counter()
        if m == "bicubic":
            pass
        elif m == "tartiflette5":
            w_path = _find_tartiflette_weights()
            weights_mb = w_path.stat().st_size / (1024 * 1024)
            net = _get_tartiflette_model()
            params_count = sum(p.numel() for p in net.parameters())
        elif m == "swinir":
            weights_mb = SWINIR_WEIGHTS.stat().st_size / (1024 * 1024)
            net = _get_swinir_model()
            params_count = sum(p.numel() for p in net.parameters())
        elif m == "realesrgan":
            weights_mb = REALESRGAN_WEIGHTS.stat().st_size / (1024 * 1024)
            net = _get_realesrgan_model()
            params_count = sum(p.numel() for p in net.parameters())
        cold_load_ms = (time.perf_counter() - t0) * 1000.0

        rows.append(
            {
                "model": m,
                "label": meta["label"],
                "architecture": meta["type"],
                "native_scale": meta["native_scale"],
                "params_count": int(params_count),
                "params_m": round(params_count / 1e6, 3),
                "weights_mb": round(weights_mb, 2),
                "cold_load_ms": round(cold_load_ms, 1),
                "device": device_str,
            }
        )

    return pd.DataFrame(rows)


def load_test_images(
    images_dir: Optional[Path],
    max_images: int = 5,
    max_side: int = 512,
) -> List[Tuple[str, Image.Image]]:
    """Charge un jeu d'images HR propres, redimensionnées si besoin pour maîtriser la durée."""
    folder = images_dir
    if folder is None or not folder.is_dir():
        folder = DEFAULT_DATASET_DIR if DEFAULT_DATASET_DIR.is_dir() else FALLBACK_DATASET_DIR

    files = sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not files:
        raise FileNotFoundError(f"Aucune image trouvée dans {folder}")

    loaded: List[Tuple[str, Image.Image]] = []
    for p in files[:max_images]:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if max(w, h) > max_side:
                ratio = max_side / float(max(w, h))
                rgb = rgb.resize(
                    (max(64, int(round(w * ratio))), max(64, int(round(h * ratio)))),
                    resample=Image.Resampling.LANCZOS,
                )
            loaded.append((p.stem, rgb))
    return loaded


def _crop_to_multiple(img: Image.Image, factor: int) -> Image.Image:
    w, h = img.size
    nw = (w // factor) * factor
    nh = (h // factor) * factor
    if nw < factor or nh < factor:
        raise ValueError(f"Image {w}x{h} trop petite pour le facteur {factor}")
    return img.crop((0, 0, nw, nh))


# ---------------------------------------------------------------------------
# Expérience 1 : Taux de pixélisation
# ---------------------------------------------------------------------------
def benchmark_pixelisation(
    images: Sequence[Tuple[str, Image.Image]],
    models: Sequence[str],
    factors: Sequence[int],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    visual_sample: Dict[str, Any] = {}

    for img_idx, (name, hr_raw) in enumerate(images):
        for factor in factors:
            if min(hr_raw.size) < factor * 16:
                continue
            hr = _crop_to_multiple(hr_raw, factor)
            lr = pixelise_image(hr, factor=factor)
            lr_nearest = lr.resize(hr.size, resample=Image.Resampling.NEAREST)

            for m in models:
                pred, elapsed_ms, tiles = run_model_once(m, lr, scale=factor)
                ev = evaluate_prediction(
                    pred, target=hr, block_size=factor, input_img=lr_nearest
                )
                out_mpix = (pred.width * pred.height) / 1e6
                rows.append(
                    {
                        "image": name,
                        "factor": factor,
                        "input_w": lr.width,
                        "input_h": lr.height,
                        "output_w": pred.width,
                        "output_h": pred.height,
                        "model": m,
                        "label": MODEL_META[m]["label"],
                        "elapsed_ms": round(elapsed_ms, 2),
                        "output_mpix_s": round(out_mpix / max(elapsed_ms / 1000.0, 1e-6), 4),
                        "tiles": tiles,
                        **ev,
                    }
                )

                # Conserve un échantillon visuel sur la première image pour le facteur 4 (ou max disponible)
                target_vis_factor = 4 if 4 in factors else factors[0]
                if img_idx == 0 and factor == target_vis_factor:
                    if not visual_sample:
                        visual_sample = {
                            "image_name": name,
                            "factor": factor,
                            "hr": hr,
                            "lr_nearest": lr_nearest,
                            "outputs": {},
                            "metrics": {},
                        }
                    visual_sample["outputs"][m] = pred
                    visual_sample["metrics"][m] = {
                        **ev,
                        "elapsed_ms": round(elapsed_ms, 1),
                    }

    return pd.DataFrame(rows), visual_sample


# ---------------------------------------------------------------------------
# Expérience 2 : Robustesse au flou (gaussien + mouvement)
# ---------------------------------------------------------------------------
def benchmark_blur(
    images: Sequence[Tuple[str, Image.Image]],
    models: Sequence[str],
    sigmas: Sequence[float],
    scale: int = 2,
    include_motion: bool = True,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    scenarios: List[Tuple[str, float, Callable[[Image.Image], Image.Image]]] = [
        ("gaussian", float(s), (lambda im, sig=float(s): apply_gaussian_blur(im, sig)))
        for s in sigmas
    ]
    if include_motion:
        scenarios.append(("motion_k7", 7.0, lambda im: apply_motion_blur(im, kernel_size=7)))

    for name, hr_raw in images:
        hr = _crop_to_multiple(hr_raw, scale)
        for blur_type, level, degrade_fn in scenarios:
            blurred_hr = degrade_fn(hr)
            lr = pixelise_image(blurred_hr, factor=scale)
            lr_bicubic_ref = lr.resize(hr.size, resample=Image.Resampling.BICUBIC)

            for m in models:
                pred, elapsed_ms, tiles = run_model_once(m, lr, scale=scale)
                ev = evaluate_prediction(
                    pred, target=hr, block_size=scale, input_img=lr_bicubic_ref
                )
                rows.append(
                    {
                        "image": name,
                        "blur_type": blur_type,
                        "blur_level": level,
                        "scale": scale,
                        "model": m,
                        "label": MODEL_META[m]["label"],
                        "elapsed_ms": round(elapsed_ms, 2),
                        "tiles": tiles,
                        **ev,
                    }
                )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Expérience 3 : Rapidité & mémoire en fonction de la taille d'image
# ---------------------------------------------------------------------------
def benchmark_speed_vs_size(
    base_image: Image.Image,
    models: Sequence[str],
    sizes: Sequence[int],
    scale: int = 2,
    runs: int = 2,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    proc = psutil.Process()

    for size in sizes:
        inp = base_image.resize((size, size), resample=Image.Resampling.LANCZOS)
        in_pixels = size * size
        out_pixels = (size * scale) * (size * scale)

        for m in models:
            # Warm-up (1 exécution pour stabiliser cache/allocations)
            _, _, tiles = run_model_once(m, inp, scale=scale)

            gc.collect()
            rss_before = proc.memory_info().rss / (1024 * 1024)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            timings: List[float] = []
            for _ in range(max(1, runs)):
                _, ms, tiles = run_model_once(m, inp, scale=scale)
                timings.append(ms)

            rss_after = proc.memory_info().rss / (1024 * 1024)
            peak_vram = (
                torch.cuda.max_memory_allocated() / (1024 * 1024)
                if torch.cuda.is_available()
                else 0.0
            )

            mean_ms = float(np.mean(timings))
            std_ms = float(np.std(timings)) if len(timings) > 1 else 0.0
            rows.append(
                {
                    "model": m,
                    "label": MODEL_META[m]["label"],
                    "scale": scale,
                    "input_size": size,
                    "input_label": f"{size}×{size}",
                    "input_pixels": in_pixels,
                    "output_pixels": out_pixels,
                    "tiles": tiles,
                    "mean_ms": round(mean_ms, 2),
                    "std_ms": round(std_ms, 2),
                    "min_ms": round(float(np.min(timings)), 2),
                    "max_ms": round(float(np.max(timings)), 2),
                    "input_mpix_s": round((in_pixels / 1e6) / max(mean_ms / 1000.0, 1e-6), 4),
                    "output_mpix_s": round((out_pixels / 1e6) / max(mean_ms / 1000.0, 1e-6), 4),
                    "rss_mb": round(rss_after, 1),
                    "rss_delta_mb": round(max(0.0, rss_after - rss_before), 2),
                    "peak_vram_mb": round(peak_vram, 1),
                }
            )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Synthèse quantitative multi-critères
# ---------------------------------------------------------------------------
def _norm_0_100(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    s = series.astype(float)
    lo, hi = float(s.min()), float(s.max())
    if abs(hi - lo) < 1e-12:
        return pd.Series(50.0, index=s.index)
    norm = (s - lo) / (hi - lo)
    if not higher_is_better:
        norm = 1.0 - norm
    return (norm * 100.0).round(1)


def build_summary_table(
    df_profile: pd.DataFrame,
    df_pix: pd.DataFrame,
    df_blur: pd.DataFrame,
    df_speed: pd.DataFrame,
) -> pd.DataFrame:
    pix_agg = (
        df_pix.groupby("model")
        .agg(
            pix_psnr=("psnr", "mean"),
            pix_ssim=("ssim", "mean"),
            pix_mae=("mae", "mean"),
            pix_grad_sim=("gradient_similarity", "mean"),
            pix_blockiness=("blockiness", "mean"),
            pix_blur_score=("blur_score", "mean"),
            pix_sharpness_ratio=("sharpness_ratio", "mean"),
        )
        .reset_index()
    )

    df_blur_g = df_blur[df_blur["blur_type"] == "gaussian"]
    blur_agg = (
        df_blur_g.groupby("model")
        .agg(
            blur_psnr=("psnr", "mean"),
            blur_ssim=("ssim", "mean"),
            blur_score_mean=("blur_score", "mean"),
            blur_reduction_mean=("blur_reduction", "mean"),
            blur_sharpness_ratio=("sharpness_ratio", "mean"),
            blur_grad_sim=("gradient_similarity", "mean"),
        )
        .reset_index()
    )

    speed_agg = (
        df_speed.groupby("model")
        .agg(
            speed_mean_ms=("mean_ms", "mean"),
            speed_output_mpix_s=("output_mpix_s", "mean"),
        )
        .reset_index()
    )

    # Vitesse à la taille de référence (128×128 ou médiane)
    ref_size = 128 if 128 in df_speed["input_size"].values else int(df_speed["input_size"].median())
    speed_ref = (
        df_speed[df_speed["input_size"] == ref_size][["model", "mean_ms"]]
        .rename(columns={"mean_ms": f"ms_at_{ref_size}"})
    )

    summary = (
        df_profile[["model", "label", "architecture", "params_m", "weights_mb", "cold_load_ms"]]
        .merge(pix_agg, on="model", how="left")
        .merge(blur_agg, on="model", how="left")
        .merge(speed_agg, on="model", how="left")
        .merge(speed_ref, on="model", how="left")
    )

    # 5 axes quantitatifs normalisés [0, 100] (purement calculés depuis les métriques)
    summary["score_fidelite"] = (
        0.4 * _norm_0_100(summary["pix_psnr"], True)
        + 0.4 * _norm_0_100(summary["pix_ssim"], True)
        + 0.2 * _norm_0_100(summary["pix_grad_sim"], True)
    ).round(1)

    sharp_err = (summary["blur_sharpness_ratio"] - 1.0).abs()
    summary["score_nettete"] = (
        0.45 * _norm_0_100(summary["blur_score_mean"], False)
        + 0.30 * _norm_0_100(sharp_err, False)
        + 0.25 * _norm_0_100(summary["blur_grad_sim"], True)
    ).round(1)

    summary["score_antipix"] = (
        0.5 * _norm_0_100(summary["pix_blockiness"], False)
        + 0.5 * _norm_0_100(summary["pix_ssim"], True)
    ).round(1)

    log_ms = np.log10(summary["speed_mean_ms"].clip(lower=0.1))
    summary["score_rapidite"] = _norm_0_100(log_ms, False)

    log_w = np.log10(summary["weights_mb"] + 1.0)
    summary["score_legerete"] = _norm_0_100(log_w, False)

    summary["score_global"] = (
        0.30 * summary["score_fidelite"]
        + 0.25 * summary["score_nettete"]
        + 0.15 * summary["score_antipix"]
        + 0.20 * summary["score_rapidite"]
        + 0.10 * summary["score_legerete"]
    ).round(1)

    return summary


# ---------------------------------------------------------------------------
# Génération des graphiques (300 DPI, style propre pour présentation)
# ---------------------------------------------------------------------------
def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#fafaf9",
            "axes.edgecolor": "#d4d4d8",
            "axes.grid": True,
            "grid.color": "#e4e4e7",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#e4e4e7",
        }
    )


def plot_pixelisation(df_pix: pd.DataFrame, out_path: Path) -> None:
    _apply_style()
    agg = (
        df_pix.groupby(["model", "factor"])
        .agg(
            psnr=("psnr", "mean"),
            ssim=("ssim", "mean"),
            blockiness=("blockiness", "mean"),
        )
        .reset_index()
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    metrics_cfg = [
        ("psnr", "PSNR (dB) ↑", "Fidélité pixel selon la pixélisation"),
        ("ssim", "SSIM [0-1] ↑", "Similarité structurelle selon la pixélisation"),
        ("blockiness", "Blockiness (1.0 = idéal) ↓", "Artefacts de blocs résiduels"),
    ]

    for ax, (col, ylabel, title) in zip(axes, metrics_cfg):
        for m in ALL_MODELS:
            sub = agg[agg["model"] == m].sort_values("factor")
            if sub.empty:
                continue
            meta = MODEL_META[m]
            ax.plot(
                sub["factor"],
                sub[col],
                label=meta["label"],
                color=meta["color"],
                marker=meta["marker"],
                linewidth=2.2,
                markersize=6.5,
            )
        if col == "blockiness":
            ax.axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.3, label="Référence (1.0)")
        ax.set_xticks(sorted(agg["factor"].unique()))
        ax.set_xticklabels([f"÷{int(f)}" for f in sorted(agg["factor"].unique())])
        ax.set_xlabel("Facteur de pixélisation en entrée")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8.5)

    fig.suptitle("Axe 1 — Qualité de reconstruction selon le taux de pixélisation", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_blur(df_blur: pd.DataFrame, out_path: Path) -> None:
    _apply_style()
    df_g = df_blur[df_blur["blur_type"] == "gaussian"]
    agg = (
        df_g.groupby(["model", "blur_level"])
        .agg(
            psnr=("psnr", "mean"),
            blur_score=("blur_score", "mean"),
            sharpness_ratio=("sharpness_ratio", "mean"),
        )
        .reset_index()
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    metrics_cfg = [
        ("psnr", "PSNR (dB) ↑", "Fidélité face au flou gaussien"),
        ("blur_score", "Indice de flou Crete [0-1] ↓", "Flou résiduel en sortie (0 = net)"),
        ("sharpness_ratio", "Ratio netteté (pred / HR) ≈ 1.0", "Restitution des contours"),
    ]

    for ax, (col, ylabel, title) in zip(axes, metrics_cfg):
        for m in ALL_MODELS:
            sub = agg[agg["model"] == m].sort_values("blur_level")
            if sub.empty:
                continue
            meta = MODEL_META[m]
            ax.plot(
                sub["blur_level"],
                sub[col],
                label=meta["label"],
                color=meta["color"],
                marker=meta["marker"],
                linewidth=2.2,
                markersize=6.5,
            )
        if col == "sharpness_ratio":
            ax.axhline(1.0, color="#18181b", linestyle=":", linewidth=1.4, label="Cible exacte (1.0)")
        ax.set_xlabel("Intensité du flou gaussien (σ en px)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8.5)

    fig.suptitle("Axe 2 — Robustesse au flou et restitution de la netteté", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_speed(df_speed: pd.DataFrame, out_path: Path) -> None:
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    for m in ALL_MODELS:
        sub = df_speed[df_speed["model"] == m].sort_values("input_size")
        if sub.empty:
            continue
        meta = MODEL_META[m]
        axes[0].plot(
            sub["input_size"],
            sub["mean_ms"],
            label=meta["label"],
            color=meta["color"],
            marker=meta["marker"],
            linewidth=2.2,
            markersize=6.5,
        )
        axes[1].plot(
            sub["input_size"],
            sub["output_mpix_s"],
            label=meta["label"],
            color=meta["color"],
            marker=meta["marker"],
            linewidth=2.2,
            markersize=6.5,
        )

    sizes = sorted(df_speed["input_size"].unique())
    for ax in axes:
        ax.set_xticks(sizes)
        ax.set_xticklabels([f"{s}×{s}" for s in sizes])
        ax.set_xlabel("Taille de l'image d'entrée (pixels)")
        ax.legend(fontsize=9)

    axes[0].set_yscale("log")
    axes[0].set_ylabel("Temps d'exécution (ms, échelle log) ↓")
    axes[0].set_title("Latence d'inférence vs taille d'entrée")

    axes[1].set_yscale("log")
    axes[1].set_ylabel("Débit de sortie (Mpixels/s, échelle log) ↑")
    axes[1].set_title("Débit de traitement vs taille d'entrée")

    scale = int(df_speed["scale"].iloc[0])
    fig.suptitle(f"Axe 3 — Performance d'exécution en fonction de la résolution (×{scale})", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pareto(summary: pd.DataFrame, out_path: Path) -> None:
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    for ax, col, ylabel, title in [
        (axes[0], "pix_psnr", "PSNR moyen (dB) ↑", "Compromis PSNR vs Rapidité"),
        (axes[1], "pix_ssim", "SSIM moyen ↑", "Compromis SSIM vs Rapidité"),
    ]:
        for _, row in summary.iterrows():
            m = row["model"]
            meta = MODEL_META[m]
            size = max(90.0, float(row["weights_mb"]) * 6.0 + 90.0)
            ax.scatter(
                row["speed_mean_ms"],
                row[col],
                s=size,
                color=meta["color"],
                alpha=0.88,
                edgecolors="#18181b",
                linewidth=1.2,
                zorder=4,
            )
            ax.annotate(
                f"{meta['label']}\n({row['speed_mean_ms']:.0f} ms | {row['weights_mb']:.1f} Mo)",
                (row["speed_mean_ms"], row[col]),
                textcoords="offset points",
                xytext=(8, 6),
                fontsize=8.5,
                fontweight="bold",
                color=meta["color"],
            )
        ax.set_xscale("log")
        x_min = max(0.3, float(summary["speed_mean_ms"].min()) * 0.45)
        x_max = float(summary["speed_mean_ms"].max()) * 14.0
        ax.set_xlim(x_min, x_max)
        ax.set_xlabel("Temps d'inférence moyen (ms, échelle log) ← plus rapide")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    fig.suptitle("Front de Pareto — Qualité vs Vitesse (taille des bulles = poids du modèle)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_radar(summary: pd.DataFrame, out_path: Path) -> None:
    _apply_style()
    categories = [
        "Fidélité\n(PSNR/SSIM)",
        "Netteté /\nDéfloutage",
        "Anti-\npixélisation",
        "Rapidité",
        "Légèreté\n(poids)",
    ]
    cols = [
        "score_fidelite",
        "score_nettete",
        "score_antipix",
        "score_rapidite",
        "score_legerete",
    ]
    n = len(categories)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6.8, 6.4), subplot_kw={"polar": True})
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    for _, row in summary.iterrows():
        m = row["model"]
        meta = MODEL_META[m]
        vals = [float(row[c]) for c in cols]
        vals += vals[:1]
        ax.plot(angles, vals, color=meta["color"], linewidth=2.2, label=f"{meta['label']} ({row['score_global']:.0f}/100)")
        ax.fill(angles, vals, color=meta["color"], alpha=0.12)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.set_yticks([25, 50, 75, 100])
    ax.set_yticklabels(["25", "50", "75", "100"], fontsize=8, color="#71717a")
    ax.set_title("Synthèse multi-critères normalisée (0–100)", fontsize=12.5, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.32, 1.12), fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_visual_comparison(visual_sample: Dict[str, Any], out_path: Path) -> None:
    if not visual_sample:
        return
    _apply_style()

    hr: Image.Image = visual_sample["hr"]
    lr_nearest: Image.Image = visual_sample["lr_nearest"]
    factor = visual_sample["factor"]
    outputs: Dict[str, Image.Image] = visual_sample["outputs"]
    metrics_map: Dict[str, Dict[str, Any]] = visual_sample["metrics"]

    # Sélectionne un crop central de 25% de l'image pour le zoom détaillé
    w, h = hr.size
    cw, ch = max(48, w // 3), max(48, h // 3)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    box = (x0, y0, x0 + cw, y0 + ch)

    panels: List[Tuple[str, Image.Image, str]] = [
        ("Originale (HR)", hr, f"{w}×{h} px"),
        (f"Entrée pixélisée (÷{factor})", lr_nearest, f"Entrée {w // factor}×{h // factor}"),
    ]
    for m in ALL_MODELS:
        if m not in outputs:
            continue
        mt = metrics_map[m]
        subtitle = (
            f"PSNR {mt['psnr']:.2f} dB | SSIM {mt['ssim']:.3f}\n"
            f"Flou {mt['blur_score']:.3f} | {mt['elapsed_ms']:.0f} ms"
        )
        panels.append((MODEL_META[m]["label"], outputs[m], subtitle))

    ncols = len(panels)
    fig, axes = plt.subplots(2, ncols, figsize=(3.1 * ncols, 6.4))

    for idx, (title, img, subtitle) in enumerate(panels):
        axes[0, idx].imshow(img)
        axes[0, idx].set_title(title, fontsize=10, fontweight="bold")
        axes[0, idx].set_xticks([])
        axes[0, idx].set_yticks([])

        crop = img.crop(box)
        axes[1, idx].imshow(crop)
        axes[1, idx].set_xlabel(subtitle, fontsize=8.5)
        axes[1, idx].set_xticks([])
        axes[1, idx].set_yticks([])

    axes[0, 0].set_ylabel("Image complète", fontweight="bold")
    axes[1, 0].set_ylabel("Zoom central", fontweight="bold")
    fig.suptitle(
        f"Comparaison visuelle & quantitative — « {visual_sample['image_name']} » (pixélisation ÷{factor} → upscale ×{factor})",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Rapport Markdown auto-généré
# ---------------------------------------------------------------------------
def write_markdown_report(
    out_dir: Path,
    df_profile: pd.DataFrame,
    summary: pd.DataFrame,
    df_pix: pd.DataFrame,
    df_blur: pd.DataFrame,
    df_speed: pd.DataFrame,
) -> None:
    def _df_to_md(df: pd.DataFrame) -> str:
        cols = list(df.columns)
        lines = [
            "| " + " | ".join(str(c) for c in cols) + " |",
            "| " + " | ".join("---" for _ in cols) + " |",
        ]
        for _, r in df.iterrows():
            lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
        return "\n".join(lines)

    best_fidelite = summary.loc[summary["pix_psnr"].idxmax(), "label"]
    best_ssim = summary.loc[summary["pix_ssim"].idxmax(), "label"]
    best_nettete = summary.loc[summary["blur_score_mean"].idxmin(), "label"]
    best_speed = summary.loc[summary["speed_mean_ms"].idxmin(), "label"]
    best_global = summary.loc[summary["score_global"].idxmax(), "label"]

    summary_view = summary[
        [
            "label",
            "params_m",
            "weights_mb",
            "pix_psnr",
            "pix_ssim",
            "pix_blockiness",
            "blur_psnr",
            "blur_score_mean",
            "blur_sharpness_ratio",
            "speed_mean_ms",
            "score_global",
        ]
    ].copy()
    summary_view.columns = [
        "Modèle",
        "Params (M)",
        "Poids (Mo)",
        "PSNR pix (dB) ↑",
        "SSIM pix ↑",
        "Blockiness ↓",
        "PSNR flou (dB) ↑",
        "Flou Crete ↓",
        "Ratio netteté (≈1)",
        "Temps moy. (ms) ↓",
        "Score global /100",
    ]
    for c in summary_view.columns[3:]:
        summary_view[c] = summary_view[c].round(3)

    md = f"""# Rapport Quantitatif — Comparaison des Modèles d'Upscaling

## Points clés objectifs
- **Meilleure fidélité pixel (PSNR)** : **{best_fidelite}**
- **Meilleure similarité structurelle (SSIM)** : **{best_ssim}**
- **Meilleure netteté / réduction de flou (Crete)** : **{best_nettete}**
- **Modèle le plus rapide** : **{best_speed}**
- **Meilleur compromis global pondéré** : **{best_global}**

## 1. Profil des architectures
{_df_to_md(df_profile[["label", "architecture", "native_scale", "params_m", "weights_mb", "cold_load_ms", "device"]])}

## 2. Synthèse quantitative multi-critères
{_df_to_md(summary_view)}

## 3. Graphiques générés (`charts/`)
1. `01_pixelisation_quality.png` — PSNR, SSIM et Blockiness selon le taux de pixélisation
2. `02_blur_robustness.png` — PSNR, Indice de flou (Crete) et Ratio de netteté selon le flou gaussien σ
3. `03_speed_vs_size.png` — Latence (ms) et Débit (Mpx/s) selon la taille d'entrée
4. `04_pareto_quality_speed.png` — Front de Pareto Qualité vs Vitesse
5. `05_radar_models.png` — Comparaison Radar 5 axes normalisés (0–100)
6. `06_visual_comparison.png` — Planche visuelle comparative + zoom central + métriques annotées
"""
    (out_dir / "summary_report.md").write_text(md, encoding="utf-8")


# ---------------------------------------------------------------------------
# Point d'entrée CLI
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark quantitatif complet des modèles d'upscaling.")
    ap.add_argument("--images", type=Path, default=None, help="Dossier d'images HR de test (défaut : Set5/HR)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Dossier de sortie (CSV, JSON, graphiques)")
    ap.add_argument("--models", nargs="+", default=list(ALL_MODELS), choices=list(ALL_MODELS))
    ap.add_argument("--factors", nargs="+", type=int, default=[2, 4, 8], help="Facteurs de pixélisation")
    ap.add_argument("--blurs", nargs="+", type=float, default=[0.0, 1.0, 2.0, 3.0], help="Sigmas de flou gaussien")
    ap.add_argument("--sizes", nargs="+", type=int, default=[64, 128, 192, 256], help="Tailles carrées (px) pour la vitesse")
    ap.add_argument("--speed-scale", type=int, default=2, help="Facteur d'agrandissement pour le benchmark vitesse")
    ap.add_argument("--max-images", type=int, default=5, help="Nombre max d'images HR")
    ap.add_argument("--max-side", type=int, default=384, help="Côté max des images HR (px)")
    ap.add_argument("--runs", type=int, default=2, help="Répétitions par taille pour le benchmark vitesse")
    ap.add_argument("--quick", action="store_true", help="Mode rapide (2 images, tailles réduites, 1 répétition)")
    args = ap.parse_args()

    if args.quick:
        args.max_images = min(args.max_images, 2)
        args.max_side = min(args.max_side, 256)
        args.factors = [2, 4, 8]
        args.blurs = [0.0, 1.0, 2.0, 3.0]
        args.sizes = [64, 128, 192]
        args.runs = 1

    out_dir: Path = args.out
    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Benchmark AutoBot Upscaler ===")
    print(f"Modèles  : {args.models}")
    print(f"Facteurs : {args.factors} | Flous σ : {args.blurs} | Tailles : {args.sizes}")
    print(f"Sortie   : {out_dir}\n")

    print("[1/5] Profilage des modèles (paramètres, poids, chargement)...")
    df_profile = profile_models(args.models)
    df_profile.to_csv(out_dir / "models_profile.csv", index=False)
    print(df_profile[["label", "params_m", "weights_mb", "cold_load_ms", "device"]].to_string(index=False))

    images = load_test_images(args.images, max_images=args.max_images, max_side=args.max_side)
    print(f"\nImages HR chargées ({len(images)}) : {[f'{n} ({im.width}x{im.height})' for n, im in images]}")

    print("\n[2/5] Expérience 1 — Taux de pixélisation...")
    df_pix, visual_sample = benchmark_pixelisation(images, args.models, args.factors)
    df_pix.to_csv(out_dir / "exp_pixelisation.csv", index=False)
    print(
        df_pix.groupby(["label", "factor"])[["psnr", "ssim", "blockiness", "elapsed_ms"]]
        .mean()
        .round(3)
        .to_string()
    )

    print("\n[3/5] Expérience 2 — Qualité & robustesse au flou...")
    df_blur = benchmark_blur(images, args.models, args.blurs, scale=2, include_motion=True)
    df_blur.to_csv(out_dir / "exp_blur.csv", index=False)
    print(
        df_blur.groupby(["label", "blur_type", "blur_level"])[["psnr", "ssim", "blur_score", "sharpness_ratio"]]
        .mean()
        .round(3)
        .to_string()
    )

    print("\n[4/5] Expérience 3 — Vitesse & mémoire selon la taille d'entrée...")
    df_speed = benchmark_speed_vs_size(
        images[0][1], args.models, args.sizes, scale=args.speed_scale, runs=args.runs
    )
    df_speed.to_csv(out_dir / "exp_speed.csv", index=False)
    print(
        df_speed[["label", "input_label", "tiles", "mean_ms", "output_mpix_s", "rss_mb"]]
        .to_string(index=False)
    )

    print("\n[5/5] Synthèse multi-critères & génération des graphiques...")
    summary = build_summary_table(df_profile, df_pix, df_blur, df_speed)
    summary.to_csv(out_dir / "summary_models.csv", index=False)

    plot_pixelisation(df_pix, charts_dir / "01_pixelisation_quality.png")
    plot_blur(df_blur, charts_dir / "02_blur_robustness.png")
    plot_speed(df_speed, charts_dir / "03_speed_vs_size.png")
    plot_pareto(summary, charts_dir / "04_pareto_quality_speed.png")
    plot_radar(summary, charts_dir / "05_radar_models.png")
    plot_visual_comparison(visual_sample, charts_dir / "06_visual_comparison.png")

    write_markdown_report(out_dir, df_profile, summary, df_pix, df_blur, df_speed)

    # JSON complet pour consultation par l'API / Frontend
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "models": args.models,
            "factors": args.factors,
            "blurs": args.blurs,
            "sizes": args.sizes,
            "images": [n for n, _ in images],
        },
        "profile": df_profile.to_dict(orient="records"),
        "summary": summary.to_dict(orient="records"),
        "charts": sorted(p.name for p in charts_dir.glob("*.png")),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\nBenchmark terminé ! Résultats & graphiques dans : {out_dir}")


if __name__ == "__main__":
    main()
