import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from PIL import Image

from src.Tartiflette_5.modele_v1.infer_sr import load_model, to_image

ROOT_DIR = Path(__file__).resolve().parent.parent
TARTIFLETTE_DIR = ROOT_DIR / "src" / "Tartiflette_5"
MODEL_CANDIDATES = [
    TARTIFLETTE_DIR / "modele_v1" / "best_sr.pth",
    TARTIFLETTE_DIR / "best_sr.pth",
    ROOT_DIR / "best_sr.pth",
]

_MODEL_CACHE = None
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ProgressCallback = Callable[[str, int, int, float], None]


def _find_weights() -> Path:
    for path in MODEL_CANDIDATES:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Poids Tartiflette 5 (best_sr.pth) introuvables. "
        "Placez best_sr.pth dans src/Tartiflette_5/ ou src/Tartiflette_5/modele_v1/."
    )


def _get_model():
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE

    weights_path = _find_weights()
    _MODEL_CACHE = load_model(weights_path, _DEVICE)
    return _MODEL_CACHE


@torch.no_grad()
def _infer_tiled(
    model,
    x: torch.Tensor,
    tile: int = 128,
    progress_cb: Optional[ProgressCallback] = None,
) -> torch.Tensor:
    s = model.scale
    margin = 2 * getattr(model, "n_blocks", 8) + 6
    _, _, h, w = x.shape

    tiles_x = max(1, (w + tile - 1) // tile)
    tiles_y = max(1, (h + tile - 1) // tile)
    total_tiles = tiles_x * tiles_y

    t0 = time.perf_counter()
    if progress_cb:
        progress_cb("processing", 0, total_tiles, 0.0)

    if total_tiles == 1:
        out = model(x).clamp(0, 1)
        if progress_cb:
            progress_cb("processing", 1, 1, time.perf_counter() - t0)
        return out

    out = torch.zeros(1, 3, h * s, w * s, device=x.device)
    done_tiles = 0

    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            ya, xa = max(y0 - margin, 0), max(x0 - margin, 0)
            yb, xb = min(y1 + margin, h), min(x1 + margin, w)

            res = model(x[:, :, ya:yb, xa:xb]).clamp(0, 1)
            out[:, :, y0 * s : y1 * s, x0 * s : x1 * s] = res[
                :, :, (y0 - ya) * s : (y1 - ya) * s, (x0 - xa) * s : (x1 - xa) * s
            ]

            done_tiles += 1
            if progress_cb:
                progress_cb("processing", done_tiles, total_tiles, time.perf_counter() - t0)

    return out


def upscale_image_tartiflette5(
    img: Image.Image,
    scale: int = 2,
    progress_cb: Optional[ProgressCallback] = None,
) -> Image.Image:
    if _MODEL_CACHE is None and progress_cb:
        progress_cb("loading_model", 0, 0, 0.0)
    model = _get_model()

    rgb = img.convert("RGB")
    w, h = rgb.size

    x = torch.from_numpy(np.asarray(rgb, dtype=np.float32) / 255.0)
    x = x.permute(2, 0, 1).unsqueeze(0).to(_DEVICE)

    y = _infer_tiled(model, x, tile=128, progress_cb=progress_cb)
    result = to_image(y)

    if scale != model.scale:
        result = result.resize((w * scale, h * scale), resample=Image.Resampling.LANCZOS)

    return result
