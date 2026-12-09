import sys
import time
import types
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
SWINIR_DIR = ROOT_DIR / "third_party" / "SwinIR"
DEFAULT_WEIGHTS = SWINIR_DIR / "model_zoo" / "swinir" / "001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth"

_MODEL_CACHE: Optional[nn.Module] = None
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_WINDOW_SIZE = 8

ProgressCallback = Callable[[str, int, int, float], None]


def _ensure_timm_shim() -> None:
    """Fournit DropPath, to_2tuple et trunc_normal_ si timm n'est pas installé."""
    try:
        import timm.models.layers  # noqa: F401
        return
    except ImportError:
        pass

    class DropPath(nn.Module):
        def __init__(self, drop_prob: float = 0.0, scale_by_keep: bool = True):
            super().__init__()
            self.drop_prob = drop_prob
            self.scale_by_keep = scale_by_keep

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.drop_prob == 0.0 or not self.training:
                return x
            keep_prob = 1.0 - self.drop_prob
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
            if keep_prob > 0.0 and self.scale_by_keep:
                random_tensor.div_(keep_prob)
            return x * random_tensor

    def to_2tuple(x):
        if isinstance(x, (tuple, list)):
            return tuple(x)
        return (x, x)

    def trunc_normal_(tensor: torch.Tensor, mean: float = 0.0, std: float = 1.0, a: float = -2.0, b: float = 2.0):
        return nn.init.trunc_normal_(tensor, mean=mean, std=std, a=a, b=b)

    timm_mod = types.ModuleType("timm")
    models_mod = types.ModuleType("timm.models")
    layers_mod = types.ModuleType("timm.models.layers")
    layers_mod.DropPath = DropPath
    layers_mod.to_2tuple = to_2tuple
    layers_mod.trunc_normal_ = trunc_normal_

    sys.modules.setdefault("timm", timm_mod)
    sys.modules.setdefault("timm.models", models_mod)
    sys.modules["timm.models.layers"] = layers_mod


def _get_model(weights_path: Path = DEFAULT_WEIGHTS) -> nn.Module:
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE

    if not weights_path.exists():
        raise FileNotFoundError(
            f"Poids SwinIR introuvables : {weights_path}. Exécutez scripts/setup_modeles.sh."
        )

    _ensure_timm_shim()
    if str(SWINIR_DIR) not in sys.path:
        sys.path.insert(0, str(SWINIR_DIR))

    from models.network_swinir import SwinIR

    model = SwinIR(
        upscale=4,
        in_chans=3,
        img_size=48,
        window_size=_WINDOW_SIZE,
        img_range=1.0,
        depths=[6, 6, 6, 6, 6, 6],
        embed_dim=180,
        num_heads=[6, 6, 6, 6, 6, 6],
        mlp_ratio=2,
        upsampler="pixelshuffle",
        resi_connection="1conv",
    )

    checkpoint = torch.load(weights_path, map_location=_DEVICE, weights_only=True)
    state_dict = checkpoint.get("params") or checkpoint.get("params_ema") or checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.eval().to(_DEVICE)

    _MODEL_CACHE = model
    return _MODEL_CACHE


@torch.no_grad()
def _infer_single_padded(model: nn.Module, tensor: torch.Tensor, scale: int = 4) -> torch.Tensor:
    _, _, h_old, w_old = tensor.shape
    h_pad = (h_old // _WINDOW_SIZE + 1) * _WINDOW_SIZE - h_old
    w_pad = (w_old // _WINDOW_SIZE + 1) * _WINDOW_SIZE - w_old
    if h_pad == _WINDOW_SIZE:
        h_pad = 0
    if w_pad == _WINDOW_SIZE:
        w_pad = 0

    if h_pad > 0:
        tensor = torch.cat([tensor, torch.flip(tensor, [2])], 2)[:, :, : h_old + h_pad, :]
    if w_pad > 0:
        tensor = torch.cat([tensor, torch.flip(tensor, [3])], 3)[:, :, :, : w_old + w_pad]

    output = model(tensor)
    return output[:, :, : h_old * scale, : w_old * scale]


@torch.no_grad()
def _infer_tiled(
    model: nn.Module,
    tensor: torch.Tensor,
    scale: int = 4,
    tile_size: int = 128,
    tile_pad: int = 16,
    progress_cb: Optional[ProgressCallback] = None,
) -> torch.Tensor:
    _, _, h, w = tensor.shape
    tiles_x = max(1, (w + tile_size - 1) // tile_size)
    tiles_y = max(1, (h + tile_size - 1) // tile_size)
    total_tiles = tiles_x * tiles_y

    t0 = time.perf_counter()
    if progress_cb:
        progress_cb("processing", 0, total_tiles, 0.0)

    if total_tiles == 1:
        out = _infer_single_padded(model, tensor, scale=scale)
        if progress_cb:
            progress_cb("processing", 1, 1, time.perf_counter() - t0)
        return out

    output = tensor.new_zeros((1, 3, h * scale, w * scale))
    done_tiles = 0

    for y in range(tiles_y):
        for x in range(tiles_x):
            ofs_x = x * tile_size
            ofs_y = y * tile_size
            in_x0 = max(ofs_x - tile_pad, 0)
            in_x1 = min(ofs_x + tile_size + tile_pad, w)
            in_y0 = max(ofs_y - tile_pad, 0)
            in_y1 = min(ofs_y + tile_size + tile_pad, h)

            tile = tensor[:, :, in_y0:in_y1, in_x0:in_x1]
            out_tile = _infer_single_padded(model, tile, scale=scale)

            out_x0 = ofs_x * scale
            out_x1 = min(ofs_x + tile_size, w) * scale
            out_y0 = ofs_y * scale
            out_y1 = min(ofs_y + tile_size, h) * scale

            crop_x0 = (ofs_x - in_x0) * scale
            crop_x1 = crop_x0 + (out_x1 - out_x0)
            crop_y0 = (ofs_y - in_y0) * scale
            crop_y1 = crop_y0 + (out_y1 - out_y0)

            output[:, :, out_y0:out_y1, out_x0:out_x1] = out_tile[:, :, crop_y0:crop_y1, crop_x0:crop_x1]

            done_tiles += 1
            if progress_cb:
                progress_cb("processing", done_tiles, total_tiles, time.perf_counter() - t0)

    return output


def upscale_image_swinir(
    img: Image.Image,
    scale: int = 4,
    progress_cb: Optional[ProgressCallback] = None,
) -> Image.Image:
    if _MODEL_CACHE is None and progress_cb:
        progress_cb("loading_model", 0, 0, 0.0)
    model = _get_model()

    rgb = img.convert("RGB")
    w, h = rgb.size

    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(_DEVICE)

    out_tensor = _infer_tiled(model, tensor, scale=4, progress_cb=progress_cb)
    out_arr = out_tensor.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()
    result = Image.fromarray((out_arr * 255.0).round().astype(np.uint8))

    if scale != 4:
        result = result.resize((w * scale, h * scale), resample=Image.Resampling.LANCZOS)

    return result
