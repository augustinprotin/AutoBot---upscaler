import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = ROOT_DIR / "third_party" / "Real-ESRGAN" / "weights" / "RealESRGAN_x4plus.pth"

_MODEL_CACHE: Optional[nn.Module] = None
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ProgressCallback = Callable[[str, int, int, float], None]


class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        scale: int = 4,
        num_feat: int = 64,
        num_block: int = 23,
        num_grow_ch: int = 32,
    ):
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


def _get_model(weights_path: Path = DEFAULT_WEIGHTS) -> nn.Module:
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE

    if not weights_path.exists():
        raise FileNotFoundError(
            f"Poids Real-ESRGAN introuvables : {weights_path}. Exécutez scripts/setup_modeles.sh."
        )

    model = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=23, num_grow_ch=32)
    checkpoint = torch.load(weights_path, map_location=_DEVICE, weights_only=True)
    state_dict = checkpoint.get("params_ema") or checkpoint.get("params") or checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.eval().to(_DEVICE)

    _MODEL_CACHE = model
    return _MODEL_CACHE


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
        out = model(tensor)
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
            out_tile = model(tile)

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


def upscale_image_realesrgan(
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
