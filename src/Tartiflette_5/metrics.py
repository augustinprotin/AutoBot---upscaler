from __future__ import annotations

from typing import Dict, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

try:
    from torchmetrics.functional.image import structural_similarity_index_measure as _tm_ssim
    _HAS_TM = True
except ImportError:
    _HAS_TM = False

try:
    from skimage.metrics import structural_similarity as _sk_ssim
except ImportError:
    _sk_ssim = None

ImageLike = Union[Image.Image, np.ndarray, torch.Tensor]


def pil_to_tensor01(img: Image.Image) -> torch.Tensor:
    """Convertit une image PIL en tenseur (1, C, H, W) float32 dans [0, 1]."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def tensor01_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convertit un tenseur (1, C, H, W) ou (C, H, W) dans [0, 1] en image PIL RGB."""
    t = tensor.detach().float().clamp(0.0, 1.0).cpu()
    if t.ndim == 4:
        t = t[0]
    arr = (t.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _to_numpy01(img: ImageLike) -> np.ndarray:
    """Normalise une image PIL, numpy ou torch en tableau float32 [0, 1]."""
    if isinstance(img, Image.Image):
        return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    if isinstance(img, torch.Tensor):
        t = img.detach().float().clamp(0.0, 1.0).cpu()
        if t.ndim == 4:
            t = t[0]
        if t.ndim == 3 and t.shape[0] in (1, 3):
            t = t.permute(1, 2, 0)
        arr = t.numpy()
    else:
        arr = np.asarray(img, dtype=np.float32)

    if arr.max() > 1.5:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _ensure_batch_chw(img: torch.Tensor) -> torch.Tensor:
    """Convertit (C, H, W) en (1, C, H, W) si besoin et borne sur [0, 1]."""
    img = img.detach().float().clamp(0.0, 1.0)
    if img.ndim == 3:
        img = img.unsqueeze(0)
    if img.ndim != 4:
        raise ValueError(f"Tenseur attendu en 3D ou 4D, reçu forme {tuple(img.shape)}")
    return img


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Calcule le PSNR moyen (en dB) entre l'image prédite et la cible [0, 1].
    Plus le score est élevé, plus l'erreur moyenne aux pixels est faible.
    """
    pred = _ensure_batch_chw(pred)
    target = _ensure_batch_chw(target).to(pred.device)

    mse = F.mse_loss(pred, target, reduction="none").flatten(1).mean(dim=1)
    mse = mse.clamp_min(1e-10)
    scores = 10.0 * torch.log10(1.0 / mse)
    return float(scores.mean().item())


def ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Calcule le SSIM moyen entre l'image prédite et la cible [0, 1].
    1.0 = identique. Utilise torchmetrics si disponible, sinon scikit-image.
    """
    pred = _ensure_batch_chw(pred)
    target = _ensure_batch_chw(target).to(pred.device)

    if _HAS_TM:
        return float(_tm_ssim(pred, target, data_range=1.0).item())
    if _sk_ssim is None:
        raise RuntimeError("Le SSIM nécessite torchmetrics ou scikit-image.")

    pred_np = pred.cpu().numpy()
    target_np = target.cpu().numpy()
    values = []

    for i in range(pred_np.shape[0]):
        p_hwc = np.moveaxis(pred_np[i], 0, -1)
        t_hwc = np.moveaxis(target_np[i], 0, -1)
        h, w = p_hwc.shape[:2]
        win_size = min(7, h, w)
        if win_size % 2 == 0:
            win_size -= 1
        if win_size < 3:
            raise ValueError("Image trop petite pour calculer le SSIM.")

        values.append(
            _sk_ssim(
                p_hwc,
                t_hwc,
                data_range=1.0,
                win_size=win_size,
                channel_axis=-1,
            )
        )

    return float(np.mean(values))


def blockiness_score(img: ImageLike, block_size: int = 8) -> float:
    """
    Mesure l'intensité de la grille de blocs de taille `block_size`.
    - ~1.0 : pas de saut particulier aux frontières de blocs.
    - > 1.0 : frontières de blocs marquées (plus le chiffre est haut, plus c'est pixélisé).
    """
    if block_size < 2:
        raise ValueError("block_size doit être >= 2.")

    arr = _to_numpy01(img)
    if arr.ndim == 3:
        arr = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    elif arr.ndim != 2:
        raise ValueError(f"Image attendue en 2D ou 3D, reçu forme {arr.shape}")

    h, w = arr.shape
    if h < block_size * 2 or w < block_size * 2:
        return 0.0

    dv = np.abs(arr[1:, :] - arr[:-1, :])
    dh = np.abs(arr[:, 1:] - arr[:, :-1])

    v_borders = np.arange(block_size - 1, h - 1, block_size)
    h_borders = np.arange(block_size - 1, w - 1, block_size)
    if len(v_borders) == 0 or len(h_borders) == 0:
        return 0.0

    v_mask = np.ones(h - 1, dtype=bool)
    v_mask[v_borders] = False
    h_mask = np.ones(w - 1, dtype=bool)
    h_mask[h_borders] = False

    if not v_mask.any() or not h_mask.any():
        return 0.0

    ratio_v = float(dv[v_borders, :].mean()) / max(float(dv[v_mask, :].mean()), 1e-8)
    ratio_h = float(dh[:, h_borders].mean()) / max(float(dh[:, h_mask].mean()), 1e-8)
    return 0.5 * (ratio_v + ratio_h)


def evaluate_prediction(
    pred: ImageLike,
    target: ImageLike | None = None,
    block_size: int = 8,
) -> Dict[str, float]:
    """
    Calcule les métriques disponibles pour une image prédite :
    - `blockiness` : toujours calculé (plus bas = moins de blocs)
    - `psnr` et `ssim` : calculés si `target` (image de référence) est fourni
    """
    metrics: Dict[str, float] = {
        "blockiness": blockiness_score(pred, block_size=block_size),
    }

    if target is not None:
        pred_t = pred if isinstance(pred, torch.Tensor) else torch.from_numpy(_to_numpy01(pred)).permute(2, 0, 1).unsqueeze(0)
        target_t = target if isinstance(target, torch.Tensor) else torch.from_numpy(_to_numpy01(target)).permute(2, 0, 1).unsqueeze(0)

        # Si les tailles diffèrent (ex. bicubique ou modèle ×4 face à une référence), on aligne à la taille cible
        pred_4d = _ensure_batch_chw(pred_t)
        target_4d = _ensure_batch_chw(target_t).to(pred_4d.device)
        if pred_4d.shape[-2:] != target_4d.shape[-2:]:
            pred_4d = F.interpolate(pred_4d, size=target_4d.shape[-2:], mode="bicubic", align_corners=False).clamp(0.0, 1.0)

        metrics["psnr"] = psnr(pred_4d, target_4d)
        metrics["ssim"] = ssim(pred_4d, target_4d)

    return metrics