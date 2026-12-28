from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

try:
    from torchmetrics.functional.image import (
        structural_similarity_index_measure as _tm_ssim,
    )

    _HAS_TM = True
except ImportError:
    _HAS_TM = False
    _tm_ssim = None

try:
    from skimage.metrics import structural_similarity as _sk_ssim

    _HAS_SKIMAGE = True
except ImportError:
    _HAS_SKIMAGE = False
    _sk_ssim = None

try:
    import lpips as _lpips_pkg

    _HAS_LPIPS = True
except ImportError:
    _HAS_LPIPS = False
    _lpips_pkg = None

_LPIPS_MODEL = None

ImageLike = Union[Image.Image, np.ndarray, torch.Tensor]


# ---------------------------------------------------------------------------
# Conversions & helpers
# ---------------------------------------------------------------------------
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
    """Normalise une image PIL, numpy ou torch en tableau float32 [0, 1] (H, W, C) ou (H, W)."""
    if isinstance(img, Image.Image):
        return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    if isinstance(img, torch.Tensor):
        t = img.detach().float().cpu()
        if t.ndim == 4:
            t = t[0]
        if t.ndim == 3 and t.shape[0] in (1, 3) and t.shape[-1] not in (1, 3):
            t = t.permute(1, 2, 0)
        arr = t.numpy()
    else:
        arr = np.asarray(img, dtype=np.float32)

    if arr.size > 0 and float(arr.max()) > 1.5:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)


def _to_luma01(img: ImageLike) -> np.ndarray:
    """Convertit n'importe quelle image en luminance 2D float32 dans [0, 1]."""
    arr = _to_numpy01(img)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            return arr[..., 0]
        return (
            0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        ).astype(np.float32)
    raise ValueError(f"Image attendue en 2D ou 3D, reçu forme {arr.shape}")


def _to_tensor_4d(img: ImageLike) -> torch.Tensor:
    """Convertit PIL, numpy ou torch en tenseur (N, C, H, W) float32 dans [0, 1]."""
    if isinstance(img, torch.Tensor):
        t = img.detach().float()
        if t.numel() > 0 and float(t.max().item()) > 1.5:
            t = t / 255.0
        t = t.clamp(0.0, 1.0)
        if t.ndim == 2:
            return t.unsqueeze(0).unsqueeze(0)
        if t.ndim == 3:
            if t.shape[0] in (1, 3):
                return t.unsqueeze(0)
            return t.permute(2, 0, 1).unsqueeze(0)
        if t.ndim == 4:
            return t
        raise ValueError(f"Tenseur attendu en 2D/3D/4D, reçu forme {tuple(t.shape)}")

    arr = _to_numpy01(img)
    if arr.ndim == 2:
        return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    if arr.ndim == 3:
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    raise ValueError(f"Tableau attendu en 2D ou 3D, reçu forme {arr.shape}")


def _ensure_batch_chw(img: torch.Tensor) -> torch.Tensor:
    """Convertit (C, H, W) en (1, C, H, W) si besoin et borne sur [0, 1]."""
    return _to_tensor_4d(img)


def _align_pair(pred: ImageLike, target: ImageLike) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convertit pred et target en (1, C, H, W) [0, 1] et aligne la résolution sur target."""
    p = _to_tensor_4d(pred)
    t = _to_tensor_4d(target).to(p.device)

    if p.shape[1] != t.shape[1]:
        if p.shape[1] == 1 and t.shape[1] == 3:
            p = p.repeat(1, 3, 1, 1)
        elif t.shape[1] == 1 and p.shape[1] == 3:
            t = t.repeat(1, 3, 1, 1)

    if p.shape[-2:] != t.shape[-2:]:
        p = F.interpolate(
            p, size=t.shape[-2:], mode="bicubic", align_corners=False
        ).clamp(0.0, 1.0)
    return p, t


# ---------------------------------------------------------------------------
# Métriques avec référence (Full-Reference)
# ---------------------------------------------------------------------------
def mae(pred: ImageLike, target: ImageLike) -> float:
    """Erreur absolue moyenne (L1) sur [0, 1]. Plus bas = meilleur."""
    p, t = _align_pair(pred, target)
    return float(F.l1_loss(p, t).item())


def psnr(pred: ImageLike, target: ImageLike) -> float:
    """
    Calcule le PSNR moyen (en dB) entre l'image prédite et la cible [0, 1].
    Plus le score est élevé, plus l'erreur moyenne aux pixels est faible.
    """
    p, t = _align_pair(pred, target)
    mse = F.mse_loss(p, t, reduction="none").flatten(1).mean(dim=1)
    mse = mse.clamp_min(1e-10)
    scores = 10.0 * torch.log10(1.0 / mse)
    return float(scores.mean().item())


def _gaussian_window_2d(
    win_size: int, sigma: float, channels: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    coords = torch.arange(win_size, device=device, dtype=dtype) - (win_size - 1) / 2.0
    g1d = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    return g2d.unsqueeze(0).unsqueeze(0).expand(channels, 1, win_size, win_size).contiguous()


def _torch_ssim(
    pred: torch.Tensor, target: torch.Tensor, win_size: int = 11, sigma: float = 1.5
) -> float:
    """Implémentation pure PyTorch du SSIM (Wang et al. 2004), sans dépendance externe."""
    _, c, h, w = pred.shape
    ws = min(win_size, h, w)
    if ws % 2 == 0:
        ws -= 1
    if ws < 3:
        raise ValueError("Image trop petite pour calculer le SSIM (minimum 3x3).")

    kernel = _gaussian_window_2d(ws, sigma, c, pred.device, pred.dtype)
    pad = ws // 2

    # Padding reflect pour correspondre au comportement standard sur les bords
    p_pad = F.pad(pred, (pad, pad, pad, pad), mode="reflect")
    t_pad = F.pad(target, (pad, pad, pad, pad), mode="reflect")

    mu_x = F.conv2d(p_pad, kernel, groups=c)
    mu_y = F.conv2d(t_pad, kernel, groups=c)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv2d(p_pad * p_pad, kernel, groups=c) - mu_x2
    sigma_y2 = F.conv2d(t_pad * t_pad, kernel, groups=c) - mu_y2
    sigma_xy = F.conv2d(p_pad * t_pad, kernel, groups=c) - mu_xy

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    ssim_map = num / den.clamp_min(1e-12)
    return float(ssim_map.mean().item())


def ssim(pred: ImageLike, target: ImageLike) -> float:
    """
    Calcule le SSIM moyen entre l'image prédite et la cible [0, 1].
    1.0 = identique. Utilise torchmetrics si dispo, sinon scikit-image,
    sinon une implémentation pure PyTorch (Wang et al. 2004).
    """
    p, t = _align_pair(pred, target)

    if _HAS_TM and _tm_ssim is not None:
        return float(_tm_ssim(p, t, data_range=1.0).item())

    if _HAS_SKIMAGE and _sk_ssim is not None:
        pred_np = p.cpu().numpy()
        target_np = t.cpu().numpy()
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

    return _torch_ssim(p, t)


def gradient_similarity(pred: ImageLike, target: ImageLike) -> float:
    """
    Similarité cosinus des amplitudes de gradient Sobel entre prédiction et référence.
    Dans [0, 1] : 1.0 = contours parfaitement alignés et préservés.
    """
    p_t, t_t = _align_pair(pred, target)
    p_luma = _to_luma01(p_t)
    t_luma = _to_luma01(t_t)

    gp = _sobel_magnitude(p_luma).ravel()
    gt = _sobel_magnitude(t_luma).ravel()

    denom = float(np.linalg.norm(gp) * np.linalg.norm(gt))
    if denom < 1e-12:
        return 1.0 if float(np.linalg.norm(gp - gt)) < 1e-12 else 0.0
    return float(np.clip(np.dot(gp, gt) / denom, 0.0, 1.0))


def sharpness_ratio(pred: ImageLike, target: ImageLike) -> float:
    """
    Rapport de netteté Tenengrad : tenengrad(pred) / tenengrad(target).
    - < 1.0 : résultat plus flou que la référence
    - ≈ 1.0 : niveau de netteté fidèle à la référence
    - > 1.0 : sur-accentuation / textures synthétisées (ex. GAN)
    """
    p_t, t_t = _align_pair(pred, target)
    s_pred = tenengrad(p_t)
    s_target = tenengrad(t_t)
    if s_target < 1e-10:
        return 1.0
    return float(s_pred / s_target)


def lpips_score(pred: ImageLike, target: ImageLike) -> Optional[float]:
    """
    Distance perceptuelle LPIPS (si le package `lpips` est installé).
    Plus bas = plus proche perceptuellement (0.0 = identique).
    """
    global _LPIPS_MODEL
    if not _HAS_LPIPS or _lpips_pkg is None:
        return None
    p, t = _align_pair(pred, target)
    if _LPIPS_MODEL is None:
        _LPIPS_MODEL = _lpips_pkg.LPIPS(net="alex").eval()
    device = next(_LPIPS_MODEL.parameters()).device
    with torch.no_grad():
        val = _LPIPS_MODEL(p.to(device) * 2.0 - 1.0, t.to(device) * 2.0 - 1.0)
    return float(val.mean().item())


# ---------------------------------------------------------------------------
# Métriques de flou / netteté (No-Reference)
# ---------------------------------------------------------------------------
def _sobel_magnitude(luma: np.ndarray) -> np.ndarray:
    """Amplitude du gradient de Sobel sur une image luminance 2D [0, 1]."""
    if luma.shape[0] < 3 or luma.shape[1] < 3:
        return np.zeros_like(luma, dtype=np.float32)

    p = np.pad(luma, 1, mode="edge")
    gx = (
        -p[:-2, :-2]
        + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2]
        + 2.0 * p[1:-1, 2:]
        - p[2:, :-2]
        + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2]
        - 2.0 * p[:-2, 1:-1]
        - p[:-2, 2:]
        + p[2:, :-2]
        + 2.0 * p[2:, 1:-1]
        + p[2:, 2:]
    )
    return np.hypot(gx, gy).astype(np.float32)


def laplacian_variance(img: ImageLike) -> float:
    """
    Variance du filtre Laplacien (sur luminance [0, 255]).
    Plus la valeur est élevée, plus l'image est nette (moins floue).
    """
    luma = _to_luma01(img) * 255.0
    if luma.shape[0] < 3 or luma.shape[1] < 3:
        return 0.0
    lap = (
        luma[:-2, 1:-1]
        + luma[2:, 1:-1]
        + luma[1:-1, :-2]
        + luma[1:-1, 2:]
        - 4.0 * luma[1:-1, 1:-1]
    )
    return float(np.var(lap))


def tenengrad(img: ImageLike) -> float:
    """
    Énergie moyenne du gradient de Sobel (Tenengrad, sur luminance [0, 255]).
    Robuste au bruit pour quantifier la netteté des contours. Plus haut = plus net.
    """
    luma = _to_luma01(img) * 255.0
    mag = _sobel_magnitude(luma)
    return float(np.mean(mag * mag))


def high_freq_ratio(img: ImageLike, cutoff: float = 0.25) -> float:
    """
    Proportion d'énergie spectrale 2D (FFT) située au-delà du rayon `cutoff` (en [0, 1]).
    Plus la valeur est élevée, plus l'image contient de détails haute fréquence.
    """
    luma = _to_luma01(img)
    h, w = luma.shape
    if h < 4 or w < 4:
        return 0.0

    centered = luma - float(luma.mean())
    fft2 = np.fft.fftshift(np.fft.fft2(centered))
    power = np.abs(fft2) ** 2
    total = float(power.sum())
    if total < 1e-12:
        return 0.0

    fy = np.fft.fftshift(np.fft.fftfreq(h))
    fx = np.fft.fftshift(np.fft.fftfreq(w))
    radius = np.hypot(fy[:, None], fx[None, :])
    # Rayon maximal de Nyquist = 0.5 sur chaque axe
    hf_mask = radius >= (cutoff * 0.5)
    return float(power[hf_mask].sum() / total)


def _box_blur_1d(arr: np.ndarray, axis: int, k: int = 9) -> np.ndarray:
    """Filtre moyenneur 1D rapide par somme cumulée (utilisé pour Crete et al. 2007)."""
    pad = k // 2
    if axis == 0:
        padded = np.pad(arr, ((pad, pad), (0, 0)), mode="edge")
        csum = np.cumsum(np.pad(padded, ((1, 0), (0, 0)), mode="constant"), axis=0)
        return (csum[k:, :] - csum[:-k, :]) / float(k)
    padded = np.pad(arr, ((0, 0), (pad, pad)), mode="edge")
    csum = np.cumsum(np.pad(padded, ((0, 0), (1, 0)), mode="constant"), axis=1)
    return (csum[:, k:] - csum[:, :-k]) / float(k)


def blur_score(img: ImageLike, kernel_size: int = 9) -> float:
    """
    Indice de flou sans référence (Crete et al., 2007) normalisé dans [0, 1].
    Principe : on compare la perte de variations locales après un léger re-floutage.
    - Proche de 0.0 : image nette (beaucoup de perte quand on la refloute).
    - Proche de 1.0 : image très floue (peu de différence après re-floutage).
    """
    luma = _to_luma01(img)
    h, w = luma.shape
    if h < kernel_size or w < kernel_size:
        return 0.0

    b_ver = _box_blur_1d(luma, axis=0, k=kernel_size)
    b_hor = _box_blur_1d(luma, axis=1, k=kernel_size)

    d_f_ver = np.abs(luma[1:, :] - luma[:-1, :])
    d_f_hor = np.abs(luma[:, 1:] - luma[:, :-1])

    d_b_ver = np.abs(b_ver[1:, :] - b_ver[:-1, :])
    d_b_hor = np.abs(b_hor[:, 1:] - b_hor[:, :-1])

    t_ver = np.maximum(0.0, d_f_ver - d_b_ver)
    t_hor = np.maximum(0.0, d_f_hor - d_b_hor)

    s_f_ver = float(d_f_ver.sum())
    s_f_hor = float(d_f_hor.sum())
    s_v_ver = float(t_ver.sum())
    s_v_hor = float(t_hor.sum())

    b_f_ver = (s_f_ver - s_v_ver) / max(s_f_ver, 1e-8)
    b_f_hor = (s_f_hor - s_v_hor) / max(s_f_hor, 1e-8)

    return float(np.clip(max(b_f_ver, b_f_hor), 0.0, 1.0))


# ---------------------------------------------------------------------------
# Métriques de pixélisation / blocs (No-Reference)
# ---------------------------------------------------------------------------
def blockiness_score(img: ImageLike, block_size: int = 8) -> float:
    """
    Mesure l'intensité de la grille de blocs de taille `block_size`.
    - ~1.0 : pas de saut particulier aux frontières de blocs.
    - > 1.0 : frontières de blocs marquées (plus le chiffre est haut, plus c'est pixélisé).
    """
    if block_size < 2:
        raise ValueError("block_size doit être >= 2.")

    arr = _to_luma01(img)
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
    return float(0.5 * (ratio_v + ratio_h))


def pixelation_index(
    img: ImageLike, candidate_blocks: Iterable[int] = (2, 4, 8, 16)
) -> Dict[str, float]:
    """
    Évalue l'effet de blocs sur plusieurs tailles de grille candidates et retourne
    le score maximal observé ainsi que la taille de bloc dominante.
    """
    best_score = 0.0
    best_block = 0
    for b in candidate_blocks:
        sc = blockiness_score(img, block_size=b)
        if sc > best_score:
            best_score = sc
            best_block = b
    return {
        "max_blockiness": float(best_score),
        "dominant_block_size": float(best_block),
    }


# ---------------------------------------------------------------------------
# Dégradations synthétiques reproductibles (pour tests & benchmarks)
# ---------------------------------------------------------------------------
def apply_gaussian_blur(img: Image.Image, sigma: float) -> Image.Image:
    """Applique un flou gaussien d'écart-type `sigma` (pixels) à une image PIL."""
    rgb = img.convert("RGB")
    if sigma <= 0.0:
        return rgb.copy()
    return rgb.filter(ImageFilter.GaussianBlur(radius=float(sigma)))


def apply_motion_blur(img: Image.Image, kernel_size: int = 9) -> Image.Image:
    """Applique un flou de mouvement horizontal de longueur `kernel_size` pixels."""
    rgb = img.convert("RGB")
    if kernel_size <= 1:
        return rgb.copy()
    arr = np.asarray(rgb, dtype=np.float32)
    out = np.empty_like(arr)
    for c in range(3):
        out[..., c] = _box_blur_1d(arr[..., c], axis=1, k=kernel_size)
    return Image.fromarray(np.clip(out, 0, 255).round().astype(np.uint8), mode="RGB")


# ---------------------------------------------------------------------------
# Évaluation complète (une image ou paire prédiction / référence)
# ---------------------------------------------------------------------------
def evaluate_single(img: ImageLike, block_size: int = 8) -> Dict[str, float]:
    """Calcule toutes les métriques sans référence sur une image."""
    bs = max(2, int(block_size))
    return {
        "blur_score": round(blur_score(img), 4),
        "laplacian_var": round(laplacian_variance(img), 2),
        "tenengrad": round(tenengrad(img), 2),
        "high_freq_ratio": round(high_freq_ratio(img), 4),
        "blockiness": round(blockiness_score(img, block_size=bs), 4),
    }


def evaluate_prediction(
    pred: ImageLike,
    target: Optional[ImageLike] = None,
    block_size: int = 8,
    input_img: Optional[ImageLike] = None,
) -> Dict[str, Any]:
    """
    Calcule l'ensemble des métriques quantitatives pour une image prédite :
    - Sans référence (toujours calculées) :
        `blur_score` (↓ net), `laplacian_var` (↑ net), `tenengrad` (↑ net),
        `high_freq_ratio` (↑ détails), `blockiness` (↓ blocs)
    - Avec référence (si `target` est fourni) :
        `psnr` (dB, ↑), `ssim` (↑), `mae` (↓), `gradient_similarity` (↑),
        `sharpness_ratio` (≈1.0), et `lpips` (↓, si installé)
    - Comparaison à l'entrée (si `input_img` est fourni) :
        `input_blur_score`, `blur_reduction`, `tenengrad_gain`,
        `input_blockiness`, `blockiness_reduction`
    """
    bs = max(2, int(block_size))
    metrics: Dict[str, Any] = evaluate_single(pred, block_size=bs)

    if input_img is not None:
        in_m = evaluate_single(input_img, block_size=bs)
        metrics["input_blur_score"] = in_m["blur_score"]
        metrics["input_tenengrad"] = in_m["tenengrad"]
        metrics["input_laplacian_var"] = in_m["laplacian_var"]
        metrics["input_blockiness"] = in_m["blockiness"]
        metrics["blur_reduction"] = round(in_m["blur_score"] - metrics["blur_score"], 4)
        metrics["tenengrad_gain"] = round(
            metrics["tenengrad"] / max(in_m["tenengrad"], 1e-6), 3
        )
        metrics["blockiness_reduction"] = round(
            in_m["blockiness"] - metrics["blockiness"], 4
        )

    if target is not None:
        p4, t4 = _align_pair(pred, target)
        metrics["psnr"] = round(psnr(p4, t4), 3)
        metrics["ssim"] = round(ssim(p4, t4), 4)
        metrics["mae"] = round(mae(p4, t4), 5)
        metrics["gradient_similarity"] = round(gradient_similarity(p4, t4), 4)
        metrics["sharpness_ratio"] = round(sharpness_ratio(p4, t4), 4)
        lp = lpips_score(p4, t4)
        if lp is not None:
            metrics["lpips"] = round(lp, 4)

    return metrics


def available_backends() -> Dict[str, bool]:
    """Indique les backends optionnels disponibles dans l'environnement."""
    return {
        "torchmetrics": _HAS_TM,
        "skimage": _HAS_SKIMAGE,
        "lpips": _HAS_LPIPS,
        "pure_torch_ssim": True,
    }
