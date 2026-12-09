"""
Super-résolution x2 : une image (L x H) donne une image (2L x 2H).

Dossier attendu : <dossier du script>/pixelisation/image_output/
    image_1.png        <- originale (haute résolution)
    image_1_pxl.png    <- version pixelisée / réduite x2 (average pooling)

MODE 1 (défaut) : on utilise les paires image_X / image_X_pxl.
    L'originale doit faire 2x la taille de la _pxl ; les autres paires sont ignorées.
MODE 2 (--synth) : les fichiers _pxl sont ignorés ; les paires sont fabriquées
    à la volée à partir des originales par average pooling x2.

Usage :
    python train_sr.py --epochs 100
    python train_sr.py --epochs 100 --synth
    python train_sr.py --scale 2        (x2 est la valeur par défaut)
"""
import argparse
import random
from collections import Counter, OrderedDict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SCRIPT_DIR = Path(__file__).resolve().parent


# ----------------------------------------------------------------- données
def list_files(folder):
    originals, pixelated = {}, {}
    for p in sorted(Path(folder).iterdir()):
        if p.suffix.lower() not in EXTS:
            continue
        stem = p.stem.lower()
        if stem.endswith("_pxl"):
            pixelated[stem[:-4]] = p
        else:
            originals[stem] = p
    return originals, pixelated


def image_size(p):
    with Image.open(p) as im:      # lecture de l'en-tête seulement
        return im.size             # (largeur, hauteur)


def build_items(folder, scale, synth, patch):
    """Retourne la liste de (chemin_lr | None, chemin_hr) valides pour le facteur voulu."""
    originals, pixelated = list_files(folder)

    if synth:
        items = [(None, p) for p in originals.values()
                 if min(image_size(p)) >= patch * scale]
        skipped = len(originals) - len(items)
        if skipped:
            print(f"[!] {skipped} image(s) trop petite(s) pour un patch de {patch}px x{scale}, ignorée(s)")
        return items

    keys = sorted(set(originals) & set(pixelated))
    unpaired = len(set(originals) ^ set(pixelated))
    if unpaired:
        print(f"[!] {unpaired} image(s) sans paire ignorée(s)")
    if not keys:
        raise SystemExit("Aucune paire image_X / image_X_pxl trouvée.")

    items, ratios = [], Counter()
    for k in keys:
        wl, hl = image_size(pixelated[k])
        wh, hh = image_size(originals[k])
        ratios[round((wh / wl + hh / hl) / 2)] += 1
        ok = (abs(wh - wl * scale) <= scale and abs(hh - hl * scale) <= scale
              and min(wl, hl) >= patch)
        if ok:
            items.append((pixelated[k], originals[k]))

    print(f"Facteur x{scale} : {len(items)}/{len(keys)} paires valides")
    if not items:
        raise SystemExit(
            f"Aucune paire n'a un facteur x{scale} (rapports détectés : {dict(ratios)}).\n"
            "Si les _pxl ont la même taille que les originales, relancez avec --synth.")
    if len(items) < len(keys):
        print(f"[!] paires ignorées (facteur différent de x{scale}, tailles incohérentes "
              f"ou image plus petite que --patch) ; rapports détectés : {dict(ratios)}")
    return items


def load_np(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def to_tensor(a):
    return torch.from_numpy(a.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()


def augment(tensors):
    """Mêmes flips / rotations appliqués à toutes les images du groupe."""
    if random.random() < 0.5:
        tensors = [t.flip(2) for t in tensors]
    if random.random() < 0.5:
        tensors = [t.flip(1) for t in tensors]
    k = random.randint(0, 3)
    if k:
        tensors = [torch.rot90(t, k, (1, 2)) for t in tensors]
    return tensors


class SRDataset(Dataset):
    def __init__(self, items, scale, patch, train, repeat=1, cache=8):
        self.items, self.scale, self.patch = items, scale, patch
        self.train, self.repeat, self.cache_size = train, repeat, cache
        self._cache = OrderedDict()

    def _load(self, path):
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        arr = load_np(path)
        self._cache[path] = arr
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return arr

    def __len__(self):
        return len(self.items) * (self.repeat if self.train else 1)

    def __getitem__(self, i):
        lr_path, hr_path = self.items[i % len(self.items)]
        s, ps = self.scale, self.patch
        hr_np = self._load(hr_path)
        H, W, _ = hr_np.shape

        if lr_path is None:                       # mode synthétique
            hp = ps * s
            if self.train:
                top, left = random.randint(0, H - hp), random.randint(0, W - hp)
            else:
                top, left = (H - hp) // 2, (W - hp) // 2
            hr = to_tensor(hr_np[top:top + hp, left:left + hp])
            if self.train:
                hr, = augment([hr])
            lr = F.avg_pool2d(hr.unsqueeze(0), s).squeeze(0)   # average pooling
        else:                                     # mode paires
            lr_np = self._load(lr_path)
            h = min(lr_np.shape[0], H // s)
            w = min(lr_np.shape[1], W // s)
            if self.train:
                top, left = random.randint(0, h - ps), random.randint(0, w - ps)
            else:
                top, left = (h - ps) // 2, (w - ps) // 2
            lr = to_tensor(lr_np[top:top + ps, left:left + ps])
            hr = to_tensor(hr_np[top * s:(top + ps) * s, left * s:(left + ps) * s])
            if self.train:
                lr, hr = augment([lr, hr])
        return lr, hr


# ------------------------------------------------------------------ modèle
class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


class SRNet(nn.Module):
    """sortie = bicubique(entrée) + détails appris ; taille x scale."""
    def __init__(self, scale, c=64, n_blocks=8):
        super().__init__()
        self.scale = scale
        self.head = nn.Conv2d(3, c, 3, padding=1)
        self.body = nn.Sequential(*[ResBlock(c) for _ in range(n_blocks)])
        self.up = nn.Conv2d(c, c * scale * scale, 3, padding=1)
        self.shuffle = nn.PixelShuffle(scale)
        self.tail = nn.Conv2d(c, 3, 3, padding=1)

    def forward(self, x):
        base = F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)
        f = self.head(x)
        f = f + self.body(f)
        return base + self.tail(self.shuffle(self.up(f)))


# ------------------------------------------------------------------ outils
def psnr(a, b):
    mse = F.mse_loss(a, b, reduction="none").flatten(1).mean(1).clamp_min(1e-10)
    return (10 * torch.log10(1.0 / mse)).mean().item()


def plot_curves(train_l, val_l, val_p, base_p, path):
    ep = range(1, len(train_l) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(ep, train_l, label="train")
    ax[0].plot(ep, val_l, label="validation")
    ax[0].set(xlabel="epoch", ylabel="loss L1", title="Courbe de loss")
    ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(ep, val_p, color="green", label="modèle")
    ax[1].axhline(base_p, color="gray", ls="--", label="bicubique (référence)")
    ax[1].set(xlabel="epoch", ylabel="PSNR (dB)", title="PSNR validation")
    ax[1].legend(); ax[1].grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None,
                    help="défaut : <dossier du script>/pixelisation/image_output")
    ap.add_argument("--save_dir", default=None, help="défaut : dossier du script")
    ap.add_argument("--scale", type=int, default=2, help="facteur d'agrandissement (défaut : 2)")
    ap.add_argument("--synth", action="store_true",
                    help="ignore les _pxl et fabrique les paires par average pooling")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patch", type=int, default=48, help="taille du patch BASSE résolution")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--repeat", type=int, default=8, help="crops aléatoires par image et par epoch")
    ap.add_argument("--cache", type=int, default=8, help="nb d'images gardées en mémoire")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_dir = Path(args.data) if args.data else SCRIPT_DIR / "pixelisation" / "image_output"
    if not data_dir.is_dir():
        raise SystemExit(f"Dossier introuvable : {data_dir}\nUtilisez --data /chemin")
    save_dir = Path(args.save_dir) if args.save_dir else SCRIPT_DIR
    save_dir.mkdir(parents=True, exist_ok=True)
    print("Dossier de données :", data_dir)

    random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else \
             "mps" if torch.backends.mps.is_available() else "cpu"
    print("Device :", device)

    scale = args.scale
    items = build_items(data_dir, scale, args.synth, args.patch)
    if len(items) < 2:
        raise SystemExit("Pas assez d'images valides (minimum 2).")
    random.shuffle(items)
    n_val = max(1, int(len(items) * args.val_ratio))
    val_items, train_items = items[:n_val], items[n_val:]
    print(f"{len(train_items)} images train / {len(val_items)} images val | facteur x{scale}")

    train_ds = SRDataset(train_items, scale, args.patch, True, args.repeat, args.cache)
    val_ds = SRDataset(val_items, scale, args.patch, False, 1, args.cache)
    train_dl = DataLoader(train_ds, args.batch, shuffle=True, num_workers=args.workers,
                          drop_last=len(train_ds) >= args.batch)
    val_dl = DataLoader(val_ds, args.batch, num_workers=args.workers)

    model = SRNet(scale, args.channels, args.blocks).to(device)
    print(f"Paramètres : {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=1e-6)
    loss_fn = nn.L1Loss()

    # PSNR de référence : simple agrandissement bicubique (ce que le modèle doit battre)
    with torch.no_grad():
        bp, bn = 0.0, 0
        for x, y in val_dl:
            up = F.interpolate(x, scale_factor=scale, mode="bicubic", align_corners=False)
            bp += psnr(up.clamp(0, 1), y) * x.size(0); bn += x.size(0)
        base_psnr = bp / bn
    print(f"PSNR bicubique de référence : {base_psnr:.2f} dB\n")

    train_hist, val_hist, psnr_hist = [], [], []
    best = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * x.size(0); n += x.size(0)
        sched.step()
        train_hist.append(tot / n)

        model.eval()
        vt, vp, vn = 0.0, 0.0, 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                out = model(x)
                vt += loss_fn(out, y).item() * x.size(0)
                vp += psnr(out.clamp(0, 1), y) * x.size(0)
                vn += x.size(0)
        val_hist.append(vt / vn); psnr_hist.append(vp / vn)

        ckpt = {"state_dict": model.state_dict(), "scale": scale,
                "channels": args.channels, "blocks": args.blocks, "psnr": psnr_hist[-1]}
        if psnr_hist[-1] > best:
            best = psnr_hist[-1]
            torch.save(ckpt, save_dir / "best_sr.pth")

        print(f"Epoch {epoch:3d}/{args.epochs} | train {train_hist[-1]:.5f} | "
              f"val {val_hist[-1]:.5f} | PSNR {psnr_hist[-1]:.2f} dB "
              f"({psnr_hist[-1] - base_psnr:+.2f} vs bicubique)"
              f"{' *' if psnr_hist[-1] == best else ''}")
        plot_curves(train_hist, val_hist, psnr_hist, base_psnr, save_dir / "loss_curve_sr.png")

    torch.save(ckpt, save_dir / "last_sr.pth")
    print(f"\nTerminé. Meilleur PSNR : {best:.2f} dB ({best - base_psnr:+.2f} dB vs bicubique)")
    print(f"Fichiers dans {save_dir} : best_sr.pth, last_sr.pth, loss_curve_sr.png")


if __name__ == "__main__":
    main()
