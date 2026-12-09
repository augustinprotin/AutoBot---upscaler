"""
V1 : restauration / amélioration d'images pixelisées (average pooling).

Dossier attendu (image_output/) :
    image_1.png        <- originale
    image_1_pxl.png    <- version pixelisée
    ...
La casse est ignorée (image_X / Image_X_pxl), l'extension peut varier.

Si l'image pixelisée a une taille différente de l'originale (version réduite),
elle est d'abord agrandie en bicubique à la taille de l'originale : le réseau
travaille donc toujours à résolution égale et apprend le "résiduel" manquant.

Usage :
    python train_sr.py --epochs 100
(cherche <dossier du script>/pixelisation/image_output)
"""
import argparse
import random
import re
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


# ----------------------------------------------------------------- données
def find_pairs(folder):
    """Associe image_X <-> image_X_pxl (insensible à la casse)."""
    originals, pixelated = {}, {}
    for p in sorted(Path(folder).iterdir()):
        if p.suffix.lower() not in EXTS:
            continue
        stem = p.stem.lower()
        if stem.endswith("_pxl"):
            pixelated[stem[:-4]] = p
        else:
            originals[stem] = p
    keys = sorted(set(originals) & set(pixelated))
    missing = (set(originals) ^ set(pixelated))
    if missing:
        print(f"[!] {len(missing)} image(s) sans paire ignorée(s)")
    return [(pixelated[k], originals[k]) for k in keys]


def load_pair(pxl_path, org_path):
    org = Image.open(org_path).convert("RGB")
    pxl = Image.open(pxl_path).convert("RGB")
    if pxl.size != org.size:
        pxl = pxl.resize(org.size, Image.BICUBIC)
    return pxl, org


def to_tensor(img):
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)


class PairDataset(Dataset):
    def __init__(self, pairs, patch=128, train=True, align=1, repeat=1):
        self.pairs, self.patch, self.train = pairs, patch, train
        self.align, self.repeat = align, repeat
        # on charge tout en mémoire (OK pour une base de taille raisonnable)
        self.data = [load_pair(p, o) for p, o in pairs]

    def __len__(self):
        return len(self.data) * (self.repeat if self.train else 1)

    def __getitem__(self, i):
        pxl, org = self.data[i % len(self.data)]
        x, y = to_tensor(pxl), to_tensor(org)
        _, h, w = y.shape
        ps = self.patch

        # padding si l'image est plus petite que le patch
        if h < ps or w < ps:
            ph, pw = max(0, ps - h), max(0, ps - w)
            x = F.pad(x, (0, pw, 0, ph), mode="reflect" if min(h, w) > 1 else "replicate")
            y = F.pad(y, (0, pw, 0, ph), mode="reflect" if min(h, w) > 1 else "replicate")
            _, h, w = y.shape

        if self.train:
            a = self.align  # aligner le crop sur la grille des blocs pixelisés
            top = random.randint(0, (h - ps) // a) * a
            left = random.randint(0, (w - ps) // a) * a
        else:  # validation : recadrage central déterministe
            top, left = (h - ps) // 2, (w - ps) // 2
        x = x[:, top:top + ps, left:left + ps]
        y = y[:, top:top + ps, left:left + ps]

        if self.train:  # data augmentation
            if random.random() < 0.5:
                x, y = x.flip(2), y.flip(2)          # flip horizontal
            if random.random() < 0.5:
                x, y = x.flip(1), y.flip(1)          # flip vertical
            k = random.randint(0, 3)                 # rotation 0/90/180/270
            if k:
                x, y = torch.rot90(x, k, (1, 2)), torch.rot90(y, k, (1, 2))
        return x, y


# ------------------------------------------------------------------ modèle
class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


class RestoreNet(nn.Module):
    """Sortie = entrée + correction apprise (learning résiduel)."""
    def __init__(self, c=64, n_blocks=8):
        super().__init__()
        self.head = nn.Conv2d(3, c, 3, padding=1)
        self.body = nn.Sequential(*[ResBlock(c) for _ in range(n_blocks)])
        self.tail = nn.Conv2d(c, 3, 3, padding=1)

    def forward(self, x):
        f = self.head(x)
        f = f + self.body(f)
        return (x + self.tail(f)).clamp(0, 1)


# ------------------------------------------------------------------ outils
def psnr(a, b):
    mse = F.mse_loss(a, b, reduction="none").flatten(1).mean(1).clamp_min(1e-10)
    return (10 * torch.log10(1.0 / mse)).mean().item()


def plot_curves(train_l, val_l, val_p, path):
    ep = range(1, len(train_l) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(ep, train_l, label="train")
    ax[0].plot(ep, val_l, label="validation")
    ax[0].set(xlabel="epoch", ylabel="loss L1", title="Courbe de loss")
    ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(ep, val_p, color="green")
    ax[1].set(xlabel="epoch", ylabel="PSNR (dB)", title="PSNR validation")
    ax[1].grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None,
                    help="dossier des images (défaut : <dossier du script>/pixelisation/image_output)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--align", type=int, default=1,
                    help="taille des blocs de pixelisation (aligne les crops)")
    ap.add_argument("--repeat", type=int, default=4,
                    help="nb de crops aléatoires par image et par epoch")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # dossier de données : relatif au fichier .py, pas au dossier d'exécution
    script_dir = Path(__file__).resolve().parent
    data_dir = Path(args.data) if args.data else script_dir / "pixelisation" / "image_output"
    if not data_dir.is_dir():
        raise SystemExit(f"Dossier introuvable : {data_dir}\n"
                         "Créez-le ou indiquez-en un autre avec --data /chemin")
    print("Dossier de données :", data_dir)

    random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else \
             "mps" if torch.backends.mps.is_available() else "cpu"
    print("Device :", device)

    pairs = find_pairs(data_dir)
    if len(pairs) < 2:
        raise SystemExit(f"Pas assez de paires trouvées dans '{args.data}'")
    random.shuffle(pairs)
    n_val = max(1, int(len(pairs) * args.val_ratio))
    val_pairs, train_pairs = pairs[:n_val], pairs[n_val:]
    print(f"{len(train_pairs)} paires train / {len(val_pairs)} paires val")

    train_ds = PairDataset(train_pairs, args.patch, True, args.align, args.repeat)
    val_ds = PairDataset(val_pairs, args.patch, False)
    train_dl = DataLoader(train_ds, args.batch, shuffle=True,
                          num_workers=args.workers, drop_last=len(train_ds) >= args.batch)
    val_dl = DataLoader(val_ds, args.batch, num_workers=args.workers)

    model = RestoreNet(args.channels, args.blocks).to(device)
    print(f"Paramètres : {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=1e-6)
    loss_fn = nn.L1Loss()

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
                vp += psnr(out, y) * x.size(0)
                vn += x.size(0)
        val_hist.append(vt / vn); psnr_hist.append(vp / vn)

        if psnr_hist[-1] > best:
            best = psnr_hist[-1]
            torch.save(model.state_dict(), "best_model.pth")

        print(f"Epoch {epoch:3d}/{args.epochs} | train {train_hist[-1]:.5f} | "
              f"val {val_hist[-1]:.5f} | PSNR {psnr_hist[-1]:.2f} dB"
              f"{' *' if psnr_hist[-1] == best else ''}")
        plot_curves(train_hist, val_hist, psnr_hist, "loss_curve.png")  # mise à jour live

    torch.save(model.state_dict(), "last_model.pth")
    print(f"\nTerminé. Meilleur PSNR val : {best:.2f} dB -> best_model.pth")
    print("Courbe sauvegardée : loss_curve.png")


if __name__ == "__main__":
    main()