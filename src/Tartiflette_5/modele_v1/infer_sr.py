"""
Super-résolution : agrandit les images d'un facteur x scale (lu dans le modèle).

Exemples :
    python infer_sr.py                       # traite <dossier du script>/a_ameliorer
    python infer_sr.py mon_image.png
    python infer_sr.py dossier/ --out resultats/ --bicubic
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SCRIPT_DIR = Path(__file__).resolve().parent


# --- même architecture que dans train_sr.py ---
class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


class SRNet(nn.Module):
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


def load_model(path, device):
    ck = torch.load(path, map_location=device)
    if not isinstance(ck, dict) or "scale" not in ck:
        raise SystemExit(f"{path} est un ancien modèle (V1, sans agrandissement).\n"
                         "Réentraînez avec train_sr.py (V2) : il produit best_sr.pth.")
    model = SRNet(ck["scale"], ck["channels"], ck["blocks"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    model.n_blocks = ck["blocks"]
    print(f"Modèle chargé : agrandissement x{ck['scale']}, {ck['channels']} canaux, "
          f"{ck['blocks']} blocs")
    return model


@torch.no_grad()
def enhance(model, x, tile, margin):
    """x : (1,3,h,w) dans [0,1] -> (1,3,h*s,w*s). Tuiles calculées en basse résolution."""
    s = model.scale
    _, _, h, w = x.shape
    if tile <= 0 or (h <= tile and w <= tile):
        return model(x).clamp(0, 1)
    out = torch.zeros(1, 3, h * s, w * s, device=x.device)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            ya, xa = max(y0 - margin, 0), max(x0 - margin, 0)
            yb, xb = min(y1 + margin, h), min(x1 + margin, w)
            res = model(x[:, :, ya:yb, xa:xb]).clamp(0, 1)
            out[:, :, y0 * s:y1 * s, x0 * s:x1 * s] = \
                res[:, :, (y0 - ya) * s:(y1 - ya) * s, (x0 - xa) * s:(x1 - xa) * s]
    return out


def to_image(t):
    a = (t.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(a)


def process(model, src, out_dir, tile, device, save_bicubic):
    img = Image.open(src).convert("RGB")
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
    x = x.permute(2, 0, 1).unsqueeze(0).to(device)
    margin = 2 * model.n_blocks + 6          # > champ réceptif du réseau
    y = enhance(model, x, tile, margin)
    dst = out_dir / f"{src.stem}_x{model.scale}.png"
    to_image(y).save(dst)
    print(f"{src.name} ({img.width}x{img.height}) -> {dst.name} ({y.shape[3]}x{y.shape[2]})")
    if save_bicubic:
        b = F.interpolate(x, scale_factor=model.scale, mode="bicubic", align_corners=False)
        to_image(b.clamp(0, 1)).save(out_dir / f"{src.stem}_bicubic_x{model.scale}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="?", default=None,
                    help="image ou dossier (défaut : <dossier du script>/a_ameliorer)")
    ap.add_argument("--model", default=None,
                    help="défaut : best_sr.pth à côté du script, puis dossier parent, puis dossier courant")
    ap.add_argument("--out", default=None, help="dossier de sortie")
    ap.add_argument("--tile", type=int, default=128,
                    help="taille des tuiles (en pixels d'entrée, 0 = image entière)")
    ap.add_argument("--bicubic", action="store_true",
                    help="enregistre aussi un agrandissement bicubique pour comparer")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else \
             "mps" if torch.backends.mps.is_available() else "cpu"

    candidates = [Path(args.model)] if args.model else [SCRIPT_DIR / "best_sr.pth",
                                                        SCRIPT_DIR.parent / "best_sr.pth",
                                                        Path.cwd() / "best_sr.pth"]
    model_path = next((c for c in candidates if c.is_file()), None)
    if model_path is None:
        raise SystemExit("best_sr.pth introuvable (produit par train_sr.py V2).\n"
                         "Utilisez --model /chemin/best_sr.pth")
    model = load_model(model_path, device)

    inp = Path(args.input) if args.input else SCRIPT_DIR / "a_ameliorer"
    if not inp.exists():
        raise SystemExit(f"Entrée introuvable : {inp}")
    if inp.is_dir():
        files = sorted(p for p in inp.iterdir() if p.suffix.lower() in EXTS)
        out_dir = Path(args.out) if args.out else inp.parent / (inp.name + "_enhanced")
    else:
        files = [inp]
        out_dir = Path(args.out) if args.out else inp.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    for f in files:
        process(model, f, out_dir, args.tile, device, args.bicubic)
    print(f"Terminé : {len(files)} image(s) dans {out_dir}")


if __name__ == "__main__":
    main()
