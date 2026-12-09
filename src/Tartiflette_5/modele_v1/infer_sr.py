"""
Applique best_model.pth à une image ou à un dossier d'images.

Exemples :
    python infer_sr.py mon_image.png
    python infer_sr.py dossier_images/ --out resultats/
    python infer_sr.py petite_image.png --scale 4      # agrandit x4 puis améliore
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


# --- même architecture que dans train_sr.py ---
class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


class RestoreNet(nn.Module):
    def __init__(self, c=64, n_blocks=8):
        super().__init__()
        self.head = nn.Conv2d(3, c, 3, padding=1)
        self.body = nn.Sequential(*[ResBlock(c) for _ in range(n_blocks)])
        self.tail = nn.Conv2d(c, 3, 3, padding=1)

    def forward(self, x):
        f = self.head(x)
        f = f + self.body(f)
        return (x + self.tail(f)).clamp(0, 1)


def load_model(path, device):
    """Déduit automatiquement channels et nb de blocs depuis le checkpoint."""
    state = torch.load(path, map_location=device)
    c = state["head.weight"].shape[0]
    n_blocks = len({k.split(".")[1] for k in state if k.startswith("body.")})
    model = RestoreNet(c, n_blocks).to(device)
    model.load_state_dict(state)
    model.eval()
    print(f"Modèle chargé : {c} canaux, {n_blocks} blocs")
    return model


@torch.no_grad()
def enhance(model, x, tile=256, margin=16):
    """x : tenseur (1,3,H,W) dans [0,1]. Traitement par tuiles (évite le manque de mémoire)."""
    _, _, h, w = x.shape
    if tile <= 0 or (h <= tile and w <= tile):
        return model(x)
    out = torch.zeros_like(x)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            ya, xa = max(y0 - margin, 0), max(x0 - margin, 0)
            yb, xb = min(y1 + margin, h), min(x1 + margin, w)
            res = model(x[:, :, ya:yb, xa:xb])
            out[:, :, y0:y1, x0:x1] = res[:, :, y0 - ya:y1 - ya, x0 - xa:x1 - xa]
    return out


def process(model, src, dst, scale, tile, device):
    img = Image.open(src).convert("RGB")
    if scale != 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
    x = x.permute(2, 0, 1).unsqueeze(0).to(device)
    y = enhance(model, x, tile)
    y = (y.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(y).save(dst)
    print(f"{src.name} -> {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="?", default=None,
                    help="image ou dossier d'images (défaut : <dossier du script>/a_ameliorer)")
    ap.add_argument("--model", default=None,
                    help="checkpoint (défaut : best_model.pth à côté du script, puis dossier parent, puis dossier courant)")
    ap.add_argument("--out", default=None, help="dossier de sortie (défaut : <entrée>_enhanced)")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="agrandissement bicubique préalable (1 = taille inchangée)")
    ap.add_argument("--tile", type=int, default=256,
                    help="taille des tuiles (0 = image entière ; baissez si manque de mémoire)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else \
             "mps" if torch.backends.mps.is_available() else "cpu"

    script_dir = Path(__file__).resolve().parent
    candidates = [Path(args.model)] if args.model else [script_dir / "best_model.pth",
                                                        script_dir.parent / "best_model.pth",
                                                        Path.cwd() / "best_model.pth"]
    model_path = next((c for c in candidates if c.is_file()), None)
    if model_path is None:
        raise SystemExit("best_model.pth introuvable. Utilisez --model /chemin/best_model.pth")
    model = load_model(model_path, device)

    script_dir = Path(__file__).resolve().parent
    inp = Path(args.input) if args.input else script_dir / "a_ameliorer"
    if not inp.exists():
        raise SystemExit(f"Entrée introuvable : {inp}\n"
                         "Créez le dossier 'a_ameliorer' à côté du script et mettez-y vos images,\n"
                         "ou passez un chemin en argument.")
    print("Entrée :", inp)
    if inp.is_dir():
        files = sorted(p for p in inp.iterdir() if p.suffix.lower() in EXTS)
        out_dir = Path(args.out) if args.out else inp.parent / (inp.name + "_enhanced")
    elif inp.is_file():
        files = [inp]
        out_dir = Path(args.out) if args.out else inp.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    for f in files:
        process(model, f, out_dir / f"{f.stem}_enhanced.png", args.scale, args.tile, device)
    print(f"Terminé : {len(files)} image(s) dans {out_dir}")


if __name__ == "__main__":
    main()