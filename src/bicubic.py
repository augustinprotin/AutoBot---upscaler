import time
from pathlib import Path
from PIL import Image

def upscale_image_bicubic(img: Image.Image, scale: int = 4) -> Image.Image:
    rgb = img.convert("RGB")
    w, h = rgb.size
    return rgb.resize((w * scale, h * scale), resample=Image.Resampling.BICUBIC)


def run_bicubic(
    lr_dir: str = "data/test_lr",
    out_dir: str = "outputs/predictions/bicubic",
    scale: int = 4,
) -> float:
    lr_path = Path(lr_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    files = sorted(
        [p for p in lr_path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]
    )
    if not files:
        raise FileNotFoundError(f"Aucune image trouvée dans {lr_dir}")

    times_ms = []
    for img_path in files:
        with Image.open(img_path) as img:
            t0 = time.perf_counter()
            upscaled = upscale_image_bicubic(img, scale=scale)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            times_ms.append(elapsed_ms)

            upscaled.save(out_path / img_path.name)

    avg_ms = sum(times_ms) / len(times_ms)
    print(f"[bicubic] {len(files)} images traitées | Moyenne : {avg_ms:.2f} ms/img")
    return avg_ms

if __name__ == "__main__":
    run_bicubic()