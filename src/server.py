import io
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from src.bicubic import upscale_image_bicubic
from src.realesrgan_model import upscale_image_realesrgan
from src.swinir_model import upscale_image_swinir

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"

app = FastAPI(title="AutoBot Upscaler API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "models": ["bicubic", "realesrgan", "swinir"]}


@app.post("/upscale")
async def upscale(
    image: UploadFile = File(...),
    scale: int = Form(2),
    model: str = Form("bicubic"),
):
    if scale not in (2, 4):
        raise HTTPException(status_code=400, detail="L'échelle doit être 2 ou 4.")

    raw = await image.read()
    try:
        pil_img = Image.open(io.BytesIO(raw))
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Fichier image invalide.")

    t0 = time.perf_counter()

    if model == "bicubic":
        result_img = upscale_image_bicubic(pil_img, scale=scale)
    elif model == "realesrgan":
        result_img = upscale_image_realesrgan(pil_img, scale=scale)
    elif model == "swinir":
        result_img = upscale_image_swinir(pil_img, scale=scale)
    else:
        raise HTTPException(
            status_code=501,
            detail=f"Le modèle « {model} » n'est pas encore connecté. Utilisez Bicubic, Real-ESRGAN ou SwinIR.",
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    buf = io.BytesIO()
    result_img.save(buf, format="PNG")
    buf.seek(0)

    return Response(
        content=buf.getvalue(),
        media_type="image/png",
        headers={"X-Elapsed-Ms": f"{elapsed_ms:.1f}"},
    )


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
