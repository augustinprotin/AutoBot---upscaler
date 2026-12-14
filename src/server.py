import asyncio
import io
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from src.bicubic import upscale_image_bicubic
from src.realesrgan_model import upscale_image_realesrgan
from src.swinir_model import upscale_image_swinir
from src.tartiflette5_model import upscale_image_tartiflette5
from src.Tartiflette_5.metrics import evaluate_prediction
from src.Tartiflette_5.pixelisation.pixelisation import ALLOWED_FACTORS, pixelise_image

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"

SUPPORTED_MODELS = {"bicubic", "realesrgan", "swinir", "tartiflette5"}
ALLOWED_SCALES = ALLOWED_FACTORS

app = FastAPI(title="AutoBot Upscaler API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_JOBS: Dict[str, Dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()


def _run_model(pil_img: Image.Image, scale: int, model: str, progress_cb=None) -> Image.Image:
    if model == "bicubic":
        t0 = time.perf_counter()
        if progress_cb:
            progress_cb("processing", 0, 1, 0.0)
        res = upscale_image_bicubic(pil_img, scale=scale)
        if progress_cb:
            progress_cb("processing", 1, 1, time.perf_counter() - t0)
        return res
    if model == "realesrgan":
        return upscale_image_realesrgan(pil_img, scale=scale, progress_cb=progress_cb)
    if model == "swinir":
        return upscale_image_swinir(pil_img, scale=scale, progress_cb=progress_cb)
    if model == "tartiflette5":
        return upscale_image_tartiflette5(pil_img, scale=scale, progress_cb=progress_cb)
    raise ValueError(f"Modèle non supporté : {model}")


@app.get("/health")
def health():
    return {"status": "ok", "models": sorted(SUPPORTED_MODELS)}


@app.post("/pixelise")
async def pixelise(
    image: UploadFile = File(...),
    factor: int = Form(2),
):
    if factor not in ALLOWED_FACTORS:
        raise HTTPException(
            status_code=400,
            detail=f"Le facteur doit être parmi {', '.join(map(str, ALLOWED_FACTORS))}.",
        )

    raw = await image.read()
    try:
        pil_img = Image.open(io.BytesIO(raw))
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Fichier image invalide.")

    try:
        result_img = pixelise_image(pil_img, factor=factor)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    buf = io.BytesIO()
    result_img.save(buf, format="PNG")
    buf.seek(0)
    return Response(content=buf.getvalue(), media_type="image/png")


@app.post("/upscale")
async def upscale(
    image: UploadFile = File(...),
    scale: int = Form(2),
    model: str = Form("bicubic"),
):
    if scale not in ALLOWED_SCALES:
        raise HTTPException(
            status_code=400,
            detail=f"L'échelle doit être parmi {', '.join(map(str, ALLOWED_SCALES))}.",
        )
    if model not in SUPPORTED_MODELS:
        raise HTTPException(
            status_code=501,
            detail=f"Le modèle « {model} » n'est pas encore connecté. Utilisez Bicubic, Real-ESRGAN ou SwinIR.",
        )

    raw = await image.read()
    try:
        pil_img = Image.open(io.BytesIO(raw))
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Fichier image invalide.")

    t0 = time.perf_counter()
    result_img = _run_model(pil_img, scale=scale, model=model)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    buf = io.BytesIO()
    result_img.save(buf, format="PNG")
    buf.seek(0)

    return Response(
        content=buf.getvalue(),
        media_type="image/png",
        headers={"X-Elapsed-Ms": f"{elapsed_ms:.1f}"},
    )


@app.post("/upscale/start")
async def upscale_start(
    image: UploadFile = File(...),
    scale: int = Form(2),
    model: str = Form("bicubic"),
):
    if scale not in ALLOWED_SCALES:
        raise HTTPException(
            status_code=400,
            detail=f"L'échelle doit être parmi {', '.join(map(str, ALLOWED_SCALES))}.",
        )
    if model not in SUPPORTED_MODELS:
        raise HTTPException(
            status_code=501,
            detail=f"Le modèle « {model} » n'est pas encore connecté. Utilisez Bicubic, Real-ESRGAN ou SwinIR.",
        )

    raw = await image.read()
    try:
        pil_img = Image.open(io.BytesIO(raw))
        pil_img.load()
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Fichier image invalide.")

    job_id = uuid.uuid4().hex
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "status": "starting",
            "progress": 0,
            "done_tiles": 0,
            "total_tiles": 0,
            "elapsed_s": 0.0,
            "eta_s": None,
            "error": None,
            "result_bytes": None,
            "metrics": None,
            "metrics_error": None,
            "version": 0,
        }

    def on_progress(phase: str, done_tiles: int, total_tiles: int, elapsed_s: float) -> None:
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
            if job is None:
                return
            job["status"] = phase
            job["done_tiles"] = done_tiles
            job["total_tiles"] = total_tiles
            job["elapsed_s"] = round(elapsed_s, 2)
            if phase == "processing" and total_tiles > 0:
                job["progress"] = int(round((done_tiles / total_tiles) * 100))
                if done_tiles > 0 and done_tiles < total_tiles:
                    avg_per_tile = elapsed_s / done_tiles
                    job["eta_s"] = round(avg_per_tile * (total_tiles - done_tiles), 1)
                elif done_tiles >= total_tiles:
                    job["eta_s"] = 0.0
                else:
                    job["eta_s"] = None
            job["version"] += 1

    def worker() -> None:
        try:
            result_img = _run_model(pil_img, scale=scale, model=model, progress_cb=on_progress)
            metrics = {
                "source": evaluate_prediction(pil_img),
                "result": evaluate_prediction(result_img),
            }
            metrics_error = None
            try:
                metrics["result"] = evaluate_prediction(result_img, pil_img)
            except (RuntimeError, ValueError) as exc:
                metrics_error = str(exc)

            buf = io.BytesIO()
            result_img.save(buf, format="PNG")
            with _JOBS_LOCK:
                job = _JOBS.get(job_id)
                if job is not None:
                    job["result_bytes"] = buf.getvalue()
                    job["metrics"] = metrics
                    job["metrics_error"] = metrics_error
                    job["progress"] = 100
                    job["eta_s"] = 0.0
                    job["status"] = "done"
                    job["version"] += 1
        except Exception as exc:
            with _JOBS_LOCK:
                job = _JOBS.get(job_id)
                if job is not None:
                    job["status"] = "error"
                    job["error"] = str(exc)
                    job["version"] += 1

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/upscale/progress/{job_id}")
async def upscale_progress(job_id: str):
    with _JOBS_LOCK:
        if job_id not in _JOBS:
            raise HTTPException(status_code=404, detail="Tâche introuvable.")

    async def event_stream():
        last_version = -1
        while True:
            with _JOBS_LOCK:
                job = _JOBS.get(job_id)
                if job is None:
                    break
                version = job["version"]
                payload = {
                    "status": job["status"],
                    "progress": job["progress"],
                    "done_tiles": job["done_tiles"],
                    "total_tiles": job["total_tiles"],
                    "elapsed_s": job["elapsed_s"],
                    "eta_s": job["eta_s"],
                    "error": job["error"],
                    "metrics": job["metrics"],
                    "metrics_error": job["metrics_error"],
                }

            if version != last_version:
                last_version = version
                yield f"data: {json.dumps(payload)}\n\n"
                if payload["status"] in ("done", "error"):
                    break

            await asyncio.sleep(0.15)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@app.get("/upscale/result/{job_id}")
def upscale_result(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.pop(job_id, None)

    if job is None or job["result_bytes"] is None:
        raise HTTPException(status_code=404, detail="Résultat introuvable.")

    return Response(content=job["result_bytes"], media_type="image/png")


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
