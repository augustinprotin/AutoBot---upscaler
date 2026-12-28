import asyncio
import io
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from src.bicubic import upscale_image_bicubic
from src.realesrgan_model import upscale_image_realesrgan
from src.swinir_model import upscale_image_swinir
from src.tartiflette5_model import upscale_image_tartiflette5
from src.Tartiflette_5.metrics import (
    apply_gaussian_blur,
    available_backends,
    blockiness_score,
    evaluate_prediction,
)
from src.Tartiflette_5.pixelisation.pixelisation import ALLOWED_FACTORS, pixelise_image

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
BENCHMARK_DIR = ROOT_DIR / "outputs" / "benchmark"

SUPPORTED_MODELS = {"bicubic", "realesrgan", "swinir", "tartiflette5"}
MODEL_LABELS = {
    "bicubic": "Bicubic",
    "tartiflette5": "Tartiflette 5",
    "swinir": "SwinIR",
    "realesrgan": "Real-ESRGAN",
}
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

_COMPARE_JOBS: Dict[str, Dict[str, Any]] = {}
_COMPARE_LOCK = threading.Lock()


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


def _compute_run_metrics(
    input_img: Image.Image,
    result_img: Image.Image,
    elapsed_ms: float,
    scale: int,
    reference_img: Optional[Image.Image] = None,
    block_size: Optional[int] = None,
) -> Dict[str, Any]:
    bs = max(2, int(block_size or scale))
    # Baseline bicubique à la même taille de sortie pour comparer la netteté objectivement
    bicubic_ref = input_img.convert("RGB").resize(
        result_img.size, resample=Image.Resampling.BICUBIC
    )
    nearest_ref = input_img.convert("RGB").resize(
        result_img.size, resample=Image.Resampling.NEAREST
    )

    m = evaluate_prediction(
        result_img,
        target=reference_img,
        block_size=bs,
        input_img=bicubic_ref,
    )
    # Pour la pixélisation, on mesure le blockiness d'entrée sur la grille NEAREST
    in_block = round(blockiness_score(nearest_ref, block_size=bs), 4)
    m["input_blockiness"] = in_block
    m["blockiness_reduction"] = round(in_block - m["blockiness"], 4)

    out_mpix = (result_img.width * result_img.height) / 1e6
    m["elapsed_ms"] = round(elapsed_ms, 1)
    m["output_mpix_s"] = round(out_mpix / max(elapsed_ms / 1000.0, 1e-6), 4)
    m["input_w"] = input_img.width
    m["input_h"] = input_img.height
    m["output_w"] = result_img.width
    m["output_h"] = result_img.height
    m["block_size"] = bs
    m["has_reference"] = reference_img is not None
    return m


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models": sorted(SUPPORTED_MODELS),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "metrics_backends": available_backends(),
    }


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

    return Response(content=_pil_to_png_bytes(result_img), media_type="image/png")


@app.post("/upscale")
async def upscale(
    image: UploadFile = File(...),
    scale: int = Form(2),
    model: str = Form("bicubic"),
    reference: Optional[UploadFile] = File(None),
):
    if scale not in ALLOWED_SCALES:
        raise HTTPException(
            status_code=400,
            detail=f"L'échelle doit être parmi {', '.join(map(str, ALLOWED_SCALES))}.",
        )
    if model not in SUPPORTED_MODELS:
        raise HTTPException(
            status_code=501,
            detail=f"Le modèle « {model} » n'est pas encore connecté. Utilisez Bicubic, Real-ESRGAN, SwinIR ou Tartiflette 5.",
        )

    raw = await image.read()
    try:
        pil_img = Image.open(io.BytesIO(raw))
        pil_img.load()
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Fichier image invalide.")

    ref_img: Optional[Image.Image] = None
    if reference is not None:
        ref_raw = await reference.read()
        if ref_raw:
            try:
                ref_img = Image.open(io.BytesIO(ref_raw))
                ref_img.load()
            except UnidentifiedImageError:
                ref_img = None

    t0 = time.perf_counter()
    result_img = _run_model(pil_img, scale=scale, model=model)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    metrics = _compute_run_metrics(
        pil_img, result_img, elapsed_ms, scale=scale, reference_img=ref_img
    )

    return Response(
        content=_pil_to_png_bytes(result_img),
        media_type="image/png",
        headers={
            "X-Elapsed-Ms": f"{elapsed_ms:.1f}",
            "X-Metrics": json.dumps(metrics),
        },
    )


@app.post("/upscale/start")
async def upscale_start(
    image: UploadFile = File(...),
    scale: int = Form(2),
    model: str = Form("bicubic"),
    reference: Optional[UploadFile] = File(None),
    block_size: Optional[int] = Form(None),
):
    if scale not in ALLOWED_SCALES:
        raise HTTPException(
            status_code=400,
            detail=f"L'échelle doit être parmi {', '.join(map(str, ALLOWED_SCALES))}.",
        )
    if model not in SUPPORTED_MODELS:
        raise HTTPException(
            status_code=501,
            detail=f"Le modèle « {model} » n'est pas encore connecté. Utilisez Bicubic, Real-ESRGAN, SwinIR ou Tartiflette 5.",
        )

    raw = await image.read()
    try:
        pil_img = Image.open(io.BytesIO(raw))
        pil_img.load()
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Fichier image invalide.")

    ref_img: Optional[Image.Image] = None
    if reference is not None:
        ref_raw = await reference.read()
        if ref_raw:
            try:
                ref_img = Image.open(io.BytesIO(ref_raw))
                ref_img.load()
            except UnidentifiedImageError:
                ref_img = None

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
            "metrics": None,
            "result_bytes": None,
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
                if 0 < done_tiles < total_tiles:
                    avg_per_tile = elapsed_s / done_tiles
                    job["eta_s"] = round(avg_per_tile * (total_tiles - done_tiles), 1)
                elif done_tiles >= total_tiles:
                    job["eta_s"] = 0.0
                else:
                    job["eta_s"] = None
            job["version"] += 1

    def worker() -> None:
        try:
            t0 = time.perf_counter()
            result_img = _run_model(pil_img, scale=scale, model=model, progress_cb=on_progress)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            metrics = _compute_run_metrics(
                pil_img,
                result_img,
                elapsed_ms=elapsed_ms,
                scale=scale,
                reference_img=ref_img,
                block_size=block_size,
            )
            png_bytes = _pil_to_png_bytes(result_img)
            with _JOBS_LOCK:
                job = _JOBS.get(job_id)
                if job is not None:
                    job["result_bytes"] = png_bytes
                    job["metrics"] = metrics
                    job["progress"] = 100
                    job["eta_s"] = 0.0
                    job["elapsed_s"] = round(elapsed_ms / 1000.0, 2)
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


# ---------------------------------------------------------------------------
# Comparaison quantitative multi-modèles en direct
# ---------------------------------------------------------------------------
@app.post("/compare/start")
async def compare_start(
    image: UploadFile = File(...),
    models: str = Form("bicubic,tartiflette5,swinir,realesrgan"),
    mode: str = Form("pixelise"),
    scale: int = Form(2),
    blur_sigma: float = Form(1.5),
):
    if scale not in ALLOWED_SCALES:
        raise HTTPException(
            status_code=400,
            detail=f"L'échelle doit être parmi {', '.join(map(str, ALLOWED_SCALES))}.",
        )
    if mode not in {"pixelise", "blur", "raw"}:
        raise HTTPException(status_code=400, detail="Mode invalide (pixelise, blur ou raw).")

    selected = [m.strip() for m in models.split(",") if m.strip() in SUPPORTED_MODELS]
    if not selected:
        raise HTTPException(status_code=400, detail="Sélectionnez au moins un modèle valide.")

    raw = await image.read()
    try:
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
        pil_img.load()
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Fichier image invalide.")

    # Prépare l'image d'entrée et la vérité terrain selon le protocole choisi
    ref_img: Optional[Image.Image] = None
    if mode in ("pixelise", "blur"):
        nw = (pil_img.width // scale) * scale
        nh = (pil_img.height // scale) * scale
        if nw < scale * 8 or nh < scale * 8:
            raise HTTPException(
                status_code=400,
                detail=f"Image trop petite ({pil_img.width}×{pil_img.height}) pour un facteur ÷{scale}.",
            )
        ref_img = pil_img.crop((0, 0, nw, nh))
        degraded = apply_gaussian_blur(ref_img, sigma=blur_sigma) if mode == "blur" else ref_img
        lr_img = pixelise_image(degraded, factor=scale)
        preview_lr = lr_img.resize(ref_img.size, resample=Image.Resampling.NEAREST)
    else:
        lr_img = pil_img
        preview_lr = pil_img

    job_id = uuid.uuid4().hex
    images_store: Dict[str, bytes] = {"input": _pil_to_png_bytes(preview_lr)}
    if ref_img is not None:
        images_store["reference"] = _pil_to_png_bytes(ref_img)

    with _COMPARE_LOCK:
        # Limite la mémoire aux 4 derniers jobs de comparaison
        while len(_COMPARE_JOBS) >= 4:
            oldest = next(iter(_COMPARE_JOBS))
            _COMPARE_JOBS.pop(oldest, None)

        _COMPARE_JOBS[job_id] = {
            "status": "running",
            "mode": mode,
            "scale": scale,
            "blur_sigma": blur_sigma,
            "has_reference": ref_img is not None,
            "models": selected,
            "current_model": selected[0],
            "model_index": 0,
            "total_models": len(selected),
            "model_progress": 0,
            "results": [],
            "images": images_store,
            "error": None,
            "version": 0,
        }

    def worker() -> None:
        try:
            for idx, m_name in enumerate(selected):
                with _COMPARE_LOCK:
                    job = _COMPARE_JOBS.get(job_id)
                    if job is None:
                        return
                    job["current_model"] = m_name
                    job["model_index"] = idx
                    job["model_progress"] = 0
                    job["version"] += 1

                def on_prog(phase: str, done_t: int, tot_t: int, elapsed_s: float) -> None:
                    with _COMPARE_LOCK:
                        j = _COMPARE_JOBS.get(job_id)
                        if j is None:
                            return
                        if phase == "processing" and tot_t > 0:
                            j["model_progress"] = int(round((done_t / tot_t) * 100))
                        j["version"] += 1

                t0 = time.perf_counter()
                out_img = _run_model(lr_img, scale=scale, model=m_name, progress_cb=on_prog)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                metrics = _compute_run_metrics(
                    lr_img,
                    out_img,
                    elapsed_ms=elapsed_ms,
                    scale=scale,
                    reference_img=ref_img,
                    block_size=scale,
                )
                png_bytes = _pil_to_png_bytes(out_img)

                with _COMPARE_LOCK:
                    j = _COMPARE_JOBS.get(job_id)
                    if j is None:
                        return
                    j["images"][m_name] = png_bytes
                    j["results"].append(
                        {
                            "model": m_name,
                            "label": MODEL_LABELS.get(m_name, m_name),
                            "metrics": metrics,
                        }
                    )
                    j["model_progress"] = 100
                    j["version"] += 1

            with _COMPARE_LOCK:
                j = _COMPARE_JOBS.get(job_id)
                if j is not None:
                    j["status"] = "done"
                    j["version"] += 1
        except Exception as exc:
            with _COMPARE_LOCK:
                j = _COMPARE_JOBS.get(job_id)
                if j is not None:
                    j["status"] = "error"
                    j["error"] = str(exc)
                    j["version"] += 1

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/compare/progress/{job_id}")
async def compare_progress(job_id: str):
    with _COMPARE_LOCK:
        if job_id not in _COMPARE_JOBS:
            raise HTTPException(status_code=404, detail="Comparaison introuvable.")

    async def event_stream():
        last_version = -1
        while True:
            with _COMPARE_LOCK:
                job = _COMPARE_JOBS.get(job_id)
                if job is None:
                    break
                version = job["version"]
                payload = {
                    "status": job["status"],
                    "mode": job["mode"],
                    "scale": job["scale"],
                    "blur_sigma": job["blur_sigma"],
                    "has_reference": job["has_reference"],
                    "current_model": job["current_model"],
                    "current_label": MODEL_LABELS.get(job["current_model"], job["current_model"]),
                    "model_index": job["model_index"],
                    "total_models": job["total_models"],
                    "model_progress": job["model_progress"],
                    "results": job["results"],
                    "error": job["error"],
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


@app.get("/compare/image/{job_id}/{key}")
def compare_image(job_id: str, key: str):
    with _COMPARE_LOCK:
        job = _COMPARE_JOBS.get(job_id)
        data = job["images"].get(key) if job else None

    if data is None:
        raise HTTPException(status_code=404, detail="Image introuvable.")
    return Response(content=data, media_type="image/png")


# ---------------------------------------------------------------------------
# Accès aux résultats du benchmark hors-ligne (outputs/benchmark/)
# ---------------------------------------------------------------------------
@app.get("/benchmark/summary")
def benchmark_summary():
    summary_path = BENCHMARK_DIR / "summary.json"
    if not summary_path.is_file():
        return {"available": False}
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        data["available"] = True
        return data
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Impossible de lire summary.json : {exc}")


@app.get("/benchmark/charts/{filename}")
def benchmark_chart(filename: str):
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Nom de fichier invalide.")
    chart_path = BENCHMARK_DIR / "charts" / filename
    if not chart_path.is_file():
        raise HTTPException(status_code=404, detail="Graphique introuvable.")
    return FileResponse(chart_path, media_type="image/png")


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
