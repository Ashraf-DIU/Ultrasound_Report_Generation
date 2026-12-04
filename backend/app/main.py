"""FastAPI inference service for the ultrasound report generator.

Endpoints
    GET  /            short JSON description
    GET  /health      {"status": "loading" | "ready" | "error", ...}
    GET  /api/info    model and corpus details shown on the website
    POST /api/report  multipart form, field "file": one ultrasound image
                      (a single frame or a whole printed sheet of frames)

Run locally:
    cd backend
    BUNDLE_DIR=/path/to/web_bundle uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

import base64
import gc
import logging
import os
import threading
import time
import traceback

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import preprocess as pp
from . import validator
from .bundle import load_bundle
from .encoder import ImageEncoder, LinearProbe
from .rag import ConsensusReporter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")

MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", "10"))
MAX_FRAMES = int(os.environ.get("MAX_FRAMES", "12"))
MIN_SIM_ENV = os.environ.get("MIN_ULTRASOUND_SIMILARITY")
MIN_ULTRASOUND_SIMILARITY = float(MIN_SIM_ENV) if MIN_SIM_ENV else None
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/jpg", "image/bmp", "image/tiff",
                 "image/webp", "application/octet-stream"}

DISCLAIMER = (
    "Research prototype for a final-year project. This draft is generated "
    "automatically by matching the image to similar past cases. It is NOT a "
    "diagnosis and must not be used for patient care. A qualified "
    "radiologist or sonologist must review every report.")

app = FastAPI(title="Ultrasound Report Generator API", version="1.0.0")

origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    # Lets every Vercel preview URL of your project through when set, e.g.
    # ALLOWED_ORIGIN_REGEX=https://ultrasound-report.*\.vercel\.app
    allow_origin_regex=os.environ.get("ALLOWED_ORIGIN_REGEX") or None,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

STATE = {"status": "loading", "error": None, "loaded_at": None}
MODEL = {}
_infer_lock = threading.Lock()    # one inference at a time: keeps memory flat


def _load():
    try:
        t0 = time.time()
        b = load_bundle()
        cfg = b.config
        pp.CFG.update({k: v for k, v in cfg.get("preprocess", {}).items() if k in pp.CFG})
        MODEL["bundle"] = b
        MODEL["encoder"] = ImageEncoder(
            b.onnx_path,
            mean=cfg.get("image_mean", (0.48145466, 0.4578275, 0.40821073)),
            std=cfg.get("image_std", (0.26862954, 0.26130258, 0.27577711)),
            image_size=int(cfg.get("image_size", 224)),
            threads=int(os.environ.get("ORT_THREADS", "1")))
        MODEL["rag"] = ConsensusReporter(
            b.studies, b.embeddings, b.ontology,
            k=int(os.environ.get("RAG_K", cfg.get("k", 5))),
            tau=float(os.environ.get("RAG_TAU", cfg.get("tau", 0.4))))
        MODEL["probe"] = LinearProbe(b.probe) if b.probe else None
        gc.collect()
        STATE.update(status="ready", loaded_at=time.time())
        log.info("Model ready in %.1fs", time.time() - t0)
    except Exception as e:                         # noqa: BLE001
        STATE.update(status="error", error=f"{type(e).__name__}: {e}")
        log.error("Model failed to load:\n%s", traceback.format_exc())


@app.on_event("startup")
def _startup():
    # Load in the background so /health answers immediately while the bundle
    # downloads (Render marks the deploy live once /health responds).
    threading.Thread(target=_load, daemon=True).start()


def _thumb(frame: np.ndarray, size: int = 160) -> str:
    small = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode() if ok else ""


@app.get("/")
def root():
    return {"service": "Ultrasound Report Generator API", "status": STATE["status"],
            "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    return {"status": STATE["status"], "error": STATE["error"]}


def _reject_non_ultrasound(
    reasons: list[str],
    quality: dict,
    detail: str,
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "detail": detail,
            "code": "NOT_ULTRASOUND",
            "is_ultrasound": False,
            "reasons": reasons,
            "report": None,
            "consensus": [],
            "classifier": [],
            "similar_cases": [],
            "frames": [],
            "quality": quality,
            "disclaimer": DISCLAIMER,
        },
    )


@app.get("/api/info")
def info():
    if STATE["status"] != "ready":
        return {"status": STATE["status"], "error": STATE["error"]}
    b = MODEL["bundle"]
    cfg = b.config
    return {
        "status": "ready",
        "model_name": cfg.get("model_name"),
        "weights": cfg.get("weights", "fp32"),
        "corpus_size": len(b.studies),
        "k": MODEL["rag"].k,
        "tau": MODEL["rag"].tau,
        "ood_threshold": cfg.get("ood_threshold"),
        "strict_ultrasound_gate": True,
        "probe_targets": MODEL["probe"].targets if MODEL["probe"] else [],
        "bundle_version": cfg.get("bundle_version"),
        "created": cfg.get("created"),
        "embedding_check": cfg.get("embedding_check"),
        "disclaimer": DISCLAIMER,
    }


@app.post("/api/report")
async def report(file: UploadFile = File(...)):
    if STATE["status"] == "loading":
        raise HTTPException(503, "The model is still loading. Try again in a minute.")
    if STATE["status"] == "error":
        raise HTTPException(500, f"The model failed to load: {STATE['error']}")
    if file.content_type and file.content_type.lower() not in ALLOWED_TYPES:
        raise HTTPException(415, "Please upload an image file (JPG or PNG).")

    data = await file.read()
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Image is larger than {MAX_UPLOAD_MB:.0f} MB.")

    try:
        bgr = pp.decode_image(data)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    del data

    cfg = MODEL["bundle"].config
    ood_thr = cfg.get("ood_threshold")

    # Stage 1: Visual ultrasound characteristics gate (runs before ONNX inference)
    raw_panels = validator.extract_raw_panels(bgr, max_frames=MAX_FRAMES)
    vis = validator.validate_visual_ultrasound(bgr, raw_panels)
    if not vis.is_ultrasound:
        log.info("Rejected upload (visual gate): %s | metrics=%s", vis.reasons, vis.metrics)
        return _reject_non_ultrasound(
            reasons=vis.reasons,
            detail="The uploaded image does not appear to be an ultrasound scan. Report generation was blocked.",
            quality={
                "is_ultrasound": False,
                "n_frames": 0,
                "top_similarity": None,
                "ood_threshold": ood_thr,
                "out_of_distribution": False,
                "warnings": vis.reasons,
                "checks": vis.metrics,
            },
        )

    t0 = time.time()
    with _infer_lock:
        frames, boxes = pp.sheet_to_frames(bgr, max_frames=MAX_FRAMES)
        frames_in = [pp.jpeg_roundtrip(f) for f in frames]
        z, _ = MODEL["encoder"].embed_study(frames_in)
        idx, sims = MODEL["rag"].retrieve(z)
        top_sim = float(sims[0]) if len(sims) else 0.0

        # Stage 2: Corpus similarity OOD gate — never fabricate findings for OOD images
        emb_check = validator.validate_embedding_similarity(
            top_sim, ood_thr, min_similarity_floor=MIN_ULTRASOUND_SIMILARITY
        )
        if not emb_check.is_ultrasound:
            log.info(
                "Rejected upload (OOD gate): top_sim=%.4f < thr=%s",
                top_sim,
                emb_check.metrics.get("ood_threshold"),
            )
            return _reject_non_ultrasound(
                reasons=emb_check.reasons,
                detail=(
                    "This image does not match any ultrasound study in the reference corpus "
                    "(it may not be an ultrasound image or may be an unsupported scan type). "
                    "No report was generated."
                ),
                quality={
                    "is_ultrasound": False,
                    "n_frames": len(frames),
                    "top_similarity": round(top_sim, 4),
                    "ood_threshold": emb_check.metrics.get("ood_threshold"),
                    "out_of_distribution": True,
                    "warnings": emb_check.reasons,
                    "checks": vis.metrics,
                },
            )

        out = MODEL["rag"].report(z)
        cls = MODEL["probe"].predict(z) if MODEL["probe"] else []
    elapsed = time.time() - t0

    warnings = []
    if len(frames) == 1 and boxes[0] == (0, 0, bgr.shape[1], bgr.shape[0]):
        warnings.append("No separate ultrasound frames were detected; the whole image was used.")

    findings_text = " ".join(f"{f['organ']}: {f['text']}" for f in out["findings"])
    return {
        "is_ultrasound": True,
        "report": {
            "exam_type": out["exam_type"],
            "findings": out["findings"],
            "findings_text": findings_text,
            "impression": out["impression"],
        },
        "consensus": out["consensus"],
        "classifier": cls,
        "similar_cases": out["similar_cases"],
        "frames": [{"index": i, "box": list(map(int, bx)), "thumbnail": _thumb(f)}
                   for i, (f, bx) in enumerate(zip(frames, boxes))],
        "quality": {
            "is_ultrasound": True,
            "n_frames": len(frames),
            "top_similarity": round(out["top_similarity"], 4),
            "ood_threshold": emb_check.metrics.get("ood_threshold"),
            "out_of_distribution": False,
            "warnings": warnings,
            "checks": vis.metrics,
        },
        "method": {
            "k": MODEL["rag"].k,
            "tau": MODEL["rag"].tau,
            "model_name": cfg.get("model_name"),
            "corpus_size": len(MODEL["bundle"].studies),
            "seconds": round(elapsed, 2),
        },
        "disclaimer": DISCLAIMER,
    }
