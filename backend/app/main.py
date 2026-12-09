from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from .inference import DemoError, ModelInferenceService, load_service, resolve_mode
from .schemas import HistoryPage, HistoryStats, Prediction
from . import storage

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    storage.initialize()
    app.state.service, app.state.service_error = load_service()
    yield


app = FastAPI(title="Agricultural Vision API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("FRONTEND_ORIGIN", "http://localhost:3210,http://127.0.0.1:3210,http://localhost:3000,http://127.0.0.1:3000").split(","),
                   allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"status": "ok" if app.state.service else "model_unavailable",
            "mode": resolve_mode(),
            "model_ready": app.state.service is not None and resolve_mode() == "model",
            "detail": app.state.service_error}


@app.get("/classes")
def classes():
    service = app.state.service
    return {"available": isinstance(service, ModelInferenceService),
            "grain_head_recognition": isinstance(service, ModelInferenceService) and service.panicle_weights is not None,
            "classes": service.class_map if isinstance(service, ModelInferenceService) else []}


@app.post("/predict", response_model=Prediction)
async def predict(image: UploadFile = File(...), mock_scenario: str | None = Form(default=None)):
    if app.state.service is None:
        raise HTTPException(status_code=503, detail=app.state.service_error or "Model unavailable")
    data = await image.read(MAX_UPLOAD_BYTES + 1)
    if not data or len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=422, detail="Image must be nonempty and at most 10 MB.")
    try:
        with Image.open(BytesIO(data)) as probe:
            if probe.format not in ALLOWED_FORMATS:
                raise HTTPException(status_code=422, detail="Use JPEG, PNG, or WebP.")
            probe.verify()
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=422, detail="Invalid or corrupt image.")
    try:
        result = app.state.service.predict(data, mock_scenario)
    except DemoError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except Exception:
        raise HTTPException(status_code=503, detail="Inference failed; please try again.")
    storage.save(Path(image.filename or "upload").name[:255], result)
    return result


@app.get("/history", response_model=HistoryPage)
def history(status: str | None = Query(default=None, pattern="^(accepted|rejected|withheld|irrelevant)$"),
            limit: int = Query(default=20, ge=1, le=100), offset: int = Query(default=0, ge=0)):
    return storage.list_history(status, limit, offset)


@app.get("/history/stats", response_model=HistoryStats)
def history_stats():
    return storage.stats()


@app.get("/metrics")
def metrics():
    path = Path(os.getenv("MODEL_DIR", "artifacts/full")) / "evaluation.json"
    if resolve_mode() != "model" or not app.state.service or not path.is_file():
        return {"available": False, "is_mock": True, "data": None}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("smoke_test"):
        return {"available": False, "is_mock": True, "data": None}
    audit_path = path.with_name("condition_evaluation.json")
    if getattr(app.state.service, "condition_head", None) is not None and audit_path.is_file():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit.get("model_hash") == app.state.service.condition_head.artifact_hash:
            data["condition_audit"] = audit["summary"]
    return {"available": True, "is_mock": False, "data": data}
