from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import ProcessingLog
from app.providers.base import ProviderError
from app.providers.gemini_provider import (
    CURATED_GEMINI_MODELS,
    list_available_gemini_models,
    test_gemini_connection,
)
from app.schemas import (
    GeminiTestRequest,
    GeneralSettingsUpdate,
    ProcessingLogOut,
    ProviderSettingsUpdate,
)
from app.security.secrets import (
    delete_gemini_api_key,
    get_gemini_key_status,
    store_gemini_api_key,
)
from app.services.log_service import add_processing_log
from app.services.settings_service import (
    get_app_config,
    get_provider_config,
    reset_app_config,
    update_app_config,
    update_provider_config,
)

router = APIRouter(prefix="/api", tags=["providers-settings"])


@router.get("/providers/status")
def get_providers_status(db: Session = Depends(get_db)):
    prov_cfg = get_provider_config(db)
    gemini_key = get_gemini_key_status()
    return {
        "gemini": {
            "key_status": gemini_key,
            "transcription_model": prov_cfg["gemini_transcription_model"],
            "translation_model": prov_cfg["gemini_translation_model"],
            "review_model": prov_cfg["gemini_review_model"],
            "curated_models": CURATED_GEMINI_MODELS,
        },
        "default_provider_mode": prov_cfg["default_provider_mode"],
    }


@router.put("/providers/settings")
def save_provider_settings(payload: ProviderSettingsUpdate, db: Session = Depends(get_db)):
    if payload.clear_gemini_api_key:
        delete_gemini_api_key()
        add_processing_log("SETTINGS", "Đã xóa Gemini API key khỏi kho lưu trữ bảo mật.", "INFO", db=db)
    elif payload.gemini_api_key is not None and payload.gemini_api_key.strip():
        backend = store_gemini_api_key(payload.gemini_api_key)
        add_processing_log("SETTINGS", f"Đã lưu Gemini API key an toàn qua {backend}.", "INFO", db=db)

    updates = payload.model_dump(exclude={"gemini_api_key", "clear_gemini_api_key"}, exclude_none=True)
    updated = update_provider_config(db, updates)
    return {
        "saved": True,
        "key_status": get_gemini_key_status(),
        "config": updated,
    }


@router.post("/providers/gemini/test")
def test_gemini(payload: GeminiTestRequest = GeminiTestRequest(), db: Session = Depends(get_db)):
    cfg = get_provider_config(db)
    target_model = payload.model or cfg.get("gemini_translation_model") or "gemini-4-hydrogen"
    res = test_gemini_connection(api_key=payload.api_key, model=target_model)
    return {
        "ok": res.ok,
        "provider": res.provider,
        "status": res.status,
        "message": res.message,
        "details": res.details,
    }


@router.post("/providers/gemini/models")
def fetch_gemini_models(payload: GeminiTestRequest = GeminiTestRequest()):
    try:
        live_models = list_available_gemini_models(api_key=payload.api_key)
        return {"ok": True, "models": live_models, "curated": CURATED_GEMINI_MODELS}
    except ProviderError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/settings")
def get_general_settings(db: Session = Depends(get_db)):
    return get_app_config(db)


@router.put("/settings")
def update_general_settings(payload: GeneralSettingsUpdate, db: Session = Depends(get_db)):
    data = payload.model_dump(exclude_none=True, exclude_unset=True)
    if "ass_style" in data and payload.ass_style is not None:
        data["ass_style"] = payload.ass_style.model_dump(exclude_none=True, exclude_unset=True)
    try:
        return update_app_config(db, data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/settings/reset")
def reset_general_settings(db: Session = Depends(get_db)):
    return reset_app_config(db)


@router.get("/logs")
def list_logs(
    project_id: Optional[str] = None,
    level: Optional[str] = None,
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
):
    stmt = select(ProcessingLog).order_by(ProcessingLog.created_at.desc()).limit(limit)
    if project_id:
        stmt = stmt.where(ProcessingLog.project_id == project_id)
    if level:
        stmt = stmt.where(ProcessingLog.level == level.upper())
    rows = db.scalars(stmt).all()
    return [ProcessingLogOut.model_validate(r) for r in rows]


@router.delete("/logs")
def clear_logs(project_id: Optional[str] = None, db: Session = Depends(get_db)):
    stmt = delete(ProcessingLog)
    if project_id:
        stmt = stmt.where(ProcessingLog.project_id == project_id)
    db.execute(stmt)
    return {"cleared": True}
