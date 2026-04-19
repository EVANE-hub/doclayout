from typing import Annotated, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from ..schemas import AnalyzeResponse
from ..service import LayoutService
from ..helpers.model_registry import MODELS
from ..settings.logger import get_logger
from ..settings.settings import Settings, get_settings

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["layout"])

from fastapi import Request


def get_layout_service(request: Request) -> LayoutService:
    return request.app.state.layout_service

@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    status_code=status.HTTP_200_OK,
    summary="Analyse un document image ou PDF",
)
async def analyze(
    file: Annotated[UploadFile, File(description="Image (jpg/png/webp) ou PDF")],
    service: Annotated[LayoutService, Depends(get_layout_service)],
    model: Annotated[Optional[str], Form()] = None,
    conf_threshold: Annotated[Optional[float], Form()] = None,
    iou_threshold: Annotated[Optional[float], Form()] = None,
    use_iomin: Annotated[bool, Form()] = False,
    dpi: Annotated[int, Form()] = 150,
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Fichier vide.")

    if model and model not in MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Modèle inconnu : '{model}'. Disponibles : {list(MODELS.keys())}",
        )

    filename = file.filename or "document.bin"
    logger.info("Request received: file=%s, size=%d bytes, model=%s", filename, len(raw), model or "default")
    return await service.analyze_image(
        raw_bytes=raw,
        filename=filename,
        model_id=model,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        use_iomin=use_iomin,
        dpi=dpi,
    )


@router.get("/models", summary="Liste des modèles disponibles")
def list_models(settings: Annotated[Settings, Depends(get_settings)]):
    return {"models": list(MODELS.keys()), "default": settings.DEFAULT_MODEL}


@router.get("/health", summary="Healthcheck")
def health():
    return {"status": "ok"}
