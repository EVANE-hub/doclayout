"""
Entry point — FastAPI application with lifespan-managed dependencies (IoC).
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from motor.motor_asyncio import AsyncIOMotorClient

from .api import router
from .helpers.model_registry import ModelRegistry
from .helpers.s3 import S3Client
from .repository.mongo_document_repository import MongoDocumentRepository
from .service.layout_service import LayoutService
from .settings.logger import get_logger
from .settings.settings import get_settings

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    mongo_client = AsyncIOMotorClient(settings.MONGO_URI)
    db = mongo_client[settings.MONGO_DB]
    repo = MongoDocumentRepository(db, settings.MONGO_COLLECTION_DOCUMENTS)
    logger.info("MongoDB connected: %s / %s", settings.MONGO_URI, settings.MONGO_DB)
    s3 = S3Client(
        bucket=settings.S3_BUCKET,
        access_key=settings.S3_ACCESS_KEY,
        secret_key=settings.S3_SECRET_KEY,
        region=settings.S3_REGION,
        endpoint_url=settings.S3_ENDPOINT_URL,
    )
    logger.info("S3 ready: bucket=%s", settings.S3_BUCKET)
    registry = ModelRegistry(models_dir=settings.MODELS_DIR)
    registry.load(settings.DEFAULT_MODEL)
    app.state.layout_service = LayoutService(
        settings=settings,
        registry=registry,
        s3=s3,
        repo=repo,
    )

    logger.info("Application started")
    yield

    mongo_client.close()
    logger.info("Application stopped")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="DocLayout Service",
        version="1.0.0",
        description="Document layout analysis API — hash-based caching, S3 crops, MongoDB",
        debug=settings.DEBUG,
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()
