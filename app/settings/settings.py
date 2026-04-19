from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8080
    DEBUG: bool = False

    # Models
    MODELS_DIR: str = "/models"
    DEFAULT_MODEL: str = "ds4sd/docling-layout-egret-xlarge"
    CONF_THRESHOLD: float = 0.6
    IOU_THRESHOLD: float = 0.5

    # MongoDB
    MONGO_URI: str = "mongodb://localhost:27017"
    MONGO_DB: str = "doclayout"
    MONGO_COLLECTION_DOCUMENTS: str = "documents"

    # S3
    S3_ENDPOINT_URL: str | None = None
    S3_ACCESS_KEY: str = ""
    S3_SECRET_KEY: str = ""
    S3_REGION: str = "us-east-1"
    S3_BUCKET: str = "doclayout-pictures"

    # Temp storage
    TMP_DIR: str = "/tmp/doclayout"


@lru_cache
def get_settings() -> Settings:
    return Settings()
