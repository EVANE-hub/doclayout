from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x_min: int
    y_min: int
    x_max: int
    y_max: int


class Detection(BaseModel):
    class_name: str = Field(alias="class")
    class_id: int
    score: float
    bbox: BoundingBox
    image_file: Optional[str] = None   # UUID filename in S3
    s3_key: Optional[str] = None       # Full S3 object key

    model_config = {"populate_by_name": True}


class PageResult(BaseModel):
    page: int
    detections: list[Detection]


class AnalyzeResponse(BaseModel):
    document_hash: str
    cached: bool
    model: str
    pages: list[PageResult]
    total_detections: int
    total_pictures: int
    processed_at: datetime


class CachedResult(BaseModel):
    """Stored in MongoDB."""
    document_hash: str
    model: str
    pages: list[PageResult]
    total_detections: int
    total_pictures: int
    processed_at: datetime
