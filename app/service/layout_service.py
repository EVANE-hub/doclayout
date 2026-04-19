"""
LayoutService — orchestrates:
  1. SHA-256 hash check against MongoDB cache
  2. Model inference (one page or multi-page PDF)
  3. Picture crop upload to S3
  4. Cache write
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Optional

import torch
from PIL import Image

from ..helpers.hash import sha256_bytes
from ..helpers.model_registry import ModelRegistry
from ..helpers.pdf import pdf_to_images
from ..helpers.s3 import S3Client
from ..helpers.vision import CLASSES_MAP, apply_nms, extract_picture_crops
from ..repository.document_repository import DocumentRepository
from ..schemas import AnalyzeResponse, CachedResult, Detection, BoundingBox, PageResult
from ..settings.logger import get_logger
from ..settings.settings import Settings

logger = get_logger(__name__)


class LayoutService:
    def __init__(
        self,
        settings: Settings,
        registry: ModelRegistry,
        s3: S3Client,
        repo: DocumentRepository,
    ) -> None:
        self._settings = settings
        self._registry = registry
        self._s3 = s3
        self._repo = repo

    async def analyze_image(
        self,
        raw_bytes: bytes,
        filename: str,
        model_id: Optional[str] = None,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        use_iomin: bool = False,
        dpi: int = 150,
    ) -> AnalyzeResponse:
        model_id = model_id or self._settings.DEFAULT_MODEL
        conf = conf_threshold if conf_threshold is not None else self._settings.CONF_THRESHOLD
        iou = iou_threshold if iou_threshold is not None else self._settings.IOU_THRESHOLD

        doc_hash = sha256_bytes(raw_bytes)
        logger.info("Document hash=%s, file=%s, model=%s", doc_hash[:12], filename, model_id)

        cached = await self._repo.find_by_hash(doc_hash, model_id)
        if cached:
            logger.info("Cache hit for %s — returning existing result (%d detections)", doc_hash[:12], cached.total_detections)
            return self._from_cache(cached)

        logger.info("Cache miss for %s — starting inference", doc_hash[:12])
        pages = await asyncio.get_event_loop().run_in_executor(
            None,
            self._infer,
            raw_bytes,
            filename,
            model_id,
            conf,
            iou,
            use_iomin,
            dpi,
        )

        total_det = sum(len(p.detections) for p in pages)
        total_pic = sum(1 for p in pages for d in p.detections if d.class_id == 6)

        logger.info("Inference complete: %d page(s), %d detections, %d pictures", len(pages), total_det, total_pic)

        result = CachedResult(
            document_hash=doc_hash,
            model=model_id,
            pages=pages,
            total_detections=total_det,
            total_pictures=total_pic,
            processed_at=datetime.now(timezone.utc),
        )
        await self._repo.save(result)
        logger.info("Result cached for %s", doc_hash[:12])

        return AnalyzeResponse(
            document_hash=doc_hash,
            cached=False,
            model=model_id,
            pages=pages,
            total_detections=total_det,
            total_pictures=total_pic,
            processed_at=result.processed_at,
        )

    def _infer(
        self,
        raw_bytes: bytes,
        filename: str,
        model_id: str,
        conf: float,
        iou: float,
        use_iomin: bool,
        dpi: int,
    ) -> list[PageResult]:
        lower = filename.lower()
        if lower.endswith(".pdf"):
            import tempfile, os
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
                f.write(raw_bytes)
                tmp_path = f.name
            try:
                pil_pages = pdf_to_images(tmp_path, dpi=dpi)
            finally:
                os.unlink(tmp_path)
            logger.info("PDF converted: %d page(s), dpi=%d", len(pil_pages), dpi)
        else:
            from io import BytesIO
            pil_pages = [Image.open(BytesIO(raw_bytes)).convert("RGB")]
            logger.info("Image loaded: %dx%d", pil_pages[0].width, pil_pages[0].height)

        entry = self._registry.load(model_id)
        results: list[PageResult] = []

        for page_num, pil_img in enumerate(pil_pages, start=1):
            logger.info("Processing page %d/%d (%dx%d)", page_num, len(pil_pages), pil_img.width, pil_img.height)
            page_result = self._process_page(pil_img, page_num, entry, conf, iou, use_iomin)
            logger.info("Page %d: %d detections", page_num, len(page_result.detections))
            results.append(page_result)

        return results

    def _process_page(self, pil_img: Image.Image, page_num: int, entry, conf: float, iou: float, use_iomin: bool) -> PageResult:
        device = self._registry.device
        inputs = entry.processor(images=[pil_img], return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = entry.model(**inputs)

        res = entry.processor.post_process_object_detection(
            outputs,
            target_sizes=torch.tensor([pil_img.size[::-1]]),
            threshold=conf,
        )

        if not res or len(res[0]["boxes"]) == 0:
            return PageResult(page=page_num, detections=[])

        r = res[0]
        boxes, scores, labels = apply_nms(r["boxes"], r["scores"], r["labels"], iou, use_iomin)

        crops = extract_picture_crops(pil_img, boxes, labels)
        s3_keys: dict[int, str] = {}
        if crops:
            logger.info("Page %d: %d picture(s) to upload to S3", page_num, len(crops))
        for det_idx, crop in crops:
            try:
                key = self._s3.upload_image(crop)
                s3_keys[det_idx] = key
                logger.debug("S3 upload OK : %s", key)
            except Exception as exc:
                logger.warning("S3 upload failed for crop %d: %s", det_idx, exc)

        detections = self._build_detections(boxes, scores, labels, s3_keys)
        return PageResult(page=page_num, detections=detections)

    def _build_detections(
        self,
        boxes: torch.Tensor,
        scores: torch.Tensor,
        labels: torch.Tensor,
        s3_keys: dict[int, str],
    ) -> list[Detection]:
        out: list[Detection] = []
        for i, (box, score, label) in enumerate(
            zip(boxes.cpu().numpy(), scores.cpu().numpy(), labels.cpu().numpy())
        ):
            cls = int(label)
            x0, y0, x1, y1 = map(int, box)
            s3_key = s3_keys.get(i)
            det = Detection(**{
                "class": CLASSES_MAP.get(cls, f"unknown_{cls}"),
                "class_id": cls,
                "score": round(float(score), 4),
                "bbox": BoundingBox(x_min=x0, y_min=y0, x_max=x1, y_max=y1),
                "image_file": s3_key.split("/")[-1] if s3_key else None,
                "s3_key": s3_key,
            })
            out.append(det)
        return out

    @staticmethod
    def _from_cache(cached: CachedResult) -> AnalyzeResponse:
        return AnalyzeResponse(
            document_hash=cached.document_hash,
            cached=True,
            model=cached.model,
            pages=cached.pages,
            total_detections=cached.total_detections,
            total_pictures=cached.total_pictures,
            processed_at=cached.processed_at,
        )
