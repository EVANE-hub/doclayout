"""
Model registry — loads and caches HuggingFace models from the shared volume.
Models are resolved in order: local MODELS_DIR first, then HuggingFace Hub fallback.
"""
from __future__ import annotations

import os
from threading import Lock
from typing import Optional

import torch
from transformers import (
    DFineForObjectDetection,
    RTDetrV2ForObjectDetection,
    RTDetrImageProcessor,
    PreTrainedModel,
)

from ..settings.logger import get_logger

logger = get_logger(__name__)

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


MODELS: dict[str, type[PreTrainedModel]] = {
    "ds4sd/docling-layout-egret-xlarge": DFineForObjectDetection,
    "ds4sd/docling-layout-egret-large": DFineForObjectDetection,
    "ds4sd/docling-layout-egret-medium": DFineForObjectDetection,
    "ds4sd/docling-layout-heron-101": RTDetrV2ForObjectDetection,
    "ds4sd/docling-layout-heron": RTDetrV2ForObjectDetection,
}


class _ModelEntry:
    __slots__ = ("processor", "model")

    def __init__(self, processor: RTDetrImageProcessor, model: PreTrainedModel) -> None:
        self.processor = processor
        self.model = model


class ModelRegistry:
    """Thread-safe singleton registry for loaded models."""

    def __init__(self, models_dir: str) -> None:
        self._models_dir = models_dir
        self._cache: dict[str, _ModelEntry] = {}
        self._lock = Lock()

    def _local_path(self, model_id: str) -> Optional[str]:
        """Return local path if the model exists on the shared volume."""
        name = model_id.split("/")[-1]
        candidate = os.path.join(self._models_dir, model_id)
        if os.path.isdir(candidate):
            return candidate
        candidate2 = os.path.join(self._models_dir, name)
        if os.path.isdir(candidate2):
            return candidate2
        return None

    def load(self, model_id: str) -> _ModelEntry:
        with self._lock:
            if model_id in self._cache:
                return self._cache[model_id]

            model_class = MODELS.get(model_id)
            if model_class is None:
                raise ValueError(f"Unknown model: {model_id}. Available: {list(MODELS)}")

            path = self._local_path(model_id) or model_id
            logger.info("Loading model '%s' from '%s'", model_id, path)

            processor = RTDetrImageProcessor.from_pretrained(path)
            model = model_class.from_pretrained(path)
            model = model.to(_DEVICE)
            model.eval()

            entry = _ModelEntry(processor, model)
            self._cache[model_id] = entry
            logger.info("Model '%s' ready on %s", model_id, _DEVICE)
            return entry

    @property
    def device(self) -> str:
        return _DEVICE
