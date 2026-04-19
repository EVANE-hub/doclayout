from abc import ABC, abstractmethod
from typing import Optional

from ..schemas import CachedResult


class DocumentRepository(ABC):
    """Interface — inversion of control."""

    @abstractmethod
    async def find_by_hash(self, document_hash: str, model: str) -> Optional[CachedResult]:
        ...

    @abstractmethod
    async def save(self, result: CachedResult) -> None:
        ...
