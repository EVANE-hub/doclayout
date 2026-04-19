from typing import Optional

from motor.motor_asyncio import AsyncIOMotorDatabase

from ..schemas import CachedResult
from .document_repository import DocumentRepository


class MongoDocumentRepository(DocumentRepository):
    def __init__(self, db: AsyncIOMotorDatabase, collection: str) -> None:
        self._col = db[collection]

    async def find_by_hash(self, document_hash: str, model: str) -> Optional[CachedResult]:
        doc = await self._col.find_one({"document_hash": document_hash, "model": model}, {"_id": 0})
        if doc is None:
            return None
        return CachedResult(**doc)

    async def save(self, result: CachedResult) -> None:
        await self._col.update_one(
            {"document_hash": result.document_hash, "model": result.model},
            {"$set": result.model_dump()},
            upsert=True,
        )
