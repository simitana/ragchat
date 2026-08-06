from __future__ import annotations

from dataclasses import dataclass

from ragchat.domain.models import Document
from ragchat.domain.ports import VectorIndex


@dataclass(slots=True)
class IngestionService:
    vector_index: VectorIndex

    def ingest(self, documents: list[Document]) -> int:
        if not documents:
            return 0
        self.vector_index.add_documents(documents)
        return len(documents)
