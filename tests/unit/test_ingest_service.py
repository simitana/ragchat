from __future__ import annotations

from ragchat.application.ingest_service import IngestionService
from ragchat.domain.models import Document, RetrievedChunk


class FakeVectorIndex:
    def __init__(self) -> None:
        self.added: list[Document] = []

    def add_documents(self, documents: list[Document]) -> None:
        self.added.extend(documents)

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        raise NotImplementedError


def test_ingest_adds_documents_and_returns_count() -> None:
    vector_index = FakeVectorIndex()
    service = IngestionService(vector_index=vector_index)
    documents = [
        Document(source="a.txt", content="hello"),
        Document(source="b.txt", content="world"),
    ]

    count = service.ingest(documents)

    assert count == 2
    assert vector_index.added == documents


def test_ingest_with_no_documents_is_a_noop() -> None:
    vector_index = FakeVectorIndex()
    service = IngestionService(vector_index=vector_index)

    count = service.ingest([])

    assert count == 0
    assert vector_index.added == []
