from __future__ import annotations

from typing import Protocol

from ragchat.domain.models import Answer, ChatTurn, Document, RetrievedChunk


class VectorIndex(Protocol):
    def add_documents(self, documents: list[Document]) -> None: ...

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]: ...


class ChatModel(Protocol):
    def generate(
        self,
        question: str,
        context: list[RetrievedChunk],
        history: list[ChatTurn],
    ) -> Answer: ...


class DocumentLoader(Protocol):
    def load(self, file_path: str, file_name: str) -> Document: ...
