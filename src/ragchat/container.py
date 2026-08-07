from __future__ import annotations

from dataclasses import dataclass

from ragchat.application.chat_service import ChatService
from ragchat.application.ingest_service import IngestionService
from ragchat.config import Settings, get_settings
from ragchat.infrastructure.document_loader import FileDocumentLoader
from ragchat.infrastructure.langchain_chat import LangChainOllamaChatModel
from ragchat.infrastructure.llamaindex_index import LlamaIndexQdrantIndex


@dataclass(slots=True)
class Container:
    settings: Settings
    document_loader: FileDocumentLoader
    ingestion_service: IngestionService
    chat_service: ChatService


def build_container() -> Container:
    settings = get_settings()
    vector_index = LlamaIndexQdrantIndex(settings)
    chat_model = LangChainOllamaChatModel(settings)
    return Container(
        settings=settings,
        document_loader=FileDocumentLoader(),
        ingestion_service=IngestionService(vector_index=vector_index),
        chat_service=ChatService(
            vector_index=vector_index, chat_model=chat_model, top_k=settings.top_k
        ),
    )
