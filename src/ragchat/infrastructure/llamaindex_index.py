from __future__ import annotations

from llama_index.core import Document as LlamaDocument
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.settings import Settings as LlamaSettings
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from ragchat.config import Settings
from ragchat.domain.models import Document, RetrievedChunk


class LlamaIndexQdrantIndex:
    def __init__(self, settings: Settings) -> None:
        self._client = QdrantClient(url=settings.qdrant_url)
        self._vector_store = QdrantVectorStore(
            client=self._client, collection_name=settings.qdrant_collection
        )
        self._storage_context = StorageContext.from_defaults(vector_store=self._vector_store)

        LlamaSettings.embed_model = OllamaEmbedding(
            model_name=settings.ollama_embed_model, base_url=settings.ollama_base_url
        )
        LlamaSettings.node_parser = SentenceSplitter(
            chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
        )

        self._index = VectorStoreIndex.from_vector_store(self._vector_store)

    def add_documents(self, documents: list[Document]) -> None:
        for document in documents:
            llama_document = LlamaDocument(
                text=document.content,
                metadata={"source": document.source, **document.metadata},
            )
            self._index.insert(llama_document)

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        retriever = self._index.as_retriever(similarity_top_k=top_k)
        nodes = retriever.retrieve(query)
        return [
            RetrievedChunk(
                content=node.get_content(),
                source=node.metadata.get("source", "unknown"),
                score=node.score or 0.0,
            )
            for node in nodes
        ]
