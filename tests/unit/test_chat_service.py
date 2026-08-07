from __future__ import annotations

from ragchat.application.chat_service import ChatService
from ragchat.domain.models import Answer, ChatRole, ChatTurn, Document, RetrievedChunk


class FakeVectorIndex:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks
        self.last_query: str | None = None
        self.last_top_k: int | None = None

    def add_documents(self, documents: list[Document]) -> None:
        raise NotImplementedError

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        self.last_query = query
        self.last_top_k = top_k
        return self._chunks[:top_k]


class FakeChatModel:
    def __init__(self, answer: Answer) -> None:
        self._answer = answer
        self.received_context: list[RetrievedChunk] | None = None
        self.received_history: list[ChatTurn] | None = None

    def generate(
        self, question: str, context: list[RetrievedChunk], history: list[ChatTurn]
    ) -> Answer:
        self.received_context = context
        self.received_history = history
        return self._answer


def test_ask_retrieves_context_and_delegates_to_chat_model() -> None:
    chunks = [RetrievedChunk(content="Paris is the capital of France.", source="geo.txt", score=0.9)]
    vector_index = FakeVectorIndex(chunks)
    expected_answer = Answer(content="Paris.", sources=tuple(chunks))
    chat_model = FakeChatModel(expected_answer)
    service = ChatService(vector_index=vector_index, chat_model=chat_model, top_k=2)

    result = service.ask("What is the capital of France?", history=[])

    assert result is expected_answer
    assert vector_index.last_query == "What is the capital of France?"
    assert vector_index.last_top_k == 2
    assert chat_model.received_context == chunks


def test_ask_passes_history_through_to_chat_model() -> None:
    vector_index = FakeVectorIndex([])
    answer = Answer(content="Hi there.", sources=())
    chat_model = FakeChatModel(answer)
    service = ChatService(vector_index=vector_index, chat_model=chat_model)
    history = [ChatTurn(role=ChatRole.USER, content="Hello")]

    service.ask("How are you?", history=history)

    assert chat_model.received_history == history


def test_ask_uses_default_top_k_when_not_configured() -> None:
    vector_index = FakeVectorIndex([RetrievedChunk(content="a", source="a.txt", score=1.0)] * 10)
    chat_model = FakeChatModel(Answer(content="ok", sources=()))
    service = ChatService(vector_index=vector_index, chat_model=chat_model)

    service.ask("question", history=[])

    assert vector_index.last_top_k == 4
