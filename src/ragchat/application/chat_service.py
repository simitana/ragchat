from __future__ import annotations

from dataclasses import dataclass

from ragchat.domain.models import Answer, ChatTurn
from ragchat.domain.ports import ChatModel, VectorIndex


@dataclass(slots=True)
class ChatService:
    vector_index: VectorIndex
    chat_model: ChatModel
    top_k: int = 4

    def ask(self, question: str, history: list[ChatTurn]) -> Answer:
        context = self.vector_index.search(question, self.top_k)
        return self.chat_model.generate(question, context, history)
