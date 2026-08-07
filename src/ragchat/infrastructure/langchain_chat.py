from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from ragchat.config import Settings
from ragchat.domain.models import Answer, ChatRole, ChatTurn, RetrievedChunk

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions strictly using the "
    "provided context. If the answer is not contained in the context, say "
    "you don't have enough information to answer."
)


class LangChainOllamaChatModel:
    def __init__(self, settings: Settings) -> None:
        self._llm = ChatOllama(model=settings.ollama_llm_model, base_url=settings.ollama_base_url)

    def generate(
        self,
        question: str,
        context: list[RetrievedChunk],
        history: list[ChatTurn],
    ) -> Answer:
        messages = self._build_messages(question, context, history)
        response = self._llm.invoke(messages)
        return Answer(content=str(response.content), sources=tuple(context))

    def _build_messages(
        self,
        question: str,
        context: list[RetrievedChunk],
        history: list[ChatTurn],
    ) -> list[BaseMessage]:
        context_block = "\n\n".join(f"[{chunk.source}]\n{chunk.content}" for chunk in context)
        if not context_block:
            context_block = "No relevant context was found for this question."

        messages: list[BaseMessage] = [
            SystemMessage(content=f"{SYSTEM_PROMPT}\n\nContext:\n{context_block}")
        ]
        for turn in history:
            if turn.role is ChatRole.USER:
                messages.append(HumanMessage(content=turn.content))
            else:
                messages.append(AIMessage(content=turn.content))
        messages.append(HumanMessage(content=question))
        return messages
