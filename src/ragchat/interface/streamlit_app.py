from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from ragchat.container import Container, build_container
from ragchat.domain.models import ChatRole, ChatTurn, Document


@st.cache_resource
def get_container() -> Container:
    return build_container()


def render_sidebar(container: Container) -> None:
    st.sidebar.header("Documents")
    uploaded_files = st.sidebar.file_uploader(
        "Upload documents", type=["pdf", "txt", "md"], accept_multiple_files=True
    )

    if st.sidebar.button("Ingest", disabled=not uploaded_files):
        with st.sidebar.status("Ingesting documents..."):
            documents = [_load_uploaded_file(container, uploaded_file) for uploaded_file in uploaded_files]
            ingested_count = container.ingestion_service.ingest(documents)
        st.sidebar.success(f"Ingested {ingested_count} document(s).")


def _load_uploaded_file(container: Container, uploaded_file: object) -> Document:
    suffix = Path(uploaded_file.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name
    return container.document_loader.load(tmp_path, uploaded_file.name)


def render_chat(container: Container) -> None:
    if "history" not in st.session_state:
        st.session_state.history = []

    for turn in st.session_state.history:
        with st.chat_message(turn.role.value):
            st.markdown(turn.content)

    question = st.chat_input("Ask something about your documents")
    if not question:
        return

    st.session_state.history.append(ChatTurn(role=ChatRole.USER, content=question))
    with st.chat_message(ChatRole.USER.value):
        st.markdown(question)

    with st.chat_message(ChatRole.ASSISTANT.value):
        with st.spinner("Thinking..."):
            answer = container.chat_service.ask(question, st.session_state.history[:-1])
        st.markdown(answer.content)
        if answer.sources:
            with st.expander("Sources"):
                for source in answer.sources:
                    st.markdown(f"**{source.source}** — score {source.score:.2f}")
                    st.caption(source.content[:300])

    st.session_state.history.append(ChatTurn(role=ChatRole.ASSISTANT, content=answer.content))


def main() -> None:
    st.set_page_config(page_title="RagChat", page_icon="💬", layout="wide")
    st.title("RagChat")
    container = get_container()
    render_sidebar(container)
    render_chat(container)


if __name__ == "__main__":
    main()
