from __future__ import annotations

from llama_index.core import SimpleDirectoryReader

from ragchat.domain.models import Document


class FileDocumentLoader:
    def load(self, file_path: str, file_name: str) -> Document:
        reader = SimpleDirectoryReader(input_files=[file_path])
        pages = reader.load_data()
        content = "\n\n".join(page.text for page in pages)
        return Document(source=file_name, content=content)
