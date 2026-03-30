"""
Plain-text Loader — reads .txt files into a Document.
"""

from pathlib import Path

from .base import BaseLoader, Document


class TextLoader(BaseLoader):
    SUPPORTED_EXTENSIONS = (".txt",)

    def load(self, path: str) -> Document:
        path = str(path)
        raw_text = Path(path).read_text(encoding="utf-8", errors="replace")
        return Document(
            source_path=path,
            source_type="text",
            raw_text=raw_text,
            tables=[],
            metadata={"loader": "text"},
        )
