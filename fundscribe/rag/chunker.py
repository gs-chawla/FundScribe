"""
Document Chunker
----------------
Splits Document objects into overlapping text chunks for embedding.
Preserves source metadata so every chunk can be traced back to its origin.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from ..ingestion.base import Document


@dataclass
class Chunk:
    """A single text chunk ready for embedding."""

    text: str
    chunk_id: str                   # "<source_stem>_chunk_<n>"
    source_document: str            # original filename
    source_type: str                # pdf | csv | text | excel
    chunk_index: int
    metadata: dict = field(default_factory=dict)


class DocumentChunker:
    """
    Splits documents into overlapping chunks.

    Args:
        chunk_size:    Target character count per chunk.
        chunk_overlap: Overlap between consecutive chunks (characters).
        min_chunk_size: Chunks smaller than this are discarded.
    """

    def __init__(
        self,
        chunk_size: int = 1200,
        chunk_overlap: int = 200,
        min_chunk_size: int = 100,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    def chunk_document(self, doc: Document) -> List[Chunk]:
        """Chunk a single Document into overlapping text segments."""
        text = self._build_text(doc)
        raw_chunks = self._split(text)

        from pathlib import Path
        stem = Path(doc.source_path).stem

        chunks = []
        for i, chunk_text in enumerate(raw_chunks):
            if len(chunk_text.strip()) < self.min_chunk_size:
                continue
            chunks.append(
                Chunk(
                    text=chunk_text.strip(),
                    chunk_id=f"{stem}_chunk_{i:04d}",
                    source_document=doc.filename,
                    source_type=doc.source_type,
                    chunk_index=i,
                    metadata={
                        "source_path": doc.source_path,
                        **{k: str(v) for k, v in doc.metadata.items()},
                    },
                )
            )
        return chunks

    def chunk_documents(self, docs: List[Document]) -> List[Chunk]:
        """Chunk a list of Documents."""
        all_chunks: List[Chunk] = []
        for doc in docs:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_text(self, doc: Document) -> str:
        """Combine raw text and table representations into a single string."""
        parts = [doc.raw_text]
        if doc.tables:
            for i, table in enumerate(doc.tables, 1):
                parts.append(f"\n[Table {i}]")
                for row in table:
                    parts.append(" | ".join(str(c) for c in row))
        return "\n".join(parts)

    def _split(self, text: str) -> List[str]:
        """Split text by paragraphs first, then enforce chunk_size."""
        # Prefer paragraph breaks as natural split points
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

        chunks: List[str] = []
        current = ""

        for para in paragraphs:
            if len(current) + len(para) + 2 <= self.chunk_size:
                current = (current + "\n\n" + para).strip()
            else:
                if current:
                    chunks.append(current)
                # Para itself may exceed chunk_size — hard split it
                if len(para) > self.chunk_size:
                    for hard_chunk in self._hard_split(para):
                        chunks.append(hard_chunk)
                    current = ""
                else:
                    # Start new chunk with overlap from previous
                    overlap_text = current[-self.chunk_overlap:] if current else ""
                    current = (overlap_text + "\n\n" + para).strip()

        if current:
            chunks.append(current)

        return chunks

    def _hard_split(self, text: str) -> List[str]:
        """Force-split text that exceeds chunk_size."""
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunks.append(text[start:end])
            start += self.chunk_size - self.chunk_overlap
        return chunks
