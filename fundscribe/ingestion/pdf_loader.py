"""
PDF Loader — extracts text and tables from fund PDFs.

Uses pdfplumber (preferred) with a pypdf fallback for robustness.
"""

from pathlib import Path
from typing import List

from .base import BaseLoader, Document


class PDFLoader(BaseLoader):
    SUPPORTED_EXTENSIONS = (".pdf",)

    def load(self, path: str) -> Document:
        path = str(path)
        try:
            return self._load_pdfplumber(path)
        except ImportError:
            return self._load_pypdf(path)

    # ------------------------------------------------------------------
    # pdfplumber (rich table extraction)
    # ------------------------------------------------------------------
    def _load_pdfplumber(self, path: str) -> Document:
        import pdfplumber  # type: ignore

        text_parts: List[str] = []
        tables: List[List[List[str]]] = []

        with pdfplumber.open(path) as pdf:
            num_pages = len(pdf.pages)
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                text_parts.append(page_text)

                for table in page.extract_tables():
                    # Normalise None cells to empty strings
                    clean = [
                        [cell if cell is not None else "" for cell in row]
                        for row in table
                    ]
                    tables.append(clean)

        return Document(
            source_path=path,
            source_type="pdf",
            raw_text="\n\n".join(text_parts),
            tables=tables,
            metadata={"page_count": num_pages, "loader": "pdfplumber"},
        )

    # ------------------------------------------------------------------
    # pypdf fallback (text only)
    # ------------------------------------------------------------------
    def _load_pypdf(self, path: str) -> Document:
        try:
            from pypdf import PdfReader  # type: ignore
        except ImportError:
            raise ImportError(
                "Neither pdfplumber nor pypdf is installed. "
                "Run: pip install pdfplumber"
            )

        reader = PdfReader(path)
        text_parts = [page.extract_text() or "" for page in reader.pages]

        return Document(
            source_path=path,
            source_type="pdf",
            raw_text="\n\n".join(text_parts),
            tables=[],
            metadata={"page_count": len(reader.pages), "loader": "pypdf"},
        )
