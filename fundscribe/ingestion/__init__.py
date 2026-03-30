"""
FundScribe Ingestion Layer
--------------------------
Loads fund documents (PDF, CSV, Excel, TXT) into a unified Document format.
"""

from pathlib import Path

from .base import BaseLoader, Document
from .pdf_loader import PDFLoader
from .tabular_loader import TabularLoader
from .text_loader import TextLoader


class DocumentIngester:
    """
    Routes files to the correct loader and returns unified Documents.

    Usage:
        ingester = DocumentIngester()
        docs = ingester.load_all(["fund_report.pdf", "nav_data.csv"])
        docs = ingester.load_directory("data/funds/")
    """

    def __init__(self):
        self._loaders = [PDFLoader(), TabularLoader(), TextLoader()]

    @property
    def supported_extensions(self) -> list[str]:
        exts = []
        for loader in self._loaders:
            exts.extend(loader.SUPPORTED_EXTENSIONS)
        return exts

    def load(self, path: str) -> Document:
        for loader in self._loaders:
            if loader.can_load(path):
                return loader.load(path)
        raise ValueError(
            f"No loader available for '{path}'. "
            f"Supported: {', '.join(e.lstrip('.').upper() for e in self.supported_extensions)}"
        )

    def load_all(self, paths: list[str]) -> list[Document]:
        docs = []
        for path in paths:
            try:
                doc = self.load(path)
                docs.append(doc)
            except Exception as e:
                print(f"  [ingestion] Warning: could not load '{path}': {e}")
        return docs

    def load_directory(self, directory: str, recursive: bool = False) -> list[Document]:
        """
        Discover and load all supported files in a directory.

        Args:
            directory: Path to the directory to scan.
            recursive: If True, scans sub-directories as well.
        """
        dir_path = Path(directory)
        if not dir_path.is_dir():
            raise ValueError(f"Not a directory: '{directory}'")

        glob_pattern = "**/*" if recursive else "*"
        found = sorted(
            p for p in dir_path.glob(glob_pattern)
            if p.is_file() and p.suffix.lower() in self.supported_extensions
        )

        if not found:
            print(f"  [ingestion] No supported files found in '{directory}'.")
            return []

        print(f"  [ingestion] Found {len(found)} file(s) in '{directory}':")
        for p in found:
            print(f"    • {p.name}")

        return self.load_all([str(p) for p in found])


__all__ = ["DocumentIngester", "Document", "BaseLoader"]
