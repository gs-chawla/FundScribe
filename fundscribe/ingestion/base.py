"""
Base loader interface for FundScribe document ingestion.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class Document:
    """Unified document representation used throughout the pipeline."""

    source_path: str
    source_type: str                        # "pdf" | "csv" | "excel" | "text"
    raw_text: str                           # Full extracted text
    tables: List[List[List[str]]] = field(default_factory=list)  # rows × cols
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def filename(self) -> str:
        return Path(self.source_path).name

    def summary(self) -> str:
        return (
            f"[{self.source_type.upper()}] {self.filename} — "
            f"{len(self.raw_text):,} chars, {len(self.tables)} table(s)"
        )


class BaseLoader(ABC):
    """All loaders implement this interface."""

    SUPPORTED_EXTENSIONS: tuple = ()

    def can_load(self, path: str) -> bool:
        return Path(path).suffix.lower() in self.SUPPORTED_EXTENSIONS

    @abstractmethod
    def load(self, path: str) -> Document:
        """Load a file and return a Document."""
        ...
