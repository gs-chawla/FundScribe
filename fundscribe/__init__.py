"""
FundScribe — Agentic AI Fund Reporting Automation
==================================================
"""

from .config import FundScribeConfig
from .extraction import FundExtractor, ExtractionResult
from .reporting import ReportGenerator, GeneratedReport
from .ingestion import DocumentIngester, Document

__version__ = "0.1.0"

__all__ = [
    "FundScribeConfig",
    "FundExtractor",
    "ExtractionResult",
    "ReportGenerator",
    "GeneratedReport",
    "DocumentIngester",
    "Document",
]
