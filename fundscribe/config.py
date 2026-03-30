"""
FundScribe Configuration
------------------------
Central config for model settings, prompts, and pipeline behaviour.
"""

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class FundScribeConfig:
    # Anthropic
    api_key: str = field(default_factory=lambda: os.environ.get("ANTHROPIC_API_KEY", ""))
    model: str = "claude-opus-4-6"

    # Extraction
    extraction_max_tokens: int = 4096
    extraction_temperature: float = 0.0   # deterministic for structured data

    # Reporting
    report_max_tokens: int = 8192
    report_temperature: float = 0.3
    stream_reports: bool = True

    # Pipeline
    verbose: bool = True

    def validate(self):
        if not self.api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY is not set. "
                "Export it as an environment variable or pass it explicitly."
            )


# Singleton-style default config — override per-run as needed
DEFAULT_CONFIG = FundScribeConfig()
