"""
FundScribe Extraction Engine
-----------------------------
Uses Claude with structured tool use to extract fund metrics from documents.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import anthropic

from ..config import FundScribeConfig, DEFAULT_CONFIG
from ..ingestion.base import Document
from .tools import FUND_EXTRACTION_TOOLS


# ---------------------------------------------------------------------------
# Output model
# ---------------------------------------------------------------------------

@dataclass
class ExtractionResult:
    """Structured output from the extraction pass."""

    source_document: str
    fund_overview: Dict[str, Any] = field(default_factory=dict)
    performance_metrics: Dict[str, Any] = field(default_factory=dict)
    portfolio_summary: Dict[str, Any] = field(default_factory=dict)
    cash_flows: Dict[str, Any] = field(default_factory=dict)
    key_highlights: Dict[str, Any] = field(default_factory=dict)

    # Raw tool call results for auditing
    raw_tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_document": self.source_document,
            "fund_overview": self.fund_overview,
            "performance_metrics": self.performance_metrics,
            "portfolio_summary": self.portfolio_summary,
            "cash_flows": self.cash_flows,
            "key_highlights": self.key_highlights,
            "warnings": self.warnings,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)


# ---------------------------------------------------------------------------
# Extraction engine
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are FundScribe, an expert financial analyst specialising in \
private market fund reporting. Your job is to carefully read fund documents and extract \
structured data using the provided tools.

Guidelines:
- Call ALL relevant tools — do not skip any that could yield data from the document.
- Only populate fields you can directly support from the text. Do not guess or hallucinate values.
- If a value is ambiguous or has multiple interpretations, pick the most conservative / \
  explicit one and note it in warnings.
- Monetary values should be normalised to USD millions (USD mn) where possible.
- Percentages should be expressed as plain numbers (e.g. 12.5 for 12.5%, NOT 0.125).
"""

USER_PROMPT_TEMPLATE = """Please extract all available fund data from the following document.

Document: {filename}
Source type: {source_type}

--- DOCUMENT CONTENT START ---
{content}
--- DOCUMENT CONTENT END ---

Use the available tools to extract every piece of structured data you can find. \
Call as many tools as are relevant."""


class FundExtractor:
    """
    Extracts structured fund metrics from a Document using Claude tool use.

    Usage:
        extractor = FundExtractor(config)
        result = extractor.extract(document)
    """

    def __init__(self, config: FundScribeConfig = DEFAULT_CONFIG):
        self.config = config
        self.client = anthropic.Anthropic(api_key=config.api_key)

    def extract(self, doc: Document) -> ExtractionResult:
        """Run the full extraction agentic loop on a Document."""

        if self.config.verbose:
            print(f"  [extractor] Processing: {doc.summary()}")

        # Truncate very long documents to fit context window (rough heuristic)
        content = self._prepare_content(doc)

        messages = [
            {
                "role": "user",
                "content": USER_PROMPT_TEMPLATE.format(
                    filename=doc.filename,
                    source_type=doc.source_type,
                    content=content,
                ),
            }
        ]

        result = ExtractionResult(source_document=doc.filename)

        # Agentic tool-use loop
        while True:
            response = self.client.messages.create(
                model=self.config.model,
                max_tokens=self.config.extraction_max_tokens,
                temperature=self.config.extraction_temperature,
                system=SYSTEM_PROMPT,
                tools=FUND_EXTRACTION_TOOLS,
                messages=messages,
            )

            # Collect any tool calls from this turn
            tool_use_blocks = [b for b in response.content if b.type == "tool_use"]

            if tool_use_blocks:
                # Process each tool call and build tool results
                tool_results = []
                for block in tool_use_blocks:
                    self._apply_tool_result(result, block.name, block.input)
                    result.raw_tool_calls.append(
                        {"tool": block.name, "input": block.input}
                    )
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": "Extraction recorded.",
                        }
                    )

                    if self.config.verbose:
                        print(f"    → Tool called: {block.name}")

                # Continue the loop with tool results fed back
                messages.append({"role": "assistant", "content": response.content})
                messages.append({"role": "user", "content": tool_results})

            # Stop when Claude is done (end_turn or no more tool use)
            if response.stop_reason == "end_turn" or not tool_use_blocks:
                break

        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _prepare_content(self, doc: Document, max_chars: int = 80_000) -> str:
        """Build the text content to pass to Claude, including table representation."""
        parts = [doc.raw_text]

        if doc.tables:
            parts.append("\n\n=== EXTRACTED TABLES ===")
            for i, table in enumerate(doc.tables, 1):
                parts.append(f"\n--- Table {i} ---")
                for row in table:
                    parts.append(" | ".join(row))

        content = "\n".join(parts)

        if len(content) > max_chars:
            content = content[:max_chars] + "\n\n[... document truncated for context window ...]"

        return content

    def _apply_tool_result(
        self, result: ExtractionResult, tool_name: str, data: Dict[str, Any]
    ) -> None:
        """Map tool call output to the appropriate field on ExtractionResult."""
        mapping = {
            "extract_fund_overview": "fund_overview",
            "extract_performance_metrics": "performance_metrics",
            "extract_portfolio_summary": "portfolio_summary",
            "extract_cash_flows": "cash_flows",
            "extract_key_highlights": "key_highlights",
        }
        attr = mapping.get(tool_name)
        if attr:
            # Merge — later calls can enrich earlier ones
            existing = getattr(result, attr)
            existing.update({k: v for k, v in data.items() if v is not None})
        else:
            result.warnings.append(f"Unknown tool called: {tool_name}")
