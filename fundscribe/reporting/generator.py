"""
FundScribe Report Generator
-----------------------------
Takes extracted fund data and generates professional fund reports using Claude.
Supports streaming output for real-time display.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Iterator, Literal, Optional

import anthropic

from ..config import FundScribeConfig, DEFAULT_CONFIG
from ..extraction.extractor import ExtractionResult
from .prompts import REPORT_SYSTEM_PROMPT, REPORT_TEMPLATES


ReportType = Literal[
    "quarterly_update",
    "investor_letter",
    "performance_summary",
    "custom",
]


@dataclass
class GeneratedReport:
    """The final output from the report generator."""

    report_type: str
    content: str                    # Full markdown report
    source_document: str
    word_count: int = 0

    def __post_init__(self):
        self.word_count = len(self.content.split())

    def save(self, path: str) -> None:
        """Save report as a markdown file."""
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.content)
        print(f"  [generator] Report saved → {path}")

    def save_docx(self, path: str) -> None:
        """Save report as a .docx Word document, converting markdown formatting."""
        from docx import Document as DocxDocument
        from docx.shared import Pt, RGBColor
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        import re

        doc = DocxDocument()

        # Set document title style margins
        section = doc.sections[0]
        section.top_margin = Pt(72)
        section.bottom_margin = Pt(72)
        section.left_margin = Pt(90)
        section.right_margin = Pt(90)

        def add_styled_run(paragraph, text: str) -> None:
            """Parse inline **bold** and add runs accordingly."""
            parts = re.split(r"(\*\*[^*]+\*\*)", text)
            for part in parts:
                if part.startswith("**") and part.endswith("**"):
                    run = paragraph.add_run(part[2:-2])
                    run.bold = True
                else:
                    paragraph.add_run(part)

        def parse_table(lines: list[str], start: int) -> tuple[int, list[list[str]]]:
            """Collect consecutive markdown table lines; return (end_index, rows)."""
            rows = []
            i = start
            while i < len(lines):
                line = lines[i].strip()
                if not line.startswith("|"):
                    break
                # Skip separator rows (e.g. |---|---|)
                if re.match(r"^\|[\s\-|:]+\|$", line):
                    i += 1
                    continue
                cells = [c.strip() for c in line.strip("|").split("|")]
                rows.append(cells)
                i += 1
            return i, rows

        lines = self.content.splitlines()
        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()

            # Headings
            if stripped.startswith("### "):
                doc.add_heading(stripped[4:], level=3)
                i += 1
            elif stripped.startswith("## "):
                doc.add_heading(stripped[3:], level=2)
                i += 1
            elif stripped.startswith("# "):
                doc.add_heading(stripped[2:], level=1)
                i += 1

            # Markdown table
            elif stripped.startswith("|"):
                i, rows = parse_table(lines, i)
                if rows:
                    col_count = max(len(r) for r in rows)
                    tbl = doc.add_table(rows=len(rows), cols=col_count)
                    tbl.style = "Table Grid"
                    for r_idx, row in enumerate(rows):
                        for c_idx, cell_text in enumerate(row):
                            cell = tbl.cell(r_idx, c_idx)
                            cell.text = ""
                            p = cell.paragraphs[0]
                            add_styled_run(p, cell_text)
                            if r_idx == 0:
                                for run in p.runs:
                                    run.bold = True
                    doc.add_paragraph()  # spacing after table

            # Bullet list items
            elif stripped.startswith("- ") or stripped.startswith("* "):
                p = doc.add_paragraph(style="List Bullet")
                add_styled_run(p, stripped[2:])
                i += 1

            # Horizontal rule
            elif stripped in ("---", "***", "___"):
                doc.add_paragraph("─" * 60)
                i += 1

            # Blank line → paragraph break (skip)
            elif stripped == "":
                i += 1

            # Normal paragraph
            else:
                p = doc.add_paragraph()
                add_styled_run(p, stripped)
                i += 1

        doc.save(path)
        print(f"  [generator] Report saved → {path}")


class ReportGenerator:
    """
    Generates fund reports from ExtractionResult objects.

    Usage:
        generator = ReportGenerator(config)

        # Stream to stdout
        report = generator.generate(extraction_result, report_type="quarterly_update")

        # Or with custom instructions
        report = generator.generate(
            extraction_result,
            report_type="custom",
            user_context="Write a 2-page executive summary for our investment committee.",
        )
    """

    def __init__(self, config: FundScribeConfig = DEFAULT_CONFIG):
        self.config = config
        self.client = anthropic.Anthropic(api_key=config.api_key)

    def generate(
        self,
        extraction: ExtractionResult,
        report_type: ReportType = "quarterly_update",
        user_context: str = "",
        stream_to_stdout: bool = True,
    ) -> GeneratedReport:
        """
        Generate a report from extracted fund data.

        Args:
            extraction:        ExtractionResult from FundExtractor
            report_type:       Type of report to generate
            user_context:      Optional additional instructions or context
            stream_to_stdout:  Print the report in real time as it generates

        Returns:
            GeneratedReport with the full markdown content
        """

        if self.config.verbose:
            print(f"\n  [generator] Drafting '{report_type}' report for: {extraction.source_document}")

        template = REPORT_TEMPLATES.get(report_type, REPORT_TEMPLATES["custom"])
        user_prompt = template.format(
            extracted_data_json=extraction.to_json(),
            user_context=user_context or "No additional context provided.",
        )

        if self.config.stream_reports:
            content = self._generate_streaming(
                user_prompt=user_prompt,
                stream_to_stdout=stream_to_stdout,
            )
        else:
            content = self._generate_blocking(user_prompt=user_prompt)

        return GeneratedReport(
            report_type=report_type,
            content=content,
            source_document=extraction.source_document,
        )

    # ------------------------------------------------------------------
    # Streaming generation
    # ------------------------------------------------------------------

    def _generate_streaming(
        self, user_prompt: str, stream_to_stdout: bool
    ) -> str:
        parts = []

        if stream_to_stdout:
            print("\n" + "─" * 60)

        with self.client.messages.stream(
            model=self.config.model,
            max_tokens=self.config.report_max_tokens,
            temperature=self.config.report_temperature,
            system=REPORT_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        ) as stream:
            for text in stream.text_stream:
                if stream_to_stdout:
                    print(text, end="", flush=True)
                parts.append(text)

        if stream_to_stdout:
            print("\n" + "─" * 60 + "\n")

        return "".join(parts)

    # ------------------------------------------------------------------
    # Blocking generation (non-streaming)
    # ------------------------------------------------------------------

    def _generate_blocking(self, user_prompt: str) -> str:
        response = self.client.messages.create(
            model=self.config.model,
            max_tokens=self.config.report_max_tokens,
            temperature=self.config.report_temperature,
            system=REPORT_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return response.content[0].text

    # ------------------------------------------------------------------
    # Convenience: stream report chunks as a generator
    # ------------------------------------------------------------------

    def stream_chunks(
        self,
        extraction: ExtractionResult,
        report_type: ReportType = "quarterly_update",
        user_context: str = "",
    ) -> Iterator[str]:
        """
        Yield report text chunks as they arrive from the API.
        Useful for web/API integrations.

        for chunk in generator.stream_chunks(extraction):
            send_to_client(chunk)
        """
        template = REPORT_TEMPLATES.get(report_type, REPORT_TEMPLATES["custom"])
        user_prompt = template.format(
            extracted_data_json=extraction.to_json(),
            user_context=user_context or "No additional context provided.",
        )

        with self.client.messages.stream(
            model=self.config.model,
            max_tokens=self.config.report_max_tokens,
            temperature=self.config.report_temperature,
            system=REPORT_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        ) as stream:
            for text in stream.text_stream:
                yield text
