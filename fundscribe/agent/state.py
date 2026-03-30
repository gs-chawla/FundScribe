"""
LangGraph State for FundScribe Agent
--------------------------------------
Single TypedDict that flows through every node in the graph.
"""

from __future__ import annotations

from typing import Annotated, Any, Dict, List, Optional
from typing_extensions import TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class FundScribeState(TypedDict):
    """
    Shared state that every LangGraph node reads from and writes to.

    Fields are designed to be append-safe — nodes should only add or update
    fields they own, never delete fields set by earlier nodes.
    """

    # ── Mode & inputs ──────────────────────────────────────────────────
    mode: str
    """'report' | 'qa'"""

    file_paths: List[str]
    """Source document paths to ingest."""

    query: str
    """User question (Q&A mode) or report focus hint (report mode)."""

    report_type: str
    """quarterly_update | investor_letter | performance_summary | custom"""

    user_context: str
    """Free-text additional instructions passed by the user."""

    model: str
    """Anthropic model name to use for generation."""

    # ── RAG ───────────────────────────────────────────────────────────
    retrieved_chunks: List[Dict[str, Any]]
    """Chunks returned by the vector store for the current query."""

    # ── Extraction ────────────────────────────────────────────────────
    extraction_json: str
    """JSON string of extracted fund metrics (from FundExtractor)."""

    # ── Report generation loop ────────────────────────────────────────
    plan: str
    """Agent's plan for what to retrieve and write."""

    draft: str
    """Current draft of the report."""

    critique: str
    """Self-critique of the draft: what's missing or weak."""

    needs_refinement: bool
    """Whether the critique node determined a refinement pass is needed."""

    iterations: int
    """Number of critique→refine cycles completed."""

    max_iterations: int
    """Maximum refinement cycles before forcing END."""

    # ── Q&A ───────────────────────────────────────────────────────────
    answer: str
    """Answer to the user's question (Q&A mode)."""

    # ── Final output ──────────────────────────────────────────────────
    final_output: str
    """The finished report or answer ready for the user."""

    output_path: str
    """Path where the output was saved."""

    # ── Conversation history ──────────────────────────────────────────
    messages: Annotated[List[BaseMessage], add_messages]
    """Full message history (uses LangGraph's reducer for safe appending)."""


def initial_state(
    mode: str = "report",
    file_paths: List[str] = None,
    query: str = "",
    report_type: str = "quarterly_update",
    user_context: str = "",
    model: str = "claude-opus-4-6",
    max_iterations: int = 2,
) -> FundScribeState:
    """Build a clean initial state dict."""
    return FundScribeState(
        mode=mode,
        file_paths=file_paths or [],
        query=query,
        report_type=report_type,
        user_context=user_context,
        model=model,
        retrieved_chunks=[],
        extraction_json="{}",
        plan="",
        draft="",
        critique="",
        needs_refinement=False,
        iterations=0,
        max_iterations=max_iterations,
        answer="",
        final_output="",
        output_path="",
        messages=[],
    )
