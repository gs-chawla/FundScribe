"""
LangGraph Node Functions for FundScribe Agent
-----------------------------------------------
Each function takes FundScribeState and returns a dict of updated fields.

Node execution order (report mode):
  ingest → plan → retrieve → extract → draft → critique → [refine →]* finalize

Node execution order (qa mode):
  ingest → retrieve → answer → finalize
"""

from __future__ import annotations

import json
from typing import Any, Dict

import anthropic

from ..config import FundScribeConfig
from ..ingestion import DocumentIngester
from ..extraction import FundExtractor
from ..rag import RAGIndex
from .state import FundScribeState


# ── Shared RAG index (module-level singleton so it persists across nodes) ───
_rag_index: RAGIndex | None = None

def get_rag_index(persist_dir: str = ".chroma") -> RAGIndex:
    global _rag_index
    if _rag_index is None:
        _rag_index = RAGIndex(persist_dir=persist_dir)
    return _rag_index


def _client(state: FundScribeState) -> anthropic.Anthropic:
    """Return an Anthropic client from state config."""
    import os
    return anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))


def _call_claude(state: FundScribeState, system: str, user: str, max_tokens: int = 4096) -> str:
    """Convenience: call Claude and return the text response."""
    response = _client(state).messages.create(
        model=state["model"],
        max_tokens=max_tokens,
        temperature=0.3,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return response.content[0].text.strip()


# ═══════════════════════════════════════════════════════════════════════════
# NODE 1 — ingest
# ═══════════════════════════════════════════════════════════════════════════

def node_ingest(state: FundScribeState) -> Dict[str, Any]:
    """
    Load documents from file_paths, chunk them, and embed into ChromaDB.
    Also runs structured extraction for the report pipeline.
    """
    print("\n[agent] ── Node: ingest ──────────────────────────────────")

    file_paths = state["file_paths"]
    if not file_paths:
        print("  No files to ingest.")
        return {"extraction_json": "{}"}

    # ── Ingest documents ──────────────────────────────────────────────
    ingester = DocumentIngester()
    documents = ingester.load_all(file_paths)
    print(f"  Loaded {len(documents)} document(s).")

    # ── Embed into RAG index ──────────────────────────────────────────
    rag = get_rag_index()
    added = rag.ingest(documents, verbose=True)
    stats = rag.stats()
    print(f"  Vector store: {stats['total_chunks']} total chunks | sources: {stats['sources']}")

    # ── Structured extraction (for report mode) ───────────────────────
    extraction_json = "{}"
    if state["mode"] == "report":
        config = FundScribeConfig(model=state["model"])
        extractor = FundExtractor(config)
        merged: Dict[str, Any] = {
            "fund_overview": {},
            "performance_metrics": {},
            "portfolio_summary": {},
            "cash_flows": {},
            "key_highlights": {},
        }
        for doc in documents:
            result = extractor.extract(doc)
            for key in merged:
                merged[key].update(getattr(result, key, {}))
        extraction_json = json.dumps(merged, indent=2, default=str)

    return {"extraction_json": extraction_json}


# ═══════════════════════════════════════════════════════════════════════════
# NODE 2a — plan  (report mode only)
# ═══════════════════════════════════════════════════════════════════════════

PLAN_SYSTEM = """You are FundScribe, an expert fund analyst and report writer.
Your task is to plan a high-quality fund report before writing it.
Be concise and structured. Output a numbered plan only."""

def node_plan(state: FundScribeState) -> Dict[str, Any]:
    """
    Decide what sections to write, what data to retrieve, and what to emphasise.
    """
    print("\n[agent] ── Node: plan ────────────────────────────────────")

    extraction = json.loads(state["extraction_json"])
    fund_name = extraction.get("fund_overview", {}).get("fund_name", "the fund")

    user_prompt = f"""
You are about to write a '{state["report_type"]}' report for: {fund_name}

Extracted fund data summary:
{state["extraction_json"][:2000]}

User context: {state["user_context"] or "None provided."}

Plan the report:
1. List the key sections you will write (3-6 sections).
2. Note the 2-3 most important data points to highlight.
3. Identify any gaps in the data that need to be flagged.
4. State the tone and audience for this report type.
"""

    plan = _call_claude(state, PLAN_SYSTEM, user_prompt, max_tokens=800)
    print(f"  Plan drafted ({len(plan.split())} words).")
    return {"plan": plan}


# ═══════════════════════════════════════════════════════════════════════════
# NODE 3 — retrieve
# ═══════════════════════════════════════════════════════════════════════════

def node_retrieve(state: FundScribeState) -> Dict[str, Any]:
    """
    Query the vector store to fetch relevant chunks for the current task.
    Uses the plan (report mode) or user query (qa mode) as the search query.
    """
    print("\n[agent] ── Node: retrieve ────────────────────────────────")

    rag = get_rag_index()

    if state["mode"] == "qa":
        search_query = state["query"]
    else:
        # Combine plan + extraction highlights as the retrieval query
        extraction = json.loads(state["extraction_json"])
        fund_name = extraction.get("fund_overview", {}).get("fund_name", "fund")
        search_query = f"{state['report_type']} {fund_name} performance IRR NAV portfolio {state['plan'][:300]}"

    chunks = rag.retrieve(search_query, n_results=8)
    print(f"  Retrieved {len(chunks)} chunk(s). Top score: {chunks[0]['score'] if chunks else 'n/a'}")

    for i, c in enumerate(chunks[:3]):
        print(f"    [{i+1}] {c['source_document']} (score={c['score']:.3f}): {c['text'][:80]}...")

    return {"retrieved_chunks": chunks}


# ═══════════════════════════════════════════════════════════════════════════
# NODE 4a — draft  (report mode)
# ═══════════════════════════════════════════════════════════════════════════

DRAFT_SYSTEM = """You are FundScribe, a professional fund reporting specialist.
Write clear, data-driven, institutional-quality fund reports in markdown.
Only include facts supported by the provided data. Use ## for sections."""

def node_draft(state: FundScribeState) -> Dict[str, Any]:
    """
    Write an initial draft report using extracted data + RAG context.
    """
    print("\n[agent] ── Node: draft ───────────────────────────────────")

    rag_context = "\n\n---\n\n".join(
        f"[Source: {c['source_document']}]\n{c['text']}"
        for c in state["retrieved_chunks"]
    )

    user_prompt = f"""
Write a '{state["report_type"]}' report following this plan:

{state["plan"]}

Structured extracted data:
{state["extraction_json"]}

Additional context from source documents (via RAG):
{rag_context or "No additional context retrieved."}

User instructions: {state["user_context"] or "None."}

Write the full report in markdown now.
"""

    draft = _call_claude(state, DRAFT_SYSTEM, user_prompt, max_tokens=6000)
    print(f"  Draft written ({len(draft.split())} words).")
    return {"draft": draft}


# ═══════════════════════════════════════════════════════════════════════════
# NODE 5 — critique  (report mode)
# ═══════════════════════════════════════════════════════════════════════════

CRITIQUE_SYSTEM = """You are a rigorous senior editor reviewing a fund report draft.
Your job is to find weaknesses, missing data, factual issues, and structural problems.
Be specific and actionable. If the report is good enough, say APPROVED."""

def node_critique(state: FundScribeState) -> Dict[str, Any]:
    """
    Self-review the draft and decide if a refinement pass is needed.
    Sets needs_refinement=True if significant issues are found.
    """
    print("\n[agent] ── Node: critique ────────────────────────────────")

    iterations = state.get("iterations", 0)
    max_iter = state.get("max_iterations", 2)

    if iterations >= max_iter:
        print(f"  Max iterations ({max_iter}) reached — skipping critique.")
        return {"needs_refinement": False, "critique": "Max iterations reached."}

    user_prompt = f"""
Review this fund report draft and identify up to 5 specific issues:

--- DRAFT START ---
{state["draft"]}
--- DRAFT END ---

Available source data:
{state["extraction_json"][:1500]}

For each issue: describe the problem and what should be done to fix it.
If the draft is complete and accurate, output exactly: APPROVED
"""

    critique = _call_claude(state, CRITIQUE_SYSTEM, user_prompt, max_tokens=1000)
    needs_refinement = "APPROVED" not in critique.upper()

    if needs_refinement:
        print(f"  Critique found issues (iteration {iterations + 1}/{max_iter}): {critique[:120]}...")
    else:
        print("  Critique: APPROVED ✓")

    return {
        "critique": critique,
        "needs_refinement": needs_refinement,
        "iterations": iterations + 1,
    }


# ═══════════════════════════════════════════════════════════════════════════
# NODE 6 — refine  (report mode, conditional)
# ═══════════════════════════════════════════════════════════════════════════

REFINE_SYSTEM = """You are FundScribe. You are revising a fund report draft based on
editorial feedback. Apply all feedback, improve the weak sections, and produce
a polished final version. Keep what was good. Output the full revised report."""

def node_refine(state: FundScribeState) -> Dict[str, Any]:
    """
    Incorporate critique feedback and produce an improved draft.
    """
    print("\n[agent] ── Node: refine ──────────────────────────────────")

    user_prompt = f"""
Revise this fund report based on the critique below.

--- CURRENT DRAFT ---
{state["draft"]}

--- CRITIQUE ---
{state["critique"]}

--- EXTRACTED DATA (for filling gaps) ---
{state["extraction_json"]}

--- RAG CONTEXT ---
{chr(10).join(c['text'] for c in state['retrieved_chunks'][:4])}

Output the complete revised report in markdown.
"""

    refined = _call_claude(state, REFINE_SYSTEM, user_prompt, max_tokens=6000)
    print(f"  Refined draft ({len(refined.split())} words).")
    return {"draft": refined}


# ═══════════════════════════════════════════════════════════════════════════
# NODE 4b — answer  (Q&A mode)
# ═══════════════════════════════════════════════════════════════════════════

ANSWER_SYSTEM = """You are FundScribe, an expert private market fund analyst.
Answer questions accurately using only the provided document excerpts.
Cite the source document for each fact. If the answer is not in the sources,
say so clearly. Be concise and professional."""

def node_answer(state: FundScribeState) -> Dict[str, Any]:
    """
    Answer the user's question using RAG-retrieved chunks.
    """
    print("\n[agent] ── Node: answer ──────────────────────────────────")

    rag_context = "\n\n---\n\n".join(
        f"[Source: {c['source_document']} | relevance: {c['score']:.2f}]\n{c['text']}"
        for c in state["retrieved_chunks"]
    )

    user_prompt = f"""
Question: {state["query"]}

Relevant document excerpts:
{rag_context or "No relevant documents found."}

Answer the question based solely on the excerpts above.
"""

    answer = _call_claude(state, ANSWER_SYSTEM, user_prompt, max_tokens=2000)
    print(f"  Answer generated ({len(answer.split())} words).")
    return {"answer": answer}


# ═══════════════════════════════════════════════════════════════════════════
# NODE 7 — finalize
# ═══════════════════════════════════════════════════════════════════════════

def node_finalize(state: FundScribeState) -> Dict[str, Any]:
    """
    Set final_output from the appropriate field depending on mode.
    """
    print("\n[agent] ── Node: finalize ────────────────────────────────")

    if state["mode"] == "qa":
        final = state["answer"]
    else:
        final = state["draft"]

    word_count = len(final.split())
    print(f"  Final output: {word_count} words ({state['mode']} mode).")

    return {"final_output": final}


# ═══════════════════════════════════════════════════════════════════════════
# ROUTING FUNCTIONS  (used as conditional_edges)
# ═══════════════════════════════════════════════════════════════════════════

def route_by_mode(state: FundScribeState) -> str:
    """After ingestion, route to plan (report) or retrieve (qa)."""
    return "plan" if state["mode"] == "report" else "retrieve"


def route_after_critique(state: FundScribeState) -> str:
    """After critique, route to refine or finalize."""
    if state.get("needs_refinement", False):
        return "refine"
    return "finalize"
