"""
FundScribe LangGraph
---------------------
Assembles the StateGraph from nodes and wires up all edges.

Graph topology:

  Report mode:
    START → ingest → [plan] → retrieve → draft → critique
                                                      │
                                          ┌───────────┴───────────┐
                                    needs_refinement?        approved?
                                          │                        │
                                        refine              finalize → END
                                          │
                                    (back to critique, max N times)

  Q&A mode:
    START → ingest → retrieve → answer → finalize → END
"""

from __future__ import annotations

from langgraph.graph import StateGraph, START, END

from .state import FundScribeState
from .nodes import (
    node_ingest,
    node_plan,
    node_retrieve,
    node_draft,
    node_critique,
    node_refine,
    node_answer,
    node_finalize,
    route_by_mode,
    route_after_critique,
)


def build_graph():
    """
    Build and compile the FundScribe LangGraph.

    Returns:
        A compiled LangGraph runnable.
    """
    g = StateGraph(FundScribeState)

    # ── Register nodes ───────────────────────────────────────────────
    g.add_node("ingest",   node_ingest)
    g.add_node("plan",     node_plan)
    g.add_node("retrieve", node_retrieve)
    g.add_node("draft",    node_draft)
    g.add_node("critique", node_critique)
    g.add_node("refine",   node_refine)
    g.add_node("answer",   node_answer)
    g.add_node("finalize", node_finalize)

    # ── Entry edge ───────────────────────────────────────────────────
    g.add_edge(START, "ingest")

    # ── Route after ingest based on mode ────────────────────────────
    g.add_conditional_edges(
        "ingest",
        route_by_mode,
        {"plan": "plan", "retrieve": "retrieve"},
    )

    # ── Report path ──────────────────────────────────────────────────
    g.add_edge("plan", "retrieve")

    # After retrieve, branch: report mode → draft, qa mode → answer
    g.add_conditional_edges(
        "retrieve",
        lambda s: "draft" if s["mode"] == "report" else "answer",
        {"draft": "draft", "answer": "answer"},
    )

    g.add_edge("draft", "critique")

    # Conditional: critique decides whether to refine or finalize
    g.add_conditional_edges(
        "critique",
        route_after_critique,
        {"refine": "refine", "finalize": "finalize"},
    )

    # Refine loops back to critique for another pass
    g.add_edge("refine", "critique")

    # ── Q&A path ─────────────────────────────────────────────────────
    g.add_edge("answer", "finalize")

    # ── Exit ────────────────────────────────────────────────────────
    g.add_edge("finalize", END)

    return g.compile()


# Module-level compiled graph (lazy singleton)
_compiled_graph = None


def get_graph():
    """Return the compiled graph, building it on first call."""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph
