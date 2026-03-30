#!/usr/bin/env python3
"""
FundScribe — Main Entry Point
==============================
Command-line interface for the FundScribe agentic fund reporting tool.

Modes:
  agent     LangGraph agent with RAG, planning, and self-critique (default)
  qa        Ask a question across your indexed fund documents

Usage examples:
  # LangGraph agent — agentic report with RAG + self-critique
  python main.py fund_report.pdf
  python main.py fund_report.pdf --report-type investor_letter
  python main.py report.pdf nav.csv --mode agent --report-type performance_summary

  # Q&A over indexed documents
  python main.py --mode qa --query "What is the net IRR of Horizon Growth Fund IV?"
  python main.py report.pdf --mode qa --query "What are the top 3 holdings?"

  # Options
  python main.py report.pdf --context "Focus on technology sector exposure"
  python main.py report.pdf --output-dir my_reports/
  python main.py report.pdf --model claude-sonnet-4-6

  # Info
  python main.py --list-report-types
  python main.py --list-samples

Environment:
  ANTHROPIC_API_KEY  Required. Set in environment or in a .env file.
"""

import argparse
import os
import sys
from pathlib import Path

# ── Load .env if present (optional dependency) ──────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ── Allow running from the project root without pip install ──────────────────
sys.path.insert(0, str(Path(__file__).parent))

from fundscribe.reporting.generator import GeneratedReport
from fundscribe.reporting.prompts import REPORT_TEMPLATES


# ── Constants ────────────────────────────────────────────────────────────────

VALID_REPORT_TYPES = list(REPORT_TEMPLATES.keys())

SAMPLE_FILES = [
    "data/samples/horizon_growth_fund_iv_q4_2024.txt",
    "data/samples/kpmg_illustrative_pe_fund_financials.txt",
    "data/samples/fund_nav_timeseries.csv",
    "data/samples/calpers_pe_portfolio_jun2024.csv",
    "data/samples/kpmg_illustrative_pe_fund_report.pdf",
]

REPORT_TYPE_DESCRIPTIONS = {
    "quarterly_update":    "Quarterly investor update with fund overview, performance, and portfolio activity",
    "investor_letter":     "GP-to-LP investor letter with executive summary and forward-looking commentary",
    "performance_summary": "Data-dense performance report for investment committees or boards",
    "custom":              "Custom report — provide full instructions via --context",
}

BANNER = """
╔══════════════════════════════════════════════════════╗
║          FundScribe — AI Fund Reporting              ║
║          Powered by Anthropic Claude                 ║
╚══════════════════════════════════════════════════════╝
"""


# ── CLI argument parser ──────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fundscribe",
        description="FundScribe: Agentic AI fund reporting automation.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Positional: files to process
    parser.add_argument(
        "files",
        nargs="*",
        metavar="FILE",
        help=(
            "Fund document(s) or directory to process: PDF, CSV, XLSX, or TXT. "
            "Pass a directory to auto-discover all supported files within it. "
            "If omitted, runs on built-in sample data."
        ),
    )

    # Mode selection
    parser.add_argument(
        "--mode",
        choices=["agent", "qa"],
        default="agent",
        help=(
            "Execution mode: "
            "'agent' = LangGraph agent with RAG + self-critique (default); "
            "'qa' = answer a question across indexed documents."
        ),
    )
    parser.add_argument(
        "--query", "-Q",
        default="",
        metavar="QUESTION",
        help="Question to answer in Q&A mode (--mode qa).",
    )

    # Report options
    parser.add_argument(
        "--report-type", "-r",
        choices=VALID_REPORT_TYPES,
        default="quarterly_update",
        metavar="TYPE",
        help=(
            f"Report type to generate. Choices: {', '.join(VALID_REPORT_TYPES)}. "
            f"Default: quarterly_update"
        ),
    )
    parser.add_argument(
        "--context", "-c",
        default="",
        metavar="TEXT",
        help="Additional instructions passed to the report generator (e.g. audience, focus area).",
    )

    # Output
    parser.add_argument(
        "--output-dir", "-o",
        default="output/",
        metavar="DIR",
        help="Directory to save generated reports and extraction JSON. Default: output/",
    )

    # Mode flags
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable streaming; wait for full report before printing.",
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress progress output (errors still shown).",
    )

    # Model
    parser.add_argument(
        "--model", "-m",
        default="claude-opus-4-6",
        metavar="MODEL",
        help="Anthropic model to use. Default: claude-opus-4-6",
    )

    # Info commands
    parser.add_argument(
        "--list-report-types",
        action="store_true",
        help="Print available report types and exit.",
    )
    parser.add_argument(
        "--list-samples",
        action="store_true",
        help="Print bundled sample data files and exit.",
    )

    return parser


# ── Helpers ──────────────────────────────────────────────────────────────────

def check_api_key() -> str:
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        print(
            "\n[ERROR] ANTHROPIC_API_KEY is not set.\n"
            "  Set it in your environment:\n"
            "    export ANTHROPIC_API_KEY=sk-ant-...\n"
            "  Or create a .env file in this directory with:\n"
            "    ANTHROPIC_API_KEY=sk-ant-...\n",
            file=sys.stderr,
        )
        sys.exit(1)
    return key


def resolve_files(files: list[str]) -> list[str]:
    """Resolve paths; expand directories; use sample data if no files given."""
    from fundscribe.ingestion import DocumentIngester

    if not files:
        root = Path(__file__).parent
        resolved = [str(root / rel) for rel in SAMPLE_FILES if (root / rel).exists()]
        if not resolved:
            print("[ERROR] No input files provided and sample data not found.", file=sys.stderr)
            sys.exit(1)
        print("No files provided — using sample data:\n" + "\n".join(f"  • {f}" for f in resolved))
        return resolved

    supported_exts = set(DocumentIngester().supported_extensions)
    expanded: list[str] = []
    missing: list[str] = []

    for entry in files:
        p = Path(entry)
        if p.is_dir():
            dir_files = sorted(
                str(f) for f in p.glob("*")
                if f.is_file() and f.suffix.lower() in supported_exts
            )
            if not dir_files:
                print(f"[WARNING] No supported files found in directory: {entry}", file=sys.stderr)
            else:
                print(f"Directory '{entry}': found {len(dir_files)} file(s):")
                for f in dir_files:
                    print(f"  • {Path(f).name}")
                expanded.extend(dir_files)
        elif not p.exists():
            missing.append(entry)
        else:
            expanded.append(entry)

    if missing:
        for f in missing:
            print(f"[ERROR] File not found: {f}", file=sys.stderr)
        sys.exit(1)

    if not expanded:
        print("[ERROR] No supported files to process.", file=sys.stderr)
        sys.exit(1)

    return expanded


def print_list_report_types():
    print("\nAvailable report types:")
    for rt, desc in REPORT_TYPE_DESCRIPTIONS.items():
        print(f"  {rt:<22}  {desc}")
    print()


def print_list_samples():
    root = Path(__file__).parent
    print("\nBundled sample data files:")
    for rel in SAMPLE_FILES:
        p = root / rel
        size = f"{p.stat().st_size // 1024}KB" if p.exists() else "missing"
        status = "✓" if p.exists() else "✗"
        print(f"  {status} {rel:<60} {size}")
    print()


def run_agent(args, files: list[str]):
    """Run the LangGraph agentic pipeline (report or Q&A mode)."""
    from fundscribe.agent import get_graph, initial_state
    import os

    mode = "qa" if args.mode == "qa" else "report"

    if mode == "qa" and not args.query:
        print("[ERROR] --query is required when using --mode qa.", file=sys.stderr)
        sys.exit(1)

    state = initial_state(
        mode=mode,
        file_paths=files,
        query=args.query,
        report_type=args.report_type,
        user_context=args.context,
        model=args.model,
        max_iterations=2,
    )

    print(f"\nMode         : agent ({mode})")
    print(f"Files        : {', '.join(Path(f).name for f in files)}")
    if mode == "qa":
        print(f"Question     : {args.query}")
    else:
        print(f"Report type  : {args.report_type}")
    print(f"Model        : {args.model}")
    print()

    graph = get_graph()
    result = graph.invoke(state)

    output = result.get("final_output", "")

    # Save output
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if mode == "qa":
        qa_content = f"# Q&A Answer\n\n**Question:** {args.query}\n\n---\n\n{output}"
        qa_report = GeneratedReport(
            report_type="custom",
            content=qa_content,
            source_document="Q&A"
        )
        qa_file = out_dir / "qa_answer.docx"
        qa_report.save_docx(str(qa_file))
    else:
        stem = Path(files[0]).stem if files else "report"
        report = GeneratedReport(
            report_type=args.report_type,
            content=output,
            source_document=files[0] if files else "report"
        )
        docx_file = out_dir / f"{stem}_{args.report_type}_agent.docx"
        report.save_docx(str(docx_file))

        # Also save extraction JSON if available
        extraction = result.get("extraction_json", "{}")
        json_file = out_dir / f"{stem}_extraction.json"
        json_file.write_text(extraction, encoding="utf-8")

    print(f"\n{'─' * 54}")
    if mode == "qa":
        print(f"✅ Agent output saved → {qa_file}")
    else:
        print(f"✅ Agent output saved → {docx_file}")
        print(f"   Extraction  → {json_file}")
        print(f"   Iterations  : {result.get('iterations', 0)}")

    return result


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = build_parser()
    args = parser.parse_args()

    # Info-only commands
    if args.list_report_types:
        print_list_report_types()
        return

    if args.list_samples:
        print_list_samples()
        return

    # Print banner
    if not args.quiet:
        print(BANNER)

    # API key check
    check_api_key()

    # Resolve input files
    files = resolve_files(args.files)

    # ── Agent / Q&A mode ──────────────────────────────────────────────────
    run_agent(args, files)


if __name__ == "__main__":
    main()
