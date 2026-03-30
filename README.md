# FundScribe

AI-powered fund reporting automation for private markets. FundScribe ingests fund documents (PDFs, CSVs, spreadsheets) and generates institutional-quality investor reports using an agentic LangGraph pipeline powered by Anthropic Claude.

## Features

- **Structured extraction** — Claude tool use pulls fund metrics (IRR, NAV, TVPI, DPI, cash flows, portfolio data) directly from documents
- **RAG retrieval** — Documents are chunked, embedded, and stored in ChromaDB for semantic search
- **Agentic report generation** — Plan → Draft → Critique → Refine loop produces polished reports
- **Multiple report types** — Quarterly updates, investor letters, performance summaries, or custom
- **Q&A mode** — Ask questions across your indexed fund documents
- **DOCX output** — Reports saved as Word documents ready for distribution

## Architecture

```
Report mode:
  ingest → plan → retrieve → draft → critique → [refine →]* finalize → .docx

Q&A mode:
  ingest → retrieve → answer → finalize
```

## Installation

```bash
git clone https://github.com/gs-chawla/FundScribe.git
cd FundScribe
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Set your Anthropic API key:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
# or create a .env file:
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env
```

## Usage

```bash
# Generate a quarterly update from a PDF (default)
python main.py fund_report.pdf

# Choose a report type
python main.py fund_report.pdf --report-type investor_letter
python main.py fund_report.pdf --report-type performance_summary

# Multiple files (PDF + CSV)
python main.py report.pdf nav.csv --report-type performance_summary

# Process an entire directory
python main.py data/my_fund/

# Add custom instructions
python main.py report.pdf --context "Focus on technology sector exposure"

# Q&A over documents
python main.py --mode qa --query "What is the net IRR of the fund?"
python main.py report.pdf --mode qa --query "What are the top 3 holdings?"

# Run on bundled sample data
python main.py

# Use a specific model
python main.py report.pdf --model claude-sonnet-4-6

# Save output to a custom directory
python main.py report.pdf --output-dir my_reports/
```

## Report Types

| Type | Description |
|------|-------------|
| `quarterly_update` | Quarterly LP investor update with fund overview, performance, and portfolio activity |
| `investor_letter` | GP-to-LP letter with executive summary and forward-looking commentary |
| `performance_summary` | Data-dense report for investment committees or boards |
| `custom` | Fully custom — provide instructions via `--context` |

```bash
python main.py --list-report-types
```

## Supported File Types

| Format | Notes |
|--------|-------|
| `.pdf` | Text and table extraction via pdfplumber |
| `.csv` | Tabular data via pandas |
| `.xlsx` / `.xls` | Excel workbooks via pandas |
| `.txt` | Plain text fund documents |

## Output

Reports are saved to `output/` (configurable with `--output-dir`):

- `{filename}_{report_type}_agent.docx` — generated report
- `{filename}_extraction.json` — structured extracted data (for audit/debug)

## Sample Data

Bundled sample files are included in `data/samples/`:

```bash
python main.py --list-samples
```

## Options

```
positional arguments:
  FILE                  Fund document(s) or directory to process

options:
  --mode {agent,qa}     Execution mode (default: agent)
  --query, -Q           Question for Q&A mode
  --report-type, -r     Report type to generate (default: quarterly_update)
  --context, -c         Additional instructions for the report generator
  --output-dir, -o      Output directory (default: output/)
  --model, -m           Anthropic model to use (default: claude-opus-4-6)
  --no-stream           Disable streaming output
  --quiet, -q           Suppress progress output
  --list-report-types   Print available report types and exit
  --list-samples        Print bundled sample files and exit
```

## Requirements

- Python 3.10+
- `ANTHROPIC_API_KEY` from [console.anthropic.com](https://console.anthropic.com)
