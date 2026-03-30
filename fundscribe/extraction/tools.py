"""
Claude tool definitions for structured fund data extraction.

Each tool maps to a category of fund metrics. Claude decides which
tools to call based on the document content, then we collect the results.
"""

from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# Tool schemas (Anthropic tool_use format)
# ---------------------------------------------------------------------------

FUND_EXTRACTION_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "extract_fund_overview",
        "description": (
            "Extract high-level fund identification and overview information "
            "such as fund name, manager, strategy, vintage year, and fund size."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "fund_name": {"type": "string", "description": "Full legal name of the fund"},
                "fund_manager": {"type": "string", "description": "Name of the fund manager / GP"},
                "strategy": {
                    "type": "string",
                    "description": "Investment strategy (e.g. buyout, venture, credit, real estate)",
                },
                "vintage_year": {"type": "integer", "description": "Year the fund was established"},
                "fund_size_usd_mn": {
                    "type": "number",
                    "description": "Total committed capital in USD millions",
                },
                "currency": {"type": "string", "description": "Reporting currency (e.g. USD, EUR)"},
                "reporting_period": {
                    "type": "string",
                    "description": "Period covered by this report (e.g. Q4 2024, FY2024)",
                },
            },
            "required": ["fund_name"],
        },
    },
    {
        "name": "extract_performance_metrics",
        "description": (
            "Extract fund performance metrics including IRR, TVPI, DPI, RVPI, "
            "NAV, called capital, distributed capital, and benchmark comparisons."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "net_irr_pct": {"type": "number", "description": "Net IRR as a percentage"},
                "gross_irr_pct": {"type": "number", "description": "Gross IRR as a percentage"},
                "tvpi": {"type": "number", "description": "Total Value to Paid-In (TVPI) multiple"},
                "dpi": {"type": "number", "description": "Distributions to Paid-In (DPI) multiple"},
                "rvpi": {"type": "number", "description": "Residual Value to Paid-In (RVPI) multiple"},
                "nav_usd_mn": {"type": "number", "description": "Net Asset Value in USD millions"},
                "called_capital_pct": {
                    "type": "number",
                    "description": "Percentage of committed capital called",
                },
                "distributed_capital_usd_mn": {
                    "type": "number",
                    "description": "Total distributions in USD millions",
                },
                "benchmark_irr_pct": {
                    "type": "number",
                    "description": "Benchmark or peer median IRR for comparison",
                },
                "as_of_date": {
                    "type": "string",
                    "description": "Date these metrics are as of (ISO format YYYY-MM-DD if available)",
                },
            },
            "required": [],
        },
    },
    {
        "name": "extract_portfolio_summary",
        "description": (
            "Extract a summary of portfolio companies / investments, including "
            "count, sector breakdown, geographic exposure, and top holdings."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "num_investments": {
                    "type": "integer",
                    "description": "Total number of portfolio investments",
                },
                "active_investments": {"type": "integer", "description": "Number of active holdings"},
                "realised_investments": {
                    "type": "integer",
                    "description": "Number of fully exited / realised investments",
                },
                "sector_breakdown": {
                    "type": "object",
                    "description": "Sector name → percentage allocation (e.g. {'Technology': 35.0})",
                    "additionalProperties": {"type": "number"},
                },
                "geography_breakdown": {
                    "type": "object",
                    "description": "Region/country → percentage allocation",
                    "additionalProperties": {"type": "number"},
                },
                "top_holdings": {
                    "type": "array",
                    "description": "List of top holdings by value",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "sector": {"type": "string"},
                            "nav_pct": {"type": "number", "description": "% of total NAV"},
                            "cost_usd_mn": {"type": "number"},
                            "fair_value_usd_mn": {"type": "number"},
                        },
                        "required": ["name"],
                    },
                },
            },
            "required": [],
        },
    },
    {
        "name": "extract_cash_flows",
        "description": (
            "Extract capital call and distribution information for the reporting period."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "period_calls_usd_mn": {
                    "type": "number",
                    "description": "Capital called in this reporting period (USD millions)",
                },
                "period_distributions_usd_mn": {
                    "type": "number",
                    "description": "Distributions made in this period (USD millions)",
                },
                "cumulative_calls_usd_mn": {
                    "type": "number",
                    "description": "Total cumulative capital called since inception",
                },
                "cumulative_distributions_usd_mn": {
                    "type": "number",
                    "description": "Total cumulative distributions since inception",
                },
                "unfunded_commitment_usd_mn": {
                    "type": "number",
                    "description": "Remaining uncalled / unfunded commitment",
                },
            },
            "required": [],
        },
    },
    {
        "name": "extract_key_highlights",
        "description": (
            "Extract qualitative key highlights, notable events, and risks "
            "mentioned in the fund report for the reporting period."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "highlights": {
                    "type": "array",
                    "description": "Bullet-point highlights from the reporting period",
                    "items": {"type": "string"},
                },
                "risks": {
                    "type": "array",
                    "description": "Key risks or concerns mentioned",
                    "items": {"type": "string"},
                },
                "outlook": {
                    "type": "string",
                    "description": "Forward-looking commentary or outlook statement",
                },
            },
            "required": [],
        },
    },
]
