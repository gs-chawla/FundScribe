"""
Report generation prompts for FundScribe.

Each report type has a system prompt and a user prompt template.
"""

from typing import Dict

# ---------------------------------------------------------------------------
# Shared system prompt
# ---------------------------------------------------------------------------

REPORT_SYSTEM_PROMPT = """You are FundScribe, an expert private market fund reporting \
specialist. You draft professional, accurate, and well-structured fund reports for \
institutional investors.

Your writing style:
- Clear, precise, and professional — suitable for LPs and institutional readers
- Data-driven: cite specific numbers from the extracted data
- Balanced: acknowledge both strengths and risks
- Concise but complete: no unnecessary filler; every sentence carries meaning

Formatting:
- Use markdown headings (##, ###) for sections
- Use tables where appropriate for performance data
- Bold key metrics for scannability
- Avoid jargon without explanation
"""

# ---------------------------------------------------------------------------
# Report type → user prompt templates
# ---------------------------------------------------------------------------

REPORT_TEMPLATES: Dict[str, str] = {
    "quarterly_update": """
Draft a **Quarterly Fund Update** for institutional limited partners (LPs) based on the \
extracted fund data below.

Structure the report with these sections:
1. Fund Overview
2. Performance Highlights
3. Portfolio Activity
4. Cash Flow Summary
5. Key Developments & Outlook

Extracted Fund Data:
{extracted_data_json}

Additional context provided by the user:
{user_context}

Write a professional quarterly update that an LP would receive in their investor portal.
""",

    "investor_letter": """
Draft an **Investor Letter** from the General Partner (GP) to Limited Partners (LPs) \
based on the extracted fund data below.

The letter should:
- Open with a brief executive summary of the quarter/period
- Highlight performance vs. expectations
- Discuss key portfolio developments
- Address any risks or headwinds
- Close with a forward-looking statement

Extracted Fund Data:
{extracted_data_json}

Additional context provided by the user:
{user_context}

Write the letter in a professional but engaging first-person GP voice.
""",

    "performance_summary": """
Draft a **Performance Summary Report** suitable for an investment committee or board presentation.

Focus on:
- Key performance metrics (IRR, TVPI, DPI, RVPI, NAV)
- Benchmark comparison if available
- Portfolio composition and concentration
- Cash flow status

Extracted Fund Data:
{extracted_data_json}

Additional context provided by the user:
{user_context}

Be concise and data-centric. Use tables where helpful.
""",

    "custom": """
{user_context}

Extracted Fund Data:
{extracted_data_json}
""",
}
