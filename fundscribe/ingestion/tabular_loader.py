"""
Tabular Loader — handles CSV, TSV, and Excel (.xlsx / .xls) files.
"""

from pathlib import Path
from typing import List

from .base import BaseLoader, Document


class TabularLoader(BaseLoader):
    SUPPORTED_EXTENSIONS = (".csv", ".tsv", ".xlsx", ".xls")

    def load(self, path: str) -> Document:
        import pandas as pd  # type: ignore

        path = str(path)
        suffix = Path(path).suffix.lower()

        if suffix in (".csv", ".tsv"):
            sep = "\t" if suffix == ".tsv" else ","
            df = pd.read_csv(path, sep=sep)
            source_type = "csv"
        else:
            df = pd.read_excel(path)
            source_type = "excel"

        # Represent the table as a list-of-lists (header + rows)
        header = [str(col) for col in df.columns.tolist()]
        rows = df.fillna("").astype(str).values.tolist()
        table = [header] + rows

        # Build a readable text representation for Claude
        raw_text = df.to_string(index=False)

        return Document(
            source_path=path,
            source_type=source_type,
            raw_text=raw_text,
            tables=[table],
            metadata={
                "rows": len(df),
                "columns": len(df.columns),
                "column_names": header,
                "loader": "pandas",
            },
        )
