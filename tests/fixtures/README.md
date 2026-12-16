# Recorded responses

Real responses from each source, cut down to a few rows (or, for HTML pages, only the
lines with download links). The format is exactly what each source returns. Tests never
call live APIs.

Re-record when a source changes format (needs network access):

    uv run python scripts/record_fixtures.py

Exceptions: `jst_dataset.xlsx` and `shiller_ie_data.xlsx` are re-saved subsets of the real
workbooks (same columns and header rows), and `yfinance_GSPC.csv` is the yfinance
`history()` frame saved as CSV, because yfinance is called through its Python API.
