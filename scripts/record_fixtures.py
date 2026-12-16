"""Record trimmed real responses into tests/fixtures/ (run by hand; needs network).

    uv run python scripts/record_fixtures.py

Responses are cut down to a few rows so the fixtures stay small, but their format is
exactly what each source returns. Re-run when a source changes format.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd

from crisis_radar import config
from crisis_radar.data import http, markets, oecd
from crisis_radar.data.fred import CSV_URL
from crisis_radar.data.worldbank import BULK_URL as WB_BULK

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures"


def trim_lines(content: bytes, head: int, tail: int = 0) -> bytes:
    lines = content.decode().splitlines()
    keep = lines[:head] + (lines[-tail:] if tail else [])
    return ("\n".join(keep) + "\n").encode()


def save(name: str, content: bytes) -> None:
    (OUT / name).write_bytes(content)
    print(f"{name}: {len(content):,} bytes")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = config.load("sources")

    for sid in ("NFCI", "UNRATE", "GDPC1"):
        save(f"fred_{sid}.csv", trim_lines(http.get(CSV_URL, params={"id": sid}), 25, 3))

    # Full USREC history: the recession labels are checked against NBER dates.
    save("fred_USREC.csv", http.get(CSV_URL, params={"id": "USREC"}))

    wb = "NY.GDP.MKTP.KD.ZG"
    raw = zipfile.ZipFile(
        io.BytesIO(http.get(WB_BULK.format(indicator=wb), params={"downloadformat": "csv"}))
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in raw.namelist():
            text = raw.read(name).decode("utf-8-sig")
            if name.startswith("API_"):  # keep the preamble, header and a few countries
                lines = text.splitlines()
                keep = [ln for ln in lines[5:] if '"USA"' in ln or '"DEU"' in ln]
                text = "\n".join(lines[:5] + keep) + "\n"
            zf.writestr(name, text)
    save(f"worldbank_{wb}.zip", buf.getvalue())

    spec = cfg["oecd"]["cli"]
    url = oecd.BASE.format(dataflow=spec["dataflow"], key=oecd.cli_key(["USA", "DEU"]))
    save(
        "oecd_cli.csv",
        http.get(
            url, params={"format": "csvfile", "startPeriod": "2025-01", "endPeriod": "2025-06"}
        ),
    )

    raw = zipfile.ZipFile(
        io.BytesIO(http.get("https://data.bis.org/static/bulk/WS_CREDIT_GAP_csv_flat.zip"))
    )
    name = raw.namelist()[0]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(name, trim_lines(raw.read(name), 30))
    save("bis_WS_CREDIT_GAP_csv_flat.zip", buf.getvalue())

    # JST: the page (only the lines with download links) and the first rows of the workbook.
    page = http.get(cfg["jst"]["page"]).decode()
    save(
        "jst_page.html",
        "\n".join(ln for ln in page.splitlines() if "/app/download/" in ln).encode(),
    )
    xurl = http.find_link(page, cfg["jst"]["file_pattern"], cfg["jst"]["page"])
    jst = pd.read_excel(io.BytesIO(http.get(xurl)), engine="calamine")
    sub = pd.concat([jst[jst.iso == "USA"].head(5), jst[jst.iso == "GBR"].tail(5)])
    buf = io.BytesIO()
    sub.to_excel(buf, index=False)
    save("jst_dataset.xlsx", buf.getvalue())

    # Shiller: page link lines, and the Data sheet's header, first and last rows (as xlsx).
    page = http.get(cfg["shiller"]["page"]).decode()
    save("shiller_page.html", "\n".join(ln for ln in page.splitlines() if ".xls" in ln).encode())
    surl = http.find_link(page, cfg["shiller"]["file_pattern"], cfg["shiller"]["page"])
    sheet = pd.read_excel(
        io.BytesIO(http.get(surl)), sheet_name="Data", header=None, engine="calamine"
    )
    sub = pd.concat([sheet.iloc[:20], sheet.iloc[-4:]])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as xw:
        pd.DataFrame([["disclaimer"]]).to_excel(
            xw, sheet_name="Disclaimer", header=False, index=False
        )
        sub.to_excel(xw, sheet_name="Data", header=False, index=False)
    save("shiller_ie_data.xlsx", buf.getvalue())

    hist = markets.yf_history("^GSPC")
    save("yfinance_GSPC.csv", pd.concat([hist.head(5), hist.tail(5)]).to_csv().encode())
    # Daily closes 1985-2023 for the equity-crash checks (1987, 2000-02, 2007-09, 2020, 2022).
    closes = markets.normalize(hist)[["observation_date", "close"]]
    closes = closes[closes["observation_date"].between("1985-01-01", "2023-12-31")]
    buf = io.BytesIO()
    closes.to_parquet(buf, index=False)
    save("yfinance_GSPC_close_1985_2023.parquet", buf.getvalue())


if __name__ == "__main__":
    main()
