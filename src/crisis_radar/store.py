"""Raw-data cache: one parquet file per (source, series), with fetch metadata.

Layout: ``data/raw/<source>/<series_id>.parquet``. Metadata (source, series ID, URL,
fetch time) is kept in the parquet schema so every file is self-describing.
DuckDB queries the files in place.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from crisis_radar import config

META_KEY = b"crisis_radar"


def safe_name(series_id: str) -> str:
    """File-system safe version of a series ID ('^GSPC' -> '_GSPC')."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", series_id)


@dataclass(frozen=True)
class RawStore:
    """Parquet cache rooted at ``root`` (defaults to ``data/raw``)."""

    root: Path

    @classmethod
    def default(cls) -> RawStore:
        return cls(config.data_dir() / "raw")

    def path(self, source: str, series_id: str) -> Path:
        return self.root / source / f"{safe_name(series_id)}.parquet"

    def exists(self, source: str, series_id: str) -> bool:
        return self.path(source, series_id).exists()

    def write(self, df: pd.DataFrame, source: str, series_id: str, **meta: Any) -> Path:
        """Write ``df`` with metadata; returns the file path."""
        if "observation_date" not in df.columns:
            raise ValueError(f"{source}:{series_id} frame has no observation_date column")
        info = {
            "source": source,
            "series_id": series_id,
            "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "rows": len(df),
            "first_observation": str(df["observation_date"].min().date()) if len(df) else None,
            "last_observation": str(df["observation_date"].max().date()) if len(df) else None,
            **meta,
        }
        table = pa.Table.from_pandas(df.reset_index(drop=True), preserve_index=False)
        table = table.replace_schema_metadata(
            {**(table.schema.metadata or {}), META_KEY: json.dumps(info, default=str).encode()}
        )
        path = self.path(source, series_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".parquet.tmp")
        pq.write_table(table, tmp)
        tmp.replace(path)
        return path

    def read(self, source: str, series_id: str) -> pd.DataFrame:
        return pd.read_parquet(self.path(source, series_id))

    def meta(self, source: str, series_id: str) -> dict[str, Any]:
        return read_meta(self.path(source, series_id))

    def catalog(self) -> pd.DataFrame:
        """One row of metadata per cached file."""
        rows = [read_meta(p) for p in sorted(self.root.glob("*/*.parquet"))]
        return pd.DataFrame(rows)

    def duckdb(self) -> duckdb.DuckDBPyConnection:
        """In-memory DuckDB connection with one view per cached file, named ``<source>__<id>``."""
        con = duckdb.connect()
        for p in sorted(self.root.glob("*/*.parquet")):
            view = f"{p.parent.name}__{p.stem}".replace("-", "_").replace(".", "_")
            con.execute(f"CREATE VIEW \"{view}\" AS SELECT * FROM read_parquet('{p}')")
        return con


def read_meta(path: Path) -> dict[str, Any]:
    """Metadata stored in a raw parquet file."""
    raw = pq.read_schema(path).metadata or {}
    return json.loads(raw.get(META_KEY, b"{}"))
