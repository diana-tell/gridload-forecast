"""Fetch and validate hourly, UTC-indexed load series."""
from pathlib import Path
import hashlib
import json
import urllib.request
import pandas as pd

SOURCE = "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv"
COLUMN = "DE_load_actual_entsoe_transparency"

def fetch(out: Path, column: str = COLUMN) -> dict:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(SOURCE, timeout=120) as response:
        df = pd.read_csv(response, usecols=["utc_timestamp", column])
    df = df.rename(columns={"utc_timestamp": "timestamp", column: "load_mw"})
    df.to_csv(out, index=False)
    meta = {"source": SOURCE, "source_column": column, "data_version": "2020-10-06",
            "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "rows": len(df)}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta

def load_hourly(path: Path) -> pd.Series:
    df = pd.read_csv(path, usecols=["timestamp", "load_mw"])
    df["timestamp"] = pd.to_datetime(df.timestamp, utc=True, errors="raise")
    if df.timestamp.duplicated().any():
        raise ValueError("Duplicate timestamps; resolve the source before training.")
    if (df.timestamp.dt.floor("h") != df.timestamp).any():
        raise ValueError("Expected timestamps aligned to an hour.")
    s = pd.to_numeric(df.set_index("timestamp").load_mw, errors="coerce").sort_index()
    s = s.where(s > 0).asfreq("h")
    # Preserve missing values: exclude windows containing gaps, never interpolate future data.
    return s
