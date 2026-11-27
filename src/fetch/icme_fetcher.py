from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import requests
import yaml

ICME_URL = (
    "https://cdaweb.gsfc.nasa.gov/pub/pre_generated_plots/"
    "ace/level3/icmetable2.htm"
)


def load_config(config_path: str | Path = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def download_icme(output_path: Path) -> Path:
    """Download the Richardson & Cane ICME catalog if not already cached."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and output_path.stat().st_size > 0:
        print(f"Using cached ICME catalog: {output_path}")
        return output_path

    print(f"Downloading ICME list from {ICME_URL}...")
    response = requests.get(
        ICME_URL,
        headers={"User-Agent": "TDAM-PyTorch-Research/1.0"},
        timeout=60,
    )
    response.raise_for_status()

    text = response.content.decode("cp1252", errors="replace")
    output_path.write_text(text, encoding="utf-8")
    print(f"Saved: {output_path}")
    return output_path


def load_icme_intervals(html_path: Path) -> pd.DataFrame:
    """Parse raw ICME plasma/field start and end intervals from the HTML table."""
    tables = pd.read_html(html_path, flavor="lxml")
    if not tables:
        raise ValueError(f"No HTML tables found in {html_path}")

    raw = tables[0]
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(-1)

    disturbance_col = next(
        col for col in raw.columns if "Disturbance" in str(col)
    )
    icme_columns = [
        col for col in raw.columns if "ICME Plasma/Field Start" in str(col)
    ]
    if len(icme_columns) < 2:
        raise ValueError("Could not locate ICME start/end columns in HTML table.")

    result = pd.DataFrame(
        {
            "disturbance_time": raw[disturbance_col],
            "icme_start": raw[icme_columns[0]],
            "icme_end": raw[icme_columns[1]],
        }
    )
    return result.dropna(
        how="all", subset=["disturbance_time", "icme_start", "icme_end"]
    ).reset_index(drop=True)


def parse_icme_datetime(value) -> pd.Timestamp:
    """Strip catalog footnote markers (e.g. '(S)', '*') and parse UTC timestamps."""
    if pd.isna(value):
        return pd.NaT

    cleaned = re.sub(r"[^0-9/ ]", "", str(value)).strip()
    if not cleaned:
        return pd.NaT

    return pd.to_datetime(
        cleaned,
        format="%Y/%m/%d %H%M",
        utc=True,
        errors="coerce",
    )


def fetch_icme_range(
    start_date: str,
    end_date: str,
    raw_dir: str | Path,
    interim_csv: str | Path,
) -> pd.DataFrame:
    """Convert ICME intervals into a binary hourly UTC series (1 = active ICME, 0 = quiet)."""
    raw_dir = Path(raw_dir)
    interim_csv = Path(interim_csv)
    interim_csv.parent.mkdir(parents=True, exist_ok=True)

    html_path = download_icme(raw_dir / "icmetable2.htm")
    intervals_df = load_icme_intervals(html_path)

    start_ts = pd.to_datetime(start_date, utc=True)
    end_ts = pd.to_datetime(end_date, utc=True) + pd.Timedelta(hours=23)

    result = pd.DataFrame(
        {
            "timestamp": pd.date_range(start=start_ts, end=end_ts, freq="1h"),
            "icme": 0,
        }
    )

    matched_events = 0
    for _, row in intervals_df.iterrows():
        icme_start = parse_icme_datetime(row["icme_start"])
        icme_end = parse_icme_datetime(row["icme_end"])

        if pd.isna(icme_start) or pd.isna(icme_end):
            continue
        if icme_end < start_ts or icme_start > end_ts:
            continue

        matched_events += 1
        interval_start = max(icme_start, start_ts).floor("h")
        interval_end = min(icme_end, end_ts).floor("h")

        mask = (result["timestamp"] >= interval_start) & (
            result["timestamp"] <= interval_end
        )
        result.loc[mask, "icme"] = 1

    result.to_csv(interim_csv, index=False)

    print(f"\nICME hourly dataset saved to: {interim_csv}")
    print(f"Total hourly rows ({start_date} to {end_date}): {len(result):,}")
    print(f"ICME events overlapping window: {matched_events}")
    print(f"Active ICME hours (icme == 1): {int(result['icme'].sum()):,}")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download and parse Richardson & Cane ICME intervals into hourly binary flags."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--start", type=str, default=None)
    parser.add_argument("--end", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    interim_out = args.out or (Path(cfg["paths"]["interim_dir"]) / "icme_hourly.csv")

    fetch_icme_range(
        start_date=args.start or cfg["data"]["fetch_start"],
        end_date=args.end or cfg["data"]["fetch_end"],
        raw_dir=cfg["paths"]["raw_icme_dir"],
        interim_csv=interim_out,
    )