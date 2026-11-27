from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

OMNI_BASE_URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni"

# OMNI2 missing-value sentinel numbers (NASA OMNI2 documentation)
OMNI_FILL_VALUES = {
    "speed": [9999.0],
    "density": [999.9],
    "temperature": [9999999.0],
    "sigma_B": [999.9],
    "pressure": [99.99],
}


def load_config(config_path: str | Path = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _create_session() -> requests.Session:
    """Create an HTTP session with automatic retries for transient SSL/network stalls."""
    session = requests.Session()
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=2.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "TDAM-PyTorch-Research/1.0"})
    return session


def download_year(year: int, raw_dir: Path, session: requests.Session) -> Path:
    """Download one annual OMNI2 hourly ASCII file if not already cached."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_path = raw_dir / f"omni2_{year}.dat"

    if output_path.exists() and output_path.stat().st_size > 0:
        print(f"Using cached OMNI file: {output_path}")
        return output_path

    url = f"{OMNI_BASE_URL}/omni2_{year}.dat"
    print(f"Downloading OMNI2 data for {year} from {url}...")

    tmp_path = output_path.with_suffix(".dat.tmp")
    with session.get(url, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        with tmp_path.open("wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)

    tmp_path.replace(output_path)
    print(f"Saved: {output_path}")
    return output_path


def parse_year_file(path: Path) -> pd.DataFrame:
    """
    Parse an annual OMNI2 ASCII file and extract the 5 plasma/magnetic features
    used by TDAM (bulk speed, proton density, proton temperature, sigma_B, flow pressure).
    """
    rows = []
    with path.open("r", encoding="ascii") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 25:
                continue

            try:
                rows.append(
                    {
                        "year": int(parts[0]),
                        "day_of_year": int(parts[1]),
                        "hour": int(parts[2]),
                        "sigma_B": float(parts[18]),      # Word 19: Field magnitude RMS (nT)
                        "temperature": float(parts[22]),  # Word 23: Proton temperature (K)
                        "density": float(parts[23]),      # Word 24: Proton density (n/cc)
                        "speed": float(parts[24]),        # Word 25: Bulk flow speed (km/s)
                        "pressure": float(parts[28]) if len(parts) >= 29 else np.nan,  # Word 29: Flow pressure (nPa)
                    }
                )
            except (ValueError, IndexError):
                continue

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No valid OMNI records found in {path}")

    df["timestamp"] = (
        pd.to_datetime(
            df["year"].astype(str) + df["day_of_year"].astype(str).str.zfill(3),
            format="%Y%j",
            utc=True,
            errors="coerce",
        )
        + pd.to_timedelta(df["hour"], unit="h")
    )

    df = df.dropna(subset=["timestamp"])
    return (
        df[["timestamp", "speed", "density", "temperature", "sigma_B", "pressure"]]
        .sort_values("timestamp")
        .drop_duplicates(subset="timestamp")
        .reset_index(drop=True)
    )


def replace_fill_values(df: pd.DataFrame) -> pd.DataFrame:
    """Replace NASA OMNI2 sentinel fill values (9999, 999.9, etc.) with NaN."""
    df = df.copy()
    for column, sentinels in OMNI_FILL_VALUES.items():
        if column in df.columns:
            df.loc[df[column].isin(sentinels), column] = np.nan
    return df


def fetch_omni_range(
    start_date: str,
    end_date: str,
    raw_dir: str | Path,
    interim_csv: str | Path,
) -> pd.DataFrame:
    """Download, parse, clean sentinel values, and align OMNI2 data onto a strict hourly UTC grid."""
    raw_dir = Path(raw_dir)
    interim_csv = Path(interim_csv)
    interim_csv.parent.mkdir(parents=True, exist_ok=True)

    start_ts = pd.to_datetime(start_date, utc=True)
    end_ts = pd.to_datetime(end_date, utc=True) + pd.Timedelta(hours=23)

    session = _create_session()
    frames = []
    for year in range(start_ts.year, end_ts.year + 1):
        dat_path = download_year(year, raw_dir, session)
        frames.append(parse_year_file(dat_path))

    raw_df = pd.concat(frames, ignore_index=True)
    raw_df = (
        raw_df.sort_values("timestamp")
        .drop_duplicates(subset="timestamp")
        .reset_index(drop=True)
    )
    cleaned_df = replace_fill_values(raw_df)

    # Reindex onto an unbroken hourly UTC grid so missing rows never shift 96h lags
    full_grid = pd.DataFrame(
        {"timestamp": pd.date_range(start=start_ts, end=end_ts, freq="1h")}
    )
    aligned_df = full_grid.merge(cleaned_df, on="timestamp", how="left")

    aligned_df.to_csv(interim_csv, index=False)

    print(f"\nOMNI hourly dataset saved to: {interim_csv}")
    print(f"Total hourly rows ({start_date} to {end_date}): {len(aligned_df):,}")
    print("Missing values per column (to be interpolated in preprocessing):")
    print(aligned_df.isna().sum().to_string())

    return aligned_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download and parse NASA OMNI2 hourly plasma and magnetic field data."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--start", type=str, default=None)
    parser.add_argument("--end", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    interim_out = args.out or (Path(cfg["paths"]["interim_dir"]) / "omni_hourly.csv")

    fetch_omni_range(
        start_date=args.start or cfg["data"]["fetch_start"],
        end_date=args.end or cfg["data"]["fetch_end"],
        raw_dir=cfg["paths"]["raw_omni_dir"],
        interim_csv=interim_out,
    )