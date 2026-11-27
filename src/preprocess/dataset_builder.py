from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from astropy.io import fits
from sklearn.preprocessing import StandardScaler

# Feature order matching Section 2.2 / Table 2 of Sun et al. (2021)
FEATURE_COLUMNS = [
    "speed",
    "coronal_hole",
    "density",
    "temperature",
    "sigma_B",
    "pressure",
    "icme",
]


def load_config(config_path: str | Path = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_coronal_hole_proxy(
    filepath: Path,
    threshold_255: float = 15.0,
) -> float:
    """
    Compute the solar disk coronal hole intensity proxy from an AIA 131 Å FITS file.

    Normalizes detector counts by EXPTIME, masks out off-limb sky using FITS WCS
    solar radius metadata (`R_SUN` in pixels), maps solar disk pixels onto a [0, 255]
    scale (matching Section 2.2.1 / Table 5 of Sun et al., 2021), and sums pixels
    below `threshold_255`.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fits.open(filepath, memmap=False) as hdul:
            image_hdu = next((h for h in hdul if h.data is not None), None)
            if image_hdu is None:
                return np.nan

            data = np.asarray(image_hdu.data, dtype=np.float32)
            header = image_hdu.header
            exptime = float(header.get("EXPTIME", 1.0))
            if exptime <= 0:
                exptime = 1.0

            clean = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
            norm_rate = np.clip(clean / exptime, 0.0, None)

            # Convert 1-indexed FITS CRPIX center to 0-indexed array coordinates;
            # R_SUN in AIA Level-1 headers is already reported in pixels (~1574-1629 px).
            h, w = norm_rate.shape
            cx = float(header.get("CRPIX1", (w + 1) / 2.0)) - 1.0
            cy = float(header.get("CRPIX2", (h + 1) / 2.0)) - 1.0

            r_sun_px = float(header.get("R_SUN", 0.0))
            if r_sun_px <= 0:
                rsun_obs = float(header.get("RSUN_OBS", 0.0))
                cdelt1 = float(header.get("CDELT1", 0.6))
                r_sun_px = (rsun_obs / cdelt1) if rsun_obs > 0 else 1600.0

            yy, xx = np.ogrid[:h, :w]
            disk_mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (r_sun_px ** 2)
            disk_pixels = norm_rate[disk_mask]

            if disk_pixels.size == 0:
                return np.nan

            p995 = float(np.percentile(disk_pixels, 99.5))
            if p995 <= 0:
                return np.nan

            scaled_255 = np.clip((disk_pixels / p995) * 255.0, 0.0, 255.0)
            return float(scaled_255[scaled_255 < threshold_255].sum())


def extract_sdo_hourly_series(
    raw_sdo_dir: Path,
    interim_sdo_csv: Path,
    start_date: str,
    end_date: str,
    threshold_255: float = 15.0,
    force_recompute: bool = False,
) -> pd.DataFrame:
    """
    Build an hourly UTC series of coronal hole values from validated FITS files
    and cache it to `interim_sdo_csv` so FITS images do not need to be re-read.
    """
    if interim_sdo_csv.exists() and not force_recompute:
        print(f"Loading cached SDO coronal hole series: {interim_sdo_csv}")
        df = pd.read_csv(interim_sdo_csv)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df

    report_path = raw_sdo_dir / "selection_report.csv"
    if not report_path.exists():
        raise FileNotFoundError(f"SDO selection report not found at {report_path}")

    report = pd.read_csv(report_path)
    report["timestamp"] = pd.to_datetime(report["target_time"], utc=True)

    valid_rows = report[report["selection_status"] == "downloaded_valid"].copy()
    print(f"Extracting coronal hole features from {len(valid_rows):,} FITS files...")

    records = []
    for idx, row in enumerate(valid_rows.itertuples(), start=1):
        fp = Path(str(row.filepath))
        ch_val = (
            compute_coronal_hole_proxy(fp, threshold_255=threshold_255)
            if fp.exists()
            else np.nan
        )
        records.append({"timestamp": row.timestamp, "coronal_hole": ch_val})
        if idx % 500 == 0 or idx == len(valid_rows):
            print(f"  Processed {idx:,}/{len(valid_rows):,} FITS files...")

    extracted_df = pd.DataFrame(records).drop_duplicates(subset="timestamp")

    start_ts = pd.to_datetime(start_date, utc=True)
    end_ts = pd.to_datetime(end_date, utc=True) + pd.Timedelta(hours=23)
    full_grid = pd.DataFrame(
        {"timestamp": pd.date_range(start=start_ts, end=end_ts, freq="1h")}
    )

    sdo_hourly = full_grid.merge(extracted_df, on="timestamp", how="left")
    interim_sdo_csv.parent.mkdir(parents=True, exist_ok=True)
    sdo_hourly.to_csv(interim_sdo_csv, index=False)
    print(f"Saved SDO coronal hole time series to: {interim_sdo_csv}")
    return sdo_hourly


def interpolate_short_gaps(df: pd.DataFrame, max_gap_hours: int = 12) -> pd.DataFrame:
    """
    Fill missing gaps < `max_gap_hours` in continuous OMNI2 variables using Cubic B-spline
    interpolation (Sun et al., 2021, Section 2.2.2), and fill missing SDO coronal hole
    hours using the nearest available valid observation.
    """
    df = df.copy()
    omni_continuous_cols = [
        "speed",
        "density",
        "temperature",
        "sigma_B",
        "pressure",
    ]

    for col in omni_continuous_cols:
        df[col] = df[col].interpolate(
            method="cubicspline",
            limit=max_gap_hours - 1,
            limit_area="inside",
        )
        df[col] = df[col].ffill().bfill()

    # SDO coronal hole proxy: use nearest available valid observation (no spline)
    df["coronal_hole"] = df["coronal_hole"].interpolate(method="nearest").ffill().bfill()

    # ICME catalog is a binary event indicator (0 or 1), never interpolated
    df["icme"] = df["icme"].fillna(0.0).astype(np.float32)
    return df

def build_aligned_windows(
    df: pd.DataFrame,
    seq_len: int = 96,
    horizon: int = 24,
    ch_lag_center: int = 96,
    ch_lag_half_width: int = 10,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """
    Construct lag-aligned input tensors X of shape (N, 96, 7) and target y = speed(t + 24h):
      - In-situ L1 & ICME features: [t - 96h, t) -> 96 hourly steps
      - Coronal hole proxy: [t - 106h, t - 86h) -> 20 hourly steps, zero-padded to 96
    """
    df = df.sort_values("timestamp").reset_index(drop=True)
    n = len(df)

    min_history = max(seq_len, ch_lag_center + ch_lag_half_width)

    in_situ_cols = ["speed", "density", "temperature", "sigma_B", "pressure", "icme"]
    in_situ_arr = df[in_situ_cols].to_numpy(dtype=np.float32)
    ch_arr = df["coronal_hole"].to_numpy(dtype=np.float32)
    speed_arr = df["speed"].to_numpy(dtype=np.float32)
    timestamps = df["timestamp"]

    X_list, y_list, target_times = [], [], []

    for t in range(min_history, n - horizon):
        w_insitu = in_situ_arr[t - seq_len : t]  # (96, 6)

        ch_start = t - ch_lag_center - ch_lag_half_width
        ch_end = t - ch_lag_center + ch_lag_half_width
        ch_slice = ch_arr[ch_start:ch_end]  # (20,)

        w_ch = np.zeros((seq_len, 1), dtype=np.float32)
        w_ch[: len(ch_slice), 0] = ch_slice

        window = np.concatenate(
            [w_insitu[:, 0:1], w_ch, w_insitu[:, 1:]],
            axis=1,
        )

        X_list.append(window)
        y_list.append(speed_arr[t + horizon])
        target_times.append(timestamps.iloc[t + horizon])

    return (
        np.stack(X_list, axis=0),
        np.array(y_list, dtype=np.float32),
        pd.DatetimeIndex(target_times),
    )


def build_and_save_dataset(
    cfg: dict,
    force_recompute_sdo: bool = False,
) -> None:
    paths = cfg["paths"]
    data_cfg = cfg["data"]
    sdo_cfg = cfg["sdo"]
    prep_cfg = cfg["preprocessing"]
    split_cfg = cfg["splits"]

    interim_dir = Path(paths["interim_dir"])
    processed_dir = Path(paths["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load or extract SDO coronal hole series
    sdo_df = extract_sdo_hourly_series(
        raw_sdo_dir=Path(paths["raw_sdo_dir"]),
        interim_sdo_csv=interim_dir / "sdo_hourly.csv",
        start_date=data_cfg["fetch_start"],
        end_date=data_cfg["fetch_end"],
        threshold_255=float(sdo_cfg["coronal_hole_threshold"]),
        force_recompute=force_recompute_sdo,
    )

    # 2. Load OMNI and ICME interim hourly tables
    omni_path = interim_dir / "omni_hourly.csv"
    icme_path = interim_dir / "icme_hourly.csv"
    if not omni_path.exists() or not icme_path.exists():
        raise FileNotFoundError(
            "Both omni_hourly.csv and icme_hourly.csv must exist in data/interim/ first."
        )

    omni_df = pd.read_csv(omni_path)
    omni_df["timestamp"] = pd.to_datetime(omni_df["timestamp"], utc=True)

    icme_df = pd.read_csv(icme_path)
    icme_df["timestamp"] = pd.to_datetime(icme_df["timestamp"], utc=True)

    # 3. Merge onto unified hourly UTC timeline
    merged = (
        omni_df.merge(sdo_df, on="timestamp", how="inner")
        .merge(icme_df, on="timestamp", how="inner")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # 4. Cubic B-spline interpolation for gaps < 12h
    cleaned = interpolate_short_gaps(
        merged, max_gap_hours=int(prep_cfg["max_interp_gap_hours"])
    )
    cleaned.to_csv(processed_dir / "merged_2017_hourly.csv", index=False)

    # 5. Build lag-aligned 96h windows
    X, y, target_times = build_aligned_windows(
        cleaned,
        seq_len=int(prep_cfg["sequence_length"]),
        horizon=int(prep_cfg["predict_horizon"]),
        ch_lag_center=int(prep_cfg["ch_lag_center"]),
        ch_lag_half_width=int(prep_cfg["ch_lag_half_width"]),
    )

    # 6. Filter strictly to 2017 targets and split chronologically
    target_year = int(data_cfg["target_year"])
    year_mask = target_times.year == target_year
    X, y, target_times = X[year_mask], y[year_mask], target_times[year_mask]

    train_end = pd.Timestamp(split_cfg["train_end"])
    val_end = pd.Timestamp(split_cfg["val_end"])

    train_mask = target_times <= train_end
    val_mask = (target_times > train_end) & (target_times <= val_end)
    test_mask = target_times > val_end

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    # 7. Fit scalers ONLY on training data (fixing pre-split scaling leakage)
    n_train, seq_len, n_feat = X_train.shape
    ch_valid_len = 2 * int(prep_cfg["ch_lag_half_width"])  # 20 hours

    scaler_X = StandardScaler()
    scaler_X.fit(X_train.reshape(-1, n_feat))

    def scale_features(arr: np.ndarray) -> np.ndarray:
        n_samples = arr.shape[0]
        scaled = scaler_X.transform(arr.reshape(-1, n_feat)).reshape(
            n_samples, seq_len, n_feat
        )
        # Preserve zero-padding in the coronal_hole channel (index 1) after step 20
        scaled[:, ch_valid_len:, 1] = 0.0
        return scaled.astype(np.float32)

    X_train_s = scale_features(X_train)
    X_val_s = scale_features(X_val)
    X_test_s = scale_features(X_test)

    scaler_y = StandardScaler()
    y_train_s = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel().astype(np.float32)
    y_val_s = scaler_y.transform(y_val.reshape(-1, 1)).ravel().astype(np.float32)
    y_test_s = scaler_y.transform(y_test.reshape(-1, 1)).ravel().astype(np.float32)

    # 8. Save processed arrays and scalers
    np.savez_compressed(
        processed_dir / "tdam_2017_splits.npz",
        X_train=X_train_s,
        y_train=y_train_s,
        y_train_raw=y_train,
        train_times=target_times[train_mask].astype(str).to_numpy(),
        X_val=X_val_s,
        y_val=y_val_s,
        y_val_raw=y_val,
        val_times=target_times[val_mask].astype(str).to_numpy(),
        X_test=X_test_s,
        y_test=y_test_s,
        y_test_raw=y_test,
        test_times=target_times[test_mask].astype(str).to_numpy(),
    )
    joblib.dump({"scaler_X": scaler_X, "scaler_y": scaler_y}, processed_dir / "scalers.joblib")

    print("\nProcessed 2017 dataset saved successfully:")
    print(f"  Train samples: {len(X_train_s):,} ({target_times[train_mask].min()} -> {target_times[train_mask].max()})")
    print(f"  Val samples:   {len(X_val_s):,} ({target_times[val_mask].min()} -> {target_times[val_mask].max()})")
    print(f"  Test samples:  {len(X_test_s):,} ({target_times[test_mask].min()} -> {target_times[test_mask].max()})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract coronal hole features, interpolate, align lags, and build 2017 splits."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument(
        "--recompute-sdo",
        action="store_true",
        help="Re-extract coronal hole values from raw FITS even if sdo_hourly.csv exists.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    build_and_save_dataset(cfg, force_recompute_sdo=args.recompute_sdo)