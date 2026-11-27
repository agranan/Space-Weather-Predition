from __future__ import annotations

import argparse
import os
import re
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import drms
import numpy as np
import pandas as pd
import yaml
from astropy.io import fits

MAX_QUERY_RETRIES = 3
RETRY_DELAY_SECONDS = 5

METADATA_KEYS = [
    "T_REC",
    "T_OBS",
    "WAVELNTH",
    "QUALITY",
    "EXPTIME",
    "DATAMIN",
    "DATAMAX",
    "DATAMEAN",
    "DATARMS",
]


def load_config(config_path: str | Path = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def numeric(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan

def _parse_quality(val) -> float:
    if pd.isna(val):
        return np.nan
    try:
        return float(int(str(val).strip(), 0))
    except ValueError:
        return np.nan

def parse_record_time(value) -> pd.Timestamp:
    """Parse timestamps from JSOC T_REC strings and AIA FITS filenames."""
    value = str(value)

    match = re.search(
        r"\d{4}-\d{2}-\d{2}T\d{2}[:_]\d{2}[:_]\d{2}(?:\.\d+)?Z?",
        value,
    )
    if match:
        ts = match.group(0).replace("_", ":")
        return pd.to_datetime(ts, utc=True, errors="coerce")

    match = re.search(
        r"\d{4}\.\d{2}\.\d{2}_\d{2}:\d{2}:\d{2}_TAI",
        value,
    )
    if match:
        return pd.to_datetime(
            match.group(0),
            format="%Y.%m.%d_%H:%M:%S_TAI",
            utc=True,
            errors="coerce",
        )

    return pd.NaT


def timestamp_string(value) -> str:
    return pd.to_datetime(value, utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")


def generate_targets(start_date: str, end_date: str) -> pd.DatetimeIndex:
    """Generate an inclusive hourly UTC grid from start_date 00:00 to end_date 23:00."""
    start_ts = pd.to_datetime(start_date, utc=True)
    end_ts = pd.to_datetime(end_date, utc=True) + pd.Timedelta(hours=23)
    return pd.date_range(start=start_ts, end=end_ts, freq="1h")


def query_metadata_for_window(
    client: drms.Client,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    series: str,
    wavelength: int,
) -> pd.DataFrame:
    """Query JSOC metadata for an entire window (24 hours + padding) in one call."""
    duration_seconds = int((window_end - window_start).total_seconds())
    recordset = (
        f"{series}[{timestamp_string(window_start)}/{duration_seconds}s][{wavelength}]"
    )

    for attempt in range(1, MAX_QUERY_RETRIES + 1):
        try:
            metadata = client.query(recordset, key=",".join(METADATA_KEYS))
            if metadata is None or metadata.empty:
                return pd.DataFrame()

            metadata = metadata.copy()
            metadata["T_REC_PARSED"] = metadata["T_REC"].apply(parse_record_time)
            metadata["T_OBS_PARSED"] = metadata["T_OBS"].apply(parse_record_time)
            return metadata

        except Exception as error:
            print(f"Metadata query attempt {attempt}/{MAX_QUERY_RETRIES} failed: {error}")
            if attempt < MAX_QUERY_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS * attempt)
            else:
                raise

    return pd.DataFrame()


def filter_metadata(metadata: pd.DataFrame, wavelength: int) -> pd.DataFrame:
    """Filter candidate JSOC records by wavelength, positive exposure, and QUALITY == 0."""
    if metadata.empty:
        return metadata

    candidates = metadata.copy()
    candidates = candidates[candidates["T_REC_PARSED"].notna()]
    candidates = candidates[
        pd.to_numeric(candidates["WAVELNTH"], errors="coerce") == wavelength
    ]
    candidates = candidates[
        pd.to_numeric(candidates["EXPTIME"], errors="coerce") > 0
    ]
    candidates = candidates[candidates["T_OBS_PARSED"].notna()]

    quality = candidates["QUALITY"].apply(_parse_quality)
    candidates = candidates[quality == 0]

    return candidates.sort_values("T_REC_PARSED")


def select_best_observation(
    filtered_metadata: pd.DataFrame,
    target: pd.Timestamp,
    used_records: set[str],
    max_offset_minutes: int,
) -> dict | None:
    """Select the closest unused valid observation within max_offset_minutes."""
    if filtered_metadata.empty:
        return None

    candidates = filtered_metadata[
        ~filtered_metadata["T_REC"].astype(str).isin(used_records)
    ].copy()
    if candidates.empty:
        return None

    candidates["TIME_DIFFERENCE"] = (candidates["T_REC_PARSED"] - target).abs()
    candidates = candidates[
        candidates["TIME_DIFFERENCE"] <= pd.Timedelta(minutes=max_offset_minutes)
    ]
    if candidates.empty:
        return None

    best = candidates.sort_values("TIME_DIFFERENCE").iloc[0]
    return {
        "selected_T_REC": str(best["T_REC"]).strip(),
        "selected_T_OBS": str(best["T_OBS"]).strip(),
        "time_offset_seconds": best["TIME_DIFFERENCE"].total_seconds(),
        "metadata_quality": best["QUALITY"],
        "metadata_exposure": best["EXPTIME"],
    }


def download_single_record(
    client: drms.Client,
    t_rec: str,
    target_dir: Path,
    series: str,
    wavelength: int,
    segment: str,
    jsoc_email: str,
) -> tuple[str, Path | None, str | None]:
    """Download one FITS file using url_quick."""
    recordset = f"{series}[{t_rec.strip()}][{wavelength}]{{{segment}}}"
    try:
        request = client.export(
            recordset,
            method="url_quick",
            protocol="as-is",
            email=jsoc_email,
        )
        res = request.download(str(target_dir))
        if res is not None and not res.empty and "download" in res.columns:
            return t_rec, Path(res["download"].iloc[0]), None
        return t_rec, None, "Empty download result from drms"
    except Exception as exc:
        return t_rec, None, str(exc)


def download_day_observations(
    client: drms.Client,
    t_recs: list[str],
    target_dir: Path,
    series: str,
    wavelength: int,
    segment: str,
    jsoc_email: str,
    max_workers: int = 3,
) -> tuple[dict[str, Path], dict[str, str]]:
    """Download up to 24 FITS files for a day using 3 concurrent url_quick workers."""
    target_dir.mkdir(parents=True, exist_ok=True)
    downloaded: dict[str, Path] = {}
    errors: dict[str, str] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(
                download_single_record,
                client,
                t_rec,
                target_dir,
                series,
                wavelength,
                segment,
                jsoc_email,
            )
            for t_rec in t_recs
        ]
        for fut in as_completed(futures):
            t_rec, filepath, err = fut.result()
            if filepath is not None:
                downloaded[t_rec] = filepath
            else:
                errors[t_rec] = err or "Unknown download error"

    return downloaded, errors


def validate_fits(
    filepath: Path,
    expected_shape: tuple[int, int],
    min_finite_fraction: float,
    wavelength: int,
) -> dict:
    """Verify FITS shape, finite pixel fraction, header flags, and checksums."""
    result = {
        "filepath": str(filepath),
        "valid": False,
        "shape": None,
        "finite_fraction": np.nan,
        "fits_quality": np.nan,
        "fits_wavelength": np.nan,
        "fits_exposure": np.nan,
        "checksum_ok": True,
        "validation_message": "",
    }

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with fits.open(filepath, memmap=False, checksum=True) as hdul:
                hdul.verify("silentfix")
                image_hdu = next((h for h in hdul if h.data is not None), None)
                if image_hdu is None:
                    raise ValueError("No image data found in FITS HDU.")

                data = np.asarray(image_hdu.data)
                header = image_hdu.header

                result["shape"] = str(data.shape)
                result["fits_quality"] = numeric(header.get("QUALITY"))
                result["fits_wavelength"] = numeric(header.get("WAVELNTH"))
                result["fits_exposure"] = numeric(header.get("EXPTIME"))

                shape_ok = data.shape == expected_shape
                finite_fraction = (
                    float(np.isfinite(data).sum() / data.size) if data.size > 0 else 0.0
                )
                result["finite_fraction"] = finite_fraction

                finite_ok = finite_fraction >= min_finite_fraction
                quality_ok = result["fits_quality"] == 0
                wavelength_ok = result["fits_wavelength"] == wavelength
                exposure_ok = result["fits_exposure"] > 0

                checksum_ok = True
                for hdu in hdul:
                    if "CHECKSUM" in hdu.header and hdu.verify_checksum() == 0:
                        checksum_ok = False
                    if "DATASUM" in hdu.header and hdu.verify_datasum() == 0:
                        checksum_ok = False
                result["checksum_ok"] = checksum_ok

                failures = []
                if not shape_ok:
                    failures.append("incorrect_shape")
                if not finite_ok:
                    failures.append("non_finite_pixels")
                if not quality_ok:
                    failures.append("invalid_quality")
                if not wavelength_ok:
                    failures.append("incorrect_wavelength")
                if not exposure_ok:
                    failures.append("invalid_exposure")
                if not checksum_ok:
                    failures.append("checksum_failure")

                result["valid"] = len(failures) == 0
                result["validation_message"] = (
                    "valid" if result["valid"] else ";".join(failures)
                )

    except Exception as error:
        result["valid"] = False
        result["validation_message"] = f"FITS validation error: {error}"

    return result


def save_batch_selection_progress(report_rows: list[dict], report_path: Path) -> None:
    if not report_rows:
        return
    new_df = pd.DataFrame(report_rows)
    if report_path.exists():
        existing = pd.read_csv(report_path)
        updated_keys = set(new_df["target_time"].astype(str))
        if "target_time" in existing.columns:
            existing = existing[~existing["target_time"].astype(str).isin(updated_keys)]
        updated = pd.concat([existing, new_df], ignore_index=True)
    else:
        updated = new_df
    updated.to_csv(report_path, index=False)


def append_batch_validation_progress(results: list[dict], report_path: Path) -> None:
    if not results:
        return
    pd.DataFrame(results).to_csv(
        report_path,
        mode="a",
        header=not report_path.exists(),
        index=False,
    )


def download_sdo_range(
    start_date: str,
    end_date: str,
    output_dir: str | Path,
    sdo_cfg: dict,
) -> None:
    jsoc_email = os.environ.get("JSOC_EMAIL")
    if not jsoc_email:
        raise RuntimeError("Set the JSOC_EMAIL environment variable first.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    selection_report_path = output_dir / "selection_report.csv"
    validation_report_path = output_dir / "validation_report.csv"

    series = sdo_cfg["series"]
    wavelength = int(sdo_cfg["wavelength"])
    segment = sdo_cfg["segment"]
    max_offset = int(sdo_cfg["max_time_offset_minutes"])
    expected_shape = tuple(sdo_cfg["expected_shape"])
    min_finite = float(sdo_cfg["min_finite_fraction"])

    client = drms.Client(email=jsoc_email)
    targets = generate_targets(start_date, end_date)
    print(f"Total hourly targets ({start_date} to {end_date}): {len(targets):,}")

    previous_report = (
        pd.read_csv(selection_report_path)
        if selection_report_path.exists()
        else pd.DataFrame()
    )

    completed_targets: set[str] = set()
    used_records: set[str] = set()
    if not previous_report.empty:
        valid_rows = previous_report[
            previous_report["selection_status"] == "downloaded_valid"
        ]
        completed_targets = set(valid_rows["target_time"].astype(str))
        used_records = set(valid_rows["selected_T_REC"].dropna().astype(str))

    # Group targets by UTC calendar day (up to 24 targets per daily batch)
    target_series = pd.Series(targets)
    grouped_days = list(target_series.groupby(target_series.dt.date))

    for day_idx, (day_date, day_targets_series) in enumerate(grouped_days, start=1):
        pending_targets = [
            t for t in day_targets_series if timestamp_string(t) not in completed_targets
        ]
        if not pending_targets:
            continue

        print(
            f"[Day {day_idx}/{len(grouped_days)}] {day_date} "
            f"({len(pending_targets)} pending targets)..."
        )

        day_dir = (
            output_dir
            / f"{day_date.year:04d}"
            / f"{day_date.month:02d}"
            / f"{day_date.day:02d}"
        )

        window_start = min(pending_targets) - pd.Timedelta(minutes=max_offset)
        window_end = max(pending_targets) + pd.Timedelta(minutes=max_offset)

        day_rows: dict[str, dict] = {}
        for t in pending_targets:
            t_text = timestamp_string(t)
            day_rows[t_text] = {
                "target_time": t_text,
                "selected_T_REC": None,
                "selected_T_OBS": None,
                "time_offset_seconds": np.nan,
                "metadata_quality": None,
                "metadata_exposure": np.nan,
                "selection_status": None,
                "filepath": None,
                "validation_message": None,
            }

        # 1. Single daily metadata query
        try:
            raw_meta = query_metadata_for_window(
                client=client,
                window_start=window_start,
                window_end=window_end,
                series=series,
                wavelength=wavelength,
            )
            filtered_meta = filter_metadata(raw_meta, wavelength=wavelength)
        except Exception as error:
            for row in day_rows.values():
                row["selection_status"] = "query_error"
                row["validation_message"] = str(error)
            save_batch_selection_progress(list(day_rows.values()), selection_report_path)
            continue

        # 2. Match best unused observation for each pending hour
        selected_by_trec: dict[str, str] = {}
        for t in pending_targets:
            t_text = timestamp_string(t)
            best = select_best_observation(
                filtered_metadata=filtered_meta,
                target=t,
                used_records=used_records,
                max_offset_minutes=max_offset,
            )
            if best is None:
                day_rows[t_text]["selection_status"] = "metadata_missing"
                continue

            t_rec = best["selected_T_REC"]
            day_rows[t_text].update(best)
            used_records.add(t_rec)
            selected_by_trec[t_rec] = t_text

        if not selected_by_trec:
            save_batch_selection_progress(list(day_rows.values()), selection_report_path)
            continue

        # 3. Concurrent url_quick downloads for this day (3 workers)
        downloaded_map, download_errors = download_day_observations(
            client=client,
            t_recs=list(selected_by_trec.keys()),
            target_dir=day_dir,
            series=series,
            wavelength=wavelength,
            segment=segment,
            jsoc_email=jsoc_email,
        )

        # 4. Validate every downloaded FITS file for this day
        validation_results: list[dict] = []
        for t_rec, t_text in selected_by_trec.items():
            filepath = downloaded_map.get(t_rec)
            if filepath is None:
                day_rows[t_text]["selection_status"] = "download_error"
                day_rows[t_text]["validation_message"] = download_errors.get(
                    t_rec, "File missing after download"
                )
                continue

            day_rows[t_text]["filepath"] = str(filepath)
            val = validate_fits(
                filepath=filepath,
                expected_shape=expected_shape,
                min_finite_fraction=min_finite,
                wavelength=wavelength,
            )
            val["target_time"] = t_text
            val["selected_T_REC"] = t_rec
            validation_results.append(val)

            day_rows[t_text]["selection_status"] = (
                "downloaded_valid" if val["valid"] else "downloaded_invalid"
            )
            day_rows[t_text]["validation_message"] = val["validation_message"]

        append_batch_validation_progress(validation_results, validation_report_path)
        save_batch_selection_progress(list(day_rows.values()), selection_report_path)

    print(f"Finished. Selection report saved to: {selection_report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download quality-selected SDO/AIA 131 Å FITS files in daily batches."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--start", type=str, default=None)
    parser.add_argument("--end", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    download_sdo_range(
        start_date=args.start or cfg["data"]["fetch_start"],
        end_date=args.end or cfg["data"]["fetch_end"],
        output_dir=args.out or cfg["paths"]["raw_sdo_dir"],
        sdo_cfg=cfg["sdo"],
    )