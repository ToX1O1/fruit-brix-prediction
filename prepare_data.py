from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

CHANNEL_TO_NM = {
    "A": 410,
    "B": 435,
    "C": 460,
    "D": 485,
    "E": 510,
    "F": 535,
    "G": 560,
    "H": 585,
    "R": 610,
    "I": 645,
    "S": 680,
    "J": 705,
    "T": 730,
    "U": 760,
    "V": 810,
    "W": 860,
    "K": 900,
    "L": 940,
}
CHANNELS = tuple(CHANNEL_TO_NM)
FILENAME_PATTERN = re.compile(
    r"^(?P<label>.+)__fruit_(?P<fruit_id>\d+)__subsample_(?P<subsample>\d+)\.csv$"
)
VARIETY_LABELS = {
    ("Guava", "red_guava"): "Red guava",
    ("Guava", "white_guava"): "White guava",
    ("Guava", "white"): "White guava",
    ("Guava", "thai_guava"): "Thai guava",
    ("Guava", "thailand"): "Thai guava",
    ("Guava", "thailand_guava"): "Thai guava",
    ("Guava", "indian"): "Indian",
    ("Mango", "neelam"): "Neelam",
    ("Mango", "totapuri"): "Totapuri",
    ("Mango", "totapuri_3"): "Totapuri",
}
# Guava IDs 101-159 were recorded on device 2 a few minutes after IDs 1-59 on
# device 1, and repeat the same side-by-side Brix values. They are the same
# physical fruits scanned on both devices, so validation must keep them together.
GUAVA_RESCAN_IDS = range(101, 160)
GUAVA_RESCAN_OFFSET = 100
REQUIRED_COLUMNS = {
    "variant",
    "brix_value",
    "received_at",
    "device_id",
    "channel_id",
    "sub_sample_number",
    *CHANNELS,
}


def single_value(values: pd.Series, field: str, filename: str):
    unique_values = values.dropna().unique().tolist()
    if len(unique_values) != 1:
        raise ValueError(
            f"Expected one {field} value in {filename}; found {unique_values[:5]}"
        )
    return unique_values[0]


def local_time(value: pd.Timestamp | None) -> str | None:
    if value is None or pd.isna(value):
        return None
    return value.tz_convert("Asia/Kolkata").isoformat()


def read_reference_scans(reference_dir: Path) -> list[dict]:
    scans = []
    for path in sorted(reference_dir.glob("*.csv")):
        name = path.stem.lower()
        if name.startswith("white_"):
            kind = "white"
        elif name.startswith("dark_"):
            kind = "dark"
        else:
            continue

        frame = pd.read_csv(path)
        missing = set(CHANNELS).difference(frame.columns)
        if missing:
            raise ValueError(f"{path.name} is missing channels: {sorted(missing)}")

        times = pd.to_datetime(frame["received_at"], utc=True, errors="coerce").dropna()
        if times.empty:
            raise ValueError(f"No valid received_at values in {path.name}")

        scans.append(
            {
                "kind": kind,
                "filename": path.name,
                "device_id": int(single_value(frame["device_id"], "device_id", path.name)),
                "channel_id": int(single_value(frame["channel_id"], "channel_id", path.name)),
                "start_time": times.min(),
                "mean_spectrum": frame.loc[:, CHANNELS].mean().to_numpy(dtype=float),
            }
        )
    return scans


def match_reference(
    scans: list[dict],
    kind: str,
    device_id: int,
    channel_id: int,
    sample_time: pd.Timestamp,
) -> dict | None:
    eligible = [
        scan
        for scan in scans
        if scan["kind"] == kind
        and scan["device_id"] == device_id
        and scan["channel_id"] == channel_id
        and scan["start_time"] <= sample_time
    ]
    return max(eligible, key=lambda scan: scan["start_time"]) if eligible else None


def harmonise_variety(fruit_type: str, filename_label: str) -> str:
    key = (fruit_type, filename_label.lower().replace("-", "_"))
    if key not in VARIETY_LABELS:
        raise ValueError(f"Unknown variety label in filename: {fruit_type}/{filename_label}")
    return VARIETY_LABELS[key]


def physical_fruit_id(fruit_type: str, fruit_id: str) -> str:
    number = int(fruit_id)
    if fruit_type == "Guava" and number in GUAVA_RESCAN_IDS:
        number -= GUAVA_RESCAN_OFFSET
    return f"{fruit_type}_{number:04d}"


def check_rescan_pairs(table: pd.DataFrame) -> tuple[int, int]:
    """Count re-scanned sides whose Brix matches the device-1 scan of the same side."""
    rescans = table.loc[table["fruit_group_id"] != table["physical_fruit_id"]]
    originals = table.set_index(["fruit_group_id", "subsample_number"])["brix_value"]
    keys = list(zip(rescans["physical_fruit_id"], rescans["subsample_number"]))
    present = [key in originals.index for key in keys]
    matched = rescans.loc[present, "brix_value"].to_numpy()
    original = originals.loc[[key for key, ok in zip(keys, present) if ok]].to_numpy()
    return int(np.isclose(matched, original).sum()), int(len(matched))


def build_analysis_table(data_root: Path) -> pd.DataFrame:
    reference_dir = data_root / "reference"
    if not reference_dir.is_dir():
        raise FileNotFoundError(f"Reference folder not found: {reference_dir}")

    scans = read_reference_scans(reference_dir)
    if not scans:
        raise FileNotFoundError(f"No white or dark reference scans found in {reference_dir}")

    sample_files = []
    for fruit_type in ("Guava", "Mango"):
        folder = data_root / fruit_type
        if not folder.is_dir():
            raise FileNotFoundError(f"Sample folder not found: {folder}")
        sample_files.extend((fruit_type, path) for path in sorted(folder.glob("*.csv")))

    if not sample_files:
        raise FileNotFoundError(f"No sample CSV files found under {data_root}")

    records = []
    for fruit_type, path in sample_files:
        match = FILENAME_PATTERN.match(path.name)
        if not match:
            raise ValueError(f"Unexpected sample filename: {path.name}")

        filename_label = match.group("label")
        fruit_id = match.group("fruit_id")
        subsample_number = int(match.group("subsample"))
        variety = harmonise_variety(fruit_type, filename_label)
        frame = pd.read_csv(path)

        missing = REQUIRED_COLUMNS.difference(frame.columns)
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")

        brix_values = frame["brix_value"].dropna().unique()
        if len(brix_values) != 1:
            raise ValueError(f"brix_value is not constant within {path.name}")

        device_id = int(single_value(frame["device_id"], "device_id", path.name))
        channel_id = int(single_value(frame["channel_id"], "channel_id", path.name))
        csv_subsample_number = int(
            single_value(frame["sub_sample_number"], "sub_sample_number", path.name)
        )
        times = pd.to_datetime(frame["received_at"], utc=True, errors="coerce").dropna()
        if times.empty:
            raise ValueError(f"No valid received_at values in {path.name}")

        sample_start = times.min()
        sample_end = times.max()
        raw_values = frame.loc[:, CHANNELS]
        raw_means = raw_values.mean().to_numpy(dtype=float)
        white_scan = match_reference(scans, "white", device_id, channel_id, sample_start)
        dark_scan = match_reference(scans, "dark", device_id, channel_id, sample_start)

        if white_scan is not None:
            white_mean = white_scan["mean_spectrum"]
            white_valid = (raw_means > 0) & (white_mean > 0)
            white_od = np.full(len(CHANNELS), np.nan)
            white_od[white_valid] = -np.log10(raw_means[white_valid] / white_mean[white_valid])
            white_gap = (sample_start - white_scan["start_time"]).total_seconds() / 3600
        else:
            white_mean = np.full(len(CHANNELS), np.nan)
            white_valid = np.zeros(len(CHANNELS), dtype=bool)
            white_od = np.full(len(CHANNELS), np.nan)
            white_gap = np.nan

        if white_scan is not None and dark_scan is not None:
            dark_mean = dark_scan["mean_spectrum"]
            numerator = raw_means - dark_mean
            denominator = white_mean - dark_mean
            dark_valid = (numerator > 0) & (denominator > 0)
            dark_white_od = np.full(len(CHANNELS), np.nan)
            dark_white_od[dark_valid] = -np.log10(
                numerator[dark_valid] / denominator[dark_valid]
            )
            dark_gap = (sample_start - dark_scan["start_time"]).total_seconds() / 3600
            dark_valid_count = int(dark_valid.sum())
            dark_excluded_count = int((~dark_valid).sum())
        else:
            dark_white_od = np.full(len(CHANNELS), np.nan)
            dark_gap = np.nan
            dark_valid_count = np.nan
            dark_excluded_count = np.nan

        original_variants = frame["variant"].dropna().astype(str).unique().tolist()
        sample_date = sample_start.tz_convert("Asia/Kolkata").date().isoformat()
        record = {
            "fruit_type": fruit_type,
            "variety": variety,
            "filename_variety_label": filename_label,
            "original_variant": " | ".join(original_variants),
            "fruit_id": fruit_id,
            "fruit_group_id": f"{fruit_type}_{fruit_id}",
            "physical_fruit_id": physical_fruit_id(fruit_type, fruit_id),
            "subsample_number": subsample_number,
            "csv_subsample_number": csv_subsample_number,
            "source_filename": path.name,
            "brix_value": float(brix_values[0]),
            "n_readings": int(len(frame)),
            "n_unique_raw_spectra": int(raw_values.drop_duplicates().shape[0]),
            "n_duplicate_raw_spectra_rows": int(raw_values.duplicated().sum()),
            "n_constant_channels": int((raw_values.nunique(dropna=False) <= 1).sum()),
            "n_missing_raw_reading_cells": int(raw_values.isna().sum().sum()),
            "n_nonpositive_raw_cells": int((raw_values <= 0).sum().sum()),
            "sample_date": sample_date,
            "sample_start_time": local_time(sample_start),
            "sample_end_time": local_time(sample_end),
            "device_id": device_id,
            "channel_id": channel_id,
            "white_reference_filename": white_scan["filename"] if white_scan else None,
            "white_reference_date": (
                white_scan["start_time"].tz_convert("Asia/Kolkata").date().isoformat()
                if white_scan else None
            ),
            "white_reference_start_time": local_time(
                white_scan["start_time"] if white_scan else None
            ),
            "white_reference_gap_hours": white_gap,
            "white_od_valid_channels": int(white_valid.sum()),
            "white_od_negative_channels": int((white_od < 0).sum()),
            "dark_reference_filename": dark_scan["filename"] if dark_scan else None,
            "dark_reference_date": (
                dark_scan["start_time"].tz_convert("Asia/Kolkata").date().isoformat()
                if dark_scan else None
            ),
            "dark_reference_start_time": local_time(
                dark_scan["start_time"] if dark_scan else None
            ),
            "dark_reference_gap_hours": dark_gap,
            "dark_white_od_valid_channels": dark_valid_count,
            "dark_white_od_excluded_channels": dark_excluded_count,
        }

        for channel, value in zip(CHANNELS, raw_means, strict=True):
            record[f"raw_mean_{channel}"] = float(value)
        for channel, value in zip(CHANNELS, white_od, strict=True):
            record[f"white_od_{channel}"] = float(value) if np.isfinite(value) else np.nan
        for channel, value in zip(CHANNELS, dark_white_od, strict=True):
            record[f"dark_white_od_{channel}"] = (
                float(value) if np.isfinite(value) else np.nan
            )
        records.append(record)

    table = pd.DataFrame(records)
    return table.sort_values(
        ["fruit_type", "fruit_id", "subsample_number"], kind="stable"
    ).reset_index(drop=True)


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=project_dir / "data" / "raw" / "organized_fruit_csvs",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_dir / "data" / "processed" / "analysis_table.csv",
    )
    args = parser.parse_args()

    table = build_analysis_table(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"Saved {len(table)} subsamples from {table['fruit_group_id'].nunique()} fruits to {args.output}")
    print(f"White-reference matches: {table['white_reference_filename'].notna().sum()}/{len(table)}")
    same_brix, paired_sides = check_rescan_pairs(table)
    print(
        f"Physical fruits after pairing guava device re-scans: "
        f"{table['physical_fruit_id'].nunique()} "
        f"({same_brix}/{paired_sides} re-scanned sides have the same Brix as the original scan)"
    )


if __name__ == "__main__":
    main()
