from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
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


def create_summary(table: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    fruit_counts = table.groupby("fruit_group_id").size()
    side_brix = table.groupby("fruit_group_id")["brix_value"].agg(["min", "max", "nunique"])
    variety_summary = (
        table.groupby(["fruit_type", "filename_variety_label"], dropna=False)
        .agg(
            fruits=("fruit_group_id", "nunique"),
            subsamples=("source_filename", "size"),
            brix_min=("brix_value", "min"),
            brix_max=("brix_value", "max"),
        )
        .reset_index()
    )

    repeated_by_date = (
        table.loc[table["n_duplicate_raw_spectra_rows"] > 0]
        .groupby(["sample_date", "fruit_type"])
        .agg(
            files_with_repeats=("source_filename", "size"),
            repeated_rows=("n_duplicate_raw_spectra_rows", "sum"),
        )
        .reset_index()
    )
    id_collisions = table.groupby("fruit_id")["fruit_type"].nunique().gt(1).sum()
    matched_white = table["white_reference_filename"].notna()
    white_gaps = table.loc[matched_white, "white_reference_gap_hours"]
    white_columns = [f"white_od_{channel}" for channel in CHANNELS]
    dark_columns = [f"dark_white_od_{channel}" for channel in CHANNELS]
    raw_columns = [f"raw_mean_{channel}" for channel in CHANNELS]

    summary = {
        "sample_files": int(len(table)),
        "physical_fruits": int(table["fruit_group_id"].nunique()),
        "physical_fruits_after_pairing_device_rescans": int(table["physical_fruit_id"].nunique()),
        "guava_subsamples": int((table["fruit_type"] == "Guava").sum()),
        "mango_subsamples": int((table["fruit_type"] == "Mango").sum()),
        "files_with_30_readings": int((table["n_readings"] == 30).sum()),
        "files_with_other_reading_count": int((table["n_readings"] != 30).sum()),
        "missing_raw_spectral_cells": int(table["n_missing_raw_reading_cells"].sum()),
        "raw_spectral_cells_missing_after_averaging": int(table[raw_columns].isna().sum().sum()),
        "nonpositive_raw_reading_cells": int(table["n_nonpositive_raw_cells"].sum()),
        "files_with_repeated_spectral_rows": int((table["n_duplicate_raw_spectra_rows"] > 0).sum()),
        "repeated_spectral_rows": int(table["n_duplicate_raw_spectra_rows"].sum()),
        "files_with_at_least_10_constant_channels": int((table["n_constant_channels"] >= 10).sum()),
        "white_reference_matches": int(matched_white.sum()),
        "white_reference_unmatched_samples": int((~matched_white).sum()),
        "white_references_older_than_24_hours": int((white_gaps > 24).sum()),
        "white_reference_gap_median_hours": float(white_gaps.median()),
        "white_reference_gap_max_hours": float(white_gaps.max()),
        "negative_white_optical_density_values": int((table[white_columns] < 0).sum().sum()),
        "white_optical_density_missing_values": int(table[white_columns].isna().sum().sum()),
        "dark_corrected_valid_channel_values": int(table["dark_white_od_valid_channels"].sum()),
        "dark_corrected_excluded_channel_values": int(table["dark_white_od_excluded_channels"].sum()),
        "fruit_ids_reused_across_fruit_types": int(id_collisions),
        "fruits_with_different_brix_between_subsamples": int((side_brix["nunique"] > 1).sum()),
        "maximum_side_to_side_brix_difference": float((side_brix["max"] - side_brix["min"]).max()),
        "variety_counts_by_source_label": variety_summary.to_dict(orient="records"),
        "repeated_readings_by_date": repeated_by_date.to_dict(orient="records"),
        "dark_corrected_missing_feature_cells": int(table[dark_columns].isna().sum().sum()),
    }
    return summary, variety_summary, repeated_by_date


def create_plots(table: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    groups = list(table.groupby(["fruit_type", "filename_variety_label"], sort=True))
    labels = [f"{fruit}\n{variety}" for (fruit, variety), _ in groups]
    values = [group["brix_value"].dropna().to_numpy() for _, group in groups]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.boxplot(values, tick_labels=labels, showfliers=True)
    ax.set_ylabel("Brix (°Brix)")
    ax.set_title("Brix values by fruit type and source variety label")
    fig.tight_layout()
    fig.savefig(output_dir / "brix_by_variety.png", dpi=180)
    plt.close(fig)

    wavelengths = np.array([CHANNEL_TO_NM[channel] for channel in CHANNELS])
    for prefix, title, ylabel, filename in (
        ("raw_mean_", "Mean raw spectra", "Mean intensity", "raw_spectra_by_variety.png"),
        ("white_od_", "Mean white-reference spectra", "Optical density", "white_reference_spectra.png"),
    ):
        fig, ax = plt.subplots(figsize=(10, 4.8))
        for (fruit, variety), group in table.groupby(["fruit_type", "variety"], sort=True):
            columns = [f"{prefix}{channel}" for channel in CHANNELS]
            means = group[columns].mean(axis=0).to_numpy(dtype=float)
            ax.plot(wavelengths, means, marker="o", label=f"{fruit} - {variety}")
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=180)
        plt.close(fig)


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=project_dir / "data" / "processed" / "analysis_table.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_dir / "reports",
    )
    args = parser.parse_args()

    table = pd.read_csv(args.input)
    summary, variety_summary, repeated_by_date = create_summary(table)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "dataset_audit.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    variety_summary.to_csv(args.output_dir / "variety_summary.csv", index=False)
    repeated_by_date.to_csv(args.output_dir / "repeated_readings_by_date.csv", index=False)
    create_plots(table, args.output_dir / "figures")

    print(f"Sample files: {summary['sample_files']}")
    print(f"Physical fruits: {summary['physical_fruits']}")
    print(f"White-reference matches: {summary['white_reference_matches']}")
    print(f"Repeated spectral rows: {summary['repeated_spectral_rows']}")
    print(f"Negative white optical-density values: {summary['negative_white_optical_density_values']}")
    print(f"Saved audit and plots to {args.output_dir}")


if __name__ == "__main__":
    main()
