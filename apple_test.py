"""Blind test of the single guava + mango model on apples, a fruit it was never trained on.

This is the average of tuned models (combined-average in universal_model.py). The TabPFN
version has the same test in tabpfn_test.py.

The apple workbook holds raw readings only: 18 channels, Brix and variety, without fruit
IDs, devices, dates or white scans. Two consequences:
- Consecutive rows are grouped into scans and averaged (see load_apples in apple_model.py).
  Which scans belong to the same apple is unknown.
- The matching white scan is unknown. The model is run with each white scan of the
  dataset, and the main prediction is the average over them. The spread over the white
  scans is reported.

Run `python universal_model.py train` first. Reading the workbook needs openpyxl.
Outputs in reports/extended/universal/: apple_predictions.csv and apple_summary.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import prepare_data as prep
import train_models as tm
import universal_model as um
from apple_model import load_apples

RAW = um.PROJECT / "data" / "raw" / "organized_fruit_csvs"


def predict_with_whites(bundle: dict, scans: pd.DataFrame, references: list[dict]) -> pd.DataFrame:
    """Long table: one prediction per apple scan and white scan."""
    raw = scans[[f"raw_mean_{c}" for c in tm.CHANNELS]].to_numpy()
    parts = []
    for white in references:
        od = pd.DataFrame(-np.log10(raw / white["mean_spectrum"]), columns=[f"white_od_{c}" for c in tm.CHANNELS])
        parts.append(scans[["scan", "variety", "brix_value", "n_readings"]].assign(white_scan=white["filename"]).join(
            um.predict_brix(bundle, od)))
    return pd.concat(parts, ignore_index=True)


def score(y: np.ndarray, pred: np.ndarray) -> dict:
    error = pred - y
    return {"scans": len(y), "brix_mean": y.mean(), "predicted_mean": pred.mean(), "predicted_sd": pred.std(),
            "rmse": np.sqrt((error ** 2).mean()), "mae": np.abs(error).mean(), "bias": error.mean(),
            "rmse_without_bias": error.std(),
            "r": np.corrcoef(y, pred)[0, 1] if pred.std() > 1e-9 else np.nan}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apples", type=Path, default=RAW / "apple_to_Class.xlsx")
    parser.add_argument("--white", type=Path, default=RAW / "reference")
    parser.add_argument("--model", type=Path, default=um.OUTPUT / "universal_model.joblib")
    args = parser.parse_args()

    scans = load_apples(args.apples)
    print(f"{scans['n_readings'].sum()} readings -> {len(scans)} scans: {scans['variety'].value_counts().to_dict()}")
    whites = [s for s in prep.read_reference_scans(args.white) if s["kind"] == "white"]
    long = predict_with_whites(joblib.load(args.model), scans, whites)
    by_scan = long.groupby("scan")
    result = scans[["scan", "variety", "brix_value", "n_readings"]].set_index("scan").assign(
        predicted_brix=by_scan["predicted_brix"].mean(),
        lowest_white=by_scan["predicted_brix"].min(), highest_white=by_scan["predicted_brix"].max(),
        unlike_training=by_scan["unlike_training"].mean(), distance_to_training=by_scan["distance_to_training"].mean())

    y = result["brix_value"].to_numpy()
    table, keep = um.load_normal_scans(um.PROJECT / "data" / "processed" / "analysis_table.csv")
    training_mean = table.loc[keep, "brix_value"].mean()
    summary = [{"what": "single model", "group": "All", **score(y, result["predicted_brix"].to_numpy())},
               {"what": "always the guava + mango mean", "group": "All", **score(y, np.full(len(y), training_mean))},
               {"what": "always the apple mean (hindsight)", "group": "All", **score(y, np.full(len(y), y.mean()))}]
    summary += [{"what": "single model", "group": v, **score(g["brix_value"].to_numpy(), g["predicted_brix"].to_numpy())}
                for v, g in result.groupby("variety")]
    summary += [{"what": f"single model, {w}", "group": "All", **score(g["brix_value"].to_numpy(), g["predicted_brix"].to_numpy())}
                for w, g in long.groupby("white_scan")]
    summary = pd.DataFrame(summary)

    rng = np.random.default_rng(0)
    p = result["predicted_brix"].to_numpy()
    draws = [np.corrcoef(y[i], p[i])[0, 1] for i in rng.integers(0, len(y), size=(5000, len(y)))]
    um.OUTPUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(um.OUTPUT / "apple_predictions.csv")
    summary.to_csv(um.OUTPUT / "apple_summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(summary.round(2).to_string(index=False))
    print("95% range of r over scans:", np.percentile(draws, [2.5, 97.5]).round(2))
    print(f"Spread over the white scans, average per scan: {(result.highest_white - result.lowest_white).mean():.2f} °Brix")
    print(f"Scans unlike the training fruits: {(result['unlike_training'] > 0.5).sum()} of {len(result)}; "
          f"median distance {result['distance_to_training'].median():.2f} (limit 1)")


if __name__ == "__main__":
    main()
