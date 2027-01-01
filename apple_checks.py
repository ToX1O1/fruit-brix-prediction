"""Three checks that explain the blind apple result of apple_test.py.

The apple workbook has no white scans, so everything here uses raw readings: -log10(I) for
the 18 channels and the log ratios of all channel pairs. Every model is the average of the
11 tuned models on both feature sources, and sees the spectrum only.

- "apples unseen": trained on guava and mango, tested on apples. Against apple_test.py this
  shows how much the missing white scan matters.
- "apples in training": one model trained on all three fruits. "guava + mango only" is the
  same model without the apples, scored on guava and mango.
- "apples only": trained and tested on apples.

The last three use 5 outer folds, once. Guava and mango keep the folds of train_models.py
(first repeat). The workbook has no fruit IDs, so each apple variety is cut into 5 runs of
consecutive scans, one per fold, because scans of one apple are most likely next to each
other. This cannot rule out that one apple is in both training and test.

Reading the workbook needs openpyxl. Outputs in reports/extended/universal/:
apple_check_predictions.csv and apple_check_summary.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import apple_test as at
import train_models as tm
import universal_model as um

NEIGHBOURS = 3  # consecutive apple scans that stay together in the inner folds


def load_three_fruits(apples_path: Path, seed: int) -> pd.DataFrame:
    table, keep = um.load_normal_scans(um.PROJECT / "data" / "processed" / "analysis_table.csv")
    table = table.assign(fold=tm.assign_outer_folds(table, seed))[keep]
    apples = at.load_apples(apples_path)
    position = apples.groupby("variety").cumcount()
    size = apples.groupby("variety")["scan"].transform("size")
    fold = position * tm.N_FOLDS // size
    apples = apples.assign(
        fruit_type="Apple", source_filename="apple_" + apples["scan"].astype(str), fold=fold,
        physical_fruit_id="Apple_" + apples["variety"] + "_" + fold.astype(str) + "_" + (position // NEIGHBOURS).astype(str))
    both = pd.concat([table, apples], ignore_index=True)
    # feature_frame builds the band ratios from the white_od columns. Raw values go in here,
    # because the apples have no white scan.
    both[[f"white_od_{c}" for c in tm.CHANNELS]] = -np.log10(
        both[[f"raw_mean_{c}" for c in tm.CHANNELS]].to_numpy(dtype=float))
    return both


def make_jobs(table: pd.DataFrame) -> list[tuple]:
    apple, fold = table["fruit_type"].eq("Apple").to_numpy(), table["fold"].to_numpy()
    rows = np.flatnonzero
    jobs = [("apples unseen", (0, 0, "All", rows(~apple), rows(apple)))]
    for k in range(tm.N_FOLDS):
        train, test = fold != k, fold == k
        jobs += [("apples in training", (0, k, "All", rows(train), rows(test))),
                 ("guava + mango only", (0, k, "All", rows(train & ~apple), rows(test & ~apple))),
                 ("apples only", (0, k, "Apple", rows(train & apple), rows(test & apple)))]
    return jobs


def run_job(table, features, check, split, seed) -> pd.DataFrame:
    blocks, _ = tm.evaluate_split(table, features, split, False, seed, um.ALL_MODELS, True)
    blocks = pd.concat(blocks, ignore_index=True)
    blocks.insert(0, "check", check)
    variety_means = table.loc[split[3]].groupby("variety")["brix_value"].mean()
    return blocks.assign(variety_mean=blocks["variety"].map(variety_means))


def change_from_variety_mean(part: pd.DataFrame, draws: int = 5000) -> dict:
    """RMSE change, with a 95% range from resampling fruits (groups of neighbours for apples)."""
    sq = part.assign(a=(part["predicted_brix"] - part["brix_value"]) ** 2,
                     b=(part["variety_mean"] - part["brix_value"]) ** 2)
    if sq["b"].isna().any():  # the variety is not in the training data
        return {}
    sums = sq.groupby("physical_fruit_id").agg(a=("a", "sum"), b=("b", "sum"), n=("a", "size"))
    w = np.random.default_rng(0).multinomial(len(sums), np.full(len(sums), 1 / len(sums)), size=draws)
    n = w @ sums["n"].to_numpy()
    low, high = np.percentile(np.sqrt(w @ sums["a"].to_numpy() / n) - np.sqrt(w @ sums["b"].to_numpy() / n), [2.5, 97.5])
    base = np.sqrt(sq["b"].mean())
    return {"variety_mean_rmse": base, "change": np.sqrt(sq["a"].mean()) - base, "change_low": low, "change_high": high}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apples", type=Path, default=at.RAW / "apple_to_Class.xlsx")
    parser.add_argument("--output-dir", type=Path, default=um.OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    table = load_three_fruits(args.apples, args.seed)
    for column in tm.ID_COLUMNS:
        if column not in table:
            table[column] = np.nan
    features = {source: tm.feature_frame(table, source) for source in um.SOURCES}
    predictions = pd.concat(Parallel(n_jobs=args.n_jobs)(
        delayed(run_job)(table, features, check, split, args.seed) for check, split in make_jobs(table)), ignore_index=True)
    average = predictions[predictions["model"].eq(tm.AVERAGE_MODEL)]
    summary = pd.DataFrame([
        {"check": check, "fruit_type": fruit_type,
         **at.score(part["brix_value"].to_numpy(), part["predicted_brix"].to_numpy()), **change_from_variety_mean(part)}
        for (check, fruit_type), part in average.groupby(["check", "fruit_type"], sort=False)])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output_dir / "apple_check_predictions.csv", index=False)
    summary.to_csv(args.output_dir / "apple_check_summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
