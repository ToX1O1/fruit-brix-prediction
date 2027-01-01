"""Small feature sets from fruit optics, tested on the apple data.

The apple model averages 11 tuned models on 18 channels and 153 band ratios. This script
tests whether a few features with a known meaning do as well or better. Both sets were
fixed before any score was computed:
- "five channels": 535, 680, 730, 760 and 900 nm, the channels chosen for apples measured
  with the same 18-channel sensor by Tran and Fukuzawa (Sensors 2020, 20, 5883).
- "domain features": the 10 log ratios in DOMAIN, for chlorophyll, carotenoids,
  anthocyanins, water and sugar.
There are no white scans, so the published reflectance indices are replaced by log ratios
of the same channels. The white scan would only shift a log ratio by a constant.

The outer folds are read from the predictions of apple_model.py, because scikit-learn versions
shuffle them differently. The inner folds, settings grids and variety input follow
apple_model.py. Ridge on the 18 channels is run again as a check: it repeats the earlier
predictions exactly with the same scikit-learn version, and closely with another one.
The main comparison is ridge on each set. The average of the 11 tuned models on each set is
a second comparison, on the neighbour blocks only.

Run `python apple_model.py evaluate` first. Outputs in reports/extended/apple/:
feature_predictions.csv and feature_summary.csv.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import apple_model as am
import prepare_data as prep
import train_models as tm

NM = {nm: i for i, nm in enumerate(prep.CHANNEL_TO_NM.values())}
FIVE = (535, 680, 730, 760, 900)
# name: (channel, channel) in nm. The value is the log ratio of the two readings.
DOMAIN = {
    "chlorophyll 810/705": (810, 705),
    "chlorophyll 810/645": (810, 645),
    "ripeness 730/680": (730, 680),  # nearest to the 670/720 nm absorbance difference
    "carotenoids 705/510": (705, 510),
    "anthocyanins 705/560": (705, 560),
    "carotenoids to chlorophyll 485/680": (485, 680),
    "sugar to water 900/940": (900, 940),
    "water 810/760": (810, 760),
    "sugar to water 900/760": (900, 760),
}
SETS = ("five channels", "domain features")
CHECK = "18 channels"


def feature_set(table: pd.DataFrame, name: str) -> np.ndarray:
    logs = np.log10(table[[f"raw_mean_{c}" for c in tm.CHANNELS]].to_numpy(dtype=float))
    if name == CHECK:
        return -logs
    if name == "five channels":
        return -logs[:, [NM[nm] for nm in FIVE]]
    ratios = [logs[:, NM[a]] - logs[:, NM[b]] for a, b in DOMAIN.values()]
    # Depth of the chlorophyll dip at 680 nm below the line from 645 to 705 nm.
    line = (logs[:, NM[645]] * (705 - 680) + logs[:, NM[705]] * (680 - 645)) / (705 - 645)
    return np.column_stack([*ratios, line - logs[:, NM[680]]])


def tuned_prediction(X, varieties, y, groups, train, test, model_name, snv_options, inner_seed):
    model, grid = am.ALL_MODELS[model_name]
    grid = dict(grid)
    n_spectral, n_all = X.shape[1], X.shape[1] + varieties.shape[1]
    if "model__regressor__gamma" in grid:  # as for band ratios: scaled to the number of features
        grid["model__regressor__gamma"] = [g * len(tm.CHANNELS) / n_spectral for g in grid["model__regressor__gamma"]]
    for key in ("model__n_components", "model__pca__n_components"):
        if key in grid:  # the one-hot variety columns add one rank less than their number
            grid[key] = [n for n in grid[key] if n < n_all]
    pipeline = Pipeline([
        ("features", ColumnTransformer([
            ("spec", Pipeline([("snv", tm.SNV()), ("scale", StandardScaler())]), slice(0, n_spectral)),
            ("variety", StandardScaler(), slice(n_spectral, n_all))])),
        ("model", clone(model))])
    search = GridSearchCV(pipeline, {"features__spec__snv__enabled": snv_options, **grid},
                          cv=GroupKFold(n_splits=tm.N_FOLDS, shuffle=True, random_state=inner_seed),
                          scoring="neg_root_mean_squared_error")
    both = np.hstack([X, varieties])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(both[train], y[train], groups=groups[train])
        return np.ravel(search.predict(both[test]))


def run_job(table, grouping, repeat, fold, folds, groups, features, model_name, seed):
    train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
    snv = [False] if features == "domain features" else [False, True]
    varieties = pd.get_dummies(table["variety"]).to_numpy(dtype=float)
    pred = tuned_prediction(feature_set(table, features), varieties, table["brix_value"].to_numpy(), groups,
                            train, test, model_name, snv, seed + 1000 * repeat + fold)
    return table.loc[test, ["source_filename", "variety", "block", "brix_value"]].assign(
        split=grouping, repeat=repeat, fold=fold, model=model_name, features=features, predicted_brix=pred)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apples", type=Path, default=am.WORKBOOK)
    parser.add_argument("--output-dir", type=Path, default=am.OUTPUT)
    parser.add_argument("--ridge-only", action="store_true", help="Skip the averages of 11 models")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message=".*least populated class.*")

    table = am.modelling_table(args.apples)
    old = pd.read_csv(args.output_dir / "predictions.csv")
    old = old[old["variety_input"]]
    jobs = []
    for grouping, column in (("neighbour blocks", "block"), ("single scans", "source_filename")):
        groups = table[column].to_numpy()
        for repeat in range(5):
            saved = old[old["split"].eq(grouping) & old["repeat"].eq(repeat)].drop_duplicates("source_filename")
            folds = saved.set_index("source_filename")["fold"].loc[table["source_filename"]].to_numpy()
            if pd.Series(folds).groupby(groups).nunique().max() != 1:
                raise SystemExit("The saved folds split a group: rerun apple_model.py evaluate")
            for fold in range(tm.N_FOLDS):
                for features in (CHECK, *SETS):
                    everything = features != CHECK and grouping == "neighbour blocks" and not args.ridge_only
                    for model_name in am.ALL_MODELS if everything else ["Ridge"]:
                        jobs.append((table, grouping, repeat, fold, folds, groups, features, model_name, args.seed))
    pred = pd.concat(Parallel(n_jobs=args.n_jobs)(delayed(run_job)(*job) for job in jobs), ignore_index=True)

    keys = ["split", "repeat", "fold", "source_filename"]
    check = pred[pred["features"].eq(CHECK)].merge(
        old[old["model"].eq("Ridge") & old["features"].eq("raw")], on=keys, suffixes=("", "_old"), validate="1:1")
    new_rmse, old_rmse = (np.sqrt(((check[c] - check["brix_value"]) ** 2).mean()) for c in ("predicted_brix", "predicted_brix_old"))
    gap = (check["predicted_brix"] - check["predicted_brix_old"]).abs().max()
    print(f"Check, ridge on 18 channels: RMSE {new_rmse:.3f} here, {old_rmse:.3f} in apple_model.py, largest gap {gap:.1g}")

    pred = pred[pred["features"].ne(CHECK)]
    if not args.ridge_only:
        full = pred[pred["split"].eq("neighbour blocks")]
        average = full.groupby([*keys, "variety", "block", "brix_value", "features"], as_index=False)["predicted_brix"].mean()
        pred = pd.concat([pred, average.assign(model=tm.AVERAGE_MODEL)], ignore_index=True)
    references = old[old["model"].isin([tm.AVERAGE_MODEL, "Variety mean"]) | (old["model"].eq("Ridge") & old["features"].eq("raw"))]
    references = references.replace({"features": {"raw": CHECK, "all": "channels and band ratios"}})
    pred = pd.concat([references[pred.columns], pred], ignore_index=True)

    rows = []
    for grouping, data in pred.groupby("split", sort=False):
        bases = {"variety_mean": data[data["model"].eq("Variety mean")],
                 "current": data[data["features"].eq("channels and band ratios")]}
        for (model, features), part in data.groupby(["model", "features"], sort=False):
            for group in ["All", *sorted(part["variety"].unique())]:
                own = part if group == "All" else part[part["variety"].eq(group)]
                row = {"split": grouping, "model": model, "features": features, "group": group, **am.score(own)}
                for name, base in bases.items():
                    base = base if group == "All" else base[base["variety"].eq(group)]
                    change = am.change_from_baseline(own, base)
                    row.update({f"vs_{name}": change["change"], f"vs_{name}_low": change["change_low"],
                                f"vs_{name}_high": change["change_high"]})
                rows.append(row)
    summary = pd.DataFrame(rows)
    pred.to_csv(args.output_dir / "feature_predictions.csv", index=False)
    summary.to_csv(args.output_dir / "feature_summary.csv", index=False)
    pd.set_option("display.width", 260, "display.max_rows", 300, "display.max_columns", 30)
    print(summary[summary["group"].eq("All")].drop(columns=["group", "scans", "brix_sd"]).round(2).to_string(index=False))
    main_rows = summary["model"].isin(["Ridge", tm.AVERAGE_MODEL]) & summary["split"].eq("neighbour blocks")
    print(summary[main_rows & summary["group"].ne("All")][
        ["model", "features", "group", "rmse", "r2", "vs_variety_mean", "vs_current"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
