"""Brix model for apples only, built the same way as the guava and mango models.

Same nested cross-validation as train_models.py: 5 grouped outer folds stratified by
variety and repeated 5 times, grouped inner folds for the settings, 11 tuned models on
two feature sources, and their plain average as the main model. Spectra only and
spectra + variety are reported separately, next to the matching mean baselines.

The apple workbook holds one row per reading. Consecutive rows with the same Brix and
variety are one scan and are averaged. A block is split where the spectrum jumps, because
two scans can share a Brix value. It differs from the guava and mango files in two ways:
- There are no white scans. The features are -log10(I) for the 18 channels, and the log
  ratios of all 153 channel pairs.
- There are no fruit IDs, so the two sides of an apple cannot be kept together for
  certain. Two splits are run:
  - "neighbour blocks" (main): runs of BLOCK consecutive scans of a variety stay in the
    same fold, because sides of one apple are most likely next to each other.
  - "single scans": every scan is its own group. If this looks much better than the
    blocks, neighbouring scans share information and it is too optimistic.

    python apple_model.py evaluate
    python apple_model.py combine FOLDER [FOLDER ...]
    python apple_model.py train
    python apple_model.py predict READINGS.csv

evaluate can run some of the repeats only (--only-repeats 0 3), for example to spread them
over machines. combine joins the output folders of such runs and scores them together.

predict needs one row per scan or reading, with the channels as columns A-L (the sensor
letters) or as wavelengths in nm, and a variety column.

Reading the workbook needs openpyxl. Outputs in reports/extended/apple/: predictions.csv,
tuning.csv, summary.csv and apple_model.joblib.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GridSearchCV, GroupKFold

import prepare_data as prep
import train_models as tm

PROJECT = Path(__file__).resolve().parent
OUTPUT = PROJECT / "reports" / "extended" / "apple"
WORKBOOK = PROJECT / "data" / "raw" / "organized_fruit_csvs" / "apple_to_Class.xlsx"
JUMP = 0.05  # mean |log10 ratio| between consecutive rows; repeats of one scan stay near 0.001
SOURCES = ("raw", tm.BAND_RATIOS)
ALL_MODELS = {**tm.MODELS, **tm.EXTRA_MODELS}
BLOCK = 4
BASELINES = {True: "Variety mean", False: "Fruit-type mean"}


def load_apples(path: Path) -> pd.DataFrame:
    """One row per scan, with raw_mean_<channel>, brix_value and variety."""
    rows = pd.read_excel(path)
    wavelengths = [int(float(c)) for c in rows.columns[:18]]
    if wavelengths != list(prep.CHANNEL_TO_NM.values()):
        raise ValueError(f"Unexpected channel order: {wavelengths}")
    channels = list(tm.CHANNELS)
    rows.columns = [*channels, "brix_value", "variety"]
    jump = np.log10(rows[channels].interpolate()).diff().abs().mean(axis=1) > JUMP
    new = rows["brix_value"].ne(rows["brix_value"].shift()) | rows["variety"].ne(rows["variety"].shift())
    scans = rows.groupby((new | jump).cumsum().rename("scan")).agg(
        variety=("variety", "first"), brix_value=("brix_value", "first"), n_readings=("brix_value", "size"),
        **{f"raw_mean_{c}": (c, "mean") for c in channels})
    return scans.reset_index()


def modelling_table(path: Path) -> pd.DataFrame:
    """One row per scan, with the columns train_models.py expects."""
    scans = load_apples(path)
    position = scans.groupby("variety").cumcount() // BLOCK
    table = scans.assign(
        fruit_type="Apple", filename_variety_label=scans["variety"], source_filename=scans["scan"].map("scan_{:03d}".format),
        block=scans["variety"] + "_" + position.astype(str),
        subsample_number=1, device_id=-1, sample_date="", white_reference_gap_hours=np.nan, stuck_sensor=False)
    table["fruit_group_id"] = table["source_filename"]
    return table


def make_features(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    # Without a white scan the ratios are taken between raw channels. The white scan would
    # only shift each ratio by a constant, which the scaling removes.
    logs = -np.log10(table[[f"raw_mean_{c}" for c in tm.CHANNELS]].to_numpy(dtype=float))
    table = table.assign(**{f"white_od_{c}": logs[:, i] for i, c in enumerate(tm.CHANNELS)})
    return {source: tm.feature_frame(table, source) for source in SOURCES}


# --- evaluate -----------------------------------------------------------------

def run_split(table, features, grouping, split, use_variety, seed):
    blocks, tuning = tm.evaluate_split(table, features, split, use_variety, seed, ALL_MODELS, True)
    blocks, tuning = pd.concat(blocks, ignore_index=True), pd.DataFrame(tuning)
    blocks.insert(0, "split", grouping)
    tuning.insert(0, "split", grouping)
    return blocks, tuning


def score(part: pd.DataFrame) -> dict:
    """Errors pooled over repeats. R2 and correlation are averaged over repeats."""
    y, error = part["brix_value"], part["predicted_brix"] - part["brix_value"]
    repeats = [g for _, g in part.groupby("repeat")]
    r2 = [1 - ((g.predicted_brix - g.brix_value) ** 2).sum() / ((g.brix_value - g.brix_value.mean()) ** 2).sum()
          for g in repeats]
    r = [np.corrcoef(g.predicted_brix, g.brix_value)[0, 1] if g.predicted_brix.std() > 1e-9 else np.nan for g in repeats]
    return {"scans": part["source_filename"].nunique(), "brix_sd": y.std(ddof=0),
            "rmse": np.sqrt((error ** 2).mean()), "mae": error.abs().mean(), "bias": error.mean(),
            "r2": np.mean(r2), "r": np.mean(r)}


def change_from_baseline(part: pd.DataFrame, base: pd.DataFrame, draws: int = 5000) -> dict:
    """RMSE change against a baseline, with a 95% range from resampling neighbour blocks."""
    keys = ["repeat", "source_filename"]
    both = part.merge(base[keys + ["predicted_brix"]], on=keys, suffixes=("", "_base"), validate="1:1")
    both["a"] = (both["predicted_brix"] - both["brix_value"]) ** 2
    both["b"] = (both["predicted_brix_base"] - both["brix_value"]) ** 2
    sums = both.groupby("block").agg(a=("a", "sum"), b=("b", "sum"), n=("a", "size"))
    w = np.random.default_rng(0).multinomial(len(sums), np.full(len(sums), 1 / len(sums)), size=draws)
    n = w @ sums["n"].to_numpy()
    low, high = np.percentile(np.sqrt(w @ sums["a"].to_numpy() / n) - np.sqrt(w @ sums["b"].to_numpy() / n), [2.5, 97.5])
    return {"change": np.sqrt(both["a"].mean()) - np.sqrt(both["b"].mean()), "change_low": low, "change_high": high}


def summarise(pred: pd.DataFrame) -> pd.DataFrame:
    """Every model against the variety mean of the same split."""
    rows = []
    for grouping, data in pred.groupby("split", sort=False):
        base = data[data["model"].eq(BASELINES[True])]
        for keys, part in data.groupby(["model", "features", "variety_input"], sort=False):
            for group in ["All", *sorted(part["variety"].unique())]:
                sub, sub_base = (p if group == "All" else p[p["variety"].eq(group)] for p in (part, base))
                rows.append({"split": grouping, **dict(zip(["model", "features", "variety_input"], keys)),
                             "group": group, **score(sub), **change_from_baseline(sub, sub_base)})
    return pd.DataFrame(rows)


def evaluate(args) -> None:
    table = modelling_table(args.apples)
    features = make_features(table)
    print(f"{len(table)} scans, {table['block'].nunique()} neighbour blocks: {table['variety'].value_counts().to_dict()}")
    jobs = []
    for grouping, column in (("neighbour blocks", "block"), ("single scans", "source_filename")):
        grouped = table.assign(physical_fruit_id=table[column])
        for repeat in args.only_repeats:
            folds = tm.assign_outer_folds(grouped, args.seed + repeat)
            for fold in range(tm.N_FOLDS):
                split = (repeat, fold, "Apple", np.flatnonzero(folds != fold), np.flatnonzero(folds == fold))
                jobs += [(grouped, features, grouping, split, use_variety, args.seed) for use_variety in (False, True)]
    blocks, tuning = [], []
    results = Parallel(n_jobs=args.n_jobs, return_as="generator")(delayed(run_split)(*job) for job in jobs)
    for done, (block, choices) in enumerate(results, start=1):
        blocks.append(block)
        tuning.append(choices)
        if done % 10 == 0 or done == len(jobs):
            print(f"{done}/{len(jobs)} split settings done", flush=True)
    pred = pd.concat(blocks, ignore_index=True).merge(table[["source_filename", "block"]], on="source_filename")
    pred = pred.drop(columns=["device_id", "sample_date", "white_reference_gap_hours", "stuck_sensor", "subsample_number"])
    save_results(pred, pd.concat(tuning, ignore_index=True), args.output_dir)


def combine(args) -> None:
    pred, tuning = (pd.concat([pd.read_csv(folder / name) for folder in args.folders], ignore_index=True)
                    for name in ("predictions.csv", "tuning.csv"))
    if pred.duplicated(["split", "repeat", "model", "features", "variety_input", "source_filename"]).any():
        raise SystemExit("The folders contain the same repeat more than once")
    print(f"Repeats: {sorted(pred['repeat'].unique().tolist())}")
    save_results(pred, tuning, args.output_dir)


def save_results(pred: pd.DataFrame, tuning: pd.DataFrame, output_dir: Path) -> None:
    summary = summarise(pred)
    output_dir.mkdir(parents=True, exist_ok=True)
    pred.to_csv(output_dir / "predictions.csv", index=False)
    tuning.to_csv(output_dir / "tuning.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)

    pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_columns", 30)
    print(summary[summary["group"].eq("All")].round(2).to_string(index=False))
    main_model = summary["model"].isin([tm.AVERAGE_MODEL, BASELINES[True]]) & summary["group"].ne("All")
    print(summary[main_model & summary["split"].eq("neighbour blocks")].round(2).to_string(index=False))


# --- train --------------------------------------------------------------------

def fit_one(X, y, groups, name, source, seed):
    model, grid = ALL_MODELS[name]
    columns = [c for c in X.columns if c != "variety"]
    if source == tm.BAND_RATIOS and "model__regressor__gamma" in grid:
        shrink = len(tm.CHANNELS) / len(columns)  # as in train_models.evaluate_split
        grid = {**grid, "model__regressor__gamma": [g * shrink for g in grid["model__regressor__gamma"]]}
    search = GridSearchCV(
        tm.build_pipeline(model, True, columns),
        {"features__spec__snv__enabled": [False] if source == tm.BAND_RATIOS else [False, True], **grid},
        cv=GroupKFold(n_splits=tm.N_FOLDS, shuffle=True, random_state=seed), scoring="neg_root_mean_squared_error")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(X, y, groups=groups)
    return name, source, search.best_estimator_


def train(args) -> None:
    table = modelling_table(args.apples)
    features = make_features(table)
    y, groups = table["brix_value"].to_numpy(), table["block"].to_numpy()
    models = Parallel(n_jobs=args.n_jobs)(
        delayed(fit_one)(features[s], y, groups, name, s, args.seed) for s in SOURCES for name in ALL_MODELS)
    bundle = {"models": models, "varieties": sorted(table["variety"].unique()),
              "brix_range": (float(y.min()), float(y.max())), "trained_on": table["variety"].value_counts().to_dict()}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "apple_model.joblib"
    joblib.dump(bundle, path, compress=3)
    print(f"Trained {len(models)} models on {len(table)} apple scans. Saved {path}")


# --- predict ------------------------------------------------------------------

def predict_brix(bundle: dict, scans: pd.DataFrame) -> pd.DataFrame:
    """`scans` needs raw_mean_<channel> for the 18 channels and variety."""
    unknown = sorted(set(scans["variety"]) - set(bundle["varieties"]))
    if unknown:
        raise ValueError(f"Unknown varieties {unknown}. The model knows {bundle['varieties']}")
    features = make_features(scans)
    each = np.column_stack([np.ravel(m.predict(features[s])) for _, s, m in bundle["models"]])
    return pd.DataFrame({"predicted_brix": each.mean(axis=1), "lowest_model": each.min(axis=1),
                         "highest_model": each.max(axis=1)}, index=scans.index)


def predict(args) -> None:
    rows = pd.read_csv(args.readings)
    names = {str(nm): c for c, nm in prep.CHANNEL_TO_NM.items()}
    rows = rows.rename(columns={c: names.get(c, c) for c in rows.columns})
    missing = {*tm.CHANNELS, "variety"}.difference(rows.columns)
    if missing:
        raise SystemExit(f"Missing columns: {sorted(missing)}")
    scans = rows.rename(columns={c: f"raw_mean_{c}" for c in tm.CHANNELS})
    result = scans[["variety"]].join(predict_brix(joblib.load(args.model), scans))
    print(result.round(2).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, run in (("evaluate", evaluate), ("train", train)):
        sub = commands.add_parser(name)
        sub.add_argument("--apples", type=Path, default=WORKBOOK)
        sub.add_argument("--output-dir", type=Path, default=OUTPUT)
        sub.add_argument("--seed", type=int, default=42)
        sub.add_argument("--n-jobs", type=int, default=-1)
        sub.set_defaults(run=run)
        if name == "evaluate":
            sub.add_argument("--only-repeats", type=int, nargs="+", default=list(range(5)))
    sub = commands.add_parser("combine")
    sub.add_argument("folders", type=Path, nargs="+", help="Output folders of evaluate runs")
    sub.add_argument("--output-dir", type=Path, default=OUTPUT)
    sub.set_defaults(run=combine)
    sub = commands.add_parser("predict")
    sub.add_argument("readings", type=Path, help="CSV with the 18 channels and a variety column")
    sub.add_argument("--model", type=Path, default=OUTPUT / "apple_model.joblib")
    sub.set_defaults(run=predict)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message=".*least populated class.*")
    args.run(args)


if __name__ == "__main__":
    main()
