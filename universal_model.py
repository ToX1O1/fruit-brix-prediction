"""The final Brix models: one combined model for every fruit, and separate guava and mango models.

The combined model is fitted on guava and mango together and sees the spectrum only, so it
needs no fruit or variety name and can be run on a fruit it has never seen. It is TabPFN v2
on the 18 white-referenced channels, which beat the average of tuned models in
tabpfn_test.py. It needs `pip install tabpfn`. The earlier version, the plain average of the
11 tuned models on both feature sources (see train_models.py), is kept as combined-average.
The separate models use that average too, but each is fitted on one fruit and also gets the
variety. Normal scans only.

    python universal_model.py evaluate
    python universal_model.py train
    python universal_model.py predict SCANS --white WHITE_SCAN_OR_FOLDER
    python universal_model.py predict SCANS --white WHITE_SCAN_OR_FOLDER --model guava --variety "Red guava"

evaluate runs two kinds of test on combined-average (train_models.py tests the separate
models, and tabpfn_test.py the TabPFN version on the same splits):
- "known fruits": the grouped 5-fold split of train_models.py, with the same folds, so
  the single model can be compared with the separate guava and mango models.
- "unseen fruit" and "unseen variety": a whole fruit type or variety is left out of
  training and tuning, then predicted. This stands in for a third fruit.
A second version that also gets the variety is evaluated for comparison. An unseen
variety is encoded as all zeros there.

train fits the two combined and the two separate models on all normal scans and saves them.
--models picks some of them.

predict uses the combined model unless --model says otherwise. guava and mango need the
variety, from --variety or from file names in the style of the dataset. It reads scan CSVs
in the format of the dataset. Brix values are not needed. If they are present they are
copied to the output for comparison. Each spectrum is also compared with the training
spectra: "unlike training" means it is further from its nearest training fruits than 99%
of the training spectra are from theirs.

Outputs in reports/extended/universal/: predictions.csv, tuning.csv, summary.csv,
comparison.csv, combined_tabpfn.joblib, universal_model.joblib (combined-average),
separate_guava.joblib and separate_mango.joblib.
"""

from __future__ import annotations

import argparse
import importlib.util
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import prepare_data as prep
import train_models as tm

PROJECT = Path(__file__).resolve().parent
OUTPUT = PROJECT / "reports" / "extended" / "universal"
SOURCES = ("white_od", tm.BAND_RATIOS)
ALL_MODELS = {**tm.MODELS, **tm.EXTRA_MODELS}
NEIGHBOURS = 3
# Model name: (file, fruit type it is fitted on).
SAVED = {"combined": ("combined_tabpfn.joblib", None), "combined-average": ("universal_model.joblib", None),
         "guava": ("separate_guava.joblib", "Guava"),
         "mango": ("separate_mango.joblib", "Mango")}


def load_normal_scans(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    table = tm.load_modelling_table(path)
    return table, tm.scan_check(table).eq("normal").to_numpy()


# --- evaluate -----------------------------------------------------------------

def make_splits(table: pd.DataFrame, keep: np.ndarray, repeats: int, seed: int) -> list[tuple]:
    """(test name, split) pairs. A split is (repeat, fold, label, train rows, test rows)."""
    splits = []
    for repeat in range(repeats):
        folds = tm.assign_outer_folds(table, seed + repeat)  # same folds as train_models.py
        for fold in range(tm.N_FOLDS):
            splits.append(("known fruits", (repeat, fold, "All", np.flatnonzero(keep & (folds != fold)),
                                            np.flatnonzero(keep & (folds == fold)))))
    for test_name, column in (("unseen fruit", "fruit_type"), ("unseen variety", "variety")):
        for fold, value in enumerate(sorted(table.loc[keep, column].unique())):
            held_out = table[column].eq(value).to_numpy()
            splits.append((test_name, (0, fold, value, np.flatnonzero(keep & ~held_out),
                                       np.flatnonzero(keep & held_out))))
    return splits


def run_split(table, features, test_name, split, use_variety, seed):
    blocks, tuning = tm.evaluate_split(table, features, split, use_variety, seed, ALL_MODELS, True)
    if use_variety:
        # Not comparable with "no spectrum" for an unseen variety, so keep one baseline name.
        blocks[0]["model"] = "Training mean of the variety"
    else:
        blocks[0]["model"] = "Training mean"
    blocks = pd.concat(blocks, ignore_index=True)
    blocks.insert(0, "test", test_name)
    tuning = pd.DataFrame(tuning)
    tuning.insert(0, "test", test_name)
    return blocks, tuning


def score(part: pd.DataFrame) -> dict:
    """Errors pooled over repeats. Correlation and R2 are averaged over repeats."""
    y, error = part["brix_value"], part["predicted_brix"] - part["brix_value"]
    by_repeat = [g for _, g in part.groupby("repeat")]
    r2 = [1 - ((g.predicted_brix - g.brix_value) ** 2).sum() / ((g.brix_value - g.brix_value.mean()) ** 2).sum()
          for g in by_repeat]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = [np.corrcoef(g.predicted_brix, g.brix_value)[0, 1] if g.predicted_brix.std() > 1e-9 else np.nan
             for g in by_repeat]
    return {
        "files": part["source_filename"].nunique(), "fruits": part["physical_fruit_id"].nunique(),
        "brix_mean": y.mean(), "brix_sd": y.std(ddof=0), "predicted_mean": part["predicted_brix"].mean(),
        "rmse": np.sqrt((error ** 2).mean()), "mae": error.abs().mean(), "bias": error.mean(),
        # What is left if the average offset were known and removed.
        "rmse_without_bias": error.std(ddof=0), "r2": np.mean(r2), "r": np.mean(r),
    }


def summarise(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, part in pred.groupby(["test", "model", "features", "variety_input"], sort=False):
        groups = [("fruit", g, d) for g, d in part.groupby("fruit_type")]
        groups += [("variety", g, d) for g, d in part.groupby("variety")]
        if keys[0] == "known fruits":
            groups.insert(0, ("all", "All", part))
        for level, group, data in groups:
            if keys[0] == "unseen variety" and level == "fruit":
                continue
            rows.append({**dict(zip(["test", "model", "features", "variety_input"], keys)),
                         "level": level, "group": group, **score(data)})
    return pd.DataFrame(rows)


def compare_with_separate(pred: pd.DataFrame, separate_path: Path, draws: int = 5000) -> pd.DataFrame:
    """The single model against the separate guava and mango models on the same held-out files."""
    keys = ["repeat", "source_filename"]
    separate = pd.read_csv(separate_path)
    known = pred[pred["test"].eq("known fruits")]
    check = known.drop_duplicates(keys)[keys + ["fold"]].merge(
        separate.drop_duplicates(keys)[keys + ["fold"]], on=keys, how="left")
    if not check["fold_x"].eq(check["fold_y"]).all():
        raise ValueError("The separate models were not run on the same outer folds")
    references = {
        "separate models, spectrum only": (tm.AVERAGE_MODEL, False),
        "separate models, spectrum + variety": (tm.AVERAGE_MODEL, True),
        "variety mean": ("Variety mean", True),
    }
    rng, rows = np.random.default_rng(0), []
    for use_variety in (False, True):
        single = known[known["model"].eq(tm.AVERAGE_MODEL) & known["variety_input"].eq(use_variety)]
        for name, (model, variety_input) in references.items():
            other = separate[separate["model"].eq(model) & separate["variety_input"].eq(variety_input)]
            both = single.merge(other[keys + ["predicted_brix"]], on=keys, suffixes=("", "_other"), validate="1:1")
            if len(both) != len(single):
                raise ValueError(f"Missing predictions for {name}")
            both["sq"] = (both["predicted_brix"] - both["brix_value"]) ** 2
            both["sq_other"] = (both["predicted_brix_other"] - both["brix_value"]) ** 2
            for fruit_type, part in both.groupby("fruit_type"):
                sums = part.groupby("physical_fruit_id").agg(a=("sq", "sum"), b=("sq_other", "sum"), n=("sq", "size"))
                w = rng.multinomial(len(sums), np.full(len(sums), 1 / len(sums)), size=draws)
                n = w @ sums["n"].to_numpy()
                diff = np.sqrt(w @ sums["a"].to_numpy() / n) - np.sqrt(w @ sums["b"].to_numpy() / n)
                a, b = np.sqrt(part["sq"].mean()), np.sqrt(part["sq_other"].mean())
                low, high = np.percentile(diff, [2.5, 97.5])
                rows.append({"fruit_type": fruit_type, "single_model_gets_variety": use_variety, "compared_with": name,
                             "rmse_single": a, "rmse_other": b, "change": a - b, "change_low": low, "change_high": high})
    return pd.DataFrame(rows)


def evaluate(args) -> None:
    table, keep = load_normal_scans(args.input)
    features = {source: tm.feature_frame(table, source) for source in SOURCES}
    splits = make_splits(table, keep, args.repeats, args.seed)
    jobs = [(name, split, use_variety) for name, split in splits for use_variety in (False, True)]
    results = Parallel(n_jobs=args.n_jobs, return_as="generator")(
        delayed(run_split)(table, features, name, split, use_variety, args.seed) for name, split, use_variety in jobs)
    blocks, tuning = [], []
    for done, (block, choices) in enumerate(results, start=1):
        blocks.append(block)
        tuning.append(choices)
        if done % 8 == 0 or done == len(jobs):
            print(f"{done}/{len(jobs)} split settings done", flush=True)
    pred = pd.concat(blocks, ignore_index=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pred.to_csv(args.output_dir / "predictions.csv", index=False)
    pd.concat(tuning, ignore_index=True).to_csv(args.output_dir / "tuning.csv", index=False)
    summary = summarise(pred)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    comparison = compare_with_separate(pred, args.separate)
    comparison.to_csv(args.output_dir / "comparison.csv", index=False)

    pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_columns", 30)
    fixed = summary["model"].isin([tm.AVERAGE_MODEL, "Training mean"])
    print(summary[fixed].drop(columns=["features", "level"]).round(2).to_string(index=False))
    print(comparison.round(3).to_string(index=False))


# --- train --------------------------------------------------------------------

def fit_one(X, y, groups, name, source, seed):
    model, grid = ALL_MODELS[name]
    spectral_columns = [c for c in X.columns if c != "variety"]
    if source == tm.BAND_RATIOS and "model__regressor__gamma" in grid:
        shrink = len(tm.CHANNELS) / len(spectral_columns)  # as in train_models.evaluate_split
        grid = {**grid, "model__regressor__gamma": [g * shrink for g in grid["model__regressor__gamma"]]}
    search = GridSearchCV(
        tm.build_pipeline(model, "variety" in X.columns, spectral_columns),
        {"features__spec__snv__enabled": [False] if source == tm.BAND_RATIOS else [False, True], **grid},
        cv=GroupKFold(n_splits=tm.N_FOLDS, shuffle=True, random_state=seed),
        scoring="neg_root_mean_squared_error",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(X, y, groups=groups)
    return name, source, search.best_estimator_


def fit_tabpfn(X, y, seed):
    """Default settings on the channels only, as in tabpfn_test.py."""
    pipe = tm.build_pipeline(tm.make_tabpfn(seed), False, list(X.columns))
    return "TabPFN v2", "white_od", pipe.set_params(features__spec__snv__enabled=False).fit(X, y)


def need_tabpfn(which: str) -> None:
    if which == "combined" and importlib.util.find_spec("tabpfn") is None:
        raise SystemExit("The combined model needs TabPFN: pip install tabpfn. Without it, use combined-average.")


def spectrum_distance(similarity: dict, od: np.ndarray) -> np.ndarray:
    return similarity["neighbours"].kneighbors(similarity["space"].transform(od))[0].mean(axis=1)


def fit_similarity(od: np.ndarray, groups: np.ndarray) -> dict:
    """Distance to the nearest training spectra, with a limit set by other fruits' spectra."""
    space = make_pipeline(StandardScaler(), PCA(n_components=0.99, whiten=True)).fit(od)
    z = space.transform(od)
    own = [np.sort(np.linalg.norm(z[groups != g] - row, axis=1))[:NEIGHBOURS].mean() for row, g in zip(z, groups)]
    return {"space": space, "neighbours": NearestNeighbors(n_neighbors=NEIGHBOURS).fit(z),
            "limit": float(np.quantile(own, 0.99))}


def train(args) -> None:
    for which in args.models:
        need_tabpfn(which)
    everything, keep = load_normal_scans(args.input)
    everything = everything[keep]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for which in args.models:
        filename, fruit_type = SAVED[which]
        table = everything if fruit_type is None else everything[everything["fruit_type"].eq(fruit_type)]
        table = table.reset_index(drop=True)
        y, groups = table["brix_value"].to_numpy(), table["physical_fruit_id"].to_numpy()
        features = {s: tm.feature_frame(table, s) for s in SOURCES}
        od = features["white_od"].drop(columns="variety").to_numpy()
        if fruit_type is None:
            features = {s: X.drop(columns="variety") for s, X in features.items()}
        if which == "combined":
            models = [fit_tabpfn(features["white_od"], y, args.seed)]
        else:
            models = Parallel(n_jobs=args.n_jobs)(
                delayed(fit_one)(features[s], y, groups, name, s, args.seed) for s in SOURCES for name in ALL_MODELS)
        bundle = {"models": models, "similarity": fit_similarity(od, groups), "needs_variety": fruit_type is not None,
                  "brix_range": (float(y.min()), float(y.max())),
                  "trained_on": table["variety"].value_counts().to_dict()}
        path = args.output_dir / filename
        joblib.dump(bundle, path, compress=3)
        print(f"{which}: {len(models)} model(s) on {len(table)} scans of {len(set(groups))} fruits. Saved {path}", flush=True)


# --- predict ------------------------------------------------------------------

def predict_brix(bundle: dict, scans: pd.DataFrame) -> pd.DataFrame:
    """`scans` needs the columns white_od_<channel>, and variety for the separate models."""
    needs_variety = bundle.get("needs_variety", False)
    if needs_variety:
        unknown = set(scans["variety"]).difference(bundle["trained_on"])
        if unknown:
            raise ValueError(f"Unknown variety {sorted(map(str, unknown))}; this model knows {sorted(bundle['trained_on'])}")
    else:
        scans = scans.assign(variety="")
    features = {s: tm.feature_frame(scans, s) for s in SOURCES}
    od = features["white_od"].drop(columns="variety").to_numpy()
    if not needs_variety:
        features = {s: X.drop(columns="variety") for s, X in features.items()}
    each = np.column_stack([np.ravel(m.predict(features[s])) for _, s, m in bundle["models"]])
    distance = spectrum_distance(bundle["similarity"], od)
    spread = {} if each.shape[1] == 1 else {"lowest_model": each.min(axis=1), "highest_model": each.max(axis=1)}
    return pd.DataFrame({
        "predicted_brix": each.mean(axis=1), **spread,
        "distance_to_training": distance / bundle["similarity"]["limit"],
        "unlike_training": distance > bundle["similarity"]["limit"],
    }, index=scans.index)


def read_scan(path: Path, references: list[dict] | None, white: np.ndarray | None) -> dict:
    frame = pd.read_csv(path)
    missing = set(tm.CHANNELS).difference(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing channels: {sorted(missing)}")
    mean = frame.loc[:, tm.CHANNELS].mean().to_numpy(dtype=float)
    row = {"file": path.name}
    if white is None:
        time = pd.to_datetime(frame["received_at"], utc=True, errors="coerce").min()
        scan = prep.match_reference(references, "white", int(frame["device_id"].iloc[0]),
                                    int(frame["channel_id"].iloc[0]), time)
        if scan is None:
            raise ValueError(f"{path.name}: no earlier white scan from the same device")
        white, row["white_scan"] = scan["mean_spectrum"], scan["filename"]
    if not ((mean > 0).all() and (white > 0).all()):
        raise ValueError(f"{path.name}: readings must be above zero in every channel")
    row.update({f"white_od_{c}": v for c, v in zip(tm.CHANNELS, -np.log10(mean / white))})
    if "brix_value" in frame and frame["brix_value"].nunique() == 1:
        row["measured_brix"] = float(frame["brix_value"].dropna().iloc[0])
    return row


def variety_from_name(filename: str, fruit_type: str) -> str:
    match = prep.FILENAME_PATTERN.match(filename)
    if not match:
        raise ValueError(f"{filename}: give the variety with --variety")
    return prep.harmonise_variety(fruit_type, match.group("label"))


def predict(args) -> None:
    need_tabpfn(args.model)
    filename, fruit_type = SAVED[args.model]
    bundle = joblib.load(args.model_dir / filename)
    files = sorted(args.scans.glob("*.csv")) if args.scans.is_dir() else [args.scans]
    if not files:
        raise FileNotFoundError(f"No CSV files in {args.scans}")
    references = prep.read_reference_scans(args.white) if args.white.is_dir() else None
    white = None if args.white.is_dir() else pd.read_csv(args.white).loc[:, tm.CHANNELS].mean().to_numpy(dtype=float)
    rows = []
    for path in files:
        try:
            row = read_scan(path, references, white)
            if fruit_type is not None:
                row["variety"] = args.variety or variety_from_name(path.name, fruit_type)
            rows.append(row)
        except ValueError as error:
            print(f"Skipped: {error}")
    if not rows:
        raise SystemExit("No usable scans")
    scans = pd.DataFrame(rows)
    result = pd.concat([scans[[c for c in ("file", "variety", "white_scan", "measured_brix") if c in scans]],
                        predict_brix(bundle, scans)], axis=1)
    if args.output:
        result.to_csv(args.output, index=False)
        print(f"Saved {len(result)} predictions to {args.output}")
    pd.set_option("display.width", 250, "display.max_rows", 50, "display.max_columns", 30)
    print(result.round(2).to_string(index=False))
    if result["unlike_training"].any():
        print(f"{int(result['unlike_training'].sum())} of {len(result)} scans look unlike the training fruits. "
              "Their predictions are extrapolations.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, run in (("evaluate", evaluate), ("train", train)):
        sub = commands.add_parser(name)
        sub.add_argument("--input", type=Path, default=PROJECT / "data" / "processed" / "analysis_table.csv")
        sub.add_argument("--output-dir", type=Path, default=OUTPUT)
        sub.add_argument("--seed", type=int, default=42)
        sub.add_argument("--n-jobs", type=int, default=-1)
        sub.set_defaults(run=run)
        if name == "train":
            sub.add_argument("--models", nargs="+", choices=list(SAVED), default=list(SAVED))
        if name == "evaluate":
            sub.add_argument("--repeats", type=int, default=5)
            sub.add_argument("--separate", type=Path, help="Predictions of the separate models",
                             default=PROJECT / "reports" / "extended" / "model_predictions.csv")
    sub = commands.add_parser("predict")
    sub.add_argument("scans", type=Path, help="A scan CSV or a folder of them")
    sub.add_argument("--white", type=Path, default=PROJECT / "data" / "raw" / "organized_fruit_csvs" / "reference",
                     help="One white scan CSV, or a folder of white_*.csv scans to match by device and time")
    sub.add_argument("--model", choices=list(SAVED), default="combined")
    sub.add_argument("--variety", help="Variety of all the scans, for the guava and mango models")
    sub.add_argument("--model-dir", type=Path, default=OUTPUT)
    sub.add_argument("--output", type=Path, help="Also save the predictions to this CSV")
    sub.set_defaults(run=predict)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message=".*least populated class.*")
    warnings.filterwarnings("ignore", message=".*unknown categories.*")
    args.run(args)


if __name__ == "__main__":
    main()
