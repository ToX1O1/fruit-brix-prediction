"""Two-side blend: separate guava and mango models that use all scanned sides of a fruit.

The other separate models see one side at a time. Here every scan gets 36 channel features:
the 18 white-referenced channels of its own side, and the mean of these channels over all
normal scans of the same fruit on the same device. The mean uses spectra only, never Brix,
and all sides of a fruit are always in the same fold, so nothing leaks into training.

The blend is the plain average of three predictions, all with the variety as an input:
1. the average of the 22 tuned models of train_models.py (one side),
2. the average of five tuned models (FAMILIES) on the 36 features,
3. TabPFN v2 with its default settings on the 36 features.

    python two_side_blend.py run [--fruits guava mango] [--only-repeats 0 1]
    python two_side_blend.py summary
    python two_side_blend.py train
    python two_side_blend.py predict SCANS --white WHITE_SCAN_OR_FOLDER --model guava

run repeats the outer folds of the extended run of train_models.py. The parts are
independent and can run at the same time. summary joins them and compares the blend with
the variety mean, with the average of tuned models, and with the same blend on one side
("one-side blend"), which shows how much the second side adds. Errors are given per scan
and per fruit, where the predictions and the Brix values of a fruit are averaged first.

train fits parts 2 and 3 on all normal scans. Part 1 is the model saved by
`python universal_model.py train --models guava mango`, which has to be run first.
predict reads a folder of scans named as in the dataset, because the fruit number in the
name tells which scans belong together. A fruit with one scan is predicted from that side.

Needs `pip install tabpfn`, and for summary the results of the extended run and of
tabpfn_test.py. Outputs in reports/extended/two_sides/: one CSV per fruit and repeat,
summary.csv, and the saved models.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import prepare_data as prep
import train_models as tm
import universal_model as um

REPORTS = um.PROJECT / "reports" / "extended"
OUTPUT = REPORTS / "two_sides"
FRUITS = ("guava", "mango")
# One or two fast models of each kind: linear, kernel and trees.
FAMILIES = ("PLS", "Ridge", "SVR", "Random forest", "Extra trees")
MODELS = {name: um.ALL_MODELS[name] for name in FAMILIES}
OD = [f"white_od_{c}" for c in tm.CHANNELS]
PARTS = ("average", "tuned_two_sides", "tabpfn_two_sides")
NAMES = {"variety_mean": "Variety mean", "average": "Average of tuned models",
         "one_side_blend": "One-side blend", "two_side_blend": "Two-side blend"}


def two_side_features(scans: pd.DataFrame, fruit: pd.Series) -> pd.DataFrame:
    """Channels of the scan, mean channels of its fruit, and the variety."""
    own = scans[OD].to_numpy(dtype=float)
    mean = pd.DataFrame(own).groupby(fruit.to_numpy()).transform("mean").to_numpy()
    frame = pd.DataFrame(np.hstack([own, mean]), index=scans.index,
                         columns=[*tm.CHANNELS, *(f"{c}_fruit_mean" for c in tm.CHANNELS)])
    return frame.assign(variety=scans["variety"].to_numpy())


def tabpfn_matrix(features: pd.DataFrame, varieties: list[str]) -> np.ndarray:
    onehot = features["variety"].to_numpy()[:, None] == np.array(varieties, dtype=object)
    return np.hstack([features.drop(columns="variety").to_numpy(), onehot.astype(float)])


def load_fruit(path: Path, fruit: str) -> pd.DataFrame:
    table, keep = um.load_normal_scans(path)
    return table[keep & table["fruit_type"].eq(fruit.capitalize()).to_numpy()].reset_index(drop=True)


# --- run ----------------------------------------------------------------------

def saved_folds(table: pd.DataFrame, repeat: int) -> np.ndarray:
    """The outer folds of the extended run, so that all models are scored on the same splits."""
    saved = pd.read_csv(REPORTS / "model_predictions.csv", usecols=["repeat", "fold", "source_filename"])
    saved = saved[saved["repeat"].eq(repeat)].drop_duplicates("source_filename").set_index("source_filename")["fold"]
    folds = saved.reindex(table["source_filename"])
    if folds.isna().any() or folds.groupby(table["physical_fruit_id"].to_numpy()).nunique().gt(1).any():
        raise SystemExit("The extended run does not fit the analysis table")
    return folds.to_numpy(dtype=int)


def tuned_split(table, features, split, seed) -> tuple[np.ndarray, np.ndarray]:
    blocks, _ = tm.evaluate_split(table, {"two_sides": features}, split, True, seed, MODELS, True)
    return split[4], blocks[-1]["predicted_brix"].to_numpy()  # the last block is the average


def run(args) -> None:
    import torch

    if args.threads:
        torch.set_num_threads(args.threads)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fruit in args.fruits:
        table = load_fruit(args.input, fruit)
        features = two_side_features(table, table["fruit_group_id"])
        X, y = tabpfn_matrix(features, sorted(table["variety"].unique())), table["brix_value"].to_numpy()
        for repeat in args.only_repeats:
            folds = saved_folds(table, repeat)
            splits = [(repeat, fold, fruit.capitalize(), np.flatnonzero(folds != fold), np.flatnonzero(folds == fold))
                      for fold in range(tm.N_FOLDS)]
            result = table[["fruit_type", "variety", "source_filename", "fruit_group_id", "physical_fruit_id",
                            "brix_value"]].assign(repeat=repeat, fold=folds, tuned_two_sides=np.nan, tabpfn_two_sides=np.nan)
            for test, pred in Parallel(n_jobs=args.n_jobs)(delayed(tuned_split)(table, features, s, args.seed) for s in splits):
                result.loc[test, "tuned_two_sides"] = pred
            for *_, train_rows, test in splits:
                model = tm.make_tabpfn(args.seed).fit(X[train_rows], y[train_rows])
                result.loc[test, "tabpfn_two_sides"] = model.predict(X[test])
            result.to_csv(args.output_dir / f"predictions_{fruit}_{repeat}.csv", index=False)
            print(f"{fruit}, repeat {repeat} done", flush=True)


# --- summary ------------------------------------------------------------------

def joined_predictions(folder: Path) -> pd.DataFrame:
    """The two-side predictions next to the earlier one-side models on the same scans and folds."""
    files = sorted(folder.glob("predictions_*.csv"))
    if not files:
        raise SystemExit("Nothing to summarise: start with `python two_side_blend.py run`")
    data = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    keys = ["repeat", "source_filename"]
    earlier = pd.read_csv(REPORTS / "model_predictions.csv")
    earlier = earlier[earlier["variety_input"]]
    one_side = earlier[earlier["features"].eq("white_od") & earlier["model"].isin(FAMILIES)]
    tabpfn = pd.concat([pd.read_csv(f) for fruit in FRUITS for f in (REPORTS / "tabpfn").glob(f"predictions_{fruit}_*.csv")])
    for name, other in (("variety_mean", earlier[earlier["model"].eq("Variety mean")].set_index(keys)["predicted_brix"]),
                        ("average", earlier[earlier["model"].eq(tm.AVERAGE_MODEL)].set_index(keys)["predicted_brix"]),
                        ("tuned_one_side", one_side.groupby(keys)["predicted_brix"].mean()),
                        ("tabpfn_one_side", tabpfn.set_index(keys)["tabpfn"])):
        data = data.join(other.rename(name), on=keys, validate="1:1")
    if data.isna().any().any():
        raise SystemExit("The earlier runs are missing or used other scans")
    data["one_side_blend"] = data[["average", "tuned_one_side", "tabpfn_one_side"]].mean(axis=1)
    data["two_side_blend"] = data[list(PARTS)].mean(axis=1)
    return data


def score(data: pd.DataFrame, rng: np.random.Generator, draws: int = 5000) -> list[dict]:
    """Errors pooled over repeats, with 95% ranges from resampling physical fruits."""
    y = data["brix_value"]
    codes = data["physical_fruit_id"].astype("category").cat.codes.to_numpy()
    fruits = codes.max() + 1
    w = rng.multinomial(fruits, np.full(fruits, 1 / fruits), size=draws)
    n = w @ np.bincount(codes)
    resampled = {m: np.sqrt(w @ np.bincount(codes, weights=(data[m] - y) ** 2) / n) for m in NAMES}
    rmse = {m: np.sqrt(((data[m] - y) ** 2).mean()) for m in NAMES}
    rows = []
    for m, name in NAMES.items():
        by_repeat = [g for _, g in data.groupby("repeat")]
        row = {"model": name, "fruits": fruits, "rmse": rmse[m], "mae": (data[m] - y).abs().mean(), "bias": (data[m] - y).mean(),
               "r2": np.mean([1 - ((g[m] - g["brix_value"]) ** 2).sum() / ((g["brix_value"] - g["brix_value"].mean()) ** 2).sum() for g in by_repeat]),
               "r": np.mean([np.corrcoef(g[m], g["brix_value"])[0, 1] for g in by_repeat]),
               "repeats_better_than_average": sum(((g[m] - g["brix_value"]) ** 2).mean() < ((g["average"] - g["brix_value"]) ** 2).mean() for g in by_repeat)}
        for other in ("variety_mean", "average", "one_side_blend"):
            low, high = np.percentile(resampled[m] - resampled[other], [2.5, 97.5])
            row.update({f"vs_{other}": rmse[m] - rmse[other], f"vs_{other}_low": low, f"vs_{other}_high": high})
        rows.append(row)
    return rows


def summary(args) -> None:
    data = joined_predictions(args.output_dir)
    rng, rows = np.random.default_rng(0), []
    for fruit, part in data.groupby("fruit_type"):
        per_fruit = part.groupby(["repeat", "physical_fruit_id", "variety"], as_index=False)[["brix_value", *NAMES]].mean()
        for level, table in (("scan", part), ("whole fruit", per_fruit)):
            groups = [("All", table)] + [(v, g) for v, g in table.groupby("variety")
                                         if g["physical_fruit_id"].nunique() >= tm.UNCERTAIN_BELOW_FRUITS]
            for group, g in groups:
                rows += [{"fruit_type": fruit, "level": level, "group": group, "repeats": g["repeat"].nunique(), **r} for r in score(g, rng)]
    result = pd.DataFrame(rows)
    result.to_csv(args.output_dir / "summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_columns", 30)
    print(result.round(3).to_string(index=False))


# --- train and predict --------------------------------------------------------

def train(args) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fruit in args.fruits:
        table = load_fruit(args.input, fruit)
        features = two_side_features(table, table["fruit_group_id"])
        y, varieties = table["brix_value"].to_numpy(), sorted(table["variety"].unique())
        tuned = Parallel(n_jobs=args.n_jobs)(
            delayed(um.fit_one)(features, y, table["physical_fruit_id"].to_numpy(), name, "white_od", args.seed) for name in FAMILIES)
        bundle = {"tuned": [model for *_, model in tuned], "varieties": varieties,
                  "tabpfn": tm.make_tabpfn(args.seed).fit(tabpfn_matrix(features, varieties), y)}
        path = args.output_dir / f"two_side_{fruit}.joblib"
        joblib.dump(bundle, path, compress=3)
        print(f"{fruit}: fitted on {len(table)} scans of {table['physical_fruit_id'].nunique()} fruits. Saved {path}", flush=True)


def predict_brix(bundle: dict, one_side_bundle: dict, scans: pd.DataFrame) -> pd.DataFrame:
    """`scans` needs the columns white_od_<channel>, variety and fruit."""
    one_side = um.predict_brix(one_side_bundle, scans)  # also checks the variety
    features = two_side_features(scans, scans["fruit"])
    parts = np.column_stack([
        one_side["predicted_brix"],
        np.mean([np.ravel(m.predict(features)) for m in bundle["tuned"]], axis=0),
        bundle["tabpfn"].predict(tabpfn_matrix(features, bundle["varieties"])),
    ])
    result = pd.DataFrame(parts, columns=list(PARTS), index=scans.index)
    result.insert(0, "predicted_brix", parts.mean(axis=1))
    result.insert(1, "fruit_brix", result["predicted_brix"].groupby(scans["fruit"]).transform("mean"))
    return result.assign(unlike_training=one_side["unlike_training"])


def predict(args) -> None:
    paths = args.model_dir / f"two_side_{args.model}.joblib", args.one_side_dir / um.SAVED[args.model][0]
    for path in paths:
        if not path.exists():
            raise SystemExit(f"{path} is missing: run `python universal_model.py train --models {args.model}` "
                             f"and `python two_side_blend.py train --fruits {args.model}`")
    references = prep.read_reference_scans(args.white) if args.white.is_dir() else None
    white = None if args.white.is_dir() else pd.read_csv(args.white).loc[:, tm.CHANNELS].mean().to_numpy(dtype=float)
    rows = []
    for path in sorted(args.scans.glob("*.csv")) if args.scans.is_dir() else [args.scans]:
        try:
            name = prep.FILENAME_PATTERN.match(path.name)
            if not name:
                raise ValueError(f"{path.name}: the name must give the variety and the fruit number, as in the dataset")
            rows.append({**um.read_scan(path, references, white), "fruit": path.name.split("__subsample")[0],
                         "variety": um.variety_from_name(path.name, args.model.capitalize())})
        except ValueError as error:
            print(f"Skipped: {error}")
    if not rows:
        raise SystemExit("No usable scans")
    scans = pd.DataFrame(rows)
    shown = [c for c in ("file", "fruit", "variety", "white_scan", "measured_brix") if c in scans]
    result = pd.concat([scans[shown], predict_brix(*(joblib.load(p) for p in paths), scans)], axis=1)
    if args.output:
        result.to_csv(args.output, index=False)
        print(f"Saved {len(result)} predictions to {args.output}")
    pd.set_option("display.width", 250, "display.max_rows", 50, "display.max_columns", 30)
    print(result.round(2).to_string(index=False))
    if result["unlike_training"].any():
        print(f"{int(result['unlike_training'].sum())} of {len(result)} scans look unlike the training fruits. They also change "
              "the mean spectrum of their fruit, so leave them out if they are faulty.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, function in (("run", run), ("summary", summary), ("train", train)):
        sub = commands.add_parser(name)
        sub.add_argument("--output-dir", type=Path, default=OUTPUT)
        sub.set_defaults(run=function)
        if name == "summary":
            continue
        sub.add_argument("--input", type=Path, default=um.PROJECT / "data" / "processed" / "analysis_table.csv")
        sub.add_argument("--fruits", nargs="+", choices=FRUITS, default=list(FRUITS))
        sub.add_argument("--seed", type=int, default=42)
        sub.add_argument("--n-jobs", type=int, default=-1)
        if name == "run":
            sub.add_argument("--only-repeats", type=int, nargs="+", default=list(range(5)))
            sub.add_argument("--threads", type=int, help="CPU threads for TabPFN (default: all)")
    sub = commands.add_parser("predict")
    sub.add_argument("scans", type=Path, help="A folder with all scans of the fruits, or one scan CSV")
    sub.add_argument("--white", type=Path, default=um.PROJECT / "data" / "raw" / "organized_fruit_csvs" / "reference",
                     help="One white scan CSV, or a folder of white_*.csv scans to match by device and time")
    sub.add_argument("--model", choices=FRUITS, required=True)
    sub.add_argument("--model-dir", type=Path, default=OUTPUT)
    sub.add_argument("--one-side-dir", type=Path, default=um.OUTPUT, help="Folder of the models saved by universal_model.py")
    sub.add_argument("--output", type=Path, help="Also save the predictions to this CSV")
    sub.set_defaults(run=predict)
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    args.run(args)


if __name__ == "__main__":
    main()
