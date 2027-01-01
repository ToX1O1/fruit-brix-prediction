"""TabPFN v2 against the average of tuned models, for the separate and the combined models.

TabPFN runs with its default settings on the 18 channels: white-referenced for guava and
mango, raw for apples. It uses the same scans and outer folds as the runs it is compared
with. Band ratios are left out, because they are differences of the same 18 channels.
"Blend" is the plain average of TabPFN and the average of tuned models. Both are fixed in
advance, so no score is used to choose between settings.

Parts:
- guava, mango: separate models with the variety (train_models.py --normal-scans-only ...).
- apple: separate model with the variety, neighbour blocks (apple_model.py evaluate).
- combined: one model for guava and mango, spectrum only (universal_model.py evaluate).
- unseen: the combined model with guava, mango or the apples left out (universal_model.py
  evaluate and apple_test.py). Apples are averaged over the white scans, as there.

    python tabpfn_test.py run [--parts guava mango] [--only-repeats 0 1]
    python tabpfn_test.py summary

The parts are independent and can run at the same time. summary joins whatever is there.
Needs `pip install tabpfn`. Outputs in reports/extended/tabpfn/: one CSV per part and
repeat, and summary.csv.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import apple_model as am
import prepare_data as prep
import train_models as tm
import universal_model as um
from apple_test import RAW

REPORTS = um.PROJECT / "reports" / "extended"
OUTPUT = REPORTS / "tabpfn"
PARTS = ("guava", "mango", "apple", "combined", "unseen")
COLUMNS = ["repeat", "fold", "fruit_type", "variety", "source_filename", "brix_value"]


def fit_predict(X: pd.DataFrame, y: np.ndarray, X_test: pd.DataFrame, use_variety: bool, seed: int) -> np.ndarray:
    pipe = tm.build_pipeline(tm.make_tabpfn(seed), use_variety, [c for c in X.columns if c != "variety"])
    pipe.set_params(features__spec__snv__enabled=False)
    return np.ravel(pipe.fit(X, y).predict(X_test))


def saved_apple_folds(apples: pd.DataFrame, repeat: int) -> np.ndarray:
    """The folds stored by apple_model.py. Running the same seed again gave another shuffle."""
    saved = pd.read_csv(REPORTS / "apple" / "predictions.csv", usecols=["split", "repeat", "fold", "source_filename"])
    saved = saved[saved["split"].eq("neighbour blocks") & saved["repeat"].eq(repeat)]
    folds = saved.drop_duplicates("source_filename").set_index("source_filename")["fold"].reindex(apples["source_filename"])
    if folds.isna().any() or folds.groupby(apples["block"].to_numpy()).nunique().gt(1).any():
        raise SystemExit("The saved apple run does not fit the workbook")
    return folds.to_numpy(dtype=int)


def cross_validate(table, keep, features, groups, part, use_variety, repeat, seed, folds) -> pd.DataFrame:
    blocks = []
    for fold in range(tm.N_FOLDS):
        train, test = np.flatnonzero(keep & (folds != fold)), np.flatnonzero(keep & (folds == fold))
        pred = fit_predict(features.loc[train], table.loc[train, "brix_value"].to_numpy(), features.loc[test], use_variety, seed)
        blocks.append(table.loc[test].assign(part=part, repeat=repeat, fold=fold, group=groups[test], tabpfn=pred))
    return pd.concat(blocks)[["part", *COLUMNS, "group", "tabpfn"]]


def unseen_fruits(table, keep, features, seed) -> pd.DataFrame:
    blocks = []
    for fold, fruit in enumerate(("Guava", "Mango")):
        held_out = table["fruit_type"].eq(fruit).to_numpy()
        train, test = np.flatnonzero(keep & ~held_out), np.flatnonzero(keep & held_out)
        pred = fit_predict(features.loc[train], table.loc[train, "brix_value"].to_numpy(), features.loc[test], False, seed)
        blocks.append(table.loc[test].assign(part="unseen", repeat=0, fold=fold, group=table.loc[test, "physical_fruit_id"], tabpfn=pred))
    apples = am.modelling_table(RAW / "apple_to_Class.xlsx")
    raw = apples[[f"raw_mean_{c}" for c in tm.CHANNELS]].to_numpy()
    whites = [s["mean_spectrum"] for s in prep.read_reference_scans(RAW / "reference") if s["kind"] == "white"]
    X = pd.DataFrame(np.vstack([-np.log10(raw / w) for w in whites]), columns=list(tm.CHANNELS)).assign(variety="")
    pred = fit_predict(features.loc[keep], table.loc[keep, "brix_value"].to_numpy(), X, False, seed)
    blocks.append(apples.assign(part="unseen", repeat=0, fold=2, group=apples["block"],
                                tabpfn=pred.reshape(len(whites), -1).mean(axis=0)))
    return pd.concat(blocks)[["part", *COLUMNS, "group", "tabpfn"]]


def run(args) -> None:
    import torch

    if args.threads:
        torch.set_num_threads(args.threads)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table, keep = um.load_normal_scans(um.PROJECT / "data" / "processed" / "analysis_table.csv")
    features, fruits = tm.feature_frame(table, "white_od"), table["physical_fruit_id"].to_numpy()
    for part in args.parts:
        for repeat in [0] if part == "unseen" else args.only_repeats:
            if part == "unseen":
                result = unseen_fruits(table, keep, features, args.seed)
            elif part == "apple":
                apples = am.modelling_table(RAW / "apple_to_Class.xlsx")
                result = cross_validate(apples, np.ones(len(apples), dtype=bool), am.make_features(apples)["raw"],
                                        apples["block"].to_numpy(), part, True, repeat, args.seed, saved_apple_folds(apples, repeat))
            else:
                rows = keep if part == "combined" else keep & table["fruit_type"].eq(part.capitalize()).to_numpy()
                result = cross_validate(table, rows, features, fruits, part, part != "combined", repeat, args.seed,
                                        tm.assign_outer_folds(table, args.seed + repeat))
            result.to_csv(args.output_dir / f"predictions_{part}_{repeat}.csv", index=False)
            print(f"{part}, repeat {repeat} done", flush=True)


# --- summary ------------------------------------------------------------------

def earlier_results() -> pd.DataFrame:
    """Held-out predictions of the average of tuned models and the variety mean, by part."""
    separate = pd.read_csv(REPORTS / "model_predictions.csv")
    separate = separate[separate["variety_input"]].assign(part=separate["fruit_type"].str.lower())
    apple = pd.read_csv(REPORTS / "apple" / "predictions.csv")
    apple = apple[apple["split"].eq("neighbour blocks") & apple["variety_input"]].assign(part="apple")
    single = pd.read_csv(REPORTS / "universal" / "predictions.csv")
    single = single[~single["variety_input"] & single["test"].isin(["known fruits", "unseen fruit"])]
    single = single.assign(part=single["test"].map({"known fruits": "combined", "unseen fruit": "unseen"}))
    both = pd.concat([separate, apple, single])
    keys = ["part", "repeat", "source_filename"]
    wide = both[both["model"].eq(tm.AVERAGE_MODEL)][[*keys, "fold", "predicted_brix"]].rename(columns={"predicted_brix": "average"})
    means = both[both["model"].eq("Variety mean")][[*keys, "predicted_brix"]].rename(columns={"predicted_brix": "variety_mean"})
    # The combined model is compared with the same variety means as the separate models.
    means = pd.concat([means, means[means["part"].isin(["guava", "mango"])].assign(part="combined")])
    blind = pd.read_csv(REPORTS / "universal" / "apple_predictions.csv")
    blind = pd.DataFrame({"part": "unseen", "repeat": 0, "source_filename": blind["scan"].map("scan_{:03d}".format),
                          "fold": 2, "average": blind["predicted_brix"]})
    return pd.concat([wide, blind]).merge(means, on=keys, how="left")


def summary(args) -> None:
    pred = pd.concat([pd.read_csv(f) for f in sorted(args.output_dir.glob("predictions_*.csv"))], ignore_index=True)
    data = pred.merge(earlier_results(), on=["part", "repeat", "source_filename"], how="left", suffixes=("", "_earlier"), validate="1:1")
    if data["average"].isna().any() or not data["fold"].eq(data["fold_earlier"]).all():
        raise SystemExit("The earlier runs are missing or used other folds")
    data["blend"] = (data["tabpfn"] + data["average"]) / 2
    rows, rng = [], np.random.default_rng(0)
    for (part, fruit), g in data.groupby(["part", "fruit_type"], sort=False):
        y = g["brix_value"]
        row = {"part": part, "fruit": fruit, "scans": g["source_filename"].nunique(), "repeats": g["repeat"].nunique()}
        for name in ("variety_mean", "average", "tabpfn", "blend"):
            row[f"rmse {name}"] = np.sqrt(((g[name] - y) ** 2).mean()) if g[name].notna().all() else np.nan
        row["bias tabpfn"] = (g["tabpfn"] - y).mean()
        for name in ("average", "tabpfn", "blend"):
            row[f"r {name}"] = np.mean([np.corrcoef(h[name], h["brix_value"])[0, 1] for _, h in g.groupby("repeat")])
        codes = g["group"].astype("category").cat.codes.to_numpy()
        w = rng.multinomial(codes.max() + 1, np.full(codes.max() + 1, 1 / (codes.max() + 1)), size=5000)
        n = w @ np.bincount(codes)

        def rmse_draws(name):
            return np.sqrt(w @ np.bincount(codes, weights=(g[name] - y) ** 2) / n)

        for name, other in (("tabpfn", "average"), ("blend", "average"), ("tabpfn", "variety_mean"), ("blend", "variety_mean")):
            if g[other].notna().all():
                low, high = np.percentile(rmse_draws(name) - rmse_draws(other), [2.5, 97.5])
                row[f"{name} - {other}"] = f"{row[f'rmse {name}'] - row[f'rmse {other}']:+.3f} ({low:+.3f}, {high:+.3f})"
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(args.output_dir / "summary.csv", index=False)
    print(result.set_index(["part", "fruit"]).round(3).T.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, function in (("run", run), ("summary", summary)):
        sub = commands.add_parser(name)
        sub.add_argument("--output-dir", type=Path, default=OUTPUT)
        sub.set_defaults(run=function)
        if name == "run":
            sub.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
            sub.add_argument("--only-repeats", type=int, nargs="+", default=list(range(5)))
            sub.add_argument("--threads", type=int, help="CPU threads to use (default: all)")
            sub.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    args.run(args)


if __name__ == "__main__":
    main()
