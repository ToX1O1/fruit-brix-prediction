"""Variance of the point estimates: an inverse-variance model average and a range for every prediction.

Works on the extended run of train_models.py (normal scans only, variety given). For
each outer split it refits the 22 tuned models (11 models x 2 feature sources) with
the settings the inner folds chose, on the same inner folds, to get out-of-fold
predictions for the training part. Nothing from the test part is used.

From these out-of-fold predictions:
- Inverse-variance average: each model gets the weight 1 / (its out-of-fold mean
  squared error), rescaled to sum to 1, instead of the equal weights of the plain average.
- Error variance of the point estimate: the out-of-fold mean squared error of the
  average within the variety (pooled over the fruit type for varieties with fewer than
  MIN_FILES training files). Its square root is the standard error reported for each prediction.
- 90% ranges, two ways:
  - "variety": prediction +- the 90% quantile of the absolute out-of-fold error in the variety.
  - "variety and disagreement": the variety width scaled by how much the 22 models
    disagree on this fruit, relative to their typical disagreement in training.
  Both use the split-conformal quantile ceil((n + 1) * 0.9) / n.

Outputs in reports/extended/:
- uncertainty_predictions.csv: every held-out prediction with its standard error and ranges.
- uncertainty_summary.csv: coverage and width of the ranges, by fruit type and variety.
- inverse_variance_weights.csv: the weight of each model in each outer split.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

import train_models as tm
import weighted_models as wm

LEVEL = 0.9
MIN_FILES = 10
ALL_MODELS = {**tm.MODELS, **tm.EXTRA_MODELS}
SOURCES = ("white_od", tm.BAND_RATIOS)


def tuned_pipeline(name: str, source: str, columns: list[str], params: dict):
    """The pipeline with the settings stored in model_tuning.csv."""
    model, grid = ALL_MODELS[name]
    keys = {"snv": "features__spec__snv__enabled"}
    keys.update({tm.PARAM_NAMES[k]: k for k in grid})
    pipe = tm.build_pipeline(model, True, columns)
    return pipe.set_params(**{keys[k]: v for k, v in params.items()})


def conformal_quantile(scores: np.ndarray) -> float:
    n = len(scores)
    return float(np.quantile(scores, min(1.0, np.ceil((n + 1) * LEVEL) / n), method="higher"))


def by_variety(variety: np.ndarray, values: np.ndarray, statistic) -> dict:
    """Statistic of the training values in each variety, or of the whole fruit type for small varieties."""
    pooled = statistic(values)
    out = {}
    for v in np.unique(variety):
        rows = variety == v
        out[v] = statistic(values[rows]) if rows.sum() >= MIN_FILES else pooled
    return out, pooled


def evaluate_split(table, features, split, tuning: pd.DataFrame, test_pred: pd.DataFrame, seed: int):
    repeat, fold, fruit_type, train, test = split
    y = table.loc[train, "brix_value"].to_numpy()
    groups = table.loc[train, "physical_fruit_id"].to_numpy()
    inner = GroupKFold(n_splits=tm.N_FOLDS, shuffle=True, random_state=seed + 1000 * repeat + fold)
    configs = [(name, source) for source in SOURCES for name in ALL_MODELS]
    oof = np.zeros((len(train), len(configs)))
    for j, (name, source) in enumerate(configs):
        X = features[source].loc[train]
        columns = [c for c in X.columns if c != "variety"]
        params = json.loads(tuning.loc[(repeat, fold, fruit_type, name, source), "params"])
        for fit_rows, val_rows in inner.split(X, y, groups):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe = tuned_pipeline(name, source, columns, params).fit(X.iloc[fit_rows], y[fit_rows])
                oof[val_rows, j] = np.ravel(pipe.predict(X.iloc[val_rows]))

    mse = ((oof - y[:, None]) ** 2).mean(axis=0)
    weights = (1 / mse) / (1 / mse).sum()
    variety = table.loc[train, "variety"].to_numpy()
    spread = oof.std(axis=1)
    offset = np.median(spread)  # keeps the relative disagreement away from zero
    relative = (spread + offset) / np.mean(spread + offset)

    # The 22 test predictions come from the main run, so they are exactly the reported models.
    names = [f"{n} / {s}" for n, s in configs]
    wide = test_pred.pivot_table(index="source_filename", columns="config", values="predicted_brix")[names]
    test_rows = table.loc[test].set_index("source_filename").loc[wide.index]
    test_relative = (wide.to_numpy().std(axis=1) + offset) / np.mean(spread + offset)
    rows = []
    for label, w in (("Average of tuned models", np.full(len(configs), 1 / len(configs))),
                     ("Inverse-variance average", weights)):
        residual = oof @ w - y
        rms, rms_all = by_variety(variety, residual, lambda r: np.sqrt(np.mean(r ** 2)))
        width, width_all = by_variety(variety, np.abs(residual), conformal_quantile)
        scaled, scaled_all = by_variety(variety, np.abs(residual) / relative, conformal_quantile)
        block = test_rows[[c for c in tm.ID_COLUMNS if c != "source_filename"]].reset_index()
        block.insert(0, "fold", fold)
        block.insert(0, "repeat", repeat)
        block["model"] = label
        block["predicted_brix"] = wide.to_numpy() @ w
        block["residual"] = block["predicted_brix"] - block["brix_value"]
        block["model_spread"] = wide.to_numpy().std(axis=1)
        block["relative_disagreement"] = test_relative
        v = block["variety"]
        block["standard_error"] = v.map(rms).fillna(rms_all)
        block["half_width_variety"] = v.map(width).fillna(width_all)
        block["half_width_disagreement"] = v.map(scaled).fillna(scaled_all) * test_relative
        rows.append(block)
    weight_rows = pd.DataFrame({"repeat": repeat, "fold": fold, "fruit_type": fruit_type,
                                "config": names, "oof_rmse": np.sqrt(mse), "weight": weights})
    return pd.concat(rows, ignore_index=True), weight_rows


def coverage_table(pred: pd.DataFrame) -> pd.DataFrame:
    pred = pred.assign(
        z2=(pred["residual"] / pred["standard_error"]) ** 2,
        inside_variety=pred["residual"].abs() <= pred["half_width_variety"],
        inside_disagreement=pred["residual"].abs() <= pred["half_width_disagreement"],
    )
    rows = []
    for model, data in pred.groupby("model"):
        for fruit_type, part in data.groupby("fruit_type"):
            groups = [("all", part)] + [(v, g) for v, g in part.groupby("variety") if v in wm.LARGE_VARIETIES]
            for group, g in groups:
                rows.append({
                    "model": model, "fruit_type": fruit_type, "group": group, "files": g["source_filename"].nunique(),
                    "rmse": np.sqrt((g["residual"] ** 2).mean()),
                    "mean_standard_error": np.sqrt((g["standard_error"] ** 2).mean()),
                    "mean_z2": g["z2"].mean(),
                    "coverage_variety": g["inside_variety"].mean(),
                    "width_variety": 2 * g["half_width_variety"].mean(),
                    "coverage_disagreement": g["inside_disagreement"].mean(),
                    "width_disagreement": 2 * g["half_width_disagreement"].mean(),
                    # Does model disagreement point at the larger errors? (rank correlation)
                    "spread_vs_error": g["model_spread"].corr(g["residual"].abs(), method="spearman"),
                })
    return pd.DataFrame(rows)


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    out = project_dir / "reports" / "extended"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=project_dir / "data" / "processed" / "analysis_table.csv")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--summary-only", action="store_true", help="Reuse uncertainty_predictions.csv")
    args = parser.parse_args()

    table = tm.load_modelling_table(args.input)
    keep = tm.scan_check(table).eq("normal").to_numpy()
    main_run = pd.read_csv(out / "model_predictions.csv")
    main_run = main_run[main_run["variety_input"]]
    if not args.summary_only:
        tuning = pd.read_csv(out / "model_tuning.csv")
        tuning = tuning[tuning["variety_input"]].set_index(["repeat", "fold", "fruit_type", "model", "features"])
        single = main_run[main_run["model"].isin(list(ALL_MODELS))]
        single = single.assign(config=single["model"] + " / " + single["features"])
        features = {source: tm.feature_frame(table, source) for source in SOURCES}
        splits = wm.outer_splits(table, keep, args.repeats, args.seed)
        results = Parallel(n_jobs=args.n_jobs, return_as="generator")(
            delayed(evaluate_split)(table, features, split, tuning,
                                    single[single["repeat"].eq(split[0]) & single["fold"].eq(split[1])
                                           & single["fruit_type"].eq(split[2])], args.seed)
            for split in splits)
        predictions, weights = [], []
        for done, (block, w) in enumerate(results, start=1):
            predictions.append(block)
            weights.append(w)
            if done % 10 == 0 or done == len(splits):
                print(f"{done}/{len(splits)} splits done", flush=True)
        pd.concat(predictions, ignore_index=True).to_csv(out / "uncertainty_predictions.csv", index=False)
        pd.concat(weights, ignore_index=True).to_csv(out / "inverse_variance_weights.csv", index=False)

    pred = pd.read_csv(out / "uncertainty_predictions.csv")
    plain = main_run[main_run["model"].eq(tm.AVERAGE_MODEL)].set_index(["repeat", "source_filename"])["predicted_brix"]
    check = pred[pred["model"].eq(tm.AVERAGE_MODEL)].set_index(["repeat", "source_filename"])["predicted_brix"]
    if not np.allclose(check, plain.loc[check.index]):
        raise ValueError("The plain average does not match the extended run")

    coverage = coverage_table(pred)
    coverage.to_csv(out / "uncertainty_summary.csv", index=False)
    # RMSE of the two averages and the variety mean, with by-fruit ranges against the plain average.
    baseline = main_run[main_run["model"].eq("Variety mean")]
    scored = pd.concat([pred, baseline], ignore_index=True)[list(baseline.columns)]
    scored = scored.assign(average=scored["model"], model="average", features="all")
    change = wm.summarise(scored, "average", tm.AVERAGE_MODEL, wm.tail_labels(table[keep]), args.draws, args.seed)
    change.to_csv(out / "inverse_variance_summary.csv", index=False)

    pd.set_option("display.width", 250, "display.max_rows", 200)
    print(change[["fruit_type", "average", "rmse", "change", "change_low", "change_high", "balanced_rmse",
                  "within_r2", "within_r"]].round(3).to_string(index=False))
    print(coverage.round(3).to_string(index=False))
    w = pd.read_csv(out / "inverse_variance_weights.csv")
    print((w.groupby(["fruit_type", "config"])["weight"].mean() * 22).round(2).unstack(0).sort_values("Guava").to_string())


if __name__ == "__main__":
    main()
