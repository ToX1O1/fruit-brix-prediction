"""Sample weights for the Brix models: outlier weights, density weights and both together.

The tuned models that accept sample weights are run again on the same outer folds
as the extended run of train_models.py (normal scans only, variety given,
white-referenced channels and band ratios). Each weighting scheme is compared with
the unweighted models of that run, which uses the same folds and settings grids.

Weights are computed inside every fit from the training labels only:
- z is the robust z-score of Brix within the variety:
  (Brix - variety median) / (1.4826 * median absolute deviation).
  Varieties with fewer than MIN_FILES training files use the pooled scale of the fruit type.
- "outlier": weight min(1, (c / |z|)^2). Values more than c robust SDs from the
  variety median count less.
- "density": weight (p(z) / mean p)^-alpha, capped at CAP, where p is a Gaussian kernel
  density estimate of z (label distribution smoothing, Yang et al. 2021; DenseWeight,
  Steininger et al. 2021). Rare Brix values within a variety count more.
- "modified density": the density weight up to c robust SDs from the variety median,
  and the outlier weight beyond. Rare values count more, but values far enough out
  to be possible label errors (such as White guava fruit 35) are not boosted.
All weights are rescaled to a mean of 1 in each training part. The inner folds still
choose settings by plain RMSE, so a weighting only survives where it does not cost accuracy.

Outputs in reports/extended/:
- weighted_predictions.csv: held-out predictions of every model and scheme.
- weighted_tuning.csv: the settings chosen in each outer fold.
- weighted_summary.csv: error overall, within each variety and in the Brix tails.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import gaussian_kde
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import GridSearchCV, GroupKFold

import compare_runs as cr
import train_models as tm

C = 2.5
ALPHA = 0.5
CAP = 5.0
MIN_FILES = 10
SCHEMES = ("outlier", "density", "modified density")
SOURCES = ("white_od", tm.BAND_RATIOS)
# Fit parameter that carries the weights to each model inside the pipeline.
WEIGHT_PARAM = {
    "Ridge": "model__sample_weight",
    "Elastic net": "model__sample_weight",
    "SVR": "model__sample_weight",
    "PCR": "model__ols__sample_weight",
    "Random forest": "model__sample_weight",
    "Extra trees": "model__sample_weight",
    "Gradient boosting": "model__sample_weight",
    "AdaBoost": "model__sample_weight",
}
MODELS = {name: {**tm.MODELS, **tm.EXTRA_MODELS}[name] for name in WEIGHT_PARAM}
AVERAGE = "Average of weight-capable models"
LARGE_VARIETIES = ("Red guava", "White guava", "Neelam", "Totapuri")


def robust_z(y: np.ndarray, variety: np.ndarray) -> np.ndarray:
    y, variety = np.asarray(y, dtype=float), np.asarray(variety)
    centre = pd.Series(y).groupby(variety).transform("median").to_numpy()
    deviation = np.abs(y - centre)
    pooled = 1.4826 * np.median(deviation)
    scale = np.full(len(y), pooled)
    for v in np.unique(variety):
        rows = variety == v
        own = 1.4826 * np.median(deviation[rows])
        if rows.sum() >= MIN_FILES and own > 0:
            scale[rows] = own
    return (y - centre) / scale


def sample_weights(y, variety, scheme: str) -> np.ndarray:
    z = robust_z(y, variety)
    outlier = np.minimum(1.0, (C / np.maximum(np.abs(z), 1e-12)) ** 2)
    if scheme == "outlier":
        w = outlier
    else:
        kde = gaussian_kde(z)
        w = np.minimum((kde(z) / kde(z).mean()) ** -ALPHA, CAP)
        if scheme == "modified density":
            w = np.where(np.abs(z) > C, outlier, w)
    return w / w.mean()


class WeightedFit(RegressorMixin, BaseEstimator):
    """Fit a pipeline with sample weights computed from the training labels of each fit."""

    def __init__(self, estimator=None, scheme: str = "outlier", weight_param: str = "model__sample_weight"):
        self.estimator = estimator
        self.scheme = scheme
        self.weight_param = weight_param

    def fit(self, X, y):
        w = sample_weights(y, X["variety"].to_numpy(), self.scheme)
        self.estimator_ = clone(self.estimator).fit(X, y, **{self.weight_param: w})
        return self

    def predict(self, X):
        return np.ravel(self.estimator_.predict(X))


def evaluate_split(table, features, split, scheme: str, seed: int):
    repeat, fold, fruit_type, train, test = split
    y_train = table.loc[train, "brix_value"].to_numpy()
    groups = table.loc[train, "physical_fruit_id"].to_numpy()
    inner = GroupKFold(n_splits=tm.N_FOLDS, shuffle=True, random_state=seed + 1000 * repeat + fold)
    blocks, tuning = [], []
    for source, X in features.items():
        columns = [c for c in X.columns if c != "variety"]
        snv = [False] if source == tm.BAND_RATIOS else [False, True]
        for name, (model, grid) in MODELS.items():
            if source == tm.BAND_RATIOS and "model__regressor__gamma" in grid:
                shrink = len(tm.CHANNELS) / len(columns)  # as in train_models.evaluate_split
                grid = {**grid, "model__regressor__gamma": [g * shrink for g in grid["model__regressor__gamma"]]}
            grid = {f"estimator__{k}": v for k, v in {"features__spec__snv__enabled": snv, **grid}.items()}
            search = GridSearchCV(
                WeightedFit(tm.build_pipeline(model, True, columns), scheme, WEIGHT_PARAM[name]),
                grid, cv=inner, scoring="neg_root_mean_squared_error",
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                search.fit(X.loc[train], y_train, groups=groups)
                pred = search.predict(X.loc[test])
            block = tm.prediction_block(table, split, name, source, True, pred)
            block["weighting"] = scheme
            blocks.append(block)
            params = {tm.PARAM_NAMES[k.removeprefix("estimator__")]: v for k, v in search.best_params_.items()}
            tuning.append({"repeat": repeat, "fold": fold, "fruit_type": fruit_type, "weighting": scheme,
                           "model": name, "features": source, "inner_rmse": -search.best_score_,
                           "params": json.dumps(params)})
    return blocks, tuning


def outer_splits(table: pd.DataFrame, keep: np.ndarray, repeats: int, seed: int):
    """The outer splits of train_models.run_cross_validation, in the same order."""
    splits = []
    for repeat in range(repeats):
        folds = tm.assign_outer_folds(table, seed + repeat)
        for fruit_type in sorted(table["fruit_type"].unique()):
            is_type = table["fruit_type"].eq(fruit_type).to_numpy() & keep
            for fold in range(tm.N_FOLDS):
                splits.append((repeat, fold, fruit_type,
                               np.flatnonzero(is_type & (folds != fold)), np.flatnonzero(is_type & (folds == fold))))
    return splits


def add_average(pred: pd.DataFrame, by: str) -> pd.DataFrame:
    """Append the plain average of the single models for each `by` value and test file."""
    keys = [by, "repeat", "source_filename"]
    single = pred[pred["model"].isin(list(MODELS))]
    average = single.groupby(keys, as_index=False).agg(
        **{c: (c, "first") for c in single.columns if c not in keys + ["predicted_brix", "residual"]},
        predicted_brix=("predicted_brix", "mean"),
    )
    average["model"], average["features"] = AVERAGE, "all"
    average["residual"] = average["predicted_brix"] - average["brix_value"]
    return pd.concat([pred, average[pred.columns]], ignore_index=True)


def tail_labels(table: pd.DataFrame) -> pd.Series:
    """Low / middle / high Brix within the variety, by more than one SD from its mean (all normal files)."""
    stats = table.groupby("variety")["brix_value"].agg(["mean", "std"])
    z = (table["brix_value"] - table["variety"].map(stats["mean"])) / table["variety"].map(stats["std"])
    return pd.Series(np.select([z < -1, z > 1], ["low", "high"], "middle"), index=table["source_filename"])


def summarise(pred: pd.DataFrame, by: str, reference: str, tails: pd.Series, draws: int, seed: int) -> pd.DataFrame:
    """Error of every model and scheme, with the by-fruit 95% range of the RMSE change against `reference`."""
    pred = pred.assign(sq=pred["residual"] ** 2, tail=pred["source_filename"].map(tails))
    rows = []
    for fruit_type, data in pred.groupby("fruit_type"):
        fruits = pd.Index(sorted(data["physical_fruit_id"].unique()))
        weights = cr.bootstrap_weights(fruits, draws, seed)
        for (model, features), part in data.groupby(["model", "features"]):
            sums = part.groupby([by, "physical_fruit_id"])["sq"].sum().unstack().reindex(columns=fruits)
            size = part.groupby([by, "physical_fruit_id"]).size().unstack().reindex(columns=fruits)
            if reference not in sums.index:
                continue
            ref_draws = np.sqrt((weights @ sums.loc[reference].to_numpy()) / (weights @ size.loc[reference].to_numpy()))
            ref_rmse = np.sqrt(sums.loc[reference].sum() / size.loc[reference].sum())
            for value, g in part.groupby(by):
                rmse = np.sqrt(g["sq"].mean())
                draws_ = np.sqrt((weights @ sums.loc[value].to_numpy()) / (weights @ size.loc[value].to_numpy()))
                low, high = np.percentile(draws_ - ref_draws, [2.5, 97.5])
                row = {"fruit_type": fruit_type, "model": model, "features": features, by: value,
                       "files": g["source_filename"].nunique(), "rmse": rmse,
                       "change": rmse - ref_rmse, "change_low": low, "change_high": high}
                for tail in ("low", "middle", "high"):
                    row[f"rmse_{tail}"] = np.sqrt(g.loc[g["tail"].eq(tail), "sq"].mean())
                row["balanced_rmse"] = np.mean([row[f"rmse_{t}"] for t in ("low", "middle", "high")])
                within = []
                for variety, h in g.groupby("variety"):
                    if variety in LARGE_VARIETIES:
                        r2 = h.groupby("repeat")[["brix_value", "predicted_brix"]].apply(
                            lambda k: cr.r2(k["brix_value"], k["predicted_brix"])).mean()
                        slope = np.polyfit(h["brix_value"], h["predicted_brix"], 1)[0]
                        within.append((r2, h["brix_value"].corr(h["predicted_brix"]), slope))
                        row[f"r2 {variety}"] = r2
                row["within_r2"], row["within_r"], row["within_slope"] = np.mean(within, axis=0)
                rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    out = project_dir / "reports" / "extended"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=project_dir / "data" / "processed" / "analysis_table.csv")
    parser.add_argument("--unweighted", type=Path, default=out / "model_predictions.csv",
                        help="Predictions of the extended run of train_models.py")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--summary-only", action="store_true", help="Reuse weighted_predictions.csv")
    args = parser.parse_args()

    table = tm.load_modelling_table(args.input)
    keep = tm.scan_check(table).eq("normal").to_numpy()
    if not args.summary_only:
        features = {source: tm.feature_frame(table, source) for source in SOURCES}
        jobs = [(split, scheme) for split in outer_splits(table, keep, args.repeats, args.seed) for scheme in SCHEMES]
        results = Parallel(n_jobs=args.n_jobs, return_as="generator")(
            delayed(evaluate_split)(table, features, split, scheme, args.seed) for split, scheme in jobs)
        predictions, tuning = [], []
        for done, (blocks, choices) in enumerate(results, start=1):
            predictions += blocks
            tuning += choices
            if done % 10 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} split settings done", flush=True)
        pd.concat(predictions, ignore_index=True).to_csv(out / "weighted_predictions.csv", index=False)
        pd.DataFrame(tuning).to_csv(out / "weighted_tuning.csv", index=False)

    weighted = pd.read_csv(out / "weighted_predictions.csv")
    unweighted = pd.read_csv(args.unweighted)
    unweighted = unweighted[unweighted["variety_input"] & unweighted["model"].isin([*MODELS, "Variety mean"])
                            & unweighted["repeat"].isin(weighted["repeat"].unique())].assign(weighting="none")
    keys = ["repeat", "source_filename"]
    folds = weighted.drop_duplicates(keys).merge(unweighted.drop_duplicates(keys), on=keys)
    if len(folds) != weighted.drop_duplicates(keys).shape[0] or not folds["fold_x"].eq(folds["fold_y"]).all():
        raise ValueError("The weighted and unweighted runs do not share the same outer folds and files")
    pred = add_average(pd.concat([unweighted, weighted[unweighted.columns]], ignore_index=True), "weighting")
    summary = summarise(pred, "weighting", "none", tail_labels(table[keep]), args.draws, args.seed)
    summary.to_csv(out / "weighted_summary.csv", index=False)

    pd.set_option("display.width", 250, "display.max_rows", 300)
    columns = ["fruit_type", "model", "features", "weighting", "rmse", "change", "change_low", "change_high",
               "rmse_low", "rmse_middle", "rmse_high", "balanced_rmse", "within_r2", "within_r", "within_slope"]
    print(summary[columns].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
