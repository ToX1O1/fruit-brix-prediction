"""Grouped, nested cross-validation of Brix regression models.

Validation design:
- Guava and mango get separate models. Fruit type is always known when a fruit
  is scanned, and the two fruits have very different Brix ranges.
- Outer loop: 5 folds grouped by physical fruit and stratified by variety,
  repeated with different shuffles. Every fruit is in exactly one test fold per
  repeat.
- Inner loop: 5 folds grouped by physical fruit, on the outer training part
  only. It picks SNV on/off and the model hyperparameters.
- "Nested-selected" picks the model and feature source with the best inner
  score in each outer fold, so its outer score is not inflated by choosing on
  outer results.
- The 2 Indian-guava subsamples are excluded: no white reference precedes them.
- --features picks the feature sources. band_ratio is the log ratio of every pair
  of white-referenced channels.
- --more-models adds elastic net, k-nearest neighbours, extra trees and AdaBoost,
  and an average of all tuned models. The average is fixed in advance, so its
  outer score does not need a selection step.
- --normal-scans-only leaves out the guava files that are not normal fruit scans
  (see scan_check). Folds are assigned before they are removed, so the folds match
  a run that keeps them.
- Without these options the script runs the original seven models on two sources.
- With --tabpfn, TabPFN v2 is added with its default settings. It has nothing
  to tune, so each TabPFN configuration is pre-specified and its outer score is
  an honest estimate on its own. It is not one of the nested-selected
  candidates, which would need extra inner-fold fits.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    AdaBoostRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

CHANNELS = ("A", "B", "C", "D", "E", "F", "G", "H", "R", "I", "S", "J", "T", "U", "V", "W", "K", "L")
N_FOLDS = 5
UNCERTAIN_BELOW_FRUITS = 10

# Both sources are on a log scale, so the comparison isolates the white reference:
# raw = -log10(I) and white_od = -log10(I / W) = raw + log10(W).
FEATURE_SOURCES = ("raw", "white_od")
# Differences of optical densities, so each is the log of a ratio of two channels.
# A change that scales all channels equally cancels out, which is also what SNV is
# for, so SNV stays off for this source.
BAND_RATIOS = "band_ratio"
AVERAGE_MODEL = "Average of tuned models"

# SVR works on a standardised target, so one C/epsilon grid suits both fruits'
# Brix ranges. The prediction is transformed back to °Brix.
MODELS = {
    "PLS": (PLSRegression(scale=False), {"model__n_components": list(range(1, 11))}),
    "Ridge": (Ridge(), {"model__alpha": np.logspace(-3, 3, 13).tolist()}),
    "SVR": (
        TransformedTargetRegressor(regressor=SVR(kernel="rbf", epsilon=0.1), transformer=StandardScaler()),
        {
            "model__regressor__C": [0.1, 0.3, 1, 3, 10, 30],
            "model__regressor__gamma": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3],
        },
    ),
    # PCA compresses the spectra without looking at Brix; PLS's classic comparison.
    "PCR": (
        Pipeline([("pca", PCA()), ("ols", LinearRegression())]),
        {"model__pca__n_components": list(range(1, 11))},
    ),
    # Kernel length scale and noise level are fitted by marginal likelihood on the
    # training part, so only SNV is chosen by the inner folds.
    "Gaussian process": (
        GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * RBF(5.0, (0.1, 100.0)) + WhiteKernel(0.5, (1e-3, 10.0)),
            normalize_y=True,
            n_restarts_optimizer=2,
            random_state=0,
        ),
        {},
    ),
    "Random forest": (
        RandomForestRegressor(n_estimators=100, random_state=0),
        {"model__min_samples_leaf": [3, 10], "model__max_features": [0.33, 1.0]},
    ),
    # Shallow trees and a slow learning rate, because the training parts are small.
    "Gradient boosting": (
        HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, early_stopping=False, random_state=0),
        {"model__max_depth": [2, 3], "model__min_samples_leaf": [10, 20]},
    ),
}
# Added by --more-models.
EXTRA_MODELS = {
    # Like ridge, but it can drop channels or ratios that do not help.
    "Elastic net": (
        ElasticNet(max_iter=20000, tol=1e-3),
        {"model__alpha": [0.01, 0.03, 0.1, 0.3, 1.0], "model__l1_ratio": [0.1, 0.5, 0.9]},
    ),
    "k-nearest neighbours": (
        KNeighborsRegressor(),
        {"model__n_neighbors": [5, 10, 20, 40], "model__weights": ["uniform", "distance"]},
    ),
    "Extra trees": (
        ExtraTreesRegressor(n_estimators=100, random_state=0),
        {"model__min_samples_leaf": [3, 10], "model__max_features": [0.33, 1.0]},
    ),
    "AdaBoost": (
        AdaBoostRegressor(
            DecisionTreeRegressor(min_samples_leaf=5, max_features=0.33, random_state=0),
            n_estimators=100, random_state=0,
        ),
        {"model__estimator__max_depth": [2, 4], "model__learning_rate": [0.1, 1.0]},
    ),
}
# Readable names for the tuned settings in model_tuning.csv.
PARAM_NAMES = {
    "features__spec__snv__enabled": "snv",
    "model__n_components": "n_components",
    "model__alpha": "alpha",
    "model__regressor__C": "C",
    "model__regressor__gamma": "gamma",
    "model__pca__n_components": "n_components",
    "model__min_samples_leaf": "min_samples_leaf",
    "model__max_features": "max_features",
    "model__max_depth": "max_depth",
    "model__l1_ratio": "l1_ratio",
    "model__n_neighbors": "n_neighbors",
    "model__weights": "weights",
    "model__estimator__max_depth": "max_depth",
    "model__learning_rate": "learning_rate",
}


class SNV(TransformerMixin, BaseEstimator):
    """Standard normal variate: centre and scale each spectrum across its own channels.

    It uses no statistics from other samples, so it cannot leak test information.
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if not self.enabled:
            return X
        return (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)


def feature_frame(table: pd.DataFrame, source: str) -> pd.DataFrame:
    """Spectral features for one source, plus a variety column."""
    columns = list(CHANNELS)
    if source == "raw":
        values = -np.log10(table[[f"raw_mean_{c}" for c in CHANNELS]].to_numpy(dtype=float))
    elif source == "white_od":
        values = table[[f"white_od_{c}" for c in CHANNELS]].to_numpy(dtype=float)
    elif source == BAND_RATIOS:
        od = table[[f"white_od_{c}" for c in CHANNELS]].to_numpy(dtype=float)
        first, second = np.triu_indices(len(CHANNELS), k=1)
        values = od[:, first] - od[:, second]
        columns = [f"{CHANNELS[i]}/{CHANNELS[j]}" for i, j in zip(first, second)]
    else:
        raise ValueError(f"Unknown feature source: {source}")
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite {source} features in the modelling table")
    frame = pd.DataFrame(values, columns=columns, index=table.index)
    frame["variety"] = table["variety"].to_numpy()
    return frame


def build_pipeline(model, use_variety: bool, spectral_columns: list[str]) -> Pipeline:
    spectral = Pipeline([("snv", SNV()), ("scale", StandardScaler())])
    parts = [("spec", spectral, spectral_columns)]
    if use_variety:
        onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        parts.append(("variety", Pipeline([("onehot", onehot), ("scale", StandardScaler())]), ["variety"]))
    return Pipeline([("features", ColumnTransformer(parts)), ("model", clone(model))])


def load_modelling_table(path: Path) -> pd.DataFrame:
    table = pd.read_csv(path, dtype={"fruit_id": str})
    if "physical_fruit_id" not in table.columns:
        raise ValueError("physical_fruit_id is missing: rerun prepare_data.py")
    usable = table["white_reference_filename"].notna()
    excluded = table.loc[~usable, "source_filename"].tolist()
    if excluded:
        print(f"Excluded (no preceding white reference): {', '.join(excluded)}")
    table = table.loc[usable].reset_index(drop=True)
    table["stuck_sensor"] = table["n_constant_channels"] >= 10
    return table


def scan_check(table: pd.DataFrame) -> pd.Series:
    """Label files that do not hold a normal fruit scan.

    - "weak signal": the mean reading is at or below the dark scan in all 18
      channels (guava, device 2, morning of 25 September).
    - "white tile": the spectrum is close to the white scan in every channel
      (guava, device 1, 10 September).
    """
    labels = pd.Series("normal", index=table.index)
    labels[table["dark_white_od_valid_channels"].eq(0)] = "weak signal"
    labels[table[[f"white_od_{c}" for c in CHANNELS]].abs().mean(axis=1) < 0.25] = "white tile"
    return labels


def assign_outer_folds(table: pd.DataFrame, seed: int) -> np.ndarray:
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    folds = np.full(len(table), -1)
    for fold, (_, test) in enumerate(
        splitter.split(table, table["variety"], groups=table["physical_fruit_id"])
    ):
        folds[test] = fold
    return folds


def make_tabpfn(seed: int):
    # TabPFN v2 weights download without an account. Versions 2.5 and later need a
    # Prior Labs API key (TABPFN_TOKEN) after accepting their licence.
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    return TabPFNRegressor.create_default_for_version(ModelVersion.V2, random_state=seed)


ID_COLUMNS = [
    "fruit_type", "variety", "filename_variety_label", "fruit_group_id", "physical_fruit_id",
    "source_filename", "subsample_number", "device_id", "sample_date",
    "white_reference_gap_hours", "stuck_sensor", "brix_value",
]


def prediction_block(table, split, model, source, use_variety, pred, selected="") -> pd.DataFrame:
    repeat, fold, _, _, test = split
    block = table.loc[test, ID_COLUMNS].copy()
    block.insert(0, "fold", fold)
    block.insert(0, "repeat", repeat)
    block["model"] = model
    block["features"] = source
    block["variety_input"] = use_variety
    block["selected_config"] = selected
    block["predicted_brix"] = pred
    block["residual"] = block["predicted_brix"] - block["brix_value"]
    return block


def evaluate_split(table, features, split, use_variety: bool, seed: int, models: dict, add_average: bool):
    """Tune every model on the training part of one outer split and predict its test part."""
    repeat, fold, fruit_type, train, test = split
    y_train = table.loc[train, "brix_value"].to_numpy()
    groups = table.loc[train, "physical_fruit_id"].to_numpy()

    # Baselines: no spectral information.
    type_mean = y_train.mean()
    if use_variety:
        variety_means = pd.Series(y_train).groupby(table.loc[train, "variety"].to_numpy()).mean()
        variety_pred = table.loc[test, "variety"].map(variety_means).fillna(type_mean).to_numpy()
        blocks = [prediction_block(table, split, "Variety mean", "none", True, variety_pred)]
    else:
        blocks = [prediction_block(table, split, "Fruit-type mean", "none", False, np.full(len(test), type_mean))]

    inner = GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed + 1000 * repeat + fold)
    candidates, tuning = [], []
    for source, X in features.items():
        spectral_columns = [c for c in X.columns if c != "variety"]
        snv_options = [False] if source == BAND_RATIOS else [False, True]
        for name, (model, grid) in models.items():
            if source == BAND_RATIOS and "model__regressor__gamma" in grid:
                # Distances grow with the number of features, so gamma shrinks to match.
                shrink = len(CHANNELS) / len(spectral_columns)
                grid = {**grid, "model__regressor__gamma": [g * shrink for g in grid["model__regressor__gamma"]]}
            search = GridSearchCV(
                build_pipeline(model, use_variety, spectral_columns),
                {"features__spec__snv__enabled": snv_options, **grid},
                cv=inner,
                scoring="neg_root_mean_squared_error",
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # worker processes do not inherit main()'s filters
                search.fit(X.loc[train], y_train, groups=groups)
                pred = np.ravel(search.predict(X.loc[test]))
            inner_rmse = -search.best_score_
            params = {PARAM_NAMES[k]: v for k, v in search.best_params_.items()}
            blocks.append(prediction_block(table, split, name, source, use_variety, pred))
            tuning.append({
                "repeat": repeat, "fold": fold, "fruit_type": fruit_type,
                "model": name, "features": source, "variety_input": use_variety,
                "inner_rmse": inner_rmse, "params": json.dumps(params),
            })
            candidates.append((inner_rmse, f"{name} / {source}", pred))
    _, label, pred = min(candidates, key=lambda c: c[0])
    blocks.append(prediction_block(table, split, "Nested-selected", "selected", use_variety, pred, selected=label))
    if add_average:
        average = np.mean([c[2] for c in candidates], axis=0)
        blocks.append(prediction_block(table, split, AVERAGE_MODEL, "all", use_variety, average))
    return blocks, tuning


def evaluate_tabpfn(table, features, split, use_variety: bool, seed: int):
    repeat, fold, fruit_type, train, test = split
    blocks, tuning = [], []
    for source, X in features.items():
        pipe = build_pipeline(make_tabpfn(seed), use_variety, [c for c in X.columns if c != "variety"])
        pipe.set_params(features__spec__snv__enabled=False)
        pipe.fit(X.loc[train], table.loc[train, "brix_value"].to_numpy())
        pred = np.ravel(pipe.predict(X.loc[test]))
        blocks.append(prediction_block(table, split, "TabPFN v2", source, use_variety, pred))
        tuning.append({
            "repeat": repeat, "fold": fold, "fruit_type": fruit_type,
            "model": "TabPFN v2", "features": source, "variety_input": use_variety,
            "inner_rmse": np.nan, "params": json.dumps({"snv": False, "version": "v2"}),
        })
    return blocks, tuning


def run_cross_validation(
    table: pd.DataFrame,
    repeats: int,
    seed: int,
    n_jobs: int,
    use_tabpfn: bool,
    sources: tuple[str, ...] = FEATURE_SOURCES,
    models: dict = MODELS,
    add_average: bool = False,
    keep: np.ndarray | None = None,
):
    """Return held-out predictions and tuning choices. Rows outside `keep` are never used."""
    keep = np.ones(len(table), dtype=bool) if keep is None else keep
    features = {source: feature_frame(table, source) for source in sources}

    splits = []
    for repeat in range(repeats):
        folds = assign_outer_folds(table, seed + repeat)
        for fruit_type in sorted(table["fruit_type"].unique()):
            is_type = table["fruit_type"].eq(fruit_type).to_numpy() & keep
            for fold in range(N_FOLDS):
                train = np.flatnonzero(is_type & (folds != fold))
                test = np.flatnonzero(is_type & (folds == fold))
                splits.append((repeat, fold, fruit_type, train, test))

    # Whole outer splits run side by side, each on one core. The fits are small, so
    # this uses the cores better than sharing out the inner grid search of one split.
    jobs = [(split, use_variety) for split in splits for use_variety in (False, True)]
    results = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(evaluate_split)(table, features, split, use_variety, seed, models, add_average)
        for split, use_variety in jobs
    )
    predictions, tuning = [], []
    for done, (blocks, choices) in enumerate(results, start=1):
        predictions += blocks
        tuning += choices
        if done % 4 == 0 or done == len(jobs):
            print(f"{done}/{len(jobs)} split settings done", flush=True)

    if use_tabpfn:  # One at a time: TabPFN uses all cores itself.
        for split, use_variety in jobs:
            blocks, choices = evaluate_tabpfn(table, features, split, use_variety, seed)
            predictions += blocks
            tuning += choices
        print("TabPFN done", flush=True)

    return pd.concat(predictions, ignore_index=True), pd.DataFrame(tuning)


def report_groups(predictions: pd.DataFrame):
    """Yield (fruit type, group level, group name, row mask) for metric reporting."""
    for fruit_type in sorted(predictions["fruit_type"].unique()):
        is_type = predictions["fruit_type"].eq(fruit_type)
        yield fruit_type, "fruit type", fruit_type, is_type
        for variety in sorted(predictions.loc[is_type, "variety"].unique()):
            yield fruit_type, "variety", variety, is_type & predictions["variety"].eq(variety)
        for label in ("White",):
            mask = is_type & predictions["filename_variety_label"].eq(label)
            if mask.any():
                yield fruit_type, "source label", label, mask


def compute_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    config = ["model", "features", "variety_input"]
    rows = []
    for fruit_type, level, group, mask in report_groups(predictions):
        for keys, part in predictions.loc[mask].groupby(["repeat", *config], sort=False):
            y, pred = part["brix_value"].to_numpy(), part["predicted_brix"].to_numpy()
            rows.append({
                "fruit_type": fruit_type, "level": level, "group": group,
                **dict(zip(["repeat", *config], keys)),
                "subsamples": len(part),
                "physical_fruits": part["physical_fruit_id"].nunique(),
                "rmse": float(np.sqrt(mean_squared_error(y, pred))),
                "mae": float(mean_absolute_error(y, pred)),
                "r2": float(r2_score(y, pred)),
                "bias": float(np.mean(pred - y)),
            })
    metrics = pd.DataFrame(rows)
    baseline = metrics.loc[metrics["model"].eq("Variety mean"), ["fruit_type", "group", "repeat", "rmse"]]
    metrics = metrics.merge(
        baseline.rename(columns={"rmse": "variety_mean_rmse"}), on=["fruit_type", "group", "repeat"]
    )
    # Share of the variety-mean baseline's RMSE that the model removes (negative = worse).
    metrics["skill_vs_variety_mean"] = 1 - metrics["rmse"] / metrics["variety_mean_rmse"]
    metrics["uncertain"] = metrics["physical_fruits"] < UNCERTAIN_BELOW_FRUITS
    return metrics


def summarise(metrics: pd.DataFrame) -> pd.DataFrame:
    keys = ["fruit_type", "level", "group", "model", "features", "variety_input"]
    summary = (
        metrics.groupby(keys, sort=False)
        .agg(
            subsamples=("subsamples", "first"),
            physical_fruits=("physical_fruits", "first"),
            uncertain=("uncertain", "first"),
            rmse=("rmse", "mean"),
            rmse_sd=("rmse", "std"),
            mae=("mae", "mean"),
            r2=("r2", "mean"),
            bias=("bias", "mean"),
            skill_vs_variety_mean=("skill_vs_variety_mean", "mean"),
        )
        .reset_index()
    )
    return summary


def print_summary(summary: pd.DataFrame, selections: pd.DataFrame) -> None:
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    view = summary.copy()
    view["inputs"] = np.where(view["variety_input"], "spectra+variety", "spectra")
    view.loc[view["features"].eq("none"), "inputs"] = np.where(
        view.loc[view["features"].eq("none"), "variety_input"], "variety", "-"
    )
    for fruit_type in view["fruit_type"].unique():
        part = view[view["fruit_type"].eq(fruit_type) & view["level"].eq("fruit type")]
        first = part.iloc[0]
        print(f"\n=== {fruit_type}: {first.subsamples} subsamples, {first.physical_fruits} physical fruits ===")
        print(part[["model", "features", "inputs", "rmse", "rmse_sd", "mae", "r2", "bias",
                    "skill_vs_variety_mean"]].round(3).to_string(index=False))

    keep = view["model"].isin(["Fruit-type mean", "Variety mean", "Nested-selected"])
    by_group = view[keep & view["level"].ne("fruit type")].copy()
    by_group["row"] = by_group["model"] + " (" + by_group["inputs"] + ")"
    by_group["group"] = by_group["group"] + np.where(by_group["uncertain"], " *", "")
    print("\n=== Within-group RMSE (Brix); * = fewer than "
          f"{UNCERTAIN_BELOW_FRUITS} physical fruits, uncertain ===")
    print(by_group.pivot_table(index="row", columns="group", values="rmse", sort=False).round(2).to_string())
    print("\n=== Within-group R2 ===")
    print(by_group.pivot_table(index="row", columns="group", values="r2", sort=False).round(2).to_string())

    print("\n=== What nested selection picked (count of outer folds) ===")
    print(selections.to_string())


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=project_dir / "data" / "processed" / "analysis_table.csv")
    parser.add_argument("--output-dir", type=Path, default=project_dir / "reports")
    parser.add_argument("--repeats", type=int, default=5, help="Number of repeated outer 5-fold splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1, help="Outer splits to run in parallel")
    parser.add_argument("--features", nargs="+", choices=[*FEATURE_SOURCES, BAND_RATIOS], default=FEATURE_SOURCES,
                        help="Feature sources to evaluate; band_ratio is the log ratio of every channel pair")
    parser.add_argument("--more-models", action="store_true",
                        help="Add elastic net, k-nearest neighbours, extra trees, AdaBoost and a model average")
    parser.add_argument("--normal-scans-only", action="store_true",
                        help="Leave out the weak-signal and white-tile guava files")
    parser.add_argument("--tabpfn", action="store_true",
                        help="Also evaluate TabPFN v2 (needs `pip install tabpfn`)")
    args = parser.parse_args()

    # Expected and harmless here: Thai guava has only 2 physical fruits (fewer than
    # 5 folds), unknown varieties are encoded as all zeros, high PLS component
    # counts can exhaust the y residual, and TabPFN suggests a GPU for speed.
    warnings.filterwarnings("ignore", message=".*least populated class.*")
    warnings.filterwarnings("ignore", message=".*unknown categories.*")
    warnings.filterwarnings("ignore", message=".*residual is constant.*")
    warnings.filterwarnings("ignore", message=".*tabpfn-client.*")
    warnings.filterwarnings("ignore", message=".*Running on CPU.*")
    # The Gaussian process noise level can sit at its bound when the spectra explain little.
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    table = load_modelling_table(args.input)
    keep = np.ones(len(table), dtype=bool)
    if args.normal_scans_only:
        checks = scan_check(table)
        keep = checks.eq("normal").to_numpy()
        print(f"Left out, not normal scans: {checks[~keep].value_counts().to_dict()}")
    predictions, tuning = run_cross_validation(
        table, args.repeats, args.seed, args.n_jobs, args.tabpfn,
        sources=tuple(args.features),
        models={**MODELS, **EXTRA_MODELS} if args.more_models else MODELS,
        add_average=args.more_models,
        keep=keep,
    )
    metrics = compute_metrics(predictions)
    summary = summarise(metrics)

    nested = predictions[predictions["model"].eq("Nested-selected")]
    selections = (
        nested.groupby(["fruit_type", "variety_input", "repeat", "fold"])["selected_config"].first()
        .reset_index()
        .groupby(["fruit_type", "variety_input"])["selected_config"].value_counts()
        .unstack(fill_value=0)
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output_dir / "model_predictions.csv", index=False)
    tuning.to_csv(args.output_dir / "model_tuning.csv", index=False)
    metrics.to_csv(args.output_dir / "model_metrics_by_repeat.csv", index=False)
    summary.to_csv(args.output_dir / "model_summary.csv", index=False)

    print_summary(summary, selections)
    print(f"\nSaved predictions, tuning choices and metrics to {args.output_dir}")


if __name__ == "__main__":
    main()
