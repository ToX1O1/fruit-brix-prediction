"""Compare the extended run of train_models.py with the original run.

Both runs are scored on the same files: those present in the extended run, which
holds normal fruit scans only. The outer folds are identical in the two runs.

Outputs:
- reports/extended/comparison.csv: RMSE, R2 and within-variety R2 for every model,
  with the RMSE change against the variety mean and a 95% interval from resampling
  physical fruits.
- reports/figures/model_comparison.png: RMSE of every model and feature source.

The single models are compared on outer scores, so the best row in the table is
chosen with hindsight. "Nested-selected" and "Average of tuned models" are not.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_diagnostics as pdg

CONFIG = ["run", "fruit_type", "variety_input", "model", "features"]
SOURCES = [("raw", "Raw channels", "#257de0"), ("white_od", "White-referenced channels", "#f47230"),
           ("band_ratio", "Band ratios", "#00b894")]
FIXED_IN_ADVANCE = ["Nested-selected", "Average of tuned models"]
MIN_FRUITS = 10


def r2(y: pd.Series, pred: pd.Series) -> float:
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def bootstrap_weights(fruits: pd.Index, draws: int, seed: int) -> np.ndarray:
    """How often each fruit is drawn in each resample; shared by all models of a fruit type."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(len(fruits), np.full(len(fruits), 1 / len(fruits)), size=draws)


def compare(pred: pd.DataFrame, draws: int, seed: int) -> pd.DataFrame:
    rows = []
    for fruit_type, data in pred.groupby("fruit_type"):
        fruits = pd.Index(sorted(data["physical_fruit_id"].unique()))
        weights = bootstrap_weights(fruits, draws, seed)
        errors = data.assign(sq=data["residual"] ** 2)
        size = errors[errors["model"].eq("Variety mean") & errors["run"].eq("extended")]
        size = size.groupby("physical_fruit_id").size().reindex(fruits).to_numpy()
        sums = errors.groupby(CONFIG + ["physical_fruit_id"])["sq"].sum().unstack().reindex(columns=fruits)
        base = sums.loc[("extended", fruit_type, True, "Variety mean", "none")].to_numpy()

        def rmse(squares):
            return np.sqrt(squares.sum() / size.sum()), np.sqrt((weights @ squares) / (weights @ size))

        base_rmse, base_draws = rmse(base)
        base_repeat = (errors[errors["model"].eq("Variety mean") & errors["run"].eq("extended")]
                       .groupby("repeat")["sq"].mean())
        for keys, part in errors.groupby(CONFIG):
            value, sample = rmse(sums.loc[keys].to_numpy())
            low, high = np.percentile(sample - base_draws, [2.5, 97.5])
            row = dict(zip(CONFIG, keys))
            row.update(files=part["source_filename"].nunique(), rmse=value,
                       r2=part.groupby("repeat")[["brix_value", "predicted_brix"]]
                       .apply(lambda g: r2(g["brix_value"], g["predicted_brix"])).mean(),
                       change_vs_variety_mean=value - base_rmse, change_low=low, change_high=high,
                       repeats_better=int((part.groupby("repeat")["sq"].mean() < base_repeat).sum()))
            for variety, g in part.groupby("variety"):
                if g["physical_fruit_id"].nunique() >= MIN_FRUITS:
                    row[f"r2 {variety}"] = g.groupby("repeat")[["brix_value", "predicted_brix"]].apply(
                        lambda h: r2(h["brix_value"], h["predicted_brix"])).mean()
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["fruit_type", "variety_input", "run", "rmse"]).reset_index(drop=True)


def plot_models(table: pd.DataFrame, path: Path) -> None:
    data = table[table["run"].eq("extended") & table["variety_input"]]
    single = data[data["features"].isin([s for s, _, _ in SOURCES])]
    order = single.groupby("model")["change_vs_variety_mean"].mean().sort_values(ascending=False).index.tolist()
    names = FIXED_IN_ADVANCE + order
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6), sharey=True)
    for ax, fruit_type in zip(axes, ("Guava", "Mango")):
        part = data[data["fruit_type"].eq(fruit_type)]
        baseline = part.loc[part["model"].eq("Variety mean"), "rmse"].iloc[0]
        ax.axvline(baseline, color=pdg.REFERENCE_LINE, linewidth=1.2, zorder=2)
        for offset, (source, label, color) in zip((0.2, 0, -0.2), SOURCES):
            if source not in set(data["features"]):
                continue
            rows = part[part["features"].eq(source)].set_index("model")["rmse"].reindex(order)
            ax.scatter(rows, np.arange(len(order)) + len(FIXED_IN_ADVANCE) + offset, s=34, color=color,
                       edgecolor=pdg.SURFACE, linewidth=0.6, zorder=3, label=label)
        rows = part[part["model"].isin(FIXED_IN_ADVANCE)].set_index("model")["rmse"].reindex(FIXED_IN_ADVANCE)
        ax.scatter(rows, np.arange(len(FIXED_IN_ADVANCE)), s=40, marker="D", color=pdg.INK,
                   edgecolor=pdg.SURFACE, linewidth=0.6, zorder=3, label="All sources (no hindsight)")
        ax.axhline(len(FIXED_IN_ADVANCE) - 0.5, color=pdg.AXIS, linewidth=0.8)
        ax.set(title=f"{fruit_type} (line: variety mean, {baseline:.2f})", xlabel="RMSE (°Brix), lower is better")
    axes[0].set_yticks(range(len(names)), names)
    rect = pdg.add_titles(fig, "Held-out error by model and features, variety given",
                          "Grouped 5-fold cross-validation, pooled over repeats, normal fruit scans only", 0.3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.0, pdg.from_top(fig, 0.6)), ncol=4)
    fig.tight_layout(rect=rect)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    reports = Path(__file__).resolve().parent / "reports"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--original", type=Path, default=reports / "model_predictions.csv")
    parser.add_argument("--extended", type=Path, default=reports / "extended" / "model_predictions.csv")
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    original, extended = pd.read_csv(args.original), pd.read_csv(args.extended)
    original = original[original["source_filename"].isin(extended["source_filename"].unique())
                        & original["repeat"].isin(extended["repeat"].unique())]
    keys = ["repeat", "source_filename"]
    folds = original.drop_duplicates(keys).merge(extended.drop_duplicates(keys), on=keys)
    if not folds["fold_x"].eq(folds["fold_y"]).all():
        raise ValueError("The two runs do not share the same outer folds")

    table = compare(pd.concat([original.assign(run="original"), extended.assign(run="extended")]),
                    args.draws, args.seed)
    table.to_csv(args.extended.parent / "comparison.csv", index=False)
    plot_models(table, reports / "figures" / "model_comparison.png")
    pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_columns", 30)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
