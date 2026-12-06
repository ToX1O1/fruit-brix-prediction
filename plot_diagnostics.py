"""Failure-mode plots for the held-out predictions written by train_models.py.

Figures (in reports/figures/):
- actual_vs_predicted.png: measured vs predicted Brix for the variety-mean
  baseline, the two nested-selected models and, if it was run, TabPFN v2.
- residuals_vs_brix.png: residual against measured Brix, with a trend line and
  slope for each variety.
- residuals_by_group.png: mean residual (bias) and its spread by variety,
  device, measurement date, negative white-OD channels and stuck-sensor files.
- consistency_checks.png: whether spectra-only predictions follow the Brix
  difference between two sides of a fruit, and whether the two devices agree
  on the same fruit side.

The scatter plots use repeat 1 so each subsample appears once. The group
summaries pool all repeats. reports/residuals_by_group.csv holds the numbers
behind residuals_by_group.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
REFERENCE_LINE = "#8a8a8a"

# Fixed colour per variety, validated for colour-vision deficiency in each
# fruit's panels: guava uses palette slots 1-3, mango slots 7 and 8.
VARIETY_COLORS = {
    "Red guava": "#257de0",
    "White guava": "#f47230",
    "Thai guava": "#00b894",
    "Neelam": "#6a4ce2",
    "Totapuri": "#ec4647",
}
VARIETY_ORDER = {"Guava": ["Red guava", "White guava", "Thai guava"], "Mango": ["Neelam", "Totapuri"]}
UNCERTAIN_VARIETIES = {"Thai guava"}

# (model, variety_input, label, colour) for the predictors compared.
PREDICTORS = [
    ("Variety mean", True, "Variety mean (baseline)", REFERENCE_LINE),
    ("Nested-selected", False, "Spectra only", "#257de0"),
    ("Nested-selected", True, "Spectra + variety", "#f47230"),
]
# Added by main() when train_models.py was run with --tabpfn. TabPFN is shown on
# the white-referenced features, the brief's primary feature, so the plotted
# configuration is not picked by its outer score.
TABPFN_PREDICTOR = ("TabPFN v2", True, "TabPFN v2 + variety", "#00b894")
FEATURES_FOR_MODEL = {"TabPFN v2": "white_od"}
MIN_GROUP_SUBSAMPLES = 5

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 9,
    "text.color": INK,
    "axes.titlesize": 10,
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "axes.labelcolor": INK_SECONDARY,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK_SECONDARY,
    "ytick.color": INK_SECONDARY,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.dpi": 180,
    "savefig.facecolor": SURFACE,
})


def variety_label(variety: str, n: int) -> str:
    suffix = ", uncertain" if variety in UNCERTAIN_VARIETIES else ""
    return f"{variety} (n={n}{suffix})"


def predictions_for(pred: pd.DataFrame, model: str, variety_input: bool) -> pd.DataFrame:
    rows = pred["model"].eq(model) & pred["variety_input"].eq(variety_input)
    if model in FEATURES_FOR_MODEL:
        rows &= pred["features"].eq(FEATURES_FOR_MODEL[model])
    return pred[rows]


def from_top(fig, inches: float) -> float:
    """Figure-fraction y coordinate a given distance below the top edge."""
    return 1 - inches / fig.get_figheight()


def add_titles(fig, title: str, subtitle: str, extra_inches: float = 0.0) -> tuple:
    """Draw a left-aligned title and subtitle; return the tight_layout rect below them."""
    fig.text(0.01, from_top(fig, 0.12), title, ha="left", va="top", fontsize=13, color=INK, weight="bold")
    fig.text(0.01, from_top(fig, 0.42), subtitle, ha="left", va="top", fontsize=9, color=INK_SECONDARY)
    return (0, 0, 1, from_top(fig, 0.7 + extra_inches))


def scatter_by_variety(ax, data: pd.DataFrame, fruit_type: str, x: str, y: str) -> None:
    for variety in VARIETY_ORDER[fruit_type]:
        part = data[data["variety"].eq(variety)]
        if part.empty:
            continue
        ax.scatter(part[x], part[y], s=30, color=VARIETY_COLORS[variety], edgecolor=SURFACE,
                   linewidth=0.6, alpha=0.9, label=variety_label(variety, len(part)), zorder=3)


def plot_actual_vs_predicted(pred: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, len(PREDICTORS), figsize=(4 * len(PREDICTORS), 8.6))
    for row, fruit_type in enumerate(["Guava", "Mango"]):
        panels = [predictions_for(pred, m, v) for m, v, _, _ in PREDICTORS]
        panels = [p[p["repeat"].eq(0) & p["fruit_type"].eq(fruit_type)] for p in panels]
        values = np.concatenate([np.r_[p["brix_value"], p["predicted_brix"]] for p in panels])
        lims = (np.floor(values.min()) - 0.5, np.ceil(values.max()) + 0.5)
        for col, (data, (_, _, label, _)) in enumerate(zip(panels, PREDICTORS)):
            ax = axes[row, col]
            ax.plot(lims, lims, color=REFERENCE_LINE, linewidth=1, zorder=2)
            scatter_by_variety(ax, data, fruit_type, "brix_value", "predicted_brix")
            rmse = np.sqrt(np.mean(data["residual"] ** 2))
            ss_res = np.sum(data["residual"] ** 2)
            r2 = 1 - ss_res / np.sum((data["brix_value"] - data["brix_value"].mean()) ** 2)
            ax.text(0.03, 0.97, f"RMSE {rmse:.2f} °Brix\nR² {r2:.2f}", transform=ax.transAxes,
                    va="top", ha="left", fontsize=9, color=INK)
            ax.set_xlim(lims)
            ax.set_ylim(lims)
            ax.set_title(f"{fruit_type} · {label}")
            ax.set_xlabel("Measured Brix (°Brix)")
            if col == 0:
                ax.set_ylabel("Predicted Brix (°Brix)")
        axes[row, 0].legend(loc="lower right")
    rect = add_titles(fig, "Held-out predictions against measured Brix",
               "Repeat 1 of 5. Spectral models are nested-selected; TabPFN uses white-referenced features. "
               "Grey line: perfect prediction. "
               "Metrics are for this repeat and pool the varieties.")
    fig.tight_layout(rect=rect)
    fig.savefig(path)
    plt.close(fig)


def plot_residuals_vs_brix(pred: pd.DataFrame, path: Path) -> pd.DataFrame:
    fig, axes = plt.subplots(2, len(PREDICTORS) - 1, figsize=(5.5 * (len(PREDICTORS) - 1), 8.6), sharey="row")
    slopes = []
    for row, fruit_type in enumerate(["Guava", "Mango"]):
        for col, (model, variety_input, label, _) in enumerate(PREDICTORS[1:]):
            ax = axes[row, col]
            data = predictions_for(pred, model, variety_input)
            data = data[data["repeat"].eq(0) & data["fruit_type"].eq(fruit_type)]
            ax.axhline(0, color=REFERENCE_LINE, linewidth=1, zorder=2)
            for variety in VARIETY_ORDER[fruit_type]:
                part = data[data["variety"].eq(variety)]
                if len(part) < 2:
                    continue
                slope, intercept = np.polyfit(part["brix_value"], part["residual"], 1)
                slopes.append({"fruit_type": fruit_type, "predictor": label, "variety": variety,
                               "slope": slope, "subsamples": len(part)})
                color = VARIETY_COLORS[variety]
                ax.scatter(part["brix_value"], part["residual"], s=30, color=color, edgecolor=SURFACE,
                           linewidth=0.6, alpha=0.9, zorder=3,
                           label=f"{variety_label(variety, len(part))}, slope {slope:.2f}")
                xs = np.array([part["brix_value"].min(), part["brix_value"].max()])
                ax.plot(xs, intercept + slope * xs, color=color, linewidth=1.5, zorder=4)
            ax.set_title(f"{fruit_type} · {label}")
            ax.set_xlabel("Measured Brix (°Brix)")
            if col == 0:
                ax.set_ylabel("Residual, predicted − measured (°Brix)")
            ax.legend(loc="lower left")
    rect = add_titles(fig, "Residuals against measured Brix",
               "Repeat 1 of 5. A slope near −1 means the prediction ignores where a fruit sits "
               "within its variety; 0 would be unbiased at every Brix level.")
    fig.tight_layout(rect=rect)
    fig.savefig(path)
    plt.close(fig)
    return pd.DataFrame(slopes)


def negative_od_bin(count: int) -> str:
    if count == 0:
        return "0"
    if count <= 2:
        return "1–2"
    if count <= 4:
        return "3–4"
    return "5+"


def add_group_columns(pred: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    extra = table[["source_filename", "white_od_negative_channels"]]
    pred = pred.merge(extra, on="source_filename", how="left", validate="many_to_one")
    age_days = (pred["white_reference_gap_hours"] / 24).round().astype(int)
    pred["Variety"] = pred["variety"]
    pred["Device"] = "Device " + pred["device_id"].astype(str)
    pred["Measurement date (reference age)"] = pred["sample_date"].str[5:] + "\n" + age_days.astype(str) + " d old"
    pred["Negative white-OD channels"] = pred["white_od_negative_channels"].map(negative_od_bin)
    pred["Stuck-sensor file"] = np.where(pred["stuck_sensor"], "Yes", "No")
    return pred


GROUP_FACTORS = [
    "Variety",
    "Device",
    "Measurement date (reference age)",
    "Negative white-OD channels",
    "Stuck-sensor file",
]


def residual_group_stats(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fruit_type in ["Guava", "Mango"]:
        for factor in GROUP_FACTORS:
            for model, variety_input, label, _ in PREDICTORS:
                data = predictions_for(pred, model, variety_input)
                data = data[data["fruit_type"].eq(fruit_type)]
                for category, part in data.groupby(factor, sort=True):
                    rows.append({
                        "fruit_type": fruit_type, "factor": factor.replace("\n", " "),
                        "category": str(category).replace("\n", " "), "predictor": label,
                        "subsamples": part["source_filename"].nunique(),
                        "bias": part["residual"].mean(),
                        "residual_sd": part["residual"].std(),
                        "rmse": np.sqrt(np.mean(part["residual"] ** 2)),
                        "_category": category,
                    })
    return pd.DataFrame(rows)


def plot_residuals_by_group(stats: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(len(GROUP_FACTORS), 2, figsize=(12, 17), sharey="col")
    offsets = np.linspace(-0.27, 0.27, len(PREDICTORS))
    for col, fruit_type in enumerate(["Guava", "Mango"]):
        for row, factor in enumerate(GROUP_FACTORS):
            ax = axes[row, col]
            part = stats[stats["fruit_type"].eq(fruit_type) & stats["factor"].eq(factor.replace("\n", " "))]
            part = part[part["subsamples"] >= MIN_GROUP_SUBSAMPLES]
            categories = list(dict.fromkeys(part["_category"]))
            if factor == "Variety":
                categories = [v for v in VARIETY_ORDER[fruit_type] if v in categories]
            ax.set_title(f"{fruit_type} · by {factor[0].lower() + factor[1:]}")
            if len(categories) < 2:
                note = f"No {factor.lower()}s among {fruit_type.lower()} samples" if factor == "Stuck-sensor file" \
                    else "Only one group: nothing to compare"
                ax.text(0.5, 0.5, note, transform=ax.transAxes, ha="center", va="center", color=INK_SECONDARY)
                ax.set_axis_off()
                continue
            ax.axhline(0, color=REFERENCE_LINE, linewidth=1, zorder=2)
            for offset, (_, _, label, color) in zip(offsets, PREDICTORS):
                model_part = part[part["predictor"].eq(label)].set_index("_category").reindex(categories)
                x = np.arange(len(categories)) + offset
                ax.errorbar(x, model_part["bias"], yerr=model_part["residual_sd"], fmt="o", ms=6,
                            color=color, elinewidth=1.5, capsize=0, markeredgecolor=SURFACE,
                            markeredgewidth=0.8, label=label, zorder=3)
            counts = part.drop_duplicates("_category").set_index("_category")["subsamples"]
            labels = []
            for category in categories:
                text = str(category)
                if category in UNCERTAIN_VARIETIES:
                    text += "\n(uncertain)"
                labels.append(f"{text}\nn={counts[category]}")
            ax.set_xticks(np.arange(len(categories)), labels)
            ax.set_xlim(-0.6, max(len(categories), 2) - 0.4)
            ax.grid(axis="x", visible=False)
            if col == 0:
                ax.set_ylabel("Residual (°Brix)")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper left", bbox_to_anchor=(0.005, from_top(fig, 0.62)),
               ncol=len(PREDICTORS), fontsize=9)
    rect = add_titles(fig, "Where the models are biased",
               "Dot: mean residual (predicted − measured) over all 5 repeats. Bar: ±1 SD of residuals. "
               f"n: subsamples. Groups with fewer than {MIN_GROUP_SUBSAMPLES} subsamples are left out.",
               extra_inches=0.35)
    fig.tight_layout(rect=rect)
    fig.savefig(path)
    plt.close(fig)


def side_differences(data: pd.DataFrame) -> pd.DataFrame:
    """Side 2 minus side 1 for each scan series (fruit ID) with both sides."""
    wide = data.pivot_table(index=["fruit_group_id", "variety"], columns="subsample_number",
                            values=["brix_value", "predicted_brix"])
    wide = wide.dropna(subset=[("brix_value", 1), ("brix_value", 2)])
    return pd.DataFrame({
        "variety": wide.index.get_level_values("variety"),
        "actual_difference": (wide[("brix_value", 2)] - wide[("brix_value", 1)]).to_numpy(),
        "predicted_difference": (wide[("predicted_brix", 2)] - wide[("predicted_brix", 1)]).to_numpy(),
    })


def device_pairs(data: pd.DataFrame) -> pd.DataFrame:
    """The same physical fruit side scanned on device 1 and device 2."""
    wide = data.pivot_table(index=["physical_fruit_id", "subsample_number", "variety"],
                            columns="device_id", values="predicted_brix")
    wide = wide.dropna(subset=[1, 2])
    return pd.DataFrame({
        "variety": wide.index.get_level_values("variety"),
        "device_1": wide[1].to_numpy(),
        "device_2": wide[2].to_numpy(),
    })


def plot_consistency(pred: pd.DataFrame, path: Path) -> dict:
    data = predictions_for(pred, "Nested-selected", False)
    data = data[data["repeat"].eq(0)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2))
    results = {}
    for ax, fruit_type in zip(axes[:2], ["Guava", "Mango"]):
        diffs = side_differences(data[data["fruit_type"].eq(fruit_type)])
        r = np.corrcoef(diffs["actual_difference"], diffs["predicted_difference"])[0, 1]
        results[f"{fruit_type} side-to-side r"] = r
        lim = np.ceil(np.abs(diffs[["actual_difference", "predicted_difference"]]).to_numpy().max()) + 0.5
        ax.plot([-lim, lim], [-lim, lim], color=REFERENCE_LINE, linewidth=1, zorder=2)
        scatter_by_variety(ax, diffs, fruit_type, "actual_difference", "predicted_difference")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.text(0.03, 0.97, f"r = {r:.2f}\n{len(diffs)} fruit scans", transform=ax.transAxes,
                va="top", ha="left", fontsize=9, color=INK)
        ax.set_title(f"{fruit_type} · side 2 − side 1")
        ax.set_xlabel("Measured difference (°Brix)")
        ax.set_ylabel("Predicted difference (°Brix)")
        ax.legend(loc="lower right")

    ax = axes[2]
    pairs = device_pairs(data[data["fruit_type"].eq("Guava")])
    r = np.corrcoef(pairs["device_1"], pairs["device_2"])[0, 1]
    mad = np.mean(np.abs(pairs["device_1"] - pairs["device_2"]))
    results["Guava device-pair r"] = r
    results["Guava device-pair mean absolute difference"] = mad
    values = pairs[["device_1", "device_2"]].to_numpy()
    lims = (np.floor(values.min()) - 0.5, np.ceil(values.max()) + 0.5)
    ax.plot(lims, lims, color=REFERENCE_LINE, linewidth=1, zorder=2)
    scatter_by_variety(ax, pairs, "Guava", "device_1", "device_2")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.text(0.03, 0.97, f"r = {r:.2f}\nmean |difference| {mad:.2f} °Brix\n{len(pairs)} fruit sides",
            transform=ax.transAxes, va="top", ha="left", fontsize=9, color=INK)
    ax.set_title("Guava · same side, device 1 vs device 2")
    ax.set_xlabel("Predicted on device 1 (°Brix)")
    ax.set_ylabel("Predicted on device 2 (°Brix)")
    ax.legend(loc="lower right")
    rect = add_titles(fig, "Do spectra-only predictions follow Brix within a fruit, and agree across devices?",
               "Repeat 1 of 5, nested-selected spectra-only model. Grey line: perfect agreement. "
               "Both device scans of a side share one measured Brix.")
    fig.tight_layout(rect=rect)
    fig.savefig(path)
    plt.close(fig)
    return results


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, default=project_dir / "reports" / "model_predictions.csv")
    parser.add_argument("--table", type=Path, default=project_dir / "data" / "processed" / "analysis_table.csv")
    parser.add_argument("--output-dir", type=Path, default=project_dir / "reports")
    args = parser.parse_args()

    pred = pd.read_csv(args.predictions)
    if pred["model"].eq(TABPFN_PREDICTOR[0]).any():
        PREDICTORS.append(TABPFN_PREDICTOR)
    table = pd.read_csv(args.table)
    pred = add_group_columns(pred, table)
    figures = args.output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    plot_actual_vs_predicted(pred, figures / "actual_vs_predicted.png")
    slopes = plot_residuals_vs_brix(pred, figures / "residuals_vs_brix.png")
    stats = residual_group_stats(pred)
    plot_residuals_by_group(stats, figures / "residuals_by_group.png")
    consistency = plot_consistency(pred, figures / "consistency_checks.png")
    stats.drop(columns="_category").to_csv(args.output_dir / "residuals_by_group.csv", index=False)

    pd.set_option("display.width", 200)
    print("Residual slope against measured Brix (repeat 1):")
    print(slopes.round(2).to_string(index=False))
    print("\nConsistency checks (spectra-only, repeat 1):")
    for name, value in consistency.items():
        print(f"  {name}: {value:.2f}")
    print(f"\nSaved figures to {figures} and group residuals to {args.output_dir / 'residuals_by_group.csv'}")


if __name__ == "__main__":
    main()
