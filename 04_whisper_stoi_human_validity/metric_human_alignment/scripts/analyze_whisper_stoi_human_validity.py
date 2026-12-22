#!/usr/bin/env python3
"""Rebuild the Whisper/STOI validity checks against human-listener data.

This analysis compares objective intelligibility scores with human-listener keyword
correctness for the two shared speech conditions: human originals and
ElevenLabs clones.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


CONDITION_ORDER = ["Human original", "ElevenLabs clone"]
METRIC_ORDER = ["Whisper KCR", "STOI"]
CONDITION_COLORS = {
    "Human original": "#207567",
    "ElevenLabs clone": "#6B63B6",
}
METRIC_LABELS = {
    "Whisper KCR": "Whisper keyword recognition accuracy",
    "STOI": "STOI",
}


# Find the stage directory from the location of this script.
def stage_root_from_script() -> Path:
    return Path(__file__).resolve().parents[2]


# Format floating-point values consistently for CSV outputs.
def round_or_nan(value: float, digits: int = 6) -> float:
    if value is None or math.isnan(value):
        return float("nan")
    return round(float(value), digits)


# Load the long-format talker-level input and validate the expected design.
def load_talker_scores(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {
        "speaker",
        "shared_condition",
        "objective_metric",
        "human_listener_kcr",
        "objective_score_mean_4snr",
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    df = df.copy()
    df["shared_condition"] = pd.Categorical(
        df["shared_condition"], categories=CONDITION_ORDER, ordered=True
    )
    df["objective_metric"] = pd.Categorical(
        df["objective_metric"], categories=METRIC_ORDER, ordered=True
    )
    df = df.sort_values(["shared_condition", "objective_metric", "speaker"])

    expected_rows = len(CONDITION_ORDER) * len(METRIC_ORDER) * 10
    if len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} talker-level rows, found {len(df)}.")
    return df


# Fit the simple talker-level regression used to report the R-squared values.
def summarize_talker_alignment(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (condition, metric), group in df.groupby(
        ["shared_condition", "objective_metric"], observed=True
    ):
        x = group["human_listener_kcr"].to_numpy(dtype=float)
        y = group["objective_score_mean_4snr"].to_numpy(dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)
        x = x[valid]
        y = y[valid]
        if len(x) < 3:
            raise ValueError(f"Too few valid speakers for {condition} / {metric}.")

        pearson = stats.pearsonr(x, y)
        slope, intercept = np.polyfit(x, y, deg=1)
        prediction = intercept + slope * x
        residuals = y - prediction
        ss_res = float(np.sum(residuals**2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        regression_r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

        rows.append(
            {
                "shared_condition": str(condition),
                "objective_metric": str(metric),
                "n_speakers": int(len(x)),
                "pearson_r": round_or_nan(pearson.statistic),
                "pearson_p": round_or_nan(pearson.pvalue),
                "regression_slope_objective_on_human": round_or_nan(slope),
                "regression_intercept_objective_on_human": round_or_nan(intercept),
                "regression_r2": round_or_nan(regression_r2),
            }
        )

    table = pd.DataFrame(rows)
    table["shared_condition"] = pd.Categorical(
        table["shared_condition"], categories=CONDITION_ORDER, ordered=True
    )
    table["objective_metric"] = pd.Categorical(
        table["objective_metric"], categories=METRIC_ORDER, ordered=True
    )
    return table.sort_values(["shared_condition", "objective_metric"])


# Summarize same-scale absolute agreement for Whisper and human-listener keyword accuracy.
def summarize_whisper_absolute_agreement(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {
        "shared_condition",
        "n_snr",
        "n_speakers",
        "human_listener_kcr_reported_in_dissertation",
        "human_listener_kcr_raw_from_trial_csv",
        "whisper_glmm_equal_snr_kcr",
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    rows = []
    for _, row in df.iterrows():
        whisper = float(row["whisper_glmm_equal_snr_kcr"])
        reported_human = float(row["human_listener_kcr_reported_in_dissertation"])
        raw_human = float(row["human_listener_kcr_raw_from_trial_csv"])
        rows.append(
            {
                "shared_condition": row["shared_condition"],
                "n_snr": int(row["n_snr"]),
                "n_speakers": int(row["n_speakers"]),
                "human_listener_keyword_accuracy_reported": round_or_nan(reported_human),
                "human_listener_keyword_accuracy_from_trials": round_or_nan(raw_human),
                "whisper_glmm_equal_snr_keyword_accuracy": round_or_nan(whisper),
                "signed_difference_vs_reported_human": round_or_nan(whisper - reported_human),
                "signed_difference_vs_reported_human_percent": round_or_nan(
                    100.0 * (whisper - reported_human), digits=3
                ),
                "signed_difference_vs_raw_human": round_or_nan(whisper - raw_human),
                "signed_difference_vs_raw_human_percent": round_or_nan(
                    100.0 * (whisper - raw_human), digits=3
                ),
            }
        )

    table = pd.DataFrame(rows)
    table["shared_condition"] = pd.Categorical(
        table["shared_condition"], categories=CONDITION_ORDER, ordered=True
    )
    return table.sort_values("shared_condition")


# Add speaker labels with small panel-specific offsets to avoid collisions.
def label_points(ax: plt.Axes, group: pd.DataFrame, condition: str, metric: str) -> None:
    offsets = {
        ("Human original", "Whisper KCR", "ID01"): (4, 8),
        ("Human original", "Whisper KCR", "ID11"): (4, -5),
        ("Human original", "Whisper KCR", "ID04"): (4, -17),
        ("Human original", "STOI", "ID04"): (4, 8),
        ("Human original", "STOI", "ID11"): (4, -7),
        ("ElevenLabs clone", "Whisper KCR", "ID07"): (4, 7),
        ("ElevenLabs clone", "Whisper KCR", "ID04"): (4, -9),
        ("ElevenLabs clone", "STOI", "ID07"): (4, 7),
        ("ElevenLabs clone", "STOI", "ID04"): (4, -9),
    }
    for _, row in group.iterrows():
        offset = offsets.get((condition, metric, row["speaker"]), (4, 4))
        ax.annotate(
            row["speaker"],
            (
                row["human_listener_kcr"],
                row["objective_score_mean_4snr"],
            ),
            xytext=offset,
            textcoords="offset points",
            fontsize=8,
            color="#333333",
        )


# Draw the talker-level alignment figure.
def plot_talker_alignment(df: pd.DataFrame, summary: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.4))

    for row_index, condition in enumerate(CONDITION_ORDER):
        for col_index, metric in enumerate(METRIC_ORDER):
            ax = axes[row_index, col_index]
            group = df[
                (df["shared_condition"] == condition)
                & (df["objective_metric"] == metric)
            ].copy()
            stats_row = summary[
                (summary["shared_condition"] == condition)
                & (summary["objective_metric"] == metric)
            ].iloc[0]

            x = group["human_listener_kcr"].to_numpy(dtype=float)
            y = group["objective_score_mean_4snr"].to_numpy(dtype=float)
            slope = float(stats_row["regression_slope_objective_on_human"])
            intercept = float(stats_row["regression_intercept_objective_on_human"])
            x_line = np.linspace(float(np.min(x)), float(np.max(x)), 100)
            y_line = intercept + slope * x_line

            ax.scatter(
                x,
                y,
                s=46,
                color=CONDITION_COLORS[condition],
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
            )
            ax.plot(x_line, y_line, color="#2F2F2F", linewidth=1.4, zorder=2)
            label_points(ax, group, condition, metric)

            ax.set_title(f"{condition}: {METRIC_LABELS[metric]}", fontsize=12, pad=8)
            ax.set_xlabel("Human-listener keyword recognition accuracy")
            ax.set_ylabel("Objective score")
            ax.grid(True, color="#E6E6E6", linewidth=0.8)
            ax.text(
                0.04,
                0.94,
                f"R^2 = {float(stats_row['regression_r2']):.3f}",
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=10,
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "facecolor": "white",
                    "edgecolor": "#CCCCCC",
                    "linewidth": 0.6,
                },
            )

            if metric == "Whisper KCR":
                lower = min(float(np.min(x)), float(np.min(y))) - 0.03
                upper = max(float(np.max(x)), float(np.max(y))) + 0.06
                ax.plot(
                    [lower, upper],
                    [lower, upper],
                    color="#888888",
                    linestyle="--",
                    linewidth=1.0,
                    zorder=1,
                )
                ax.set_xlim(lower, upper)
                ax.set_ylim(lower, upper)
            else:
                ax.set_xlim(float(np.min(x)) - 0.03, float(np.max(x)) + 0.04)
                ax.set_ylim(float(np.min(y)) - 0.02, float(np.max(y)) + 0.025)

    fig.suptitle(
        "Talker-level alignment with human-listener intelligibility",
        fontsize=15,
        y=0.975,
    )
    fig.subplots_adjust(top=0.90, hspace=0.34, wspace=0.20)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# Parse command-line arguments and rebuild all retained outputs.
def main() -> None:
    stage_root = stage_root_from_script()
    parser = argparse.ArgumentParser(
        description="Recompute the retained Whisper/STOI human-validity outputs."
    )
    parser.add_argument(
        "--talker-input",
        type=Path,
        default=stage_root / "metric_human_alignment" / "analysis_inputs" / "talker_level_objective_human_scores.csv",
        help="Long-format talker-level objective and human-listener scores.",
    )
    parser.add_argument(
        "--whisper-absolute-input",
        type=Path,
        default=stage_root / "metric_human_alignment" / "analysis_inputs" / "whisper_absolute_agreement_summary_inputs.csv",
        help="Condition-level Whisper and human-listener keyword recognition accuracy values for the absolute-agreement check.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=stage_root / "metric_human_alignment" / "results",
        help="Directory for CSV analysis outputs.",
    )
    parser.add_argument(
        "--figure-path",
        type=Path,
        default=stage_root / "metric_human_alignment" / "figures" / "talker_level_objective_human_alignment.png",
        help="Path for the retained PNG figure.",
    )
    args = parser.parse_args()

    talker_scores = load_talker_scores(args.talker_input)
    alignment_table = summarize_talker_alignment(talker_scores)
    absolute_table = summarize_whisper_absolute_agreement(args.whisper_absolute_input)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    alignment_table.assign(
        objective_metric=alignment_table["objective_metric"].astype(str).map(METRIC_LABELS)
    ).to_csv(
        args.results_dir / "talker_level_alignment_table.csv", index=False
    )
    absolute_table.to_csv(
        args.results_dir / "whisper_absolute_agreement_check.csv", index=False
    )
    plot_talker_alignment(talker_scores, alignment_table, args.figure_path)

    print(f"Wrote {args.results_dir / 'talker_level_alignment_table.csv'}")
    print(f"Wrote {args.results_dir / 'whisper_absolute_agreement_check.csv'}")
    print(f"Wrote {args.figure_path}")


if __name__ == "__main__":
    main()
