#!/usr/bin/env python3
"""Analyze NISQA-TTS predicted naturalness for the final clean stimuli."""

from __future__ import annotations

import csv
import math
import os
import random
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
STAGE_ROOT = ANALYSIS_ROOT.parent
SCORES = ANALYSIS_ROOT / "analysis_inputs" / "nisqa_tts_file_scores.csv"
RESULTS_DIR = ANALYSIS_ROOT / "results"
FIGURES_DIR = ANALYSIS_ROOT / "figures"

CONDITION_ORDER = [
    "human_original",
    "xtts_v2_zeroshot",
    "xtts_v2_finetune",
    "f5_tts_zeroshot",
    "f5_tts_finetune",
    "fish_audio_zeroshot",
    "fish_audio_finetune",
    "cosyvoice3_zeroshot",
    "cosyvoice3_finetune",
    "elevenlabs_clone",
]
PLOT_CONDITIONS = [
    "xtts_v2_zeroshot",
    "xtts_v2_finetune",
    "f5_tts_zeroshot",
    "f5_tts_finetune",
    "fish_audio_zeroshot",
    "fish_audio_finetune",
    "cosyvoice3_zeroshot",
    "cosyvoice3_finetune",
    "elevenlabs_clone",
]
CONDITION_LABELS = {
    "human_original": "Natural-speech reference",
    "xtts_v2_zeroshot": "XTTS-v2 zero-shot",
    "xtts_v2_finetune": "XTTS-v2 fine-tuned",
    "f5_tts_zeroshot": "F5-TTS zero-shot",
    "f5_tts_finetune": "F5-TTS fine-tuned",
    "fish_audio_zeroshot": "Fish Audio zero-shot",
    "fish_audio_finetune": "Fish Audio fine-tuned",
    "cosyvoice3_zeroshot": "CosyVoice3 zero-shot",
    "cosyvoice3_finetune": "CosyVoice3 fine-tuned",
    "elevenlabs_clone": "ElevenLabs clone",
}
MODEL_FAMILY = {
    "xtts_v2_zeroshot": "XTTS-v2",
    "xtts_v2_finetune": "XTTS-v2",
    "f5_tts_zeroshot": "F5-TTS",
    "f5_tts_finetune": "F5-TTS",
    "fish_audio_zeroshot": "Fish Audio",
    "fish_audio_finetune": "Fish Audio",
    "cosyvoice3_zeroshot": "CosyVoice3",
    "cosyvoice3_finetune": "CosyVoice3",
    "elevenlabs_clone": "ElevenLabs",
    "human_original": "Human",
}
VERSION_GROUP = {
    "human_original": "reference",
    "xtts_v2_zeroshot": "zero-shot",
    "xtts_v2_finetune": "fine-tuned",
    "f5_tts_zeroshot": "zero-shot",
    "f5_tts_finetune": "fine-tuned",
    "fish_audio_zeroshot": "zero-shot",
    "fish_audio_finetune": "fine-tuned",
    "cosyvoice3_zeroshot": "zero-shot",
    "cosyvoice3_finetune": "fine-tuned",
    "elevenlabs_clone": "clone",
}
PAIR_FAMILIES = ["XTTS-v2", "F5-TTS", "Fish Audio", "CosyVoice3"]
COLORS = {
    "xtts_v2_zeroshot": "#56B4E9",
    "xtts_v2_finetune": "#08519C",
    "f5_tts_zeroshot": "#FF7F7F",
    "f5_tts_finetune": "#B2182B",
    "fish_audio_zeroshot": "#66C2A5",
    "fish_audio_finetune": "#006D2C",
    "cosyvoice3_zeroshot": "#B784D7",
    "cosyvoice3_finetune": "#54278F",
    "elevenlabs_clone": "#F0A202",
}


# Read the sentence-level NISQA-TTS scores used as the analysis input.
def read_score_rows(path: Path = SCORES) -> list[dict[str, str]]:
    if not path.exists():
        raise SystemExit(f"Missing NISQA-TTS score table: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


# Write dictionaries as CSV with reproducible column ordering.
def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# Return the t critical value for a two-sided 95% confidence interval.
def t_critical_95(df: int) -> float:
    try:
        from scipy.stats import t

        return float(t.ppf(0.975, df))
    except Exception:  # noqa: BLE001
        return 1.96


# Run a paired-samples t-test, falling back to the explicit formula if needed.
def paired_ttest(fine_tuned: list[float], zero_shot: list[float]) -> tuple[float, float]:
    try:
        from scipy import stats

        test = stats.ttest_rel(fine_tuned, zero_shot)
        return float(test.statistic), float(test.pvalue)
    except Exception:  # noqa: BLE001
        differences = [ft - zs for ft, zs in zip(fine_tuned, zero_shot)]
        n = len(differences)
        sd = stdev(differences)
        t_value = mean(differences) / (sd / math.sqrt(n))
        return t_value, float("nan")


# Apply Holm correction to the four within-model p values.
def holm_adjust(p_values: list[float]) -> list[float]:
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [float("nan")] * len(p_values)
    running_max = 0.0
    m = len(indexed)
    for rank, (original_index, p_value) in enumerate(indexed, start=1):
        current = min(1.0, max(running_max, (m - rank + 1) * p_value))
        adjusted[original_index] = current
        running_max = current
    return adjusted


# Validate that the final clean-stimulus design is present.
def validate_scores(rows: list[dict[str, str]]) -> None:
    condition_speaker_sentence = {
        (row["condition_id"], row["speaker"], row["sentence_key"])
        for row in rows
    }
    if len(rows) != 8000:
        raise RuntimeError(f"Expected 8,000 NISQA-TTS rows, found {len(rows)}")
    if {row["condition_id"] for row in rows} != set(CONDITION_ORDER):
        raise RuntimeError("Unexpected condition set in NISQA-TTS scores")
    if len({row["speaker"] for row in rows}) != 10:
        raise RuntimeError("Expected 10 speakers in NISQA-TTS scores")
    if len(condition_speaker_sentence) != 10 * 10 * 80:
        raise RuntimeError("Unexpected condition/speaker/sentence balance")


# Average the 80 utterance-level scores within each speaker and condition.
def build_speaker_condition_means(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["condition_id"], row["speaker"])].append(row)

    output_rows: list[dict[str, object]] = []
    for condition_id in CONDITION_ORDER:
        speakers = sorted({speaker for cond, speaker in grouped if cond == condition_id})
        for speaker in speakers:
            group = grouped[(condition_id, speaker)]
            values = [float(row["predicted_mos"]) for row in group]
            output_rows.append(
                {
                    "condition_id": condition_id,
                    "condition_label": CONDITION_LABELS[condition_id],
                    "model": MODEL_FAMILY[condition_id],
                    "version_group": VERSION_GROUP[condition_id],
                    "speaker": speaker,
                    "n_utterances": len(values),
                    "mean_predicted_mos": f"{mean(values):.12f}",
                }
            )
    return output_rows


# Summarize condition-level predicted MOS from the speaker-level means.
def summarize_conditions(speaker_means: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in speaker_means:
        grouped[str(row["condition_id"])].append(row)

    output_rows: list[dict[str, object]] = []
    for condition_id in CONDITION_ORDER:
        group = grouped[condition_id]
        values = [float(row["mean_predicted_mos"]) for row in group]
        n_speakers = len(values)
        sd = stdev(values) if n_speakers > 1 else 0.0
        se = sd / math.sqrt(n_speakers) if n_speakers > 1 else 0.0
        ci_half_width = t_critical_95(n_speakers - 1) * se if n_speakers > 1 else 0.0
        mean_value = mean(values)
        output_rows.append(
            {
                "condition_id": condition_id,
                "condition_label": CONDITION_LABELS[condition_id],
                "model": MODEL_FAMILY[condition_id],
                "version_group": VERSION_GROUP[condition_id],
                "row_type": "reference" if condition_id == "human_original" else "tts",
                "n_speakers": n_speakers,
                "n_utterances": sum(int(row["n_utterances"]) for row in group),
                "mean_predicted_mos": f"{mean_value:.12f}",
                "speaker_sd": f"{sd:.12f}",
                "speaker_se": f"{se:.12f}",
                "ci95_low": f"{mean_value - ci_half_width:.12f}",
                "ci95_high": f"{mean_value + ci_half_width:.12f}",
                "ci95_half_width": f"{ci_half_width:.12f}",
            }
        )
    return output_rows


# Compare fine-tuned and zero-shot speaker means within each open-source system.
def run_paired_tests(speaker_means: list[dict[str, object]]) -> list[dict[str, object]]:
    by_model_version_speaker = {
        (row["model"], row["version_group"], row["speaker"]): float(row["mean_predicted_mos"])
        for row in speaker_means
    }
    test_rows: list[dict[str, object]] = []
    p_values: list[float] = []

    for model in PAIR_FAMILIES:
        speakers = sorted(
            speaker
            for family, version, speaker in by_model_version_speaker
            if family == model and version == "zero-shot"
        )
        zero_shot = [by_model_version_speaker[(model, "zero-shot", speaker)] for speaker in speakers]
        fine_tuned = [by_model_version_speaker[(model, "fine-tuned", speaker)] for speaker in speakers]
        differences = [ft - zs for ft, zs in zip(fine_tuned, zero_shot)]
        n = len(differences)
        mean_diff = mean(differences)
        sd_diff = stdev(differences)
        se_diff = sd_diff / math.sqrt(n)
        ci_half_width = t_critical_95(n - 1) * se_diff
        t_value, p_value = paired_ttest(fine_tuned, zero_shot)
        p_values.append(p_value)
        test_rows.append(
            {
                "model": model,
                "n_speakers": n,
                "zero_shot_mean": f"{mean(zero_shot):.12f}",
                "fine_tuned_mean": f"{mean(fine_tuned):.12f}",
                "mean_difference_ft_minus_zs": f"{mean_diff:.12f}",
                "sd_difference": f"{sd_diff:.12f}",
                "se_difference": f"{se_diff:.12f}",
                "ci95_low_difference": f"{mean_diff - ci_half_width:.12f}",
                "ci95_high_difference": f"{mean_diff + ci_half_width:.12f}",
                "t": f"{t_value:.12f}",
                "df": n - 1,
                "p_uncorrected": f"{p_value:.12g}",
                "cohens_dz": f"{mean_diff / sd_diff:.12f}",
            }
        )

    for row, p_holm in zip(test_rows, holm_adjust(p_values)):
        row["p_holm"] = f"{p_holm:.12g}"
        row["significant_holm_0.05"] = str(p_holm < 0.05)
    return test_rows


# Combine condition summaries and paired tests into the final table CSV.
def build_results_table(
    condition_summary: list[dict[str, object]],
    paired_tests: list[dict[str, object]],
) -> list[dict[str, object]]:
    tests_by_model = {row["model"]: row for row in paired_tests}
    table_rows: list[dict[str, object]] = []
    for row in condition_summary:
        test = tests_by_model.get(str(row["model"])) if row["version_group"] == "fine-tuned" else None
        table_rows.append(
            {
                "condition_label": row["condition_label"],
                "condition_id": row["condition_id"],
                "row_type": row["row_type"],
                "n_speakers": row["n_speakers"],
                "n_utterances": row["n_utterances"],
                "mean_predicted_mos": row["mean_predicted_mos"],
                "ci95_low": row["ci95_low"],
                "ci95_high": row["ci95_high"],
                "ft_minus_zs_mean_difference": test["mean_difference_ft_minus_zs"] if test else "",
                "ft_minus_zs_ci95_low": test["ci95_low_difference"] if test else "",
                "ft_minus_zs_ci95_high": test["ci95_high_difference"] if test else "",
                "ft_vs_zs_t": test["t"] if test else "",
                "ft_vs_zs_df": test["df"] if test else "",
                "ft_vs_zs_p_uncorrected": test["p_uncorrected"] if test else "",
                "ft_vs_zs_p_holm": test["p_holm"] if test else "",
                "ft_vs_zs_significant_holm_0.05": test["significant_holm_0.05"] if test else "",
            }
        )
    return table_rows


# Configure matplotlib for non-interactive execution without writing cache files into the repository.
def setup_matplotlib():
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "nisqa_tts_matplotlib_cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


# Add a lightly jittered utterance distribution for one speech condition.
def draw_condition_points(ax, x_position: float, values: list[float], color: str, seed: int) -> None:
    rng = random.Random(seed)
    x_values = [x_position + rng.uniform(-0.07, 0.07) for _ in values]
    ax.scatter(x_values, values, s=5, color=color, alpha=0.20, linewidths=0)


# Draw the dissertation-facing naturalness figure.
def plot_naturalness(
    score_rows: list[dict[str, str]],
    speaker_means: list[dict[str, object]],
    condition_summary: list[dict[str, object]],
) -> None:
    plt = setup_matplotlib()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    score_values: dict[str, list[float]] = defaultdict(list)
    for row in score_rows:
        if row["condition_id"] in PLOT_CONDITIONS:
            score_values[row["condition_id"]].append(float(row["predicted_mos"]))

    summary_by_condition = {row["condition_id"]: row for row in condition_summary}
    family_positions = {"XTTS-v2": 0, "F5-TTS": 1, "Fish Audio": 2, "CosyVoice3": 3, "ElevenLabs": 4}
    offsets = {"zero-shot": -0.18, "fine-tuned": 0.18, "clone": 0.0}
    x_positions = {
        condition: family_positions[MODEL_FAMILY[condition]] + offsets[VERSION_GROUP[condition]]
        for condition in PLOT_CONDITIONS
    }

    human = summary_by_condition["human_original"]
    human_mean = float(human["mean_predicted_mos"])
    human_low = float(human["ci95_low"])
    human_high = float(human["ci95_high"])

    fig, ax = plt.subplots(figsize=(13.0, 7.0))
    ax.axhspan(human_low, human_high, color="#D1D5DB", alpha=0.42, linewidth=0)
    ax.axhline(human_mean, color="#6B7280", linestyle=(0, (5, 4)), linewidth=1.2)

    for index, condition in enumerate(PLOT_CONDITIONS):
        x_position = x_positions[condition]
        values = score_values[condition]
        color = COLORS[condition]
        ax.boxplot(
            values,
            positions=[x_position],
            widths=0.22,
            patch_artist=True,
            showfliers=False,
            boxprops={"facecolor": color, "alpha": 0.22, "edgecolor": "#111111", "linewidth": 0.8},
            medianprops={"color": "#111111", "linewidth": 1.0},
            whiskerprops={"color": "#111111", "linewidth": 0.8, "linestyle": (0, (4, 4))},
            capprops={"color": "#111111", "linewidth": 0.8},
        )
        draw_condition_points(ax, x_position, values, color, seed=20260806 + index)

    for model in PAIR_FAMILIES:
        zero_condition = next(condition for condition in PLOT_CONDITIONS if MODEL_FAMILY[condition] == model and VERSION_GROUP[condition] == "zero-shot")
        fine_condition = next(condition for condition in PLOT_CONDITIONS if MODEL_FAMILY[condition] == model and VERSION_GROUP[condition] == "fine-tuned")
        ax.plot(
            [x_positions[zero_condition], x_positions[fine_condition]],
            [
                float(summary_by_condition[zero_condition]["mean_predicted_mos"]),
                float(summary_by_condition[fine_condition]["mean_predicted_mos"]),
            ],
            color="#374151",
            linewidth=1.8,
            alpha=0.90,
        )

    for condition in PLOT_CONDITIONS:
        x_position = x_positions[condition]
        mean_value = float(summary_by_condition[condition]["mean_predicted_mos"])
        marker = "o" if VERSION_GROUP[condition] == "zero-shot" else "s"
        if VERSION_GROUP[condition] == "clone":
            marker = "^"
        ax.scatter(
            [x_position],
            [mean_value],
            marker=marker,
            s=76,
            facecolors="white",
            edgecolors=COLORS[condition],
            linewidths=1.7,
            zorder=10,
        )

    ax.set_title("Naturalness by Condition", fontsize=18, weight="bold", pad=12)
    ax.set_ylabel("NISQA-TTS predicted MOS", fontsize=16)
    ax.set_xlim(-0.55, 4.55)
    ax.set_ylim(1.0, 5.25)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xticklabels(["XTTS-v2", "F5-TTS", "Fish Audio", "CosyVoice3", "ElevenLabs"], fontsize=15)
    ax.tick_params(axis="y", labelsize=12)
    ax.grid(True, axis="y", color="#D1D5DB", alpha=0.65, linewidth=0.6)
    ax.grid(True, axis="x", color="#E5E7EB", alpha=0.50, linewidth=0.5)
    for spine in ax.spines.values():
        spine.set_linewidth(0.9)
        spine.set_color("#222222")

    from matplotlib.lines import Line2D

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#111111", markeredgewidth=1.2, markersize=7, label="Zero-shot condition mean"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="white", markeredgecolor="#111111", markeredgewidth=1.2, markersize=7, label="Fine-tuned condition mean"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="white", markeredgecolor="#111111", markeredgewidth=1.2, markersize=7, label="Clone condition mean"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#6B7280", markeredgecolor="#6B7280", markersize=5, alpha=0.70, label="Utterance scores"),
        Line2D([0, 1], [0, 0], color="#374151", linewidth=1.8, label="Mean FT-ZS change"),
        Line2D([0, 1], [0, 0], color="#6B7280", linewidth=3.0, linestyle=(0, (5, 4)), label="Human mean +/- 95% CI"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "nisqa_tts_predicted_naturalness_by_condition.png", dpi=300)
    plt.close(fig)


# Regenerate all retained naturalness analysis outputs from sentence-level scores.
def main() -> None:
    rows = read_score_rows()
    validate_scores(rows)
    speaker_means = build_speaker_condition_means(rows)
    condition_summary = summarize_conditions(speaker_means)
    paired_tests = run_paired_tests(speaker_means)
    results_table = build_results_table(condition_summary, paired_tests)

    write_csv(
        RESULTS_DIR / "speaker_condition_means.csv",
        speaker_means,
        ["condition_id", "condition_label", "model", "version_group", "speaker", "n_utterances", "mean_predicted_mos"],
    )
    write_csv(
        RESULTS_DIR / "finetuned_vs_zeroshot_paired_ttests_holm.csv",
        paired_tests,
        [
            "model",
            "n_speakers",
            "zero_shot_mean",
            "fine_tuned_mean",
            "mean_difference_ft_minus_zs",
            "sd_difference",
            "se_difference",
            "ci95_low_difference",
            "ci95_high_difference",
            "t",
            "df",
            "p_uncorrected",
            "cohens_dz",
            "p_holm",
            "significant_holm_0.05",
        ],
    )
    write_csv(
        RESULTS_DIR / "naturalness_results_table.csv",
        results_table,
        [
            "condition_label",
            "condition_id",
            "row_type",
            "n_speakers",
            "n_utterances",
            "mean_predicted_mos",
            "ci95_low",
            "ci95_high",
            "ft_minus_zs_mean_difference",
            "ft_minus_zs_ci95_low",
            "ft_minus_zs_ci95_high",
            "ft_vs_zs_t",
            "ft_vs_zs_df",
            "ft_vs_zs_p_uncorrected",
            "ft_vs_zs_p_holm",
            "ft_vs_zs_significant_holm_0.05",
        ],
    )
    plot_naturalness(rows, speaker_means, condition_summary)
    print(f"wrote {len(speaker_means)} speaker-condition means")
    print(f"wrote {len(paired_tests)} paired tests")
    print(f"wrote {FIGURES_DIR / 'nisqa_tts_predicted_naturalness_by_condition.png'}")


if __name__ == "__main__":
    main()
