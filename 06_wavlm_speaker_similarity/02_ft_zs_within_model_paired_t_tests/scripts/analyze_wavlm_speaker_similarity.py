#!/usr/bin/env python3
"""Analyze WavLM target-speaker similarity for clean stimuli."""

from __future__ import annotations

import csv
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
SCORES = ANALYSIS_ROOT / "analysis_inputs" / "wavlm_utterance_similarity_to_human_centroid.csv"
RESULTS_DIR = ANALYSIS_ROOT / "results"
FIGURES_DIR = ANALYSIS_ROOT / "figures"

CONDITION_ORDER = [
    "human_upper",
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
PLOT_CONDITIONS = CONDITION_ORDER[1:]
CONDITION_LABELS = {
    "human_upper": "Human natural within-speaker reference",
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
    "human_upper": "Human",
    "xtts_v2_zeroshot": "XTTS-v2",
    "xtts_v2_finetune": "XTTS-v2",
    "f5_tts_zeroshot": "F5-TTS",
    "f5_tts_finetune": "F5-TTS",
    "fish_audio_zeroshot": "Fish Audio",
    "fish_audio_finetune": "Fish Audio",
    "cosyvoice3_zeroshot": "CosyVoice3",
    "cosyvoice3_finetune": "CosyVoice3",
    "elevenlabs_clone": "ElevenLabs",
}
VERSION_GROUP = {
    "human_upper": "human_reference",
    "xtts_v2_zeroshot": "zero-shot",
    "xtts_v2_finetune": "fine-tuning",
    "f5_tts_zeroshot": "zero-shot",
    "f5_tts_finetune": "fine-tuning",
    "fish_audio_zeroshot": "zero-shot",
    "fish_audio_finetune": "fine-tuning",
    "cosyvoice3_zeroshot": "zero-shot",
    "cosyvoice3_finetune": "fine-tuning",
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
MARKERS = {
    "zero-shot": "o",
    "fine-tuning": "s",
    "clone": "^",
}


# Read the sentence-level WavLM similarity scores used as the analysis input.
def read_score_rows(path: Path = SCORES) -> list[dict[str, str]]:
    if not path.exists():
        raise SystemExit(f"Missing WavLM similarity score table: {path}")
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


# Run a paired-samples t-test, falling back to the explicit formula if SciPy is unavailable.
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


# Validate the expected clean-stimulus and human-reference design.
def validate_scores(rows: list[dict[str, str]]) -> None:
    conditions = {row["condition_id"] for row in rows}
    if conditions != set(CONDITION_ORDER):
        raise RuntimeError(f"Unexpected condition set: {sorted(conditions)}")
    if len({row["speaker"] for row in rows}) != 10:
        raise RuntimeError("Expected 10 speakers in WavLM similarity scores")

    counts = defaultdict(int)
    for row in rows:
        counts[(row["condition_id"], row["speaker"])] += 1

    for condition_id in PLOT_CONDITIONS:
        speaker_counts = [count for (condition, _), count in counts.items() if condition == condition_id]
        if sorted(speaker_counts) != [80] * 10:
            raise RuntimeError(f"Expected 80 utterances per speaker for {condition_id}")

    reference_counts = [count for (condition, _), count in counts.items() if condition == "human_upper"]
    if sorted(reference_counts) != [120] * 10:
        raise RuntimeError("Expected 120 human-reference utterances per speaker")


# Average the utterance-level scores within each speaker and condition.
def build_speaker_condition_means(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        grouped[(row["condition_id"], row["speaker"])].append(
            float(row["cosine_similarity_to_human_centroid"])
        )

    output_rows: list[dict[str, object]] = []
    for condition_id in CONDITION_ORDER:
        speakers = sorted(speaker for cond, speaker in grouped if cond == condition_id)
        for speaker in speakers:
            values = grouped[(condition_id, speaker)]
            output_rows.append(
                {
                    "condition_id": condition_id,
                    "condition_label": CONDITION_LABELS[condition_id],
                    "model": MODEL_FAMILY[condition_id],
                    "version_group": VERSION_GROUP[condition_id],
                    "row_type": "reference" if condition_id == "human_upper" else "tts",
                    "speaker": speaker,
                    "n_utterances": len(values),
                    "mean_cosine_similarity": f"{mean(values):.12f}",
                }
            )
    return output_rows


# Summarize condition-level similarity from the speaker-level means.
def summarize_conditions(speaker_means: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in speaker_means:
        grouped[str(row["condition_id"])].append(row)

    output_rows: list[dict[str, object]] = []
    for condition_id in CONDITION_ORDER:
        values = [float(row["mean_cosine_similarity"]) for row in grouped[condition_id]]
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
                "row_type": "reference" if condition_id == "human_upper" else "tts",
                "n_speakers": n_speakers,
                "n_utterances": sum(int(row["n_utterances"]) for row in grouped[condition_id]),
                "mean_cosine_similarity": f"{mean_value:.12f}",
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
        (row["model"], row["version_group"], row["speaker"]): float(row["mean_cosine_similarity"])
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
        fine_tuned = [by_model_version_speaker[(model, "fine-tuning", speaker)] for speaker in speakers]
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
                "p_uncorrected": f"{p_value:.12f}",
                "cohens_dz": f"{mean_diff / sd_diff:.12f}" if sd_diff else "",
            }
        )

    for row, adjusted_p in zip(test_rows, holm_adjust(p_values)):
        row["p_holm"] = f"{adjusted_p:.12f}"
        row["significant_holm_0.05"] = adjusted_p < 0.05
    return test_rows


# Merge descriptive rows and paired-test rows into the dissertation-facing table.
def build_results_table(
    condition_summary: list[dict[str, object]],
    paired_tests: list[dict[str, object]],
) -> list[dict[str, object]]:
    tests_by_model = {row["model"]: row for row in paired_tests}
    output_rows: list[dict[str, object]] = []

    for row in condition_summary:
        result = dict(row)
        result["ft_minus_zs_mean_difference"] = ""
        result["ft_minus_zs_ci95"] = ""
        result["ft_vs_zs_t"] = ""
        result["ft_vs_zs_df"] = ""
        result["ft_vs_zs_p_uncorrected"] = ""
        result["ft_vs_zs_p_holm"] = ""
        result["ft_vs_zs_significant_holm_0.05"] = ""

        if row["version_group"] == "fine-tuning" and row["model"] in tests_by_model:
            test = tests_by_model[row["model"]]
            result["ft_minus_zs_mean_difference"] = test["mean_difference_ft_minus_zs"]
            result["ft_minus_zs_ci95"] = (
                f"{float(test['mean_difference_ft_minus_zs']):.4f} "
                f"[{float(test['ci95_low_difference']):.4f}, {float(test['ci95_high_difference']):.4f}]"
            )
            result["ft_vs_zs_t"] = test["t"]
            result["ft_vs_zs_df"] = test["df"]
            result["ft_vs_zs_p_uncorrected"] = test["p_uncorrected"]
            result["ft_vs_zs_p_holm"] = test["p_holm"]
            result["ft_vs_zs_significant_holm_0.05"] = test["significant_holm_0.05"]
        return_value = {
            "condition_label": result.pop("condition_label"),
            **result,
            "mean_ci95": (
                f"{float(row['mean_cosine_similarity']):.3f} "
                f"[{float(row['ci95_low']):.3f}, {float(row['ci95_high']):.3f}]"
            ),
        }
        output_rows.append(return_value)
    return output_rows


# Configure matplotlib for reproducible PNG output.
def setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "legend.frameon": False,
        }
    )
    return plt


# Draw the dissertation-facing WavLM similarity figure as a single PNG.
def plot_similarity_figure(
    rows: list[dict[str, str]],
    condition_summary: list[dict[str, object]],
    out_path: Path,
) -> None:
    plt = setup_matplotlib()
    random.seed(20260816)

    x_positions = {
        "xtts_v2_zeroshot": 0.82,
        "xtts_v2_finetune": 1.18,
        "f5_tts_zeroshot": 1.82,
        "f5_tts_finetune": 2.18,
        "fish_audio_zeroshot": 2.82,
        "fish_audio_finetune": 3.18,
        "cosyvoice3_zeroshot": 3.82,
        "cosyvoice3_finetune": 4.18,
        "elevenlabs_clone": 5.00,
    }
    x_ticks = [1.0, 2.0, 3.0, 4.0, 5.0]
    x_labels = ["XTTS-v2", "F5-TTS", "Fish Audio", "CosyVoice3", "ElevenLabs"]
    values_by_condition: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row["condition_id"] in PLOT_CONDITIONS:
            values_by_condition[row["condition_id"]].append(
                float(row["cosine_similarity_to_human_centroid"])
            )

    summary_by_condition = {row["condition_id"]: row for row in condition_summary}
    human = summary_by_condition["human_upper"]
    human_mean = float(human["mean_cosine_similarity"])
    human_low = float(human["ci95_low"])
    human_high = float(human["ci95_high"])

    fig, ax = plt.subplots(figsize=(9.0, 4.9))
    ax.axhspan(human_low, human_high, color="#D1D5DB", alpha=0.46, zorder=0)
    ax.axhline(human_mean, color="#3F3F3F", linestyle="--", linewidth=1.2, label="Human reference")

    box_values = [values_by_condition[condition] for condition in PLOT_CONDITIONS]
    box_positions = [x_positions[condition] for condition in PLOT_CONDITIONS]
    boxplot = ax.boxplot(
        box_values,
        positions=box_positions,
        widths=0.21,
        patch_artist=True,
        showfliers=False,
        manage_ticks=False,
    )
    for patch, condition in zip(boxplot["boxes"], PLOT_CONDITIONS):
        patch.set_facecolor(COLORS[condition])
        patch.set_alpha(0.20)
        patch.set_edgecolor("#222222")
    for element in ("whiskers", "caps", "medians"):
        for artist in boxplot[element]:
            artist.set_color("#222222")
            artist.set_linewidth(0.8)

    for condition in PLOT_CONDITIONS:
        x_base = x_positions[condition]
        color = COLORS[condition]
        values = values_by_condition[condition]
        xs = [x_base + random.uniform(-0.055, 0.055) for _ in values]
        ax.scatter(xs, values, s=7, color=color, alpha=0.14, linewidth=0, zorder=2)

    for zero_shot, fine_tuned in [
        ("xtts_v2_zeroshot", "xtts_v2_finetune"),
        ("f5_tts_zeroshot", "f5_tts_finetune"),
        ("fish_audio_zeroshot", "fish_audio_finetune"),
        ("cosyvoice3_zeroshot", "cosyvoice3_finetune"),
    ]:
        means = [
            float(summary_by_condition[zero_shot]["mean_cosine_similarity"]),
            float(summary_by_condition[fine_tuned]["mean_cosine_similarity"]),
        ]
        ax.plot(
            [x_positions[zero_shot], x_positions[fine_tuned]],
            means,
            color="#374151",
            linewidth=1.7,
            zorder=3,
        )

    for condition in PLOT_CONDITIONS:
        summary = summary_by_condition[condition]
        x = x_positions[condition]
        y = float(summary["mean_cosine_similarity"])
        lower = y - float(summary["ci95_low"])
        upper = float(summary["ci95_high"]) - y
        version = str(summary["version_group"])
        ax.errorbar(
            x,
            y,
            yerr=[[lower], [upper]],
            fmt=MARKERS[version],
            markersize=7.5,
            markerfacecolor="white",
            markeredgecolor=COLORS[condition],
            markeredgewidth=1.4,
            color=COLORS[condition],
            ecolor="#111111",
            elinewidth=0.95,
            capsize=3,
            zorder=4,
        )

    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("WavLM cosine similarity to human centroid")
    ax.set_xlabel("Speech condition")
    ax.set_ylim(0.76, 1.005)
    ax.set_title("WavLM Target-Speaker Similarity Across Speech Conditions")

    legend_handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", markerfacecolor="white", markeredgecolor="#111111", label="Zero-shot"),
        plt.Line2D([0], [0], marker="s", linestyle="", markerfacecolor="white", markeredgecolor="#111111", label="Fine-tuned"),
        plt.Line2D([0], [0], marker="^", linestyle="", markerfacecolor="white", markeredgecolor="#111111", label="ElevenLabs"),
        plt.Line2D([0], [0], color="#3F3F3F", linestyle="--", label="Human reference"),
    ]
    ax.legend(handles=legend_handles, loc="lower right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


# Run the full speaker-level analysis and write only retained CSV/PNG outputs.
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
        [
            "condition_id",
            "condition_label",
            "model",
            "version_group",
            "row_type",
            "speaker",
            "n_utterances",
            "mean_cosine_similarity",
        ],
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
        RESULTS_DIR / "similarity_results_table.csv",
        results_table,
        [
            "condition_label",
            "condition_id",
            "model",
            "version_group",
            "row_type",
            "n_speakers",
            "n_utterances",
            "mean_cosine_similarity",
            "speaker_sd",
            "speaker_se",
            "ci95_low",
            "ci95_high",
            "ci95_half_width",
            "ft_minus_zs_mean_difference",
            "ft_minus_zs_ci95",
            "ft_vs_zs_t",
            "ft_vs_zs_df",
            "ft_vs_zs_p_uncorrected",
            "ft_vs_zs_p_holm",
            "ft_vs_zs_significant_holm_0.05",
            "mean_ci95",
        ],
    )
    plot_similarity_figure(
        rows,
        condition_summary,
        FIGURES_DIR / "wavlm_target_speaker_similarity_by_condition.png",
    )
    print(f"Wrote WavLM similarity outputs to: {ANALYSIS_ROOT}")


if __name__ == "__main__":
    main()
