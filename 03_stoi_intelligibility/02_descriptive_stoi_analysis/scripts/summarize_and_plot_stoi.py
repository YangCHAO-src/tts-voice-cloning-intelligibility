#!/usr/bin/env python3
"""Summarize and plot the retained four-SNR STOI results."""

from __future__ import annotations

import csv
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev


ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
STAGE_ROOT = ANALYSIS_ROOT.parent
SCORES = ANALYSIS_ROOT / "analysis_inputs" / "stoi_scores_4snr.csv"
SUMMARY_DIR = ANALYSIS_ROOT / "summaries"
FIGURE_DIR = ANALYSIS_ROOT / "figures"

TARGET_SNRS = [-6, -3, 0, 3]
CONDITION_ORDER = [
    "human_original",
    "xtts_v2_finetune",
    "xtts_v2_zeroshot",
    "f5_tts_finetune",
    "f5_tts_zeroshot",
    "fish_audio_finetune",
    "fish_audio_zeroshot",
    "cosyvoice3_finetune",
    "cosyvoice3_zeroshot",
    "elevenlabs_clone",
]
LEGEND_ORDER = [
    "human_original",
    "elevenlabs_clone",
    "xtts_v2_zeroshot",
    "xtts_v2_finetune",
    "f5_tts_zeroshot",
    "f5_tts_finetune",
    "fish_audio_zeroshot",
    "fish_audio_finetune",
    "cosyvoice3_zeroshot",
    "cosyvoice3_finetune",
]
DISPLAY_LABELS = {
    "human_original": "Human original",
    "xtts_v2_finetune": "XTTS-v2 fine-tuned",
    "xtts_v2_zeroshot": "XTTS-v2 zero-shot",
    "f5_tts_finetune": "F5-TTS fine-tuned",
    "f5_tts_zeroshot": "F5-TTS zero-shot",
    "fish_audio_finetune": "Fish Audio fine-tuned",
    "fish_audio_zeroshot": "Fish Audio zero-shot",
    "cosyvoice3_finetune": "CosyVoice3 fine-tuned",
    "cosyvoice3_zeroshot": "CosyVoice3 zero-shot",
    "elevenlabs_clone": "ElevenLabs clone",
}
COLORS = {
    "human_original": "#3F3F3F",
    "xtts_v2_finetune": "#0072B2",
    "xtts_v2_zeroshot": "#56B4E9",
    "f5_tts_finetune": "#D62728",
    "f5_tts_zeroshot": "#FF7F7F",
    "fish_audio_finetune": "#009E73",
    "fish_audio_zeroshot": "#66C2A5",
    "cosyvoice3_finetune": "#8E44AD",
    "cosyvoice3_zeroshot": "#B784D7",
    "elevenlabs_clone": "#F0A202",
}
MARKERS = {
    "human_original": "o",
    "xtts_v2_finetune": "s",
    "xtts_v2_zeroshot": "s",
    "f5_tts_finetune": "^",
    "f5_tts_zeroshot": "^",
    "fish_audio_finetune": "D",
    "fish_audio_zeroshot": "D",
    "cosyvoice3_finetune": "P",
    "cosyvoice3_zeroshot": "P",
    "elevenlabs_clone": "X",
}


# Read the sentence-level STOI scores produced by the STOI computation step.
def read_score_rows(path: Path = SCORES) -> list[dict[str, str]]:
    if not path.exists():
        raise SystemExit(f"Missing STOI score table: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


# Write a CSV table with an explicit and reproducible column order.
def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# Use a t critical value for 95% CIs and fall back to the normal approximation if needed.
def t_multiplier(n: int, confidence: float = 0.95) -> float:
    if n <= 1:
        return 0.0
    try:
        from scipy.stats import t

        return float(t.ppf(0.5 + confidence / 2.0, n - 1))
    except Exception:  # noqa: BLE001
        return 1.96


# Convert a raw SNR value to the integer labels used in the experimental design.
def normalize_snr(value: str | int | float) -> int:
    return int(round(float(value)))


# Format SNR labels without a plus sign for 0 dB.
def format_snr_label(snr_db: int) -> str:
    return f"{snr_db:+d}" if snr_db > 0 else str(snr_db)


# Summarize sentence-level STOI values by speech condition and SNR.
def summarize_by_condition_snr(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["condition_id"], normalize_snr(row["snr_db"]))].append(row)

    summary_rows: list[dict[str, object]] = []
    for condition in CONDITION_ORDER:
        for snr_db in TARGET_SNRS:
            group = grouped.get((condition, snr_db), [])
            if not group:
                raise RuntimeError(f"Missing STOI rows for {condition} at {snr_db} dB")
            values = [float(row["stoi"]) for row in group]
            n = len(values)
            sd = stdev(values) if n > 1 else 0.0
            sem = sd / math.sqrt(n) if n > 1 else 0.0
            ci_half_width = t_multiplier(n) * sem
            first = group[0]
            mean_value = mean(values)
            summary_rows.append(
                {
                    "condition_id": condition,
                    "condition_label": DISPLAY_LABELS[condition],
                    "model": first["model"],
                    "version": first["version"],
                    "snr_db": snr_db,
                    "snr_label": format_snr_label(snr_db),
                    "n_utterances": n,
                    "mean_stoi": f"{mean_value:.6f}",
                    "sd_stoi": f"{sd:.6f}",
                    "sem_stoi": f"{sem:.6f}",
                    "ci95_half_width": f"{ci_half_width:.6f}",
                    "ci95_low": f"{mean_value - ci_half_width:.6f}",
                    "ci95_high": f"{mean_value + ci_half_width:.6f}",
                    "median_stoi": f"{median(values):.6f}",
                    "min_utterance_stoi": f"{min(values):.6f}",
                    "max_utterance_stoi": f"{max(values):.6f}",
                }
            )
    return summary_rows


# Build the dissertation range table from the condition-by-SNR means.
def summarize_ranges(summary_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    rows_by_snr: dict[int, list[dict[str, object]]] = defaultdict(list)
    for row in summary_rows:
        rows_by_snr[int(row["snr_db"])].append(row)

    range_rows: list[dict[str, object]] = []
    for snr_db in TARGET_SNRS:
        group = rows_by_snr[snr_db]
        lowest = min(group, key=lambda row: float(row["mean_stoi"]))
        highest = max(group, key=lambda row: float(row["mean_stoi"]))
        range_rows.append(
            {
                "snr_db": snr_db,
                "snr_label": format_snr_label(snr_db),
                "lowest_condition_id": lowest["condition_id"],
                "lowest_condition_label": lowest["condition_label"],
                "lowest_mean_stoi": f"{float(lowest['mean_stoi']):.6f}",
                "highest_condition_id": highest["condition_id"],
                "highest_condition_label": highest["condition_label"],
                "highest_mean_stoi": f"{float(highest['mean_stoi']):.6f}",
                "range_stoi": f"{float(highest['mean_stoi']) - float(lowest['mean_stoi']):.6f}",
            }
        )
    return range_rows


# Validate that the retained STOI table still matches the final 10-by-10-by-80-by-4 design.
def validate_scores(rows: list[dict[str, str]]) -> None:
    expected_rows = 10 * 10 * 80 * 4
    conditions = {row["condition_id"] for row in rows}
    speakers = {row["speaker"] for row in rows}
    snrs = {normalize_snr(row["snr_db"]) for row in rows}
    condition_speaker_sentences = {
        (row["condition_id"], row["speaker"], row["sentence_key"]) for row in rows
    }
    if len(rows) != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} STOI rows, found {len(rows)}")
    if conditions != set(CONDITION_ORDER):
        raise RuntimeError(f"Unexpected condition IDs: {sorted(conditions)}")
    if len(speakers) != 10:
        raise RuntimeError(f"Expected 10 speakers, found {len(speakers)}")
    if sorted(snrs) != TARGET_SNRS:
        raise RuntimeError(f"Unexpected SNR set: {sorted(snrs)}")
    if len(condition_speaker_sentences) != 10 * 10 * 80:
        raise RuntimeError("Unexpected condition/speaker/sentence balance")


# Configure matplotlib for non-interactive script execution.
def setup_matplotlib():
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stoi_matplotlib_cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


# Draw the retained line plot with mean STOI and 95% confidence intervals.
def plot_stoi_by_condition_and_snr(summary_rows: list[dict[str, object]]) -> None:
    plt = setup_matplotlib()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        (str(row["condition_id"]), int(row["snr_db"])): row
        for row in summary_rows
    }

    fig, ax = plt.subplots(figsize=(26.0, 12.4))
    fig.subplots_adjust(left=0.065, right=0.740, top=0.970, bottom=0.130)
    handle_by_condition = {}

    for condition in CONDITION_ORDER:
        means = [float(summary[(condition, snr)]["mean_stoi"]) for snr in TARGET_SNRS]
        ci = [float(summary[(condition, snr)]["ci95_half_width"]) for snr in TARGET_SNRS]
        linestyle = "-" if condition.endswith("finetune") or condition in {"human_original", "elevenlabs_clone"} else "--"
        linewidth = 4.0 if condition == "human_original" else 3.25
        line = ax.errorbar(
            TARGET_SNRS,
            means,
            yerr=ci,
            label=DISPLAY_LABELS[condition],
            color=COLORS[condition],
            marker=MARKERS[condition],
            linestyle=linestyle,
            linewidth=linewidth,
            markersize=10.0,
            elinewidth=1.4,
            capsize=4.4,
            capthick=1.35,
        )
        handle_by_condition[condition] = line

    values = [float(row["mean_stoi"]) for row in summary_rows]
    ci_values = [float(row["ci95_half_width"]) for row in summary_rows]
    y_min = max(0.0, math.floor((min(v - c for v, c in zip(values, ci_values)) - 0.02) * 20) / 20)
    y_max = min(1.0, math.ceil((max(v + c for v, c in zip(values, ci_values)) + 0.02) * 20) / 20)

    ax.set_xlabel("SNR (dB)", fontsize=27)
    ax.set_ylabel("STOI score", fontsize=27)
    ax.set_xticks(TARGET_SNRS)
    ax.set_ylim(y_min, y_max)
    ax.set_yticks([round(y_min + 0.05 * i, 3) for i in range(int(round((y_max - y_min) / 0.05)) + 1)])
    ax.tick_params(axis="both", labelsize=24, width=1.7, length=8)
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.6)
    for spine in ax.spines.values():
        spine.set_linewidth(1.4)
    ax.legend(
        [handle_by_condition[condition] for condition in LEGEND_ORDER],
        [DISPLAY_LABELS[condition] for condition in LEGEND_ORDER],
        loc="center left",
        bbox_to_anchor=(1.025, 0.5),
        ncol=1,
        frameon=False,
        fontsize=21,
        handlelength=2.8,
        handletextpad=0.55,
        labelspacing=1.0,
        borderaxespad=0.0,
    )

    fig.savefig(FIGURE_DIR / "stoi_by_speech_condition_and_snr.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# Regenerate the retained CSV summaries and PNG figure from the sentence-level scores.
def main() -> None:
    rows = read_score_rows()
    validate_scores(rows)
    summary_rows = summarize_by_condition_snr(rows)
    range_rows = summarize_ranges(summary_rows)

    write_csv(
        SUMMARY_DIR / "summary_by_condition_snr.csv",
        summary_rows,
        [
            "condition_id",
            "condition_label",
            "model",
            "version",
            "snr_db",
            "snr_label",
            "n_utterances",
            "mean_stoi",
            "sd_stoi",
            "sem_stoi",
            "ci95_half_width",
            "ci95_low",
            "ci95_high",
            "median_stoi",
            "min_utterance_stoi",
            "max_utterance_stoi",
        ],
    )
    write_csv(
        SUMMARY_DIR / "stoi_range_by_snr.csv",
        range_rows,
        [
            "snr_db",
            "snr_label",
            "lowest_condition_id",
            "lowest_condition_label",
            "lowest_mean_stoi",
            "highest_condition_id",
            "highest_condition_label",
            "highest_mean_stoi",
            "range_stoi",
        ],
    )
    plot_stoi_by_condition_and_snr(summary_rows)
    print(f"wrote {len(summary_rows)} condition/SNR summary rows")
    print(f"wrote {len(range_rows)} SNR range rows")
    print(f"wrote {FIGURE_DIR / 'stoi_by_speech_condition_and_snr.png'}")


if __name__ == "__main__":
    main()
