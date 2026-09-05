#!/usr/bin/env python3
"""Plot descriptive Whisper keyword-correct rates by condition and SNR."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt


ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ANALYSIS_ROOT / "summaries" / "summary_by_condition_snr.csv"
PLOTS_DIR = ANALYSIS_ROOT / "figures"

# Conditions are ordered to match the experimental design rather than the
# default alphabetical order used by Python dictionaries or CSV readers.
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

# The legend order places the human-original reference and ElevenLabs benchmark
# before the paired zero-shot and fine-tuned open-source systems.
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


# Load the condition-by-SNR summary written by the keyword scoring step.
def read_rows():
    with SUMMARY.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# Draw the main all-condition line plot used for descriptive inspection.
def plot_lines(data, output_stem, y_limits=(0.2, 1.0), y_tick_step=0.05):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    snrs = [-6, -3, 0, 3]
    fig, ax = plt.subplots(figsize=(26.0, 12.4))
    fig.subplots_adjust(left=0.065, right=0.740, top=0.970, bottom=0.130)
    handle_by_condition = {}

    for condition in CONDITION_ORDER:
        linestyle = "-" if condition.endswith("finetune") or condition in {"human_original", "elevenlabs_clone"} else "--"
        linewidth = 4.0 if condition == "human_original" else 3.25
        # Fine-tuned, human-original, and ElevenLabs conditions use solid
        # lines; zero-shot conditions use dashed lines for quick visual grouping.
        line = ax.plot(
            snrs,
            [data[condition][snr] for snr in snrs],
            label=DISPLAY_LABELS[condition],
            color=COLORS[condition],
            marker=MARKERS[condition],
            linewidth=linewidth,
            linestyle=linestyle,
            markersize=10.0,
        )[0]
        handle_by_condition[condition] = line

    ax.set_xlabel("SNR (dB)", fontsize=27)
    ax.set_ylabel("Keyword-correct rate (KCR)", fontsize=27)
    ax.set_xticks(snrs)
    ax.set_ylim(*y_limits)
    tick_count = round((y_limits[1] - y_limits[0]) / y_tick_step)
    ax.set_yticks([y_limits[0] + i * y_tick_step for i in range(tick_count + 1)])
    ax.tick_params(axis="both", labelsize=24, width=1.7, length=8)
    ax.grid(True, axis="y", alpha=0.25)
    ax.spines["top"].set_linewidth(1.4)
    ax.spines["right"].set_linewidth(1.4)
    ax.spines["bottom"].set_linewidth(1.4)
    ax.spines["left"].set_linewidth(1.4)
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

    fig.savefig(PLOTS_DIR / f"{output_stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# Draw a compact condition-by-SNR heatmap from the same summary table.
def plot_heatmap(data):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    snrs = [-6, -3, 0, 3]
    matrix = [[data[condition][snr] for snr in snrs] for condition in CONDITION_ORDER]
    fig, ax = plt.subplots(figsize=(7.8, 6.2), constrained_layout=True)
    image = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_title("Whisper keyword-correct rate by condition and SNR")
    ax.set_xticks(range(len(snrs)), [f"{snr:+d}" for snr in snrs])
    ax.set_xlabel("SNR (dB)")
    ax.set_yticks(range(len(CONDITION_ORDER)), [DISPLAY_LABELS[c] for c in CONDITION_ORDER])

    for y, row in enumerate(matrix):
        for x, value in enumerate(row):
            text_color = "white" if value < 0.55 else "black"
            ax.text(x, y, f"{value:.3f}", ha="center", va="center", fontsize=8.5, color=text_color)

    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label("Keyword correct rate")
    fig.savefig(PLOTS_DIR / "whisper_large_v3_keyword_intelligibility_heatmap_condition_snr.png", dpi=300)
    plt.close(fig)


# Assemble the summary matrix and regenerate the retained descriptive figures.
def main():
    rows = read_rows()
    data = {condition: {} for condition in CONDITION_ORDER}
    for row in rows:
        condition = row["condition_id"]
        if condition not in data:
            continue
        data[condition][int(float(row["snr_db"]))] = float(row["mean_keyword_correct_rate"])

    missing = [
        (condition, snr)
        for condition in CONDITION_ORDER
        for snr in [-6, -3, 0, 3]
        if snr not in data[condition]
    ]
    if missing:
        raise SystemExit(f"Missing condition/SNR cells: {missing}")

    plot_lines(
        data,
        output_stem="whisper_large_v3_keyword_intelligibility_by_snr_all_conditions",
        y_limits=(0.2, 1.0),
        y_tick_step=0.1,
    )
    plot_heatmap(data)

    print("wrote", PLOTS_DIR / "whisper_large_v3_keyword_intelligibility_by_snr_all_conditions.png")
    print("wrote", PLOTS_DIR / "whisper_large_v3_keyword_intelligibility_heatmap_condition_snr.png")


if __name__ == "__main__":
    main()
