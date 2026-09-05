#!/usr/bin/env python3
"""Select low-NISQA utterances for naturalness quality-control audition."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path


STAGE_ROOT = Path(__file__).resolve().parents[1]
SCORES = STAGE_ROOT / "03_ft_zs_within_model_paired_t_tests" / "analysis_inputs" / "nisqa_tts_file_scores.csv"
OUTPUT = STAGE_ROOT / "02_quality_control" / "low_nisqa_quality_check_items.csv"
LOWEST_FRACTION = 0.20
OPEN_SOURCE_CONDITIONS = [
    "xtts_v2_zeroshot",
    "xtts_v2_finetune",
    "f5_tts_zeroshot",
    "f5_tts_finetune",
    "fish_audio_zeroshot",
    "fish_audio_finetune",
    "cosyvoice3_zeroshot",
    "cosyvoice3_finetune",
]
OUTPUT_COLUMNS = [
    "condition_id",
    "speaker",
    "sentence_key",
    "transcript",
    "predicted_mos",
    "rank_within_condition_lowest_first",
    "selection_rule",
    "major_failure_detected",
    "audition_notes",
    "clean_audio_path",
]


# Read the sentence-level NISQA-TTS score table used by the naturalness analysis.
def read_score_rows(path: Path = SCORES) -> list[dict[str, str]]:
    if not path.exists():
        raise SystemExit(f"Missing NISQA-TTS score table: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


# Write the quality-control selection with a compact, stable public column order.
def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# Select the lowest-scoring fraction independently within each cloned condition.
def select_low_score_items(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["condition_id"] in OPEN_SOURCE_CONDITIONS:
            grouped[row["condition_id"]].append(row)

    selected: list[dict[str, object]] = []
    for condition in OPEN_SOURCE_CONDITIONS:
        group = sorted(
            grouped[condition],
            key=lambda row: (float(row["predicted_mos"]), row["speaker"], row["sentence_key"]),
        )
        if len(group) != 800:
            raise RuntimeError(f"Expected 800 rows for {condition}, found {len(group)}")

        n_select = int(math.ceil(len(group) * LOWEST_FRACTION))
        for rank, row in enumerate(group[:n_select], start=1):
            # The compact CSV keeps only fields needed to identify, audition,
            # and document each selected item. The model family and adaptation
            # version are encoded once in condition_id.
            selected.append(
                {
                    "condition_id": row["condition_id"],
                    "speaker": row["speaker"],
                    "sentence_key": row["sentence_key"],
                    "transcript": row["transcript"],
                    "predicted_mos": row["predicted_mos"],
                    "rank_within_condition_lowest_first": rank,
                    "selection_rule": "lowest_20_percent_within_condition",
                    "major_failure_detected": "False",
                    "audition_notes": "",
                    "clean_audio_path": row["clean_audio_path"],
                }
            )
    return selected


# Rebuild the quality-control CSV and report the per-condition selection counts.
def main() -> None:
    rows = read_score_rows()
    selected = select_low_score_items(rows)
    write_csv(OUTPUT, selected, OUTPUT_COLUMNS)
    print(f"wrote {len(selected)} quality-control rows to {OUTPUT}")


if __name__ == "__main__":
    main()
