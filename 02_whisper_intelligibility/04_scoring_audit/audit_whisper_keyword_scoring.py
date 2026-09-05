#!/usr/bin/env python3
"""Audit the final Whisper keyword-scoring outputs.

This script checks the derived transcription and scoring files against the
design described in the dissertation: 32,000 noisy stimuli, five scored
keywords per stimulus, four SNRs, ten speech conditions, ten talkers, and 80
held-out test sentences.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


EXPECTED_CONDITIONS = {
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
}
EXPECTED_SNRS = {"-6", "-3", "0", "3"}
EXPECTED_MATCH_TYPES = {
    "exact",
    "regular_suffix",
    "joined_adjacent_keywords",
    "incorrect",
}


# Normalize transcript text in the same way as the scoring script.
# The function is repeated locally so the audit script can be run independently.
def normalize_text(text: str) -> str:
    text = (text or "").lower().replace("'", "")
    text = re.sub(r"[-_/]", " ", text)
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# Read a headered CSV into dictionaries while accepting UTF-8 BOMs.
def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# Write a small audit CSV and create the parent directory if needed.
def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# Add one pass/fail row to the audit checklist.
def add_check(
    rows: list[dict[str, str]],
    check_name: str,
    passed: bool,
    observed: str | int | float,
    expected: str | int | float,
    details: str = "",
) -> None:
    rows.append({
        "check": check_name,
        "status": "PASS" if passed else "FAIL",
        "observed": str(observed),
        "expected": str(expected),
        "details": details,
    })


# Return a stable key for one utterance in the 32,000-row design.
def utterance_key(row: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        row["condition_id"],
        row["speaker"],
        row.get("sentence_key", row.get("canonical_sentence_id", "")),
        row["snr_db"],
    )


# Compare floating-point values with enough tolerance for six-decimal CSV fields.
def close_enough(value: str, target: float) -> bool:
    try:
        return abs(float(value) - target) < 1e-6
    except ValueError:
        return False


# Confirm that each sentence-level row agrees with its five keyword slots.
def audit_sentence_keyword_consistency(
    scored_rows: list[dict[str, str]],
    keyword_rows: list[dict[str, str]],
) -> tuple[int, int]:
    keyword_correct_by_row = defaultdict(int)
    keyword_count_by_row = Counter()
    for row in keyword_rows:
        row_index = row["row_index"]
        keyword_count_by_row[row_index] += 1
        keyword_correct_by_row[row_index] += int(row["correct"])

    bad_count_rows = 0
    bad_score_rows = 0
    for row in scored_rows:
        row_index = row["row_index"]
        n_correct = int(row["n_keywords_correct"])
        if keyword_count_by_row[row_index] != 5:
            bad_count_rows += 1
        if keyword_correct_by_row[row_index] != n_correct:
            bad_score_rows += 1
    return bad_count_rows, bad_score_rows


# Build the compact overall audit summary used to document the final scoring.
def build_overall_summary(keyword_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    counts = Counter(row["match_type"] for row in keyword_rows)
    total = sum(counts.values())
    correct = total - counts["incorrect"]
    tolerance = counts["regular_suffix"] + counts["joined_adjacent_keywords"]

    return [
        {"metric": "total_keyword_slots", "value": str(total)},
        {"metric": "correct_keyword_slots", "value": str(correct)},
        {"metric": "incorrect_keyword_slots", "value": str(counts["incorrect"])},
        {"metric": "keyword_correct_rate", "value": f"{correct / total:.6f}"},
        {"metric": "exact_correct_matches", "value": str(counts["exact"])},
        {"metric": "regular_suffix_matches", "value": str(counts["regular_suffix"])},
        {"metric": "joined_adjacent_keyword_matches", "value": str(counts["joined_adjacent_keywords"])},
        {"metric": "exact_prop_among_correct", "value": f"{counts['exact'] / correct:.6f}"},
        {"metric": "tolerance_prop_among_correct", "value": f"{tolerance / correct:.6f}"},
    ]


# Select a balanced 800-utterance CSV for manual or reader inspection.
def build_stratified_review_sample(
    scored_rows: list[dict[str, str]],
    n_per_condition_speaker_snr: int,
    random_seed: int,
) -> list[dict[str, str]]:
    keyword_fields = []
    for pos in range(1, 6):
        keyword_fields.extend([
            f"kw{pos}_keyword",
            f"kw{pos}_correct",
            f"kw{pos}_matched_form",
            f"kw{pos}_match_type",
            f"kw{pos}_accept_forms",
        ])

    groups = defaultdict(list)
    for row in scored_rows:
        groups[(row["condition_id"], row["speaker"], row["snr_db"])].append(row)

    rng = random.Random(random_seed)
    sample_rows = []
    for key in sorted(groups, key=lambda item: (item[0], item[1], float(item[2]))):
        rows = sorted(groups[key], key=lambda row: int(row["row_index"]))
        if len(rows) < n_per_condition_speaker_snr:
            raise SystemExit(
                f"Cannot sample {n_per_condition_speaker_snr} rows from stratum {key}; "
                f"found {len(rows)}"
            )
        selected = rng.sample(rows, n_per_condition_speaker_snr)
        for row in selected:
            sample_rows.append({
                "row_index": row["row_index"],
                "condition_id": row["condition_id"],
                "model": row["model"],
                "version": row["version"],
                "speaker": row["speaker"],
                "snr_db": row["snr_db"],
                "canonical_sentence_id": row["canonical_sentence_id"],
                "reference_transcript": row["reference_transcript"],
                "asr_text": row["asr_text"],
                "asr_normalized": row["asr_normalized"],
                "n_keywords_correct": row["n_keywords_correct"],
                "keyword_correct_rate": row["keyword_correct_rate"],
                "audio_path": row["audio_path"],
            })
            for field in keyword_fields:
                sample_rows[-1][field] = row[field]
    return sample_rows


# Run all scoring audits and write CSV-only quality-check outputs.
def audit_outputs(
    transcriptions_path: Path,
    scored_path: Path,
    keyword_path: Path,
    answer_sheet_path: Path,
    quality_dir: Path,
    n_review_sample_per_condition_speaker_snr: int,
    review_sample_seed: int,
) -> None:
    transcriptions = read_csv(transcriptions_path)
    scored_rows = read_csv(scored_path)
    keyword_rows = read_csv(keyword_path)
    answer_rows = read_csv(answer_sheet_path)

    checks = []
    # Row-count checks confirm that no condition, SNR, speaker, or sentence was
    # dropped between transcription, scoring, and keyword-level expansion.
    add_check(checks, "transcription_row_count", len(transcriptions) == 32000, len(transcriptions), 32000)
    add_check(checks, "scored_sentence_row_count", len(scored_rows) == 32000, len(scored_rows), 32000)
    add_check(checks, "keyword_slot_row_count", len(keyword_rows) == 160000, len(keyword_rows), 160000)
    add_check(checks, "answer_sheet_row_count", len(answer_rows) == 80, len(answer_rows), 80)

    transcription_status = Counter(row.get("status", "") for row in transcriptions)
    add_check(
        checks,
        "all_transcriptions_completed",
        transcription_status == {"ok": 32000},
        dict(transcription_status),
        "{'ok': 32000}",
    )

    conditions = {row["condition_id"] for row in scored_rows}
    snrs = {row["snr_db"] for row in scored_rows}
    speakers = {row["speaker"] for row in scored_rows}
    sentences = {row["canonical_sentence_id"] for row in scored_rows}
    add_check(checks, "condition_set", conditions == EXPECTED_CONDITIONS, sorted(conditions), sorted(EXPECTED_CONDITIONS))
    add_check(checks, "snr_set", snrs == EXPECTED_SNRS, sorted(snrs, key=float), sorted(EXPECTED_SNRS, key=float))
    add_check(checks, "speaker_count", len(speakers) == 10, len(speakers), 10)
    add_check(checks, "test_sentence_count", len(sentences) == 80, len(sentences), 80)

    condition_counts = Counter(row["condition_id"] for row in scored_rows)
    add_check(
        checks,
        "rows_per_condition",
        all(condition_counts[c] == 3200 for c in EXPECTED_CONDITIONS),
        dict(sorted(condition_counts.items())),
        "3,200 rows per condition",
    )
    condition_snr_counts = Counter((row["condition_id"], row["snr_db"]) for row in scored_rows)
    add_check(
        checks,
        "rows_per_condition_snr",
        all(count == 800 for count in condition_snr_counts.values()) and len(condition_snr_counts) == 40,
        f"{len(condition_snr_counts)} strata; min={min(condition_snr_counts.values())}; max={max(condition_snr_counts.values())}",
        "40 strata; 800 rows per stratum",
    )

    bad_normalized = sum(row["asr_normalized"] != normalize_text(row["asr_text"]) for row in scored_rows)
    add_check(checks, "normalized_text_reproducible", bad_normalized == 0, bad_normalized, 0)

    # Sentence KCR must always equal the number of correct keyword slots divided
    # by five. This catches accidental edits to either score representation.
    bad_kcr_rows = 0
    for row in scored_rows:
        n_correct = int(row["n_keywords_correct"])
        if not close_enough(row["keyword_correct_rate"], n_correct / 5):
            bad_kcr_rows += 1
    add_check(checks, "sentence_kcr_matches_keyword_count", bad_kcr_rows == 0, bad_kcr_rows, 0)

    bad_keyword_counts, bad_sentence_scores = audit_sentence_keyword_consistency(scored_rows, keyword_rows)
    add_check(checks, "five_keyword_slots_per_sentence_row", bad_keyword_counts == 0, bad_keyword_counts, 0)
    add_check(checks, "keyword_level_scores_match_sentence_totals", bad_sentence_scores == 0, bad_sentence_scores, 0)

    match_types = {row["match_type"] for row in keyword_rows}
    add_check(checks, "allowed_match_types_only", match_types == EXPECTED_MATCH_TYPES, sorted(match_types), sorted(EXPECTED_MATCH_TYPES))

    # The transcription and scored files should cover exactly the same utterance
    # keys, regardless of row order.
    transcription_keys = {utterance_key(row) for row in transcriptions}
    scored_keys = {utterance_key(row) for row in scored_rows}
    add_check(
        checks,
        "transcription_and_scored_keys_match",
        transcription_keys == scored_keys,
        f"transcriptions={len(transcription_keys)}; scored={len(scored_keys)}",
        "same 32,000 utterance keys",
    )

    summary_rows = build_overall_summary(keyword_rows)
    sample_rows = build_stratified_review_sample(
        scored_rows,
        n_review_sample_per_condition_speaker_snr,
        review_sample_seed,
    )

    write_csv(quality_dir / "scoring_audit_checks.csv", checks, ["check", "status", "observed", "expected", "details"])
    write_csv(quality_dir / "scoring_audit_summary.csv", summary_rows, ["metric", "value"])
    write_csv(quality_dir / "stratified_review_sample_800.csv", sample_rows)

    failed = [row for row in checks if row["status"] != "PASS"]
    print(f"Audit checks: {len(checks)}")
    print(f"Failed checks: {len(failed)}")
    print(f"Wrote {quality_dir / 'scoring_audit_checks.csv'}")
    print(f"Wrote {quality_dir / 'scoring_audit_summary.csv'}")
    print(f"Wrote {quality_dir / 'stratified_review_sample_800.csv'}")
    if failed:
        raise SystemExit("One or more scoring audit checks failed.")


# Command-line entrypoint for the final Whisper scoring audit.
def main() -> None:
    stage_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transcriptions",
        default=stage_root / "05_data_analysis" / "analysis_inputs" / "whisper_large_v3_transcriptions_32000.csv",
        type=Path,
    )
    parser.add_argument(
        "--scored",
        default=stage_root / "05_data_analysis" / "analysis_inputs" / "whisper_large_v3_keyword_intelligibility_scored.csv",
        type=Path,
    )
    parser.add_argument(
        "--keyword-level",
        default=stage_root / "03_keyword_scoring" / "outputs" / "whisper_large_v3_keyword_level_matches.csv",
        type=Path,
    )
    parser.add_argument("--answer-sheet", default=stage_root / "05_data_analysis" / "analysis_inputs" / "keyword_answer_sheet.csv", type=Path)
    parser.add_argument("--quality-dir", default=stage_root / "04_scoring_audit" / "outputs", type=Path)
    parser.add_argument("--review-sample-per-condition-speaker-snr", default=2, type=int)
    parser.add_argument("--review-sample-seed", default=20260523, type=int)
    args = parser.parse_args()

    audit_outputs(
        transcriptions_path=args.transcriptions.expanduser(),
        scored_path=args.scored.expanduser(),
        keyword_path=args.keyword_level.expanduser(),
        answer_sheet_path=args.answer_sheet.expanduser(),
        quality_dir=args.quality_dir.expanduser(),
        n_review_sample_per_condition_speaker_snr=args.review_sample_per_condition_speaker_snr,
        review_sample_seed=args.review_sample_seed,
    )


if __name__ == "__main__":
    main()
