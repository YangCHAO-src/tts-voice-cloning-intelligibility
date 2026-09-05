#!/usr/bin/env python3
"""Compute classical STOI values for the final four-SNR noisy stimulus set.

The script reads clean and noisy manifests from the downloaded stimuli dataset.
Each noisy utterance is paired with the clean file from the same speech
condition, speaker, and sentence before STOI is computed.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import wave
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly


STAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = STAGE_ROOT / "02_descriptive_stoi_analysis" / "analysis_inputs" / "stoi_scores_4snr.csv"

TARGET_SNRS = [-6, -3, 0, 3]
EXPECTED_CONDITIONS = 10
EXPECTED_SPEAKERS = 10
EXPECTED_SENTENCES = 80
EXPECTED_ROWS = EXPECTED_CONDITIONS * EXPECTED_SPEAKERS * EXPECTED_SENTENCES * len(TARGET_SNRS)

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

OUTPUT_FIELDS = [
    "condition_id",
    "condition_label",
    "model",
    "version",
    "speaker",
    "aru_list",
    "aru_sentence",
    "sentence_key",
    "source_sentence_key",
    "transcript",
    "snr_db",
    "snr_label",
    "stoi",
    "extended_stoi",
    "sample_rate",
    "duration_sec",
    "length_mismatch_samples_clean_minus_noisy",
    "clean_audio_path",
    "noisy_audio_path",
]


# Parse command-line options and keep dataset-specific paths outside the script.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Local root of the downloaded stimuli dataset.",
    )
    parser.add_argument(
        "--clean-manifest",
        type=Path,
        default=None,
        help="Clean-stimulus manifest. Defaults to <dataset-root>/manifests/clean_stimuli_manifest.csv.",
    )
    parser.add_argument(
        "--noisy-manifest",
        type=Path,
        default=None,
        help="Noisy-stimulus manifest. Defaults to <dataset-root>/manifests/noisy_ssn_4snr_manifest.csv.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--target-sr", type=int, default=22050)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--max-length-mismatch-ms", type=float, default=20.0)
    parser.add_argument("--limit", type=int, default=0, help="Optional smoke-test limit on noisy rows.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


# Convert an SNR value from the manifests to the integer labels used in the design.
def normalize_snr(value: str | int | float) -> int:
    return int(round(float(value)))


# Format SNR labels without introducing a plus sign for 0 dB.
def format_snr_label(snr_db: int) -> str:
    return f"{snr_db:+d}" if snr_db > 0 else str(snr_db)


# Resolve a manifest path relative to the dataset root while still accepting absolute paths.
def resolve_dataset_path(dataset_root: Path, dataset_path: str) -> Path:
    path = Path(dataset_path)
    if path.is_absolute():
        return path
    return dataset_root / path


# Load a CSV manifest into a list of dictionaries with UTF-8 BOM handling.
def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


# Write dictionaries to CSV with stable column order.
def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# Read PCM WAV samples as mono float64 values in the range used by pystoi.
def read_wav_float(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        sample_width = wav.getsampwidth()
        frames = wav.getnframes()
        raw = wav.readframes(frames)

    if sample_width == 1:
        samples = np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
        samples = (samples - 128.0) / 128.0
    elif sample_width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sample_width == 3:
        packed = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            packed[:, 0].astype(np.int32)
            | (packed[:, 1].astype(np.int32) << 8)
            | (packed[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        samples = signed.astype(np.float64) / 8388608.0
    elif sample_width == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, sample_rate


# Resample only when a file differs from the selected STOI sampling rate.
def resample_if_needed(samples: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    if source_sr == target_sr:
        return samples
    gcd = math.gcd(int(source_sr), int(target_sr))
    return resample_poly(samples, target_sr // gcd, source_sr // gcd).astype(np.float64, copy=False)


# Trim tiny clean/noisy duration differences introduced by file encoding.
def align_lengths(
    clean: np.ndarray,
    noisy: np.ndarray,
    sample_rate: int,
    max_mismatch_ms: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    mismatch = int(clean.size - noisy.size)
    if mismatch == 0:
        return clean, noisy, 0

    max_mismatch_samples = int(round(sample_rate * max_mismatch_ms / 1000.0))
    if abs(mismatch) > max_mismatch_samples:
        raise ValueError(
            f"Length mismatch too large: clean={clean.size}, noisy={noisy.size}, mismatch={mismatch}"
        )

    shared = min(clean.size, noisy.size)
    return clean[:shared], noisy[:shared], mismatch


# Build a lookup table from condition, speaker, and sentence to clean manifest rows.
def build_clean_index(clean_rows: list[dict[str, str]]) -> dict[tuple[str, str, str], dict[str, str]]:
    index: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in clean_rows:
        key = (row["condition_id"], row["speaker"], row["aru_sentence_key"])
        index[key] = row
    return index


# Convert manifest rows into STOI work items with paired clean/noisy file paths.
def build_tasks(args: argparse.Namespace) -> list[dict[str, object]]:
    clean_manifest = args.clean_manifest or args.dataset_root / "manifests" / "clean_stimuli_manifest.csv"
    noisy_manifest = args.noisy_manifest or args.dataset_root / "manifests" / "noisy_ssn_4snr_manifest.csv"

    if not clean_manifest.exists():
        raise SystemExit(f"Clean manifest does not exist: {clean_manifest}")
    if not noisy_manifest.exists():
        raise SystemExit(f"Noisy manifest does not exist: {noisy_manifest}")

    clean_index = build_clean_index(read_csv_rows(clean_manifest))
    noisy_rows = read_csv_rows(noisy_manifest)
    tasks: list[dict[str, object]] = []

    for noisy_row in noisy_rows:
        snr_db = normalize_snr(noisy_row["snr_db"])
        if snr_db not in TARGET_SNRS:
            continue

        key = (noisy_row["condition_id"], noisy_row["speaker"], noisy_row["aru_sentence_key"])
        clean_row = clean_index.get(key)
        if clean_row is None:
            raise RuntimeError(f"Missing clean reference for {key}")

        tasks.append(
            {
                "condition_id": noisy_row["condition_id"],
                "condition_label": noisy_row["condition_label"],
                "model": noisy_row["model"],
                "version": noisy_row["version"],
                "speaker": noisy_row["speaker"],
                "aru_list": noisy_row["aru_list"],
                "aru_sentence": noisy_row["aru_sentence"],
                "sentence_key": noisy_row["aru_sentence_key"],
                "source_sentence_key": noisy_row["source_sentence_key"],
                "transcript": noisy_row["transcript"],
                "snr_db": snr_db,
                "snr_label": format_snr_label(snr_db),
                "sample_rate": args.target_sr,
                "clean_audio_path": clean_row["dataset_path"],
                "noisy_audio_path": noisy_row["dataset_path"],
                "clean_resolved_path": resolve_dataset_path(args.dataset_root, clean_row["dataset_path"]),
                "noisy_resolved_path": resolve_dataset_path(args.dataset_root, noisy_row["dataset_path"]),
                "target_sr": args.target_sr,
                "max_length_mismatch_ms": args.max_length_mismatch_ms,
            }
        )

    if args.limit:
        tasks = tasks[: args.limit]

    return sort_rows(tasks)


# Group tasks by clean file so each clean reference is read once per worker task.
def group_tasks_by_clean_reference(tasks: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = {}
    for task in tasks:
        grouped.setdefault(str(task["clean_resolved_path"]), []).append(task)

    group_tasks = []
    for clean_path, rows in grouped.items():
        rows.sort(key=lambda row: int(row["snr_db"]))
        group_tasks.append({"clean_resolved_path": clean_path, "tasks": rows})
    return sort_group_tasks(group_tasks)


# Compute all STOI values that share one clean reference waveform.
def compute_group(group_task: dict[str, object]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    from pystoi import stoi

    clean_path = Path(str(group_task["clean_resolved_path"]))
    tasks = list(group_task["tasks"])
    results: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []

    try:
        clean_source, clean_sr = read_wav_float(clean_path)
    except Exception as exc:  # noqa: BLE001
        for task in tasks:
            errors.append(error_row(task, repr(exc)))
        return results, errors

    clean = resample_if_needed(clean_source, clean_sr, int(tasks[0]["target_sr"]))
    for task in tasks:
        try:
            noisy_path = Path(str(task["noisy_resolved_path"]))
            noisy, noisy_sr = read_wav_float(noisy_path)
            noisy = resample_if_needed(noisy, noisy_sr, int(task["target_sr"]))
            clean_aligned, noisy_aligned, mismatch = align_lengths(
                clean,
                noisy,
                int(task["target_sr"]),
                float(task["max_length_mismatch_ms"]),
            )
            score = float(stoi(clean_aligned, noisy_aligned, int(task["target_sr"]), extended=False))
            results.append(result_row(task, score, clean_aligned.size, mismatch))
        except Exception as exc:  # noqa: BLE001
            errors.append(error_row(task, repr(exc)))

    return results, errors


# Convert one successful task into the public sentence-level STOI row.
def result_row(task: dict[str, object], score: float, n_samples: int, mismatch: int) -> dict[str, object]:
    return {
        "condition_id": task["condition_id"],
        "condition_label": task["condition_label"],
        "model": task["model"],
        "version": task["version"],
        "speaker": task["speaker"],
        "aru_list": task["aru_list"],
        "aru_sentence": task["aru_sentence"],
        "sentence_key": task["sentence_key"],
        "source_sentence_key": task["source_sentence_key"],
        "transcript": task["transcript"],
        "snr_db": task["snr_db"],
        "snr_label": task["snr_label"],
        "stoi": f"{score:.12f}",
        "extended_stoi": "False",
        "sample_rate": task["target_sr"],
        "duration_sec": f"{n_samples / int(task['target_sr']):.6f}",
        "length_mismatch_samples_clean_minus_noisy": mismatch,
        "clean_audio_path": task["clean_audio_path"],
        "noisy_audio_path": task["noisy_audio_path"],
    }


# Convert one failed task into a compact diagnostic row for troubleshooting.
def error_row(task: dict[str, object], message: str) -> dict[str, object]:
    return {
        "condition_id": task.get("condition_id", ""),
        "speaker": task.get("speaker", ""),
        "sentence_key": task.get("sentence_key", ""),
        "snr_db": task.get("snr_db", ""),
        "clean_audio_path": task.get("clean_audio_path", ""),
        "noisy_audio_path": task.get("noisy_audio_path", ""),
        "error": message,
    }


# Sort sentence-level rows in the same order throughout the repository.
def sort_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    condition_rank = {condition: idx for idx, condition in enumerate(CONDITION_ORDER)}
    return sorted(
        rows,
        key=lambda row: (
            condition_rank.get(str(row["condition_id"]), 999),
            str(row["speaker"]),
            int(row["aru_list"]),
            int(row["aru_sentence"]),
            int(row["snr_db"]),
        ),
    )


# Sort grouped tasks by the first row in each group.
def sort_group_tasks(group_tasks: list[dict[str, object]]) -> list[dict[str, object]]:
    condition_rank = {condition: idx for idx, condition in enumerate(CONDITION_ORDER)}
    return sorted(
        group_tasks,
        key=lambda item: (
            condition_rank.get(str(item["tasks"][0]["condition_id"]), 999),
            str(item["tasks"][0]["speaker"]),
            int(item["tasks"][0]["aru_list"]),
            int(item["tasks"][0]["aru_sentence"]),
        ),
    )


# Check that the full design is present when this is not a smoke-test run.
def validate_design(rows: list[dict[str, object]], limited: bool) -> None:
    if limited:
        return

    conditions = {row["condition_id"] for row in rows}
    speakers = {row["speaker"] for row in rows}
    snrs = {int(row["snr_db"]) for row in rows}
    condition_speaker_sentences = {
        (row["condition_id"], row["speaker"], row["sentence_key"]) for row in rows
    }

    if len(rows) != EXPECTED_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_ROWS} rows, found {len(rows)}")
    if len(conditions) != EXPECTED_CONDITIONS:
        raise RuntimeError(f"Expected {EXPECTED_CONDITIONS} conditions, found {len(conditions)}")
    if len(speakers) != EXPECTED_SPEAKERS:
        raise RuntimeError(f"Expected {EXPECTED_SPEAKERS} speakers, found {len(speakers)}")
    if sorted(snrs) != TARGET_SNRS:
        raise RuntimeError(f"Unexpected SNR set: {sorted(snrs)}")
    if len(condition_speaker_sentences) != EXPECTED_CONDITIONS * EXPECTED_SPEAKERS * EXPECTED_SENTENCES:
        raise RuntimeError("Unexpected condition/speaker/sentence balance in STOI output")


# Run the grouped STOI computation with one or more worker processes.
def run_computation(tasks: list[dict[str, object]], workers: int) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    group_tasks = group_tasks_by_clean_reference(tasks)
    results: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []

    if workers <= 1:
        for group_task in group_tasks:
            group_results, group_errors = compute_group(group_task)
            results.extend(group_results)
            errors.extend(group_errors)
        return sort_rows(results), errors

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(compute_group, group_task) for group_task in group_tasks]
        for index, future in enumerate(as_completed(futures), start=1):
            group_results, group_errors = future.result()
            results.extend(group_results)
            errors.extend(group_errors)
            if index % 250 == 0:
                print(f"processed {index}/{len(group_tasks)} clean-reference groups")

    return sort_rows(results), errors


# Coordinate manifest loading, STOI computation, validation, and CSV export.
def main() -> None:
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"Output already exists: {args.output}. Re-run with --overwrite.")

    tasks = build_tasks(args)
    validate_design(tasks, limited=bool(args.limit))
    results, errors = run_computation(tasks, max(1, args.workers))

    if errors:
        error_path = args.output.with_name(args.output.stem + "_errors.csv")
        write_csv(
            error_path,
            errors,
            ["condition_id", "speaker", "sentence_key", "snr_db", "clean_audio_path", "noisy_audio_path", "error"],
        )
        raise SystemExit(f"STOI computation stopped with {len(errors)} errors. See {error_path}.")

    validate_design(results, limited=bool(args.limit))
    write_csv(args.output, results, OUTPUT_FIELDS)
    print(f"wrote {len(results)} STOI rows to {args.output}")


if __name__ == "__main__":
    main()
