#!/usr/bin/env python3
"""Run NISQA-TTS predicted-naturalness computation on clean stimuli."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path


STAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = STAGE_ROOT / "03_ft_zs_within_model_paired_t_tests" / "analysis_inputs" / "nisqa_tts_file_scores.csv"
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


# Parse paths to the downloaded stimuli dataset and local NISQA installation.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--clean-manifest", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--nisqa-root", type=Path, required=True)
    parser.add_argument("--pretrained-model", default="weights/nisqa_tts.tar")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


# Read CSV rows while tolerating a UTF-8 byte-order mark in exported files.
def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


# Write dictionaries as CSV with a stable public column order.
def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# Resolve a manifest path relative to the downloaded stimuli dataset root.
def resolve_dataset_path(dataset_root: Path, dataset_path: str) -> Path:
    path = Path(dataset_path)
    if path.is_absolute():
        return path
    return dataset_root / path


# Keep only the final ten clean-stimulus conditions and optionally shorten for smoke tests.
def load_clean_manifest(args: argparse.Namespace) -> list[dict[str, str]]:
    clean_manifest = args.clean_manifest or args.dataset_root / "manifests" / "clean_stimuli_manifest.csv"
    if not clean_manifest.exists():
        raise SystemExit(f"Clean manifest does not exist: {clean_manifest}")
    rows = [row for row in read_csv_rows(clean_manifest) if row["condition_id"] in CONDITION_ORDER]
    if args.limit:
        rows = rows[: args.limit]
    return rows


# Create the temporary one-column CSV expected by NISQA predict_csv mode.
def write_nisqa_input(rows: list[dict[str, str]], dataset_root: Path, input_csv: Path) -> None:
    input_rows = [
        {"file_path": resolve_dataset_path(dataset_root, row["dataset_path"]).as_posix()}
        for row in rows
    ]
    write_csv(input_csv, input_rows, ["file_path"])


# Call the local NISQA run_predict.py entry point and return its raw output table.
def run_nisqa(args: argparse.Namespace, input_csv: Path, raw_dir: Path) -> list[dict[str, str]]:
    nisqa_root = args.nisqa_root.expanduser().resolve()
    run_predict = nisqa_root / "run_predict.py"
    pretrained = Path(args.pretrained_model)
    pretrained_check = pretrained if pretrained.is_absolute() else nisqa_root / pretrained
    if not run_predict.exists():
        raise SystemExit(f"NISQA run_predict.py not found: {run_predict}")
    if not pretrained_check.exists():
        raise SystemExit(f"NISQA pretrained checkpoint not found: {pretrained_check}")

    raw_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(run_predict),
        "--mode",
        "predict_csv",
        "--pretrained_model",
        args.pretrained_model,
        "--csv_file",
        input_csv.as_posix(),
        "--csv_deg",
        "file_path",
        "--data_dir",
        "",
        "--output_dir",
        raw_dir.as_posix(),
        "--num_workers",
        str(args.num_workers),
        "--bs",
        str(args.batch_size),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{nisqa_root.as_posix()}:{env.get('PYTHONPATH', '')}"
    subprocess.run(command, cwd=nisqa_root, env=env, check=True)

    raw_results = raw_dir / "NISQA_results.csv"
    if not raw_results.exists():
        raise SystemExit(f"NISQA did not write expected output: {raw_results}")
    return read_csv_rows(raw_results)


# Index the NISQA raw predictions by resolved audio path.
def index_predictions(raw_rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    index: dict[str, dict[str, str]] = {}
    for row in raw_rows:
        path = row.get("file_path") or row.get("deg")
        if not path:
            raise RuntimeError(f"NISQA output row has no file path: {row}")
        if "mos_pred" not in row:
            raise RuntimeError(f"NISQA output row has no mos_pred value: {row}")
        index[Path(path).expanduser().resolve().as_posix()] = row
    return index


# Join raw predictions back to clean-stimulus metadata and use dataset-relative paths.
def build_public_score_rows(
    manifest_rows: list[dict[str, str]],
    prediction_index: dict[str, dict[str, str]],
    dataset_root: Path,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for manifest_row in manifest_rows:
        resolved_path = resolve_dataset_path(dataset_root, manifest_row["dataset_path"]).expanduser().resolve().as_posix()
        prediction = prediction_index.get(resolved_path)
        if prediction is None:
            raise RuntimeError(f"Missing NISQA prediction for {resolved_path}")
        rows.append(
            {
                "condition_id": manifest_row["condition_id"],
                "condition_label": manifest_row["condition_label"],
                "model": manifest_row["model"],
                "version": manifest_row["version"],
                "speaker": manifest_row["speaker"],
                "sentence_order": manifest_row["sentence_order"],
                "aru_list": manifest_row["aru_list"],
                "aru_sentence": manifest_row["aru_sentence"],
                "sentence_key": manifest_row["aru_sentence_key"],
                "source_sentence_key": manifest_row["source_sentence_key"],
                "transcript": manifest_row["transcript"],
                "predicted_mos": f"{float(prediction['mos_pred']):.12f}",
                "metric": "nisqa_tts",
                "nisqa_model": prediction.get("model", "NISQA_TTS_v1"),
                "sample_rate": manifest_row["sample_rate"],
                "duration_sec": f"{float(manifest_row['duration_sec']):.6f}",
                "clean_audio_path": manifest_row["dataset_path"],
            }
        )
    return sort_score_rows(rows)


# Sort score rows by design order for reproducible diffs.
def sort_score_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    condition_rank = {condition: index for index, condition in enumerate(CONDITION_ORDER)}
    return sorted(
        rows,
        key=lambda row: (
            condition_rank[str(row["condition_id"])],
            str(row["speaker"]),
            int(row["aru_list"]),
            int(row["aru_sentence"]),
        ),
    )


# Validate the full 8,000-row clean-stimulus design unless this is a smoke test.
def validate_design(rows: list[dict[str, object]], limited: bool) -> None:
    if limited:
        return
    condition_speaker_sentence = {
        (row["condition_id"], row["speaker"], row["sentence_key"])
        for row in rows
    }
    if len(rows) != 8000:
        raise RuntimeError(f"Expected 8,000 score rows, found {len(rows)}")
    if {row["condition_id"] for row in rows} != set(CONDITION_ORDER):
        raise RuntimeError("Unexpected condition set in NISQA-TTS scores")
    if len({row["speaker"] for row in rows}) != 10:
        raise RuntimeError("Expected 10 speakers in NISQA-TTS scores")
    if len(condition_speaker_sentence) != 10 * 10 * 80:
        raise RuntimeError("Unexpected condition/speaker/sentence balance")


# Coordinate manifest loading, NISQA execution, metadata join, validation, and export.
def main() -> None:
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"Output already exists: {args.output}. Re-run with --overwrite.")

    manifest_rows = load_clean_manifest(args)
    work_dir = args.output.parent / "_nisqa_runtime"
    input_csv = work_dir / "nisqa_input.csv"
    raw_dir = work_dir / "raw"
    write_nisqa_input(manifest_rows, args.dataset_root, input_csv)
    raw_rows = run_nisqa(args, input_csv, raw_dir)
    score_rows = build_public_score_rows(manifest_rows, index_predictions(raw_rows), args.dataset_root)
    validate_design(score_rows, limited=bool(args.limit))
    write_csv(args.output, score_rows, list(score_rows[0].keys()))
    print(f"wrote {len(score_rows)} NISQA-TTS score rows to {args.output}")


if __name__ == "__main__":
    main()
