#!/usr/bin/env python3
"""Transcribe the noisy stimuli with OpenAI Whisper."""

from __future__ import annotations

import argparse
import csv
import time
import traceback
from pathlib import Path

import torch
import whisper


# Output columns intentionally preserve both the original manifest metadata and
# the Whisper decoding settings, so each row is self-documenting if shards are
# later concatenated or inspected outside this repository.
FIELDNAMES = [
    "row_index",
    "condition_id",
    "model",
    "version",
    "speaker",
    "sentence_index",
    "sentence_key",
    "snr_db",
    "snr_label",
    "reference_transcript",
    "audio_path",
    "whisper_model",
    "device",
    "language",
    "beam_size",
    "temperature",
    "fp16",
    "asr_text",
    "detected_language",
    "duration_sec",
    "status",
    "error",
]


# Read the manifest and attach stable row indices for resumable transcription.
def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for idx, row in enumerate(rows):
        row["row_index"] = str(idx)
    return rows


# Select a deterministic shard, which allows the 32,000 files to be split across jobs.
def select_rows(rows: list[dict[str, str]], shard_id: int | None, num_shards: int, limit: int | None) -> list[dict[str, str]]:
    if shard_id is not None:
        if shard_id < 1 or shard_id > num_shards:
            raise ValueError("shard_id must be between 1 and num_shards")
        # Modulo sharding preserves the global manifest order and produces
        # deterministic non-overlapping shards for cluster jobs.
        rows = [row for i, row in enumerate(rows) if i % num_shards == shard_id - 1]
    if limit is not None:
        rows = rows[:limit]
    return rows


# Reuse completed rows so interrupted jobs can resume without duplicating output.
def completed_indices(output_path: Path) -> set[str]:
    if not output_path.exists():
        return set()
    done = set()
    with output_path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            # Only completed rows are skipped. Rows with errors can be retried
            # after the underlying audio path or environment issue is fixed.
            if row.get("status") == "ok":
                done.add(row["row_index"])
    return done


# Append one transcription row immediately, minimizing work lost after a job interruption.
def append_row(output_path: Path, row: dict[str, str]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not output_path.exists()
    with output_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
        f.flush()


# Resolve relative HF dataset paths against a user-supplied local stimuli root.
def resolve_audio_path(audio_path: str, audio_root: Path | None) -> Path:
    path = Path(audio_path).expanduser()
    if path.is_absolute():
        return path
    if audio_root is None:
        return path
    return audio_root.expanduser() / path


# Run deterministic independent Whisper decoding over the selected manifest rows.
def main() -> None:
    stage_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        default=stage_root / "01_manifest_preparation" / "whisper_input_manifest_32000.csv",
        type=Path,
    )
    parser.add_argument(
        "--output",
        default=stage_root / "05_data_analysis" / "analysis_inputs" / "whisper_large_v3_transcriptions_32000.csv",
        type=Path,
    )
    parser.add_argument("--audio-root", type=Path, default=None, help="Root used to resolve relative audio paths in the manifest.")
    parser.add_argument("--model", default="large-v3")
    parser.add_argument("--language", default="en")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force-cpu", action="store_true")
    args = parser.parse_args()

    rows = select_rows(read_manifest(args.manifest.expanduser()), args.shard_id, args.num_shards, args.limit)
    requested_device = "cpu" if args.force_cpu else args.device
    if requested_device == "cuda" and not torch.cuda.is_available():
        requested_device = "cpu"

    fp16 = requested_device == "cuda"
    # Print enough runtime context to make cluster logs useful without requiring
    # readers to infer the environment from the shell script that launched it.
    print(f"torch={torch.__version__}")
    print(f"cuda_available={torch.cuda.is_available()}")
    print(f"device={requested_device}")
    print(f"whisper_model={args.model}")
    print(f"rows_selected={len(rows)}")
    print(f"output={args.output}")

    model = whisper.load_model(args.model, device=requested_device)
    done = completed_indices(args.output.expanduser())
    print(f"rows_already_done={len(done)}")

    for n, source in enumerate(rows, start=1):
        if source["row_index"] in done:
            continue

        started_at = time.time()
        manifest_audio_path = source["audio_path"]
        audio_path = resolve_audio_path(manifest_audio_path, args.audio_root)
        reference_transcript = source.get("transcript", source.get("reference_transcript", ""))

        # Start from a complete output row, then fill in ASR text or error
        # details. This keeps successful and failed rows schema-compatible.
        out = {
            "row_index": source["row_index"],
            "condition_id": source["condition_id"],
            "model": source["model"],
            "version": source["version"],
            "speaker": source["speaker"],
            "sentence_index": source["sentence_index"],
            "sentence_key": source["sentence_key"],
            "snr_db": source["snr_db"],
            "snr_label": source["snr_label"],
            "reference_transcript": reference_transcript,
            "audio_path": manifest_audio_path,
            "whisper_model": args.model,
            "device": requested_device,
            "language": args.language,
            "beam_size": args.beam_size,
            "temperature": args.temperature,
            "fp16": str(fp16),
            "asr_text": "",
            "detected_language": "",
            "duration_sec": "",
            "status": "ok",
            "error": "",
        }

        try:
            # Disable previous-text conditioning so each file is decoded
            # independently. This is important for mixed-SNR batch decoding.
            result = model.transcribe(
                str(audio_path),
                language=args.language,
                task="transcribe",
                beam_size=args.beam_size,
                temperature=args.temperature,
                condition_on_previous_text=False,
                no_speech_threshold=None,
                fp16=fp16,
                verbose=False,
            )
            out["asr_text"] = result.get("text", "").strip()
            out["detected_language"] = result.get("language", "")
        except Exception:
            # Store the traceback in one CSV cell so the shard can continue and
            # failed rows can be diagnosed after the batch job finishes.
            out["status"] = "error"
            out["error"] = traceback.format_exc().replace("\n", "\\n")

        out["duration_sec"] = f"{time.time() - started_at:.3f}"
        append_row(args.output.expanduser(), out)

        if n % 25 == 0 or n == len(rows):
            print(f"processed {n}/{len(rows)}")


if __name__ == "__main__":
    main()
