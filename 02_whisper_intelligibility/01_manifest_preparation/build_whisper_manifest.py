#!/usr/bin/env python3
"""Build the Whisper input manifest for the final four-SNR noisy stimuli."""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path


# Map repository condition IDs to the display-level model and cloning-regime
# labels that are carried into transcription, scoring, and statistical analyses.
CONDITION_INFO = {
    "human_original": ("Human", "original"),
    "xtts_v2_finetune": ("XTTS-v2", "fine-tuning"),
    "xtts_v2_zeroshot": ("XTTS-v2", "zero-shot"),
    "f5_tts_finetune": ("F5-TTS", "fine-tuning"),
    "f5_tts_zeroshot": ("F5-TTS", "zero-shot"),
    "fish_audio_finetune": ("Fish Audio", "fine-tuning"),
    "fish_audio_zeroshot": ("Fish Audio", "zero-shot"),
    "cosyvoice3_finetune": ("CosyVoice3", "fine-tuning"),
    "cosyvoice3_zeroshot": ("CosyVoice3", "zero-shot"),
    "elevenlabs_clone": ("ElevenLabs", "clone"),
}
# Preserve a deterministic condition order in the manifest. This makes later
# sharding and row-index based resume behavior stable across machines.
CONDITION_ORDER = {condition: idx for idx, condition in enumerate(CONDITION_INFO)}

# Convert the Hugging Face dataset SNR directory names into numeric SNR levels.
SNR_DIR_TO_DB = {"SNR_m6dB": -6, "SNR_m3dB": -3, "SNR_p0dB": 0, "SNR_p3dB": 3}

# The filename itself repeats speaker, sentence, condition, and SNR metadata.
# Parsing those fields lets the manifest catch path/filename mismatches early.
STIMULUS_RE = re.compile(
    r"^(ID\d{2})_(L\d{2}S\d{2})_([a-z0-9_]+)_SSN_(SNR_[mp]\d+dB)\.wav$"
)


# Read a CSV into dictionaries while accepting UTF-8 files with or without BOMs.
def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# Write a headered CSV and create the parent directory when needed.
def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# Convert an ARU sentence key such as L01S05 into the original sentence number.
def source_sentence_number(sentence_key: str) -> str:
    return str(int(sentence_key.split("S", 1)[1]))


# Load the held-out test80 transcripts from the ARU stage-one manifest.
def load_test_transcripts(aru_manifest: Path) -> dict[tuple[str, str], str]:
    rows = read_csv(aru_manifest)
    test_rows = [row for row in rows if row.get("split") == "test"]
    transcripts = {
        (row["speaker"], row["sentence_id"]): row["transcript"].strip()
        for row in test_rows
    }
    if len(transcripts) != 800:
        raise SystemExit(f"Expected 800 speaker-sentence test rows, found {len(transcripts)}")
    return transcripts


# Parse one HF-style noisy stimulus path into the metadata used by Whisper.
def parse_stimulus(path: Path, stimuli_root: Path, transcripts: dict[tuple[str, str], str]) -> dict[str, str]:
    rel = path.relative_to(stimuli_root)
    parts = rel.parts
    # Expected HF dataset layout:
    # noisy_4snr/<condition_id>/<snr_dir>/<speaker>/<filename>.wav
    if len(parts) != 5 or parts[0] != "noisy_4snr":
        raise ValueError(f"Unexpected noisy stimulus layout: {rel}")

    condition_id, snr_dir, speaker = parts[1], parts[2], parts[3]
    match = STIMULUS_RE.match(parts[4])
    if not match:
        raise ValueError(f"Unexpected noisy stimulus filename: {rel}")

    file_speaker, sentence_key, file_condition, file_snr_dir = match.groups()
    if file_speaker != speaker or file_condition != condition_id or file_snr_dir != snr_dir:
        raise ValueError(f"Path and filename metadata disagree: {rel}")
    if condition_id not in CONDITION_INFO:
        raise ValueError(f"Unexpected condition_id: {condition_id}")
    if snr_dir not in SNR_DIR_TO_DB:
        raise ValueError(f"Unexpected SNR directory: {snr_dir}")

    transcript = transcripts.get((speaker, sentence_key))
    if transcript is None:
        raise ValueError(f"No ARU test transcript for {speaker} {sentence_key}")

    # Keep both machine-friendly numeric SNR and reader-friendly signed labels.
    snr_db = SNR_DIR_TO_DB[snr_dir]
    model, version = CONDITION_INFO[condition_id]
    return {
        "condition_id": condition_id,
        "model": model,
        "version": version,
        "speaker": speaker,
        "sentence_index": source_sentence_number(sentence_key),
        "sentence_key": sentence_key,
        "snr_db": str(snr_db),
        "snr_label": f"{snr_db:+d}",
        "transcript": transcript,
        "audio_path": rel.as_posix(),
    }


# Build a deterministic 32,000-row manifest from the downloaded noisy-stimulus tree.
def build_manifest(stimuli_root: Path, aru_manifest: Path) -> list[dict[str, str]]:
    transcripts = load_test_transcripts(aru_manifest)
    wavs = sorted((stimuli_root / "noisy_4snr").glob("*/*/*/*.wav"))
    if not wavs:
        raise SystemExit(f"No noisy wav files found under {stimuli_root / 'noisy_4snr'}")

    rows = [parse_stimulus(path, stimuli_root, transcripts) for path in wavs]
    rows.sort(
        key=lambda row: (
            CONDITION_ORDER[row["condition_id"]],
            row["speaker"],
            row["sentence_key"],
            float(row["snr_db"]),
        )
    )
    return rows


# Validate the balanced experimental design before the manifest is written.
def validate_rows(rows: list[dict[str, str]]) -> None:
    expected_conditions = set(CONDITION_INFO)
    expected_snrs = {"-6", "-3", "0", "3"}
    conditions = Counter(row["condition_id"] for row in rows)
    snrs = Counter(row["snr_db"] for row in rows)
    speakers = {row["speaker"] for row in rows}
    sentence_keys = {row["sentence_key"] for row in rows}

    # The final design is fully crossed: 10 conditions x 10 speakers x 80
    # sentences x 4 SNRs = 32,000 noisy files.
    if len(rows) != 32000:
        raise SystemExit(f"Expected 32,000 rows, found {len(rows)}")
    if set(conditions) != expected_conditions:
        raise SystemExit(f"Unexpected condition set: {sorted(conditions)}")
    if set(snrs) != expected_snrs:
        raise SystemExit(f"Unexpected SNR set: {sorted(snrs)}")
    if len(speakers) != 10:
        raise SystemExit(f"Expected 10 speakers, found {len(speakers)}")
    if len(sentence_keys) != 80:
        raise SystemExit(f"Expected 80 sentence keys, found {len(sentence_keys)}")
    for condition, count in conditions.items():
        if count != 3200:
            raise SystemExit(f"{condition} has {count} rows; expected 3,200")
    for snr, count in snrs.items():
        if count != 8000:
            raise SystemExit(f"SNR {snr} has {count} rows; expected 8,000")


# Command-line entrypoint for rebuilding the Whisper input manifest.
def main() -> None:
    stage_root = Path(__file__).resolve().parents[1]
    default_aru_manifest = (
        stage_root.parent
        / "01_voice_cloning_stimuli_preparation"
        / "global_aru_data_manifests"
        / "aru_audio_library_manifest.csv"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stimuli-root", required=True, type=Path, help="Root of the downloaded HF stimuli dataset.")
    parser.add_argument("--aru-manifest", default=default_aru_manifest, type=Path)
    parser.add_argument(
        "--output",
        default=stage_root / "01_manifest_preparation" / "whisper_input_manifest_32000.csv",
        type=Path,
    )
    args = parser.parse_args()

    rows = build_manifest(args.stimuli_root.expanduser(), args.aru_manifest.expanduser())
    validate_rows(rows)
    fieldnames = [
        "condition_id",
        "model",
        "version",
        "speaker",
        "sentence_index",
        "sentence_key",
        "snr_db",
        "snr_label",
        "transcript",
        "audio_path",
    ]
    write_csv(args.output, rows, fieldnames)
    print(f"Wrote {args.output}")
    print(f"Rows: {len(rows)}")


if __name__ == "__main__":
    main()
