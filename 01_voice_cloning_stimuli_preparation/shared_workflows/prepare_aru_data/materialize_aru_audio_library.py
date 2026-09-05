#!/usr/bin/env python3
"""Materialize the shared ARU by-speaker audio library from the public manifest.

The repository does not redistribute the full ARU source corpus. This script
uses the committed ``global_aru_data_manifests/aru_audio_library_manifest.csv``
as the authoritative split index and links or copies preprocessed ARU wav files
into the portable runtime layout expected by the model-specific preparation
scripts:

    <project-root>/data/ARU_22kHz_by_speaker/IDxx/IDxx_LxxSxx.wav

The preprocessed corpus can be stored as a flat folder of official ARU filenames
or as speaker-specific subfolders. Only paths are materialized; the split
decisions come from the committed manifest.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import wave
from collections import Counter
from pathlib import Path


SPEAKERS = ("ID01", "ID03", "ID04", "ID06", "ID07", "ID08", "ID09", "ID10", "ID11", "ID12")
EXPECTED_SPLIT_COUNTS = {"train": 540, "val": 60, "reference": 40, "test": 80}


def default_repo_root() -> Path:
    """Return the root of this stimulus-preparation stage."""
    # Derive the stage root from this shared workflow script so users can
    # clone the package anywhere without editing path constants.
    return Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    """Parse ARU source and output-library arguments."""
    # Keep the licensed source corpus, the cloned repository, and the user's
    # runtime audio library as separate inputs.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=default_repo_root())
    parser.add_argument(
        "--source-corpus-root",
        type=Path,
        required=True,
        help="Folder containing preprocessed ARU wavs with official filenames.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Destination root for ARU_22kHz_by_speaker.",
    )
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--mode", choices=("symlink", "copy", "hardlink"), default="symlink")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-audio-checks", action="store_true")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read the committed ARU audio-library manifest."""
    # Use utf-8-sig so a manifest opened and saved by a spreadsheet program still
    # parses cleanly.
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def source_candidates(source_root: Path, speaker: str, original_file_name: str) -> list[Path]:
    """Return possible locations for one official ARU source wav."""
    # Support both flat official-corpus exports and user-created speaker folders.
    return [
        source_root / original_file_name,
        source_root / speaker / original_file_name,
        source_root / speaker / "wav" / original_file_name,
    ]


def resolve_source_wav(source_root: Path, speaker: str, original_file_name: str) -> Path:
    """Find the concrete source wav for one manifest row."""
    # Fail with all attempted locations when a source file cannot be found.
    candidates = source_candidates(source_root, speaker, original_file_name)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    tried = "\n".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"Could not find ARU source wav {original_file_name}. Tried:\n{tried}")


def materialize_file(src: Path, dst: Path, mode: str, overwrite: bool) -> None:
    """Create one destination wav as a symlink, hardlink, or copy."""
    # The default symlink mode avoids duplicating the corpus while preserving the
    # model-facing by-speaker path layout.
    if dst.exists() or dst.is_symlink():
        if not overwrite:
            return
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        dst.symlink_to(src)
    elif mode == "hardlink":
        os.link(src, dst)
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"Unsupported materialization mode: {mode}")


def wav_info(path: Path) -> tuple[float, int, int]:
    """Return duration, sample rate, and channel count for a wav file."""
    # These light checks confirm that the materialized library matches the
    # expected preprocessed ARU format used by the TTS pipelines.
    with wave.open(str(path), "rb") as handle:
        sample_rate = handle.getframerate()
        channels = handle.getnchannels()
        duration_s = handle.getnframes() / sample_rate
    return duration_s, sample_rate, channels


def validate_rows(rows: list[dict[str, str]]) -> None:
    """Validate the manifest columns, speaker set, split counts, and uniqueness."""
    # Catch manifest corruption before any files are linked or copied.
    required = {
        "speaker",
        "sample_id",
        "sentence_id",
        "split",
        "transcript",
        "relative_audio_path",
        "original_file_name",
        "duration_s",
        "sample_rate",
        "channels",
    }
    if not rows:
        raise ValueError("The ARU audio-library manifest is empty.")
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")

    speakers = sorted({row["speaker"] for row in rows})
    if speakers != sorted(SPEAKERS):
        raise ValueError(f"Expected speakers {sorted(SPEAKERS)}, found {speakers}")

    sample_ids = Counter(row["sample_id"] for row in rows)
    duplicate_ids = [sample_id for sample_id, count in sample_ids.items() if count > 1]
    if duplicate_ids:
        raise ValueError(f"Duplicate sample_id values found: {duplicate_ids[:5]}")

    for speaker in SPEAKERS:
        speaker_rows = [row for row in rows if row["speaker"] == speaker]
        split_counts = Counter(row["split"] for row in speaker_rows)
        for split, expected in EXPECTED_SPLIT_COUNTS.items():
            observed = split_counts.get(split, 0)
            if observed != expected:
                raise ValueError(f"{speaker}/{split}: expected {expected}, found {observed}")


def materialize_library(args: argparse.Namespace) -> dict[str, object]:
    """Materialize all ARU wavs described by the committed manifest."""
    # Link or copy every manifest row and collect a compact summary for the user.
    repo_root = args.repo_root.expanduser().resolve()
    manifest = args.manifest or repo_root / "global_aru_data_manifests" / "aru_audio_library_manifest.csv"
    manifest = manifest.expanduser().resolve()
    source_root = args.source_corpus_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    rows = read_csv(manifest)
    validate_rows(rows)

    linked = 0
    checked = 0
    mismatches: list[str] = []
    for row in rows:
        src = resolve_source_wav(source_root, row["speaker"], row["original_file_name"])
        dst = output_root / row["relative_audio_path"]
        materialize_file(src, dst, args.mode, args.overwrite)
        linked += 1

        if not args.skip_audio_checks:
            duration_s, sample_rate, channels = wav_info(dst)
            checked += 1
            if sample_rate != int(row["sample_rate"]) or channels != int(row["channels"]):
                mismatches.append(
                    f"{row['sample_id']}: expected {row['sample_rate']} Hz/{row['channels']} ch, "
                    f"found {sample_rate} Hz/{channels} ch"
                )
            if abs(duration_s - float(row["duration_s"])) > 0.02:
                mismatches.append(
                    f"{row['sample_id']}: expected {row['duration_s']} s, found {duration_s:.6f} s"
                )

    if mismatches:
        preview = "\n".join(mismatches[:10])
        raise RuntimeError(f"Audio validation found {len(mismatches)} mismatch(es). First entries:\n{preview}")

    split_counts = Counter(row["split"] for row in rows)
    summary = {
        "manifest": str(manifest),
        "source_corpus_root": str(source_root),
        "output_root": str(output_root),
        "mode": args.mode,
        "n_rows": len(rows),
        "n_materialized": linked,
        "n_audio_checked": checked,
        "counts_by_split": dict(sorted(split_counts.items())),
        "speakers": list(SPEAKERS),
    }
    summary_path = output_root / "aru_audio_library_materialization_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    """Run ARU audio-library materialization from the command line."""
    # Print the same summary that is written beside the materialized audio library.
    summary = materialize_library(parse_args())
    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
