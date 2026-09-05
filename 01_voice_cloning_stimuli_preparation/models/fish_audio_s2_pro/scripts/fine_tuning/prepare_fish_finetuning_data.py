#!/usr/bin/env python3
"""Materialize Fish Audio S2-Pro ARU runtime data for one or more speakers.

The repository manifests describe the final speaker-specific selections, but
they do not bundle the licensed ARU source audio. This script bridges that gap:
it reads the public CSV manifests, finds the matching source wav files under a
user-provided ARU audio root, and writes the wav/lab folder layout expected by
the upstream Fish-Speech preprocessing tools.

For each speaker it creates:
- ``Fish_Audio_S2_Pro/fine_tuning/data/raw/train/<speaker>/*.wav`` and ``*.lab``;
- ``Fish_Audio_S2_Pro/fine_tuning/data/raw/val/<speaker>/*.wav`` and ``*.lab``;
- ``Fish_Audio_S2_Pro/zero_shot/reference_audio/<speaker>_refA_fish_s2.wav``;
- resolved runtime copies of the train, validation, reference, and test80
  manifests under ``Fish_Audio_S2_Pro/manifests/<speaker>/``.

The train manifests already encode the final project decision for Fish Audio
S2-Pro: the 540 base training utterances plus the 36 reference-pool utterances
not used in the final refA prompt are included in training.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import wave
from pathlib import Path


# The study used a fixed ten-speaker subset of the ARU corpus. Keeping the
# speaker list explicit prevents accidental materialization of unrelated local
# folders when a user points the script at a larger ARU copy.
SPEAKERS = ("ID01", "ID03", "ID04", "ID06", "ID07", "ID08", "ID09", "ID10", "ID11", "ID12")

# Public manifests cannot know another user's local or cluster paths. The
# placeholder is expanded only at runtime from --project-root.
PROJECT_PLACEHOLDER = "<PROJECT_ROOT>"

# Fish reference prompts were concatenated from four ARU utterances with a short
# deterministic gap. This mirrors the original refA prompt construction.
REFERENCE_SILENCE_SECONDS = 0.3


def default_repo_root() -> Path:
    """Return the root of the exported reproducibility package."""
    # Infer the repository root from this script location so users do not need to
    # hard-code a machine-specific path.
    return Path(__file__).resolve().parents[4]


def parse_args() -> argparse.Namespace:
    """Parse portable inputs for Fish Audio runtime data preparation."""
    # Define only portable runtime inputs: repository root, user project root,
    # licensed ARU audio root, target speakers, and materialization behavior.
    parser = argparse.ArgumentParser(description=__doc__)
    # All machine-specific locations are passed as command-line arguments so the
    # exported script can run on a laptop, shared lab storage, or an HPC system.
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=default_repo_root(),
        help="Root of this exported repository.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        required=True,
        help="User workspace root used to replace the <PROJECT_ROOT> placeholder.",
    )
    parser.add_argument(
        "--aru-audio-root",
        type=Path,
        required=True,
        help="Directory containing ARU wav files arranged as IDxx/IDxx_LxxSxx.wav.",
    )
    parser.add_argument(
        "--speakers",
        nargs="+",
        default=list(SPEAKERS),
        choices=SPEAKERS,
        help="Speaker IDs to materialize.",
    )
    parser.add_argument(
        "--mode",
        choices=("copy", "symlink"),
        default="copy",
        help="Whether runtime wav files should be copied or symlinked from the ARU audio root.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing wav/lab/reference files.",
    )
    parser.add_argument(
        "--reference-silence-ms",
        type=float,
        default=REFERENCE_SILENCE_SECONDS * 1000.0,
        help="Silence inserted between the four refA sentences.",
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a UTF-8 CSV file into a list of dictionaries."""
    # Centralize CSV loading so manifest files with or without a UTF-8 BOM are
    # handled consistently across train, validation, reference, and test inputs.
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    """Write rows with a stable field order."""
    # Runtime manifests are generated artifacts, so this helper creates parent
    # folders and preserves predictable column order for easy inspection.
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = fieldnames or (list(rows[0]) if rows else [])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, object]) -> None:
    """Write human-readable JSON provenance for a materialized runtime folder."""
    # Preparation summaries record what was materialized without requiring users
    # to inspect hundreds of wav/lab files by hand.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def sentence_with_final_punctuation(text: str) -> str:
    """Match the sentence formatting used during Fish generation."""
    # Fish prompts and .lab files are easiest to audit when each transcript has
    # normalized whitespace and explicit sentence-final punctuation.
    text = " ".join(text.strip().split())
    if not text or text[-1] in ".?!":
        return text
    return f"{text}."


def replace_project_placeholder(path_value: str, project_root: Path) -> Path:
    """Resolve a path template that may start with the public <PROJECT_ROOT> token."""
    # Public manifests use <PROJECT_ROOT>; this function turns those portable
    # templates into concrete paths in the user's runtime workspace.
    expanded = path_value.replace(PROJECT_PLACEHOLDER, str(project_root))
    return Path(expanded).expanduser()


def link_or_copy(src: Path, dst: Path, mode: str, overwrite: bool) -> None:
    """Place one wav file in the Fish runtime folder."""
    # Materialize one audio dependency without changing the source ARU corpus;
    # symlinks save space and copies make a self-contained runtime folder.
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if not overwrite:
            # The existing file is treated as already materialized. This keeps
            # reruns cheap when the same runtime folder is reused.
            return
        dst.unlink()
    if mode == "copy":
        shutil.copy2(src, dst)
    else:
        os.symlink(src, dst)


def load_global_audio_index(global_manifest: Path) -> dict[tuple[str, str], dict[str, str]]:
    """Index the global ARU manifest by speaker and sentence ID."""
    # The global manifest is the shared lookup table from public sentence IDs to
    # licensed ARU wav locations.
    rows = read_csv(global_manifest)
    index: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        index[(row["speaker"], row["sentence_id"])] = row
    return index


def source_wav_for_row(
    row: dict[str, str],
    speaker: str,
    aru_audio_root: Path,
    global_index: dict[tuple[str, str], dict[str, str]],
) -> Path:
    """Resolve the licensed ARU source wav for one model-runtime manifest row."""
    # Model-specific manifests decide which sentence to use; the global ARU index
    # supplies where that licensed wav lives under --aru-audio-root.
    # The model-specific Fish manifests are intentionally small and portable.
    # They carry sentence IDs and target Fish paths; the global ARU manifest is
    # the single source of truth for relative source wav locations.
    global_row = global_index.get((speaker, row["sentence_id"]))
    if not global_row:
        raise KeyError(f"No global ARU manifest row for {speaker} {row['sentence_id']}")
    return aru_audio_root / global_row["relative_audio_path"]


def materialize_split(
    split: str,
    rows: list[dict[str, str]],
    speaker: str,
    project_root: Path,
    aru_audio_root: Path,
    global_index: dict[tuple[str, str], dict[str, str]],
    mode: str,
    overwrite: bool,
) -> list[dict[str, object]]:
    """Copy or symlink wav files and write Fish .lab transcripts for one split."""
    # Build one Fish raw split by pairing each selected wav with the transcript
    # sidecar file consumed by Fish-Speech preprocessing.
    runtime_rows: list[dict[str, object]] = []
    for row in rows:
        # fish_wav and fish_lab are public path templates in the repository
        # manifests. Here they become concrete paths inside the user's chosen
        # reproduction workspace.
        dst_wav = replace_project_placeholder(row["fish_wav"], project_root)
        dst_lab = replace_project_placeholder(row["fish_lab"], project_root)
        src_wav = source_wav_for_row(row, speaker, aru_audio_root, global_index)

        link_or_copy(src_wav, dst_wav, mode, overwrite)
        if overwrite or not dst_lab.exists():
            dst_lab.parent.mkdir(parents=True, exist_ok=True)
            # Fish-Speech uses sidecar .lab files as transcripts during VQ
            # extraction and proto-dataset creation.
            dst_lab.write_text(sentence_with_final_punctuation(row["transcript"]) + "\n", encoding="utf-8")

        runtime_row = dict(row)
        # Runtime manifests keep both the resolved model input paths and the
        # licensed source path used to materialize them. These resolved manifests
        # are generated outputs and do not need to be committed back to the repo.
        runtime_row["fish_wav"] = str(dst_wav)
        runtime_row["fish_lab"] = str(dst_lab)
        runtime_row["source_wav"] = str(src_wav)
        runtime_row["runtime_split"] = split
        runtime_rows.append(runtime_row)

    return runtime_rows


def read_wav(path: Path) -> tuple[int, int, int, bytes]:
    """Load uncompressed PCM frames and core format metadata."""
    # Reference concatenation needs raw frames plus format metadata so all prompt
    # chunks can be checked before byte-level joining.
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    return channels, sample_width, sample_rate, frames


def silence_bytes(channels: int, sample_width: int, sample_rate: int, silence_s: float) -> bytes:
    """Create digital silence matching an existing wav format."""
    # The inserted prompt gap must use the same channel count, sample width, and
    # sample rate as the source wavs.
    n_frames = int(round(sample_rate * silence_s))
    return b"\x00" * n_frames * channels * sample_width


def concatenate_reference_wavs(wav_paths: list[Path], silence_s: float) -> tuple[int, int, int, bytes]:
    """Concatenate the final refA wav files with fixed inter-sentence silence."""
    # Rebuild the final refA prompt deterministically from its four licensed
    # source utterances instead of storing duplicate prompt audio in the repo.
    segments = [read_wav(path) for path in wav_paths]
    first_format = segments[0][:3]
    for wav_path, segment in zip(wav_paths, segments):
        # Concatenation is byte-level; every component wav must therefore share
        # channel count, sample width, and sample rate.
        if segment[:3] != first_format:
            raise ValueError(f"Wav format mismatch in reference audio: {wav_path}")

    gap = silence_bytes(*first_format, silence_s)
    frames = b""
    for index, (_, _, _, segment_frames) in enumerate(segments):
        frames += segment_frames
        if index < len(segments) - 1:
            frames += gap
    return first_format[0], first_format[1], first_format[2], frames


def write_wav(path: Path, channels: int, sample_width: int, sample_rate: int, frames: bytes) -> None:
    """Write the concatenated prompt audio."""
    # Persist the regenerated refA prompt in standard PCM wav format for
    # Fish-Speech API and training-side reference use.
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(sample_width)
        handle.setframerate(sample_rate)
        handle.writeframes(frames)


def wav_duration_s(path: Path) -> float:
    """Return wav duration in seconds."""
    # Duration is recorded in the runtime reference manifest for quick prompt
    # sanity checks.
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / float(handle.getframerate())


def materialize_reference(
    reference_rows: list[dict[str, str]],
    speaker: str,
    project_root: Path,
    aru_audio_root: Path,
    global_index: dict[tuple[str, str], dict[str, str]],
    silence_s: float,
    overwrite: bool,
) -> list[dict[str, object]]:
    """Build the final refA prompt audio and .lab file for one speaker."""
    # Convert the compact public refA row into concrete prompt wav/lab files in
    # the user's Fish runtime workspace.
    if len(reference_rows) != 1 or reference_rows[0]["reference_id"] != "refA":
        raise ValueError(f"Expected exactly one final refA row for {speaker}")

    row = reference_rows[0]
    sentence_ids = row["sentence_ids"].split()
    # The repository stores only the selected sentence IDs for refA. The actual
    # prompt wav is regenerated from the licensed source audio at runtime.
    source_wavs = [
        aru_audio_root / global_index[(speaker, sentence_id)]["relative_audio_path"]
        for sentence_id in sentence_ids
    ]
    ref_wav = replace_project_placeholder(row["reference_wav"], project_root)
    ref_lab = replace_project_placeholder(row["reference_lab"], project_root)
    ref_text = row["reference_text"].strip()

    if overwrite or not ref_wav.exists():
        channels, sample_width, sample_rate, frames = concatenate_reference_wavs(source_wavs, silence_s)
        write_wav(ref_wav, channels, sample_width, sample_rate, frames)
    else:
        channels, _, sample_rate, _ = read_wav(ref_wav)

    if overwrite or not ref_lab.exists():
        ref_lab.parent.mkdir(parents=True, exist_ok=True)
        ref_lab.write_text(ref_text + "\n", encoding="utf-8")

    runtime_row = {
        "reference_id": "refA",
        "sentence_ids": " ".join(sentence_ids),
        "reference_wav": str(ref_wav),
        "reference_lab": str(ref_lab),
        "reference_text": ref_text,
        "duration_s": round(wav_duration_s(ref_wav), 3),
        "sample_rate": sample_rate,
        "channels": channels,
    }
    return [runtime_row]


def write_runtime_manifests(
    project_root: Path,
    speaker: str,
    train_rows: list[dict[str, object]],
    val_rows: list[dict[str, object]],
    reference_rows: list[dict[str, object]],
    test_rows: list[dict[str, str]],
) -> None:
    """Write resolved speaker-first manifests for the user's runtime workspace."""
    # Save resolved paths beside the materialized Fish data so later training and
    # generation runs can audit the exact files they used.
    fish_project = project_root / "Fish_Audio_S2_Pro"
    speaker_manifest_dir = fish_project / "manifests" / speaker

    train_fields = ["sample_id", "sentence_id", "source_set", "transcript", "fish_wav", "fish_lab", "source_wav", "runtime_split"]
    val_fields = ["sample_id", "sentence_id", "transcript", "fish_wav", "fish_lab", "source_wav", "runtime_split"]
    ref_fields = ["reference_id", "sentence_ids", "reference_wav", "reference_lab", "reference_text", "duration_s", "sample_rate", "channels"]
    test_fields = ["speaker", "selected_order", "sentence_id", "transcript", "gen_text", "planned_output_name"]

    # Only one runtime manifest structure is written. Older flat manifest
    # locations from the original cluster scripts are deliberately not recreated
    # because the public repository now uses speaker-first model folders.
    write_csv(speaker_manifest_dir / "train" / "train_manifest.csv", train_rows, train_fields)
    write_csv(speaker_manifest_dir / "val" / "val_manifest.csv", val_rows, val_fields)
    write_csv(speaker_manifest_dir / "reference" / "reference_chunks.csv", reference_rows, ref_fields)
    write_csv(speaker_manifest_dir / "test" / "test80_manifest.csv", test_rows, test_fields)


def load_model_manifests(repo_root: Path, speaker: str) -> tuple[
    list[dict[str, str]],
    list[dict[str, str]],
    list[dict[str, str]],
    list[dict[str, str]],
]:
    """Read the final Fish model-runtime manifests stored in the repository."""
    # Load the four public manifest types for one speaker: train, validation,
    # final refA reference, and held-out test80 sentence list.
    model_manifest_root = repo_root / "models" / "fish_audio_s2_pro" / "manifests" / speaker
    train_rows = read_csv(model_manifest_root / "train" / "train_manifest.csv")
    val_rows = read_csv(model_manifest_root / "val" / "val_manifest.csv")
    reference_rows = read_csv(model_manifest_root / "reference" / "reference_chunks.csv")
    test_rows = read_csv(model_manifest_root / "test" / "test80_manifest.csv")
    return train_rows, val_rows, reference_rows, test_rows


def main() -> None:
    """Materialize Fish Audio train, validation, reference, and test inputs."""
    # Orchestrate materialization speaker by speaker, then write compact summaries
    # that confirm row counts and source-set composition.
    args = parse_args()
    repo_root = args.repo_root.expanduser().resolve()
    project_root = args.project_root.expanduser().resolve()
    aru_audio_root = args.aru_audio_root.expanduser().resolve()
    silence_s = args.reference_silence_ms / 1000.0

    # The global ARU manifest is used only to resolve source audio. The
    # model-specific manifests below decide which rows belong to Fish train,
    # validation, reference, and test inputs.
    global_manifest = repo_root / "global_aru_data_manifests" / "aru_audio_library_manifest.csv"
    global_index = load_global_audio_index(global_manifest)

    summary_rows: list[dict[str, object]] = []
    for speaker in args.speakers:
        # Each speaker is independent. This makes it easy to run a single
        # speaker for inspection or to parallelize across speakers on a cluster.
        train_manifest, val_manifest, reference_manifest, test_manifest = load_model_manifests(repo_root, speaker)
        train_rows = materialize_split(
            "train",
            train_manifest,
            speaker,
            project_root,
            aru_audio_root,
            global_index,
            args.mode,
            args.overwrite,
        )
        val_rows = materialize_split(
            "val",
            val_manifest,
            speaker,
            project_root,
            aru_audio_root,
            global_index,
            args.mode,
            args.overwrite,
        )
        runtime_reference = materialize_reference(
            reference_manifest,
            speaker,
            project_root,
            aru_audio_root,
            global_index,
            silence_s,
            args.overwrite,
        )
        write_runtime_manifests(
            project_root,
            speaker,
            train_rows,
            val_rows,
            runtime_reference,
            test_manifest,
        )

        fish_project = project_root / "Fish_Audio_S2_Pro"
        source_counts: dict[str, int] = {}
        for row in train_rows:
            source_counts[str(row.get("source_set", ""))] = source_counts.get(str(row.get("source_set", "")), 0) + 1

        # The summary makes the returned-reference decision visible without
        # asking users to count rows by hand.
        speaker_summary = {
            "speaker": speaker,
            "train_rows": len(train_rows),
            "val_rows": len(val_rows),
            "reference_rows": len(runtime_reference),
            "test80_rows": len(test_manifest),
            "train_source_counts": source_counts,
            "raw_train_dir": str(fish_project / "fine_tuning" / "data" / "raw" / "train" / speaker),
            "raw_val_dir": str(fish_project / "fine_tuning" / "data" / "raw" / "val" / speaker),
            "reference_audio": runtime_reference[0]["reference_wav"],
            "mode": args.mode,
        }
        write_json(
            fish_project / "manifests" / speaker / "preparation_summary.json",
            speaker_summary,
        )
        summary_rows.append(
            {
                "speaker": speaker,
                "train_rows": len(train_rows),
                "val_rows": len(val_rows),
                "reference_rows": len(runtime_reference),
                "test80_rows": len(test_manifest),
                "train_source_counts": json.dumps(source_counts, sort_keys=True),
            }
        )
        print(
            f"{speaker}: train={len(train_rows)}, val={len(val_rows)}, "
            f"reference={len(runtime_reference)}, test80={len(test_manifest)}"
        )

    # One cross-speaker summary is useful after batch materialization.
    write_csv(
        project_root / "Fish_Audio_S2_Pro" / "manifests" / "fish_runtime_preparation_summary.csv",
        summary_rows,
        ["speaker", "train_rows", "val_rows", "reference_rows", "test80_rows", "train_source_counts"],
    )


if __name__ == "__main__":
    main()
