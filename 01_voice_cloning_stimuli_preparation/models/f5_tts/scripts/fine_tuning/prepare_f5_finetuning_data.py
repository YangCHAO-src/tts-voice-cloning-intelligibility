#!/usr/bin/env python3
"""Prepare F5-TTS runtime files from the exported ARU manifests.

The repository stores portable, speaker-specific F5 manifests under
``models/f5_tts/manifests/<speaker>/``. Those manifests contain sentence IDs,
text, and relative ARU wav paths, but not the ARU corpus audio itself. This
script combines the exported manifests with a user-supplied ARU audio root and
creates the runtime files consumed by F5-TTS scripts.

For each selected speaker, the script writes:
- ``train/train.csv`` with absolute ``audio_file|text`` rows;
- ``val/val.csv`` with absolute ``audio_file|text`` rows;
- ``reference_audio/<speaker>_ref2_concat.wav`` for F5 reference conditioning;
- ``reference/prompt.csv`` pointing to the generated prompt wav;
- ``test/test80_manifest.csv`` with the prompt path resolved for generation.
"""

from __future__ import annotations

import argparse
import csv
import json
import wave
from pathlib import Path


SPEAKERS = ("ID01", "ID03", "ID04", "ID06", "ID07", "ID08", "ID09", "ID10", "ID11", "ID12")


def default_repo_root() -> Path:
    """Infer the stimulus-preparation stage root from this script's location."""
    # In the intended export layout this file lives at
    # models/f5_tts/scripts/fine_tuning/. Walking upward lets the script find
    # shared global manifests without baking in a machine-specific stage
    # path.
    model_root = default_model_root()
    if model_root.name == "f5_tts" and model_root.parent.name == "models":
        return model_root.parent.parent
    return Path.cwd()


def default_model_root() -> Path:
    """Infer ``models/f5_tts`` from this script's export location."""
    # Locate the model package folder so defaults for manifests/configs remain
    # valid after the repository is cloned elsewhere.
    for parent in Path(__file__).resolve().parents:
        if parent.name == "f5_tts" and parent.parent.name == "models":
            return parent
    return Path.cwd()


def parse_speakers(raw: str | None) -> list[str]:
    """Parse a comma- or space-separated speaker list."""
    # Default to the final ten-speaker set, while still allowing one-speaker smoke
    # tests or speaker-parallel cluster jobs.
    if not raw:
        return list(SPEAKERS)
    # Accept both "ID01,ID03" and "ID01 ID03" so shell scripts and interactive
    # command lines can use whichever form is less awkward.
    speakers = [item.strip() for chunk in raw.split(",") for item in chunk.split()]
    speakers = [speaker for speaker in speakers if speaker]
    unknown = sorted(set(speakers).difference(SPEAKERS))
    if unknown:
        raise ValueError(f"Unknown speaker IDs: {unknown}")
    return speakers


def read_csv(path: Path, *, delimiter: str = ",") -> list[dict[str, str]]:
    """Read a CSV file into dictionaries."""
    # Use one reader for comma- and pipe-delimited manifests so BOM handling stays
    # consistent across exported files.
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    """Write a standard comma-delimited CSV."""
    # Comma-delimited CSVs are used for preparation summaries and generation-side
    # manifests that are not consumed directly by F5's trainer.
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_pipe_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    """Write a pipe-delimited CSV in the format expected by F5-TTS."""
    # F5-TTS preparation examples use pipe-delimited manifests so transcripts
    # can safely contain commas without being misread as extra columns.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="|")
        writer.writeheader()
        writer.writerows(rows)


def load_global_audio_index(global_manifest: Path) -> dict[tuple[str, str], dict[str, str]]:
    """Index the global ARU manifest by speaker and sentence ID."""
    # Build the shared lookup table that maps public sentence IDs to local ARU wav
    # files under --aru-audio-root.
    rows = read_csv(global_manifest)
    required = {"speaker", "sentence_id", "relative_audio_path", "transcript"}
    missing = required.difference(rows[0].keys() if rows else [])
    if missing:
        raise ValueError(f"{global_manifest} is missing columns: {sorted(missing)}")
    return {(row["speaker"], row["sentence_id"]): row for row in rows}


def validate_relative_audio(root: Path, relative_path: str) -> Path:
    """Resolve and validate one ARU wav path from a relative manifest entry."""
    # The exported manifests stay portable by storing only corpus-relative
    # paths. The user's ARU audio root supplies the local prefix at preparation
    # time.
    path = root / relative_path
    if not path.exists():
        raise FileNotFoundError(f"Missing ARU audio file: {path}")
    return path


def wav_info(path: Path) -> tuple[float, int, int]:
    """Return duration, sample rate, and channel count for one wav file."""
    # Use the standard-library wave reader here so this preparation step has no
    # dependency on the full F5 or PyTorch environment.
    with wave.open(str(path), "rb") as wav:
        frames = wav.getnframes()
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
    return round(frames / sample_rate, 6), sample_rate, channels


def concat_wavs(source_wavs: list[Path], output_wav: Path, silence_ms: int, overwrite: bool) -> tuple[float, int, int]:
    """Concatenate selected prompt wavs with a short silence between them."""
    # Recreate the final ref2_concat F5 prompt from its selected source utterances
    # instead of storing another copy of licensed prompt audio in the repo.
    if output_wav.exists() and not overwrite:
        # Existing prompt wavs are treated as reusable runtime artifacts. Their
        # audio properties are still measured so the summary remains complete.
        return wav_info(output_wav)
    if not source_wavs:
        raise ValueError("No source wavs were provided for F5 prompt concatenation.")

    with wave.open(str(source_wavs[0]), "rb") as first:
        params = first.getparams()
        sample_rate = first.getframerate()
        channels = first.getnchannels()
        sample_width = first.getsampwidth()
        compression = first.getcomptype()

    if compression != "NONE":
        raise ValueError(f"Compressed wav is not supported: {source_wavs[0]}")

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    # The final F5 prompt is a simple waveform concatenation with a fixed silent
    # gap. This reproduces the selected ref2_concat condition without changing
    # the source wav amplitudes.
    silence_frames = int(sample_rate * silence_ms / 1000)
    silence_bytes = b"\x00" * silence_frames * channels * sample_width

    with wave.open(str(output_wav), "wb") as out_wav:
        out_wav.setparams(params)
        for index, source_wav in enumerate(source_wavs):
            with wave.open(str(source_wav), "rb") as in_wav:
                current = in_wav.getparams()
                expected_format = (params.nchannels, params.sampwidth, params.framerate, params.comptype)
                current_format = (current.nchannels, current.sampwidth, current.framerate, current.comptype)
                if current_format != expected_format:
                    # Ref concatenation is only valid when the source wavs have
                    # identical PCM layout. If not, resampling/standardization
                    # should happen in the common ARU preprocessing step, not
                    # silently inside this model-specific preparation script.
                    raise ValueError(
                        "Reference wav format mismatch:\n"
                        f"  expected {expected_format}\n"
                        f"  got      {current_format}\n"
                        f"  file     {source_wav}"
                    )
                out_wav.writeframes(in_wav.readframes(in_wav.getnframes()))
            if index < len(source_wavs) - 1 and silence_frames:
                out_wav.writeframes(silence_bytes)

    return wav_info(output_wav)


def convert_relative_manifest(rows: list[dict[str, str]], audio_root: Path) -> list[dict[str, object]]:
    """Convert ``relative_audio_file|text`` rows to absolute ``audio_file|text`` rows."""
    # Transform the portable repository train/validation manifest into the minimal
    # absolute-path CSV that F5-TTS data preparation reads.
    converted: list[dict[str, object]] = []
    for row in rows:
        if "relative_audio_file" not in row or "text" not in row:
            raise ValueError("F5 train/val manifests must contain relative_audio_file|text columns.")
        audio_path = validate_relative_audio(audio_root, row["relative_audio_file"])
        # The official F5 data-preparation script consumes only `audio_file`
        # and `text`, so the runtime CSV deliberately stays minimal.
        converted.append({"audio_file": str(audio_path), "text": row["text"]})
    return converted


def prompt_sources(
    speaker: str,
    sentence_ids: list[str],
    audio_index: dict[tuple[str, str], dict[str, str]],
    audio_root: Path,
) -> list[Path]:
    """Resolve source wavs for the selected F5 prompt sentence IDs."""
    # Resolve the fixed prompt sentence IDs through the global ARU index so prompt
    # construction uses the same audio root as the training and validation CSVs.
    source_wavs: list[Path] = []
    for sentence_id in sentence_ids:
        key = (speaker, sentence_id)
        if key not in audio_index:
            raise KeyError(f"Missing {speaker} {sentence_id} in the global ARU manifest.")
        # The prompt CSV freezes the chosen sentence IDs; the global ARU index
        # tells us where those sentence IDs live inside the user's local corpus.
        source_wavs.append(validate_relative_audio(audio_root, audio_index[key]["relative_audio_path"]))
    return source_wavs


def prepare_speaker(
    speaker: str,
    *,
    manifest_root: Path,
    global_index: dict[tuple[str, str], dict[str, str]],
    audio_root: Path,
    output_root: Path,
    silence_ms: int,
    overwrite: bool,
) -> dict[str, object]:
    """Prepare all F5 runtime files for one speaker."""
    # The speaker-specific repository manifests are the experiment record. This
    # function converts that record into the concrete files F5 needs at runtime.
    speaker_manifest = manifest_root / speaker
    train_manifest = speaker_manifest / "train" / "train.csv"
    val_manifest = speaker_manifest / "val" / "val.csv"
    prompt_manifest = speaker_manifest / "reference" / "prompt.csv"
    test_manifest = speaker_manifest / "test" / "test80_manifest.csv"
    for path in (train_manifest, val_manifest, prompt_manifest, test_manifest):
        if not path.exists():
            raise FileNotFoundError(path)

    train_rows = read_csv(train_manifest, delimiter="|")
    val_rows = read_csv(val_manifest, delimiter="|")
    prompt_rows = read_csv(prompt_manifest)
    test_rows = read_csv(test_manifest)
    if len(prompt_rows) != 1:
        raise ValueError(f"Expected one prompt row in {prompt_manifest}, got {len(prompt_rows)}")

    runtime_speaker = output_root / speaker

    # F5-TTS training reads absolute wav paths, while the repository manifest
    # stores portable relative paths. Expand the frozen split into local runtime
    # CSVs without changing the experimental train/validation membership.
    runtime_train = convert_relative_manifest(train_rows, audio_root)
    runtime_val = convert_relative_manifest(val_rows, audio_root)
    write_pipe_csv(runtime_speaker / "train" / "train.csv", runtime_train, ["audio_file", "text"])
    write_pipe_csv(runtime_speaker / "val" / "val.csv", runtime_val, ["audio_file", "text"])

    # The final F5 reference condition concatenates L50S03 and L50S04 for each
    # speaker. Store that prompt once, then point both zero-shot and fine-tuned
    # generation manifests at the same runtime wav.
    prompt_row = prompt_rows[0]
    sentence_ids = prompt_row["sentence_ids"].split()
    source_wavs = prompt_sources(speaker, sentence_ids, global_index, audio_root)
    prompt_wav = runtime_speaker / "reference_audio" / f"{speaker}_ref2_concat.wav"
    prompt_duration, prompt_sr, prompt_channels = concat_wavs(
        source_wavs,
        prompt_wav,
        silence_ms=silence_ms,
        overwrite=overwrite,
    )
    runtime_prompt = {
        "prompt_id": prompt_row["prompt_id"],
        "reference_audio_file": str(prompt_wav),
        "reference_text": prompt_row["reference_text"],
        "sentence_ids": prompt_row["sentence_ids"],
        "duration_s": prompt_duration,
        "sample_rate": prompt_sr,
        "channels": prompt_channels,
    }
    write_csv(runtime_speaker / "reference" / "prompt.csv", [runtime_prompt])

    # Keep the public test80 sentence selection unchanged, but replace portable
    # prompt references with the concrete local prompt wav created above.
    runtime_test_rows: list[dict[str, object]] = []
    for row in test_rows:
        updated = dict(row)
        updated["reference_prompt"] = str(prompt_wav)
        updated["reference_text"] = prompt_row["reference_text"]
        runtime_test_rows.append(updated)
    write_csv(runtime_speaker / "test" / "test80_manifest.csv", runtime_test_rows)

    summary = {
        "speaker": speaker,
        "train_rows": len(runtime_train),
        "val_rows": len(runtime_val),
        "test_rows": len(runtime_test_rows),
        "prompt_sentence_ids": sentence_ids,
        "prompt_wav": str(prompt_wav),
        "prompt_duration_s": prompt_duration,
        "prompt_sample_rate": prompt_sr,
        "prompt_channels": prompt_channels,
        "train_csv": str(runtime_speaker / "train" / "train.csv"),
        "val_csv": str(runtime_speaker / "val" / "val.csv"),
        "test_manifest": str(runtime_speaker / "test" / "test80_manifest.csv"),
    }
    (runtime_speaker / "preparation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    # Return one compact row for the cross-speaker preparation summary.
    return summary


def parse_args() -> argparse.Namespace:
    """Parse F5 runtime preparation arguments."""
    # Expose repository, corpus, output, and prompt-concatenation settings without
    # embedding any local machine-specific path.
    repo_root = default_repo_root()
    model_root = default_model_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--manifest-root", type=Path, default=model_root / "manifests")
    parser.add_argument("--global-manifest", type=Path, default=repo_root / "global_aru_data_manifests" / "aru_audio_library_manifest.csv")
    parser.add_argument("--aru-audio-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--speakers", default="", help="Comma- or space-separated speaker IDs. Defaults to all ten speakers.")
    parser.add_argument("--silence-ms", type=int, default=500)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Create F5 runtime manifests for selected speakers."""
    # Materialize F5 runtime files speaker by speaker, then write one compact
    # cross-speaker summary for audit.
    args = parse_args()
    manifest_root = args.manifest_root.expanduser().resolve()
    global_manifest = args.global_manifest.expanduser().resolve()
    audio_root = args.aru_audio_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    speakers = parse_speakers(args.speakers)

    if not audio_root.exists():
        raise FileNotFoundError(f"Missing ARU audio root: {audio_root}")

    # The global ARU manifest is only an index; the actual wav root is supplied
    # by the user so this script works on a laptop, server, or cluster.
    global_index = load_global_audio_index(global_manifest)

    # Process speakers independently so an error message names the first speaker
    # whose manifest/audio mapping is incomplete.
    summaries = [
        prepare_speaker(
            speaker,
            manifest_root=manifest_root,
            global_index=global_index,
            audio_root=audio_root,
            output_root=output_root,
            silence_ms=args.silence_ms,
            overwrite=args.overwrite,
        )
        for speaker in speakers
    ]
    write_csv(output_root / "f5_runtime_preparation_summary.csv", summaries)
    print(json.dumps({"speakers": speakers, "output_root": str(output_root), "summaries": summaries}, indent=2))


if __name__ == "__main__":
    main()
