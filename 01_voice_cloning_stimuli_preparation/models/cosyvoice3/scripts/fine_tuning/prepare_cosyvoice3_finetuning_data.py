#!/usr/bin/env python3
"""Prepare CosyVoice3 ARU runtime files for one speaker.

This script materializes the CosyVoice3-specific data files used by the final
ARU voice-cloning study. It reads the frozen manifests committed in this
repository and writes runtime files into a user workspace:

- Kaldi-style ``wav.scp``, ``text``, ``utt2spk``, and ``spk2utt`` files for
  train and validation splits;
- the final ``ref7_lt30s`` concatenated prompt wav and prompt text;
- runtime copies of the reference and test80 manifests.

The script does not bundle the ARU corpus. Users must provide an audio root that
contains files named ``IDxx/IDxx_LxxSxx.wav`` after applying the licensed ARU
preprocessing step.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import wave
from pathlib import Path


SPEAKERS = ("ID01", "ID03", "ID04", "ID06", "ID07", "ID08", "ID09", "ID10", "ID11", "ID12")
PROJECT_PLACEHOLDER = "<PROJECT_ROOT>"
ARU_PLACEHOLDER_ROOT = f"{PROJECT_PLACEHOLDER}/data/ARU_22kHz_by_speaker"
INSTRUCT_PREFIX = "You are a helpful assistant.<|endofprompt|>"
FINAL_REFERENCE_SUFFIX = "ref7_lt30s"


def default_repo_root() -> Path:
    """Return the root of this stimulus-preparation stage."""
    # Locate the stage root from the script location so no absolute path is
    # baked into the public data-preparation entrypoint.
    # The script lives under models/cosyvoice3/scripts/fine_tuning, so four parent
    # hops reach the stage root regardless of where the user cloned it.
    return Path(__file__).resolve().parents[4]


def parse_args() -> argparse.Namespace:
    """Parse the portable data-preparation interface."""
    # Collect the three path groups needed for data materialization: the cloned
    # repository, the user's runtime workspace, and the preprocessed ARU audio.
    # Keep repository inputs, ARU audio inputs, and generated runtime outputs
    # separate so no machine-specific path layout is assumed.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=default_repo_root())
    parser.add_argument(
        "--project-root",
        type=Path,
        required=True,
        help="Runtime workspace root used to replace <PROJECT_ROOT> path templates.",
    )
    parser.add_argument(
        "--cosyvoice-project-root",
        type=Path,
        default=None,
        help="CosyVoice3 runtime project root. Defaults to <project-root>/Fun-CosyVoice3.",
    )
    parser.add_argument(
        "--aru-audio-root",
        type=Path,
        required=True,
        help="Root containing preprocessed ARU wavs as IDxx/IDxx_LxxSxx.wav.",
    )
    parser.add_argument("--speaker", choices=SPEAKERS, default=None)
    parser.add_argument("--all-speakers", action="store_true")
    parser.add_argument("--overwrite-reference-audio", action="store_true")
    parser.add_argument(
        "--skip-audio-validation",
        action="store_true",
        help="Write manifests even if referenced ARU wav files are not present yet.",
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a UTF-8 CSV file into dictionaries."""
    # Centralize CSV reading so all manifest files are handled consistently.
    # Use utf-8-sig so manifests saved from spreadsheet tools with a BOM still
    # parse cleanly.
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    """Write a CSV with a stable column order."""
    # Centralize CSV writing so generated runtime manifests keep a predictable
    # schema across speakers.
    # Runtime manifests are audit files, so stable columns make later comparison
    # across speakers easier.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def copy_text_file(src: Path, dst: Path) -> None:
    """Copy one Kaldi text file into the runtime data directory."""
    # Preserve non-wav Kaldi files exactly; only wav.scp paths need to be rewritten
    # for the user's local audio root.
    # Keep text, utt2spk, and spk2utt byte-for-byte aligned with the committed
    # manifests, because these files already encode the final speaker split.
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def materialize_wav_path(path_text: str, project_root: Path, aru_audio_root: Path) -> str:
    """Convert a portable wav.scp path template into a user runtime path."""
    # Translate repository-safe path placeholders into concrete paths on the
    # user's machine before CosyVoice feature extraction is launched.
    # The committed wav.scp files use <PROJECT_ROOT>/data/ARU_22kHz_by_speaker.
    # If the user stores ARU wavs elsewhere, --aru-audio-root takes precedence.
    if path_text.startswith(ARU_PLACEHOLDER_ROOT + "/"):
        relative = path_text[len(ARU_PLACEHOLDER_ROOT) + 1 :]
        return str(aru_audio_root / relative)
    if PROJECT_PLACEHOLDER in path_text:
        return path_text.replace(PROJECT_PLACEHOLDER, str(project_root))
    return path_text


def write_runtime_wav_scp(src: Path, dst: Path, project_root: Path, aru_audio_root: Path) -> int:
    """Rewrite one committed wav.scp file for the user's ARU audio root."""
    # Create the actual wav.scp consumed by CosyVoice's upstream feature tools.
    # Kaldi wav.scp format is two whitespace-separated fields: utterance ID and
    # audio path. The utterance IDs remain unchanged; only path templates change.
    dst.parent.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    out_lines: list[str] = []
    for raw_line in src.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        utt_id, wav_path = raw_line.split(maxsplit=1)
        out_lines.append(f"{utt_id} {materialize_wav_path(wav_path, project_root, aru_audio_root)}")
        n_rows += 1
    dst.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return n_rows


def validate_wav_scp(path: Path) -> None:
    """Fail early if a runtime wav.scp points to missing audio files."""
    # Check the materialized audio paths while the error message can still point
    # back to the preparation step rather than a later feature-extraction crash.
    # CosyVoice feature extraction errors are clearer when missing wavs are caught
    # before the upstream tools are launched.
    missing: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        _, wav_path = line.split(maxsplit=1)
        if not Path(wav_path).exists():
            missing.append(wav_path)
    if missing:
        preview = "\n".join(missing[:10])
        raise FileNotFoundError(f"{path} references {len(missing)} missing wav files. First entries:\n{preview}")


def copy_kaldi_split(
    model_manifest_root: Path,
    runtime_data_root: Path,
    speaker: str,
    split: str,
    project_root: Path,
    aru_audio_root: Path,
    validate_audio: bool,
) -> int:
    """Materialize one committed Kaldi-style split for CosyVoice3."""
    # Copy one speaker/split directory from the public manifest layout into the
    # runtime layout expected by CosyVoice.
    # Training and validation stay in CosyVoice's native Kaldi-style format. The
    # downstream feature-extraction step converts these files into parquet/data.list.
    src_dir = model_manifest_root / speaker / split
    dst_dir = runtime_data_root / speaker / split
    n_rows = write_runtime_wav_scp(src_dir / "wav.scp", dst_dir / "wav.scp", project_root, aru_audio_root)
    for name in ("text", "utt2spk", "spk2utt"):
        copy_text_file(src_dir / name, dst_dir / name)
    if validate_audio:
        validate_wav_scp(dst_dir / "wav.scp")
    return n_rows


def source_wav_path(aru_audio_root: Path, speaker: str, sentence_id: str) -> Path:
    """Return the expected preprocessed ARU wav path for a sentence."""
    # Build the canonical filename used by the shared preprocessed ARU corpus.
    # All model-specific manifests refer to the same preprocessed ARU library
    # layout established by the global ARU data manifest.
    return aru_audio_root / speaker / f"{speaker}_{sentence_id}.wav"


def concat_wavs(wav_paths: list[Path]) -> tuple[bytes, int, int, int]:
    """Concatenate PCM wav files and return frames plus audio format metadata."""
    # Combine the selected reference utterances into the single conditioning file
    # used by the final CosyVoice3 zero-shot and fine-tuned generations.
    # CosyVoice3 reference prompts were generated by concatenating the selected
    # ARU utterances directly, preserving the preprocessed corpus sample format.
    all_frames = b""
    sample_rate: int | None = None
    channels: int | None = None
    sample_width: int | None = None
    for wav_path in wav_paths:
        with wave.open(str(wav_path), "rb") as handle:
            current = (handle.getframerate(), handle.getnchannels(), handle.getsampwidth())
            if sample_rate is None:
                sample_rate, channels, sample_width = current
            elif current != (sample_rate, channels, sample_width):
                raise ValueError(f"Wav format mismatch for {wav_path}: {current}")
            all_frames += handle.readframes(handle.getnframes())
    assert sample_rate is not None and channels is not None and sample_width is not None
    return all_frames, sample_rate, channels, sample_width


def write_wav(path: Path, frames: bytes, sample_rate: int, channels: int, sample_width: int) -> None:
    """Write concatenated PCM frames as a wav file."""
    # Serialize already-concatenated PCM frames without changing sample rate,
    # channel count, or sample width.
    # Use the same simple wave writer as the original preparation scripts; no new
    # silence trimming or loudness processing is introduced here.
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(sample_width)
        handle.setframerate(sample_rate)
        handle.writeframes(frames)


def prepare_reference_prompt(
    model_prompt_csv: Path,
    reference_audio_dir: Path,
    speaker: str,
    aru_audio_root: Path,
    overwrite: bool,
    validate_audio: bool,
) -> dict[str, object]:
    """Create the final ref7_lt30s prompt wav/text files for one speaker."""
    # Materialize the single final reference condition used by both CosyVoice3
    # generation modes.
    # Only the final generalized reference condition is materialized. Earlier
    # candidate prompt conditions are intentionally left out of the public export.
    rows = read_csv(model_prompt_csv)
    if not rows:
        raise ValueError(f"No reference prompt rows in {model_prompt_csv}")
    row = rows[0]
    prompt_id = row.get("prompt_id") or f"{speaker}_{FINAL_REFERENCE_SUFFIX}"
    sentence_ids = (row.get("sentence_ids") or "").split()
    if not sentence_ids:
        raise ValueError(f"Reference prompt row has no sentence_ids: {model_prompt_csv}")

    wav_out = reference_audio_dir / f"{prompt_id}_concat.wav"
    transcript_out = reference_audio_dir / f"{prompt_id}_transcript.txt"
    prompt_text_out = reference_audio_dir / f"{prompt_id}_cosyvoice_prompt_text.txt"
    wav_paths = [source_wav_path(aru_audio_root, speaker, sentence_id) for sentence_id in sentence_ids]
    missing = [path for path in wav_paths if not path.exists()]
    if missing and validate_audio:
        preview = "\n".join(str(path) for path in missing[:10])
        raise FileNotFoundError(f"Reference prompt is missing {len(missing)} source wavs. First entries:\n{preview}")

    raw_prompt_text = (row.get("raw_prompt_text") or "").strip()
    if not raw_prompt_text:
        raw_prompt_text = " ".join(row.get("cosyvoice_prompt_text", "").replace(INSTRUCT_PREFIX, "").split())
    cosyvoice_prompt_text = (row.get("cosyvoice_prompt_text") or f"{INSTRUCT_PREFIX}{raw_prompt_text}").strip()

    sample_rate: int | str = ""
    channels: int | str = ""
    sample_width: int | str = ""
    speech_duration: float | str = ""
    if not missing:
        if overwrite or not wav_out.exists():
            frames, sample_rate, channels, sample_width = concat_wavs(wav_paths)
            write_wav(wav_out, frames, sample_rate, channels, sample_width)
        with wave.open(str(wav_out), "rb") as handle:
            sample_rate = handle.getframerate()
            channels = handle.getnchannels()
            sample_width = handle.getsampwidth()
            speech_duration = round(handle.getnframes() / sample_rate, 6)

    transcript_out.write_text(raw_prompt_text + "\n", encoding="utf-8")
    prompt_text_out.write_text(cosyvoice_prompt_text + "\n", encoding="utf-8")
    return {
        "speaker": speaker,
        "prompt_id": prompt_id,
        "audio_path": str(wav_out),
        "transcript_path": str(transcript_out),
        "cosyvoice_prompt_text_path": str(prompt_text_out),
        "raw_prompt_text": raw_prompt_text,
        "cosyvoice_prompt_text": cosyvoice_prompt_text,
        "sentence_ids": " ".join(sentence_ids),
        "num_source_wavs": len(sentence_ids),
        "speech_duration_s": speech_duration,
        "sample_rate": sample_rate,
        "channels": channels,
        "sample_width_bytes": sample_width,
        "reference_suffix": FINAL_REFERENCE_SUFFIX,
    }


def materialize_speaker(args: argparse.Namespace, speaker: str) -> dict[str, object]:
    """Materialize CosyVoice3 runtime files for one speaker."""
    # Orchestrate all runtime files needed before CosyVoice3 feature extraction
    # and training can start for one target speaker.
    # This function is intentionally one-speaker scoped so users can prepare or
    # rerun individual speakers without touching the rest of the workspace.
    repo_root = args.repo_root.expanduser().resolve()
    project_root = args.project_root.expanduser().resolve()
    cosyvoice_project_root = (args.cosyvoice_project_root or project_root / "Fun-CosyVoice3").expanduser().resolve()
    aru_audio_root = args.aru_audio_root.expanduser().resolve()
    model_manifest_root = repo_root / "models" / "cosyvoice3" / "manifests"
    runtime_data_root = cosyvoice_project_root / "fine_tuning" / "data"
    runtime_ft_manifest_root = cosyvoice_project_root / "fine_tuning" / "manifests"
    runtime_zs_manifest_root = cosyvoice_project_root / "zero_shot" / "manifests"
    reference_audio_dir = cosyvoice_project_root / "zero_shot" / "reference_audio"
    validate_audio = not args.skip_audio_validation

    if not (model_manifest_root / speaker).is_dir():
        raise FileNotFoundError(f"Missing model manifests for {speaker}: {model_manifest_root / speaker}")

    train_rows = copy_kaldi_split(
        model_manifest_root, runtime_data_root, speaker, "train", project_root, aru_audio_root, validate_audio
    )
    val_rows = copy_kaldi_split(
        model_manifest_root, runtime_data_root, speaker, "val", project_root, aru_audio_root, validate_audio
    )

    prompt_row = prepare_reference_prompt(
        model_manifest_root / speaker / "reference" / "prompt.csv",
        reference_audio_dir,
        speaker,
        aru_audio_root,
        args.overwrite_reference_audio,
        validate_audio,
    )
    write_csv(
        runtime_zs_manifest_root / f"{speaker}_reference_prompts_manifest.csv",
        [prompt_row],
        [
            "speaker",
            "prompt_id",
            "audio_path",
            "transcript_path",
            "cosyvoice_prompt_text_path",
            "raw_prompt_text",
            "cosyvoice_prompt_text",
            "sentence_ids",
            "num_source_wavs",
            "speech_duration_s",
            "sample_rate",
            "channels",
            "sample_width_bytes",
            "reference_suffix",
        ],
    )

    test_rows = read_csv(model_manifest_root / speaker / "test" / "test80_manifest.csv")
    write_csv(
        runtime_ft_manifest_root / f"{speaker}_cv3_ft_test80_manifest.csv",
        test_rows,
        ["speaker", "selected_order", "sentence_id", "transcript", "gen_text", "source_file_name"],
    )

    summary = {
        "speaker": speaker,
        "train_rows": train_rows,
        "validation_rows": val_rows,
        "test80_rows": len(test_rows),
        "reference_prompt_id": prompt_row["prompt_id"],
        "cosyvoice_project_root": str(cosyvoice_project_root),
        "train_kaldi_dir": str(runtime_data_root / speaker / "train"),
        "val_kaldi_dir": str(runtime_data_root / speaker / "val"),
        "train_parquet_expected": str(runtime_data_root / speaker / "train" / "parquet" / "data.list"),
        "val_parquet_expected": str(runtime_data_root / speaker / "val" / "parquet" / "data.list"),
        "reference_manifest": str(runtime_zs_manifest_root / f"{speaker}_reference_prompts_manifest.csv"),
        "test_manifest": str(runtime_ft_manifest_root / f"{speaker}_cv3_ft_test80_manifest.csv"),
        "note": "Run CosyVoice3 feature extraction before fine-tuning so Kaldi files become parquet/data.list.",
    }
    summary_path = cosyvoice_project_root / "fine_tuning" / "configs" / f"{speaker}_cv3_runtime_data_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    """Prepare one speaker or all ten speakers."""
    # Entry point for either a full ten-speaker materialization or a focused
    # single-speaker smoke test.
    # Resolve the speaker list after parsing so --all-speakers can be used for the
    # complete final experiment while --speaker remains convenient for smoke tests.
    args = parse_args()
    if args.all_speakers:
        speakers = list(SPEAKERS)
    elif args.speaker:
        speakers = [args.speaker]
    else:
        raise ValueError("Provide --speaker IDxx or --all-speakers.")

    summaries = [materialize_speaker(args, speaker) for speaker in speakers]
    print(json.dumps({"prepared_speakers": speakers, "summaries": summaries}, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
