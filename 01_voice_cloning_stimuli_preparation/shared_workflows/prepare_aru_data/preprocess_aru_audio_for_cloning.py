#!/usr/bin/env python3
"""Preprocess licensed ARU source wavs before voice cloning.

This is the shared pre-cloning audio step used before zero-shot reference
selection and speaker-specific fine-tuning. It mirrors the original local
``preprocess_aru.py`` workflow, but makes all paths configurable for a public
repository.

The script leaves the official ARU corpus untouched and writes a separate
preprocessed corpus:

- mono audio;
- 22,050 Hz sampling rate;
- 70 dB SPL-equivalent RMS using the convention where RMS 1.0 is 94 dB SPL;
- 16-bit PCM WAV.

After this step, run ``materialize_aru_audio_library.py`` to arrange the
preprocessed wavs into the shared by-speaker layout used by the model-specific
fine-tuning preparation scripts.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr


DEFAULT_TARGET_SR = 22050
DEFAULT_TARGET_SPL = 70.0
DEFAULT_SPL_REF_DB = 94.0
MANIFEST_FIELDNAMES = [
    "relative_path",
    "input_path",
    "output_path",
    "orig_sample_rate",
    "target_sample_rate",
    "orig_channels",
    "orig_rms",
    "orig_dB_spl_equiv",
    "gain_applied",
    "final_rms",
    "final_dB_spl_equiv",
    "peak_after_gain",
    "clipping_avoided_by_rescale",
]


# Parse user-supplied corpus paths and normalization settings.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        required=True,
        help="Folder containing the official ARU wav files.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Destination for preprocessed wavs. This must differ from --input-root.",
    )
    parser.add_argument("--target-sr", type=int, default=DEFAULT_TARGET_SR)
    parser.add_argument("--target-spl", type=float, default=DEFAULT_TARGET_SPL)
    parser.add_argument(
        "--spl-ref-db",
        type=float,
        default=DEFAULT_SPL_REF_DB,
        help="SPL-equivalent value assigned to RMS 1.0.",
    )
    parser.add_argument("--pattern", default="*.wav", help="Recursive file pattern to process.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


# Return the root-mean-square amplitude of a signal.
def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0


# Convert digital RMS to the SPL-equivalent convention used for ARU preprocessing.
def db_spl_of_rms(value_rms: float, spl_ref_db: float) -> float:
    if value_rms <= 0.0 or not math.isfinite(value_rms):
        return float("-inf")
    return 20.0 * math.log10(value_rms) + spl_ref_db


# Convert the target SPL-equivalent value back to the corresponding digital RMS.
def target_rms_for_spl(target_spl: float, spl_ref_db: float) -> float:
    return 10.0 ** ((target_spl - spl_ref_db) / 20.0)


# Read one wav file as mono float64 audio while retaining the original channel count.
def load_mono(path: Path) -> tuple[np.ndarray, int, int]:
    audio, sample_rate = sf.read(str(path), always_2d=True, dtype="float64")
    original_channels = int(audio.shape[1])
    mono = audio.mean(axis=1) if original_channels > 1 else audio[:, 0]
    return mono, int(sample_rate), original_channels


# Resample audio only when the source sample rate differs from the requested target.
def resample_to(audio: np.ndarray, original_sr: int, target_sr: int) -> np.ndarray:
    if original_sr == target_sr:
        return audio
    return soxr.resample(audio, original_sr, target_sr, quality="HQ").astype(np.float64, copy=False)


# Scale audio to the target RMS and return both the scaled audio and applied gain.
def normalize_to_target_rms(audio: np.ndarray, target_rms: float) -> tuple[np.ndarray, float]:
    current_rms = rms(audio)
    if current_rms <= 1e-10:
        return audio, 0.0
    gain = target_rms / current_rms
    return audio * gain, gain


# Avoid hard clipping after RMS normalization and record whether this was needed.
def avoid_clipping(audio: np.ndarray) -> tuple[np.ndarray, bool, float]:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        return audio / peak, True, peak
    return audio, False, peak


# Preprocess one source wav and return a compact QC row for the output manifest.
def process_file(
    input_path: Path,
    output_path: Path,
    target_sr: int,
    target_spl: float,
    spl_ref_db: float,
) -> dict[str, object]:
    audio, original_sr, original_channels = load_mono(input_path)
    original_rms = rms(audio)
    original_spl = db_spl_of_rms(original_rms, spl_ref_db)

    audio = resample_to(audio, original_sr, target_sr)
    audio, gain = normalize_to_target_rms(audio, target_rms_for_spl(target_spl, spl_ref_db))
    audio, clipped, peak_after_gain = avoid_clipping(audio)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), audio, target_sr, subtype="PCM_16")

    final_rms = rms(audio)
    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "orig_sample_rate": original_sr,
        "target_sample_rate": target_sr,
        "orig_channels": original_channels,
        "orig_rms": original_rms,
        "orig_dB_spl_equiv": original_spl,
        "gain_applied": gain,
        "final_rms": final_rms,
        "final_dB_spl_equiv": db_spl_of_rms(final_rms, spl_ref_db),
        "peak_after_gain": peak_after_gain,
        "clipping_avoided_by_rescale": clipped,
    }


# Write one manifest row per newly processed wav.
def write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


# Run the shared ARU pre-cloning preprocessing over all matching wav files.
def main() -> None:
    args = parse_args()
    input_root = args.input_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()

    if input_root == output_root:
        raise SystemExit("[ERROR] --output-root must differ from --input-root.")
    if not input_root.exists():
        raise SystemExit(f"[ERROR] Input root does not exist: {input_root}")

    wav_paths = sorted(input_root.rglob(args.pattern))
    if not wav_paths:
        raise SystemExit(f"[ERROR] No files matching {args.pattern!r} found under {input_root}")

    print(f"Input root    : {input_root}")
    print(f"Output root   : {output_root}")
    print(f"Target SR     : {args.target_sr} Hz")
    print(f"Target SPL    : {args.target_spl} dB, RMS 1.0 = {args.spl_ref_db} dB SPL")
    print(f"Files found   : {len(wav_paths)}")

    rows: list[dict[str, object]] = []
    skipped = 0
    for index, input_path in enumerate(wav_paths, start=1):
        relative_path = input_path.relative_to(input_root)
        output_path = output_root / relative_path

        if output_path.exists() and not args.overwrite:
            skipped += 1
            continue

        row = process_file(input_path, output_path, args.target_sr, args.target_spl, args.spl_ref_db)
        row["relative_path"] = str(relative_path)
        rows.append(row)

        if index == len(wav_paths) or index % 500 == 0:
            print(f"Processed {index}/{len(wav_paths)} files...")

    if rows:
        manifest_path = output_root / "preprocessing_manifest.csv"
        write_manifest(manifest_path, rows)
        n_clipped = sum(1 for row in rows if row["clipping_avoided_by_rescale"])
        print(f"Wrote manifest: {manifest_path}")
        if n_clipped:
            print(f"[WARN] {n_clipped} file(s) needed peak rescaling after RMS normalization.")

    print(f"Done. Processed {len(rows)} file(s); skipped {skipped} existing file(s).")


if __name__ == "__main__":
    main()
