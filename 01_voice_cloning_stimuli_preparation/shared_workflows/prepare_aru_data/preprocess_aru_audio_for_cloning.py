#!/usr/bin/env python3
"""Preprocess licensed ARU source wavs before voice cloning.

This shared pre-cloning step prepares audio for zero-shot reference selection
and speaker-specific fine-tuning. Source and output roots are supplied on the
command line.

The script leaves the official ARU corpus untouched and writes a separate
preprocessed corpus:

- mono audio;
- 22,050 Hz sampling rate;
- whole-waveform RMS target 10**((70 - 94)/20) = 0.0630957 (-24 dBFS RMS)
  at the default settings. The values 70 and 94 determine digital gain;
  acoustic calibration is not applied. Peak protection can leave an output
  below the requested RMS target;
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
    "requested_target_rms",
    "requested_target_rms_dbfs",
    "rms_gain_requested",
    "peak_before_protection",
    "peak_after_protection",
    "actual_effective_gain",
    "saved_file_rms_dbfs",
    "target_error_db",
    "peak_protection_applied",
    "processing_status",
]


# Read the input/output roots and the two numerical settings used for target RMS.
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
        help="Numerical dB offset assigned to digital RMS 1.0; default 94.",
    )
    parser.add_argument("--pattern", default="*.wav", help="Recursive file pattern to process.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


# Use the whole waveform, including silence, when measuring digital RMS amplitude.
def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0


# Calculate 20*log10(digital RMS) + spl_ref_db; return -inf for invalid or zero RMS.
def db_spl_of_rms(value_rms: float, spl_ref_db: float) -> float:
    if value_rms <= 0.0 or not math.isfinite(value_rms):
        return float("-inf")
    return 20.0 * math.log10(value_rms) + spl_ref_db


# Calculate target RMS as 10**((target_spl - spl_ref_db)/20).
def target_rms_for_spl(target_spl: float, spl_ref_db: float) -> float:
    return 10.0 ** ((target_spl - spl_ref_db) / 20.0)


# Average source channels and retain the input channel count for the QC manifest.
def load_mono(path: Path) -> tuple[np.ndarray, int, int]:
    audio, sample_rate = sf.read(str(path), always_2d=True, dtype="float64")
    original_channels = int(audio.shape[1])
    mono = audio.mean(axis=1) if original_channels > 1 else audio[:, 0]
    return mono, int(sample_rate), original_channels


# Resample with SoXR HQ when the source and target rates differ.
def resample_to(audio: np.ndarray, original_sr: int, target_sr: int) -> np.ndarray:
    if original_sr == target_sr:
        return audio
    return soxr.resample(audio, original_sr, target_sr, quality="HQ").astype(np.float64, copy=False)


# Leave near-silent signals unscaled to avoid an unstable gain estimate.
def normalize_to_target_rms(audio: np.ndarray, target_rms: float) -> tuple[np.ndarray, float]:
    current_rms = rms(audio)
    if current_rms <= 1e-10:
        return audio, 0.0
    gain = target_rms / current_rms
    return audio * gain, gain


# Return the pre-protection peak so the manifest can record the applied change.
def avoid_clipping(audio: np.ndarray) -> tuple[np.ndarray, bool, float]:
    """Protect PCM16 output; a protected file may fall below the RMS target."""
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        return audio / peak, True, peak
    return audio, False, peak


# Convert one source WAV, then measure both the scaled array and the saved PCM16 file.
def process_file(
    input_path: Path,
    output_path: Path,
    target_sr: int,
    target_spl: float,
    spl_ref_db: float,
) -> dict[str, object]:
    audio, original_sr, original_channels = load_mono(input_path)
    if not np.all(np.isfinite(audio)):
        raise ValueError(f"Non-finite input samples: {input_path}")
    if not audio.size:
        raise ValueError(f"Empty input WAV: {input_path}")
    original_rms = rms(audio)
    original_spl = db_spl_of_rms(original_rms, spl_ref_db)

    audio = resample_to(audio, original_sr, target_sr)
    target_rms = target_rms_for_spl(target_spl, spl_ref_db)
    input_rms_after_resampling = rms(audio)
    audio, gain = normalize_to_target_rms(audio, target_rms)
    audio, clipped, peak_after_gain = avoid_clipping(audio)
    final_peak = float(np.max(np.abs(audio))) if audio.size else 0.0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), audio, target_sr, subtype="PCM_16")

    final_rms = rms(audio)
    # Downstream scripts read the quantised WAV, so QC uses its saved samples.
    saved, _ = sf.read(str(output_path), dtype="float64")
    saved_rms = rms(saved)
    saved_dbfs = 20.0 * math.log10(saved_rms) if saved_rms > 0 else float("-inf")
    target_dbfs = 20.0 * math.log10(target_rms)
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
        "requested_target_rms": target_rms,
        "requested_target_rms_dbfs": target_dbfs,
        "rms_gain_requested": gain,
        "peak_before_protection": peak_after_gain,
        "peak_after_protection": final_peak,
        "actual_effective_gain": final_rms / input_rms_after_resampling if input_rms_after_resampling > 0 else 0.0,
        "saved_file_rms_dbfs": saved_dbfs,
        "target_error_db": saved_dbfs - target_dbfs,
        "peak_protection_applied": clipped,
        "processing_status": "near_silence_unscaled" if input_rms_after_resampling <= 1e-10 else "processed",
    }


# Write a complete, stable-column manifest for processed and reused files.
def write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


# Read saved QC fields when a run resumes with existing output WAVs.
def read_prior_manifest(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return {row["relative_path"]: row for row in csv.DictReader(handle)}


# Recheck the saved WAV level when reusing a file without changing its samples.
def reused_row(input_path: Path, output_path: Path, relative_path: Path,
               prior: dict[str, str], target_rms: float) -> dict[str, object]:
    saved, sample_rate = sf.read(str(output_path), dtype="float64")
    saved_rms = rms(saved)
    saved_dbfs = 20.0 * math.log10(saved_rms) if saved_rms > 0 else float("-inf")
    row: dict[str, object] = {field: prior.get(field, "") for field in MANIFEST_FIELDNAMES}
    row.update({
        "relative_path": str(relative_path), "input_path": str(input_path),
        "output_path": str(output_path), "target_sample_rate": sample_rate,
        "requested_target_rms": target_rms,
        "requested_target_rms_dbfs": 20.0 * math.log10(target_rms),
        "saved_file_rms_dbfs": saved_dbfs,
        "target_error_db": saved_dbfs - 20.0 * math.log10(target_rms),
        "processing_status": "reused" if prior else "reused_without_prior_manifest",
    })
    return row


# Process files under a separate output root and keep a marker until the batch completes.
def main() -> None:
    args = parse_args()
    input_root = args.input_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()

    if output_root == input_root or input_root in output_root.parents:
        raise SystemExit("[ERROR] --output-root must be outside --input-root.")
    if not input_root.exists():
        raise SystemExit(f"[ERROR] Input root does not exist: {input_root}")

    wav_paths = sorted(input_root.rglob(args.pattern))
    if not wav_paths:
        raise SystemExit(f"[ERROR] No files matching {args.pattern!r} found under {input_root}")

    print(f"Input root    : {input_root}")
    print(f"Output root   : {output_root}")
    print(f"Target SR     : {args.target_sr} Hz")
    print(f"Digital RMS settings: target={args.target_spl} dB, offset={args.spl_ref_db} dB")
    print(f"Target digital RMS: {target_rms_for_spl(args.target_spl, args.spl_ref_db):.12g}")
    print(f"Files found   : {len(wav_paths)}")

    rows: list[dict[str, object]] = []
    manifest_path = output_root / "preprocessing_manifest.csv"
    prior_rows = read_prior_manifest(manifest_path)
    output_root.mkdir(parents=True, exist_ok=True)
    incomplete_marker = output_root / "RUN_INCOMPLETE"
    incomplete_marker.write_text("Preprocessing has not completed; do not treat this directory as a complete run.\n", encoding="utf-8")
    skipped = 0
    for index, input_path in enumerate(wav_paths, start=1):
        relative_path = input_path.relative_to(input_root)
        output_path = output_root / relative_path

        if output_path.exists() and not args.overwrite:
            skipped += 1
            rows.append(reused_row(input_path, output_path, relative_path,
                                   prior_rows.get(str(relative_path), {}),
                                   target_rms_for_spl(args.target_spl, args.spl_ref_db)))
            continue

        row = process_file(input_path, output_path, args.target_sr, args.target_spl, args.spl_ref_db)
        row["relative_path"] = str(relative_path)
        rows.append(row)

        if index == len(wav_paths) or index % 500 == 0:
            print(f"Processed {index}/{len(wav_paths)} files...")

    if rows:
        write_manifest(manifest_path, rows)
        n_clipped = sum(1 for row in rows if row["clipping_avoided_by_rescale"] is True or row["clipping_avoided_by_rescale"] == "True")
        print(f"Wrote manifest: {manifest_path}")
        if n_clipped:
            print(f"[WARN] {n_clipped} file(s) needed peak rescaling after RMS normalization.")

    incomplete_marker.unlink()
    print(f"Done. Processed {len(rows) - skipped} file(s); reused {skipped} existing file(s).")


if __name__ == "__main__":
    main()
