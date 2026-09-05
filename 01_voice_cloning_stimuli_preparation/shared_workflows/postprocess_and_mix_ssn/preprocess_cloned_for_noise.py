#!/usr/bin/env python3
"""Pre-noise-mixing audio preprocessing for generated cloned-voice test80 wavs.

Replicates the preprocessing Adank and Wang (2026, JASA) applied to their test
stimuli before speech-shaped-noise mixing:

    "All resulting 2400 files were subsequently saved as WAV files and
    resampled from 65536Hz to 22.05kHz, 65dB SPL."

i.e. resample to 22050 Hz, mixdown to mono, and RMS-normalise to an
equivalent-65-dB-SPL target using the standard 20 micropascal reference
(target_rms = 2e-5 * 10**(65/20)), matching Praat's "Scale Intensity"
convention in the absence of a lab-specific physical calibration.

This script does NOT add speech-shaped noise -- that is a separate later step.
It only performs the preprocessing that must happen before noise mixing,
and never overwrites input files: output always goes to a separate directory.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

REFERENCE_PRESSURE_PA = 2e-5  # 20 micropascals, standard 0 dB SPL reference


# Convert a target SPL-equivalent level into the corresponding linear RMS.
def target_rms_for_dB_spl(target_dB_spl: float, ref_pressure: float = REFERENCE_PRESSURE_PA) -> float:
    return ref_pressure * (10 ** (target_dB_spl / 20))


# Read a WAV file as floating-point mono audio and return the original sample rate.
def load_mono(path: Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), always_2d=True, dtype="float64")
    if audio.shape[1] > 1:
        audio = audio.mean(axis=1)
    else:
        audio = audio[:, 0]
    return audio, sr


# Resample audio only when the source and target rates differ.
def resample_to(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio
    return soxr.resample(audio, orig_sr, target_sr, quality="HQ")


# Compute linear RMS for a waveform, returning zero for empty arrays.
def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0


# Convert a linear RMS value into SPL-equivalent dB.
def dB_spl_of_rms(value_rms: float, ref_pressure: float = REFERENCE_PRESSURE_PA) -> float:
    if value_rms <= 0:
        return float("-inf")
    return 20 * np.log10(value_rms / ref_pressure)


# Preprocess one generated clean WAV and return QC metadata for the output row.
def process_file(
    in_path: Path,
    out_path: Path,
    target_sr: int,
    target_dB_spl: float,
    ref_pressure: float,
) -> dict[str, object]:
    audio, orig_sr = load_mono(in_path)
    orig_channels_rms = rms(audio)
    orig_dB = dB_spl_of_rms(orig_channels_rms, ref_pressure)

    audio = resample_to(audio, orig_sr, target_sr)

    current_rms = rms(audio)
    target_rms = target_rms_for_dB_spl(target_dB_spl, ref_pressure)
    gain = (target_rms / current_rms) if current_rms > 0 else 0.0
    audio = audio * gain

    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    clipped = peak > 1.0
    if clipped:
        audio = audio / peak  # avoid clipping; record that this happened

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), audio, target_sr, subtype="PCM_16")

    return {
        "input_path": str(in_path),
        "output_path": str(out_path),
        "orig_sample_rate": orig_sr,
        "target_sample_rate": target_sr,
        "orig_rms": orig_channels_rms,
        "orig_dB_spl_equiv": orig_dB,
        "gain_applied": gain,
        "final_rms": rms(audio),
        "final_dB_spl_equiv": dB_spl_of_rms(rms(audio), ref_pressure),
        "peak_after_gain": peak,
        "clipping_avoided_by_rescale": clipped,
    }


# Parse command-line arguments for batch preprocessing.
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True, help="Root dir to search for *.wav (recursive).")
    p.add_argument("--output-dir", type=Path, required=True, help="Root dir for preprocessed output (mirrors input structure). Must not equal --input-dir.")
    p.add_argument("--target-sr", type=int, default=22050)
    p.add_argument("--target-dB-spl", type=float, default=65.0)
    p.add_argument("--ref-pressure", type=float, default=REFERENCE_PRESSURE_PA)
    p.add_argument("--pattern", default="*.wav")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


# Run recursive preprocessing and write a manifest for newly generated files.
def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if input_dir == output_dir:
        raise SystemExit("[ERROR] --output-dir must differ from --input-dir (will not overwrite originals).")
    if not input_dir.exists():
        raise SystemExit(f"[ERROR] Missing input dir: {input_dir}")

    wav_paths = sorted(input_dir.rglob(args.pattern))
    if not wav_paths:
        raise SystemExit(f"[ERROR] No files matching {args.pattern} found under {input_dir}")

    print(f"Input dir      : {input_dir}")
    print(f"Output dir     : {output_dir}")
    print(f"Target SR      : {args.target_sr} Hz")
    print(f"Target dB SPL  : {args.target_dB_spl} (ref={args.ref_pressure} Pa)")
    print(f"Files found    : {len(wav_paths)}")

    rows: list[dict[str, object]] = []
    for index, in_path in enumerate(wav_paths, start=1):
        rel = in_path.relative_to(input_dir)
        out_path = output_dir / rel
        if out_path.exists() and not args.overwrite:
            print(f"[{index:04d}/{len(wav_paths)}] skip existing {rel}")
            continue
        row = process_file(in_path, out_path, args.target_sr, args.target_dB_spl, args.ref_pressure)
        rows.append(row)
        print(f"[{index:04d}/{len(wav_paths)}] {rel} -> {row['final_dB_spl_equiv']:.2f} dB SPL equiv, sr={row['target_sample_rate']}")

    if rows:
        manifest_path = output_dir / "preprocessing_manifest.csv"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote manifest: {manifest_path}")
        n_clipped = sum(1 for r in rows if r["clipping_avoided_by_rescale"])
        if n_clipped:
            print(f"[WARN] {n_clipped} file(s) needed peak-rescaling to avoid clipping after gain.")
    print(f"Done. Processed {len(rows)} file(s); skipped {len(wav_paths) - len(rows)} existing.")


if __name__ == "__main__":
    main()
