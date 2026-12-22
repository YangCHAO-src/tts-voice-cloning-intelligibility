#!/usr/bin/env python3
"""Prepare selected clean speech for noise mixing.

The default ``local-tts`` profile averages channels, resamples with SoXR HQ,
scales whole-waveform RMS to 2e-5 * 10**(65/20) = 0.0355656
(-28.9794001 dBFS RMS), protects peaks, and writes mono PCM16.
The ``historical-human`` profile requires 22,050-Hz mono PCM16 test80 inputs,
removes DC, scales RMS to 10**((65-94)/20) = 0.0354813 (-29 dBFS RMS),
rejects clipping, and rounds samples to PCM16. WAV samples are dimensionless;
the numerical reference settings do not calibrate acoustic pressure.
Each run writes outside its input directory.
"""

from __future__ import annotations

import argparse
import csv
import math
import wave
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

REFERENCE_PRESSURE_PA = 2e-5  # Numerical reference used to compute the local-TTS target RMS.
HUMAN_SPEAKERS = {"ID01", "ID03", "ID04", "ID06", "ID07", "ID08", "ID09", "ID10", "ID11", "ID12"}
EXTRA_FIELDS = ["relative_path", "processing_profile", "requested_target_rms",
                "requested_target_rms_dbfs", "rms_gain_requested", "peak_before_protection",
                "peak_after_protection", "actual_effective_gain", "saved_file_rms_dbfs",
                "target_error_db", "peak_protection_applied", "processing_status"]


# Calculate local-TTS target RMS as ref_pressure * 10**(target_dB_spl/20).
def target_rms_for_dB_spl(target_dB_spl: float, ref_pressure: float = REFERENCE_PRESSURE_PA) -> float:
    return ref_pressure * (10 ** (target_dB_spl / 20))


# Average channels to mono before resampling and RMS scaling.
def load_mono(path: Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), always_2d=True, dtype="float64")
    if audio.shape[1] > 1:
        audio = audio.mean(axis=1)
    else:
        audio = audio[:, 0]
    return audio, sr


# Resample with SoXR HQ when the source and target rates differ.
def resample_to(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio
    return soxr.resample(audio, orig_sr, target_sr, quality="HQ")


# Measure digital RMS across the entire waveform, including silent samples.
def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0


# Calculate 20*log10(digital RMS/ref_pressure) for the named manifest field.
def dB_spl_of_rms(value_rms: float, ref_pressure: float = REFERENCE_PRESSURE_PA) -> float:
    if value_rms <= 0:
        return float("-inf")
    return 20 * np.log10(value_rms / ref_pressure)


# Scale local TTS clean speech and record any peak protection and saved-file deviation.
def process_file(
    in_path: Path,
    out_path: Path,
    target_sr: int,
    target_dB_spl: float,
    ref_pressure: float,
) -> dict[str, object]:
    audio, orig_sr = load_mono(in_path)
    if not audio.size:
        raise ValueError(f"Empty input WAV: {in_path}")
    if not np.all(np.isfinite(audio)):
        raise ValueError(f"Non-finite input samples: {in_path}")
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
    final_peak = float(np.max(np.abs(audio))) if audio.size else 0.0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), audio, target_sr, subtype="PCM_16")
    saved, _ = sf.read(str(out_path), dtype="float64")
    saved_rms = rms(saved)
    saved_dbfs = 20 * math.log10(saved_rms) if saved_rms > 0 else float("-inf")
    target_dbfs = 20 * math.log10(target_rms)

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
        "processing_profile": "local-tts",
        "requested_target_rms": target_rms,
        "requested_target_rms_dbfs": target_dbfs,
        "rms_gain_requested": gain,
        "peak_before_protection": peak,
        "peak_after_protection": final_peak,
        "actual_effective_gain": rms(audio) / current_rms if current_rms > 0 else 0.0,
        "saved_file_rms_dbfs": saved_dbfs,
        "target_error_db": saved_dbfs - target_dbfs,
        "peak_protection_applied": clipped,
        "processing_status": "silence_unscaled" if current_rms == 0 else "processed",
    }


# Remove DC, scale human test80 RMS to the configured target, then write PCM16.
def process_human_file(in_path: Path, out_path: Path, target_sr: int,
                       nominal_level: float, ref_db: float) -> dict[str, object]:
    """Prepare selected human-original test80 speech for noise mixing."""
    with wave.open(str(in_path), "rb") as source:
        if source.getframerate() != target_sr or source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError(f"Human input must be {target_sr}-Hz mono PCM16: {in_path}")
        raw = source.readframes(source.getnframes())
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if not audio.size:
        raise ValueError(f"Empty human input WAV: {in_path}")
    orig_rms = rms(audio)
    audio = audio - float(np.mean(audio))
    current_rms = rms(audio)
    if current_rms <= 0:
        raise ValueError(f"Silent human input WAV: {in_path}")
    target_rms = 10.0 ** ((nominal_level - ref_db) / 20.0)
    gain = target_rms / current_rms
    audio = audio * gain
    final_peak = float(np.max(np.abs(audio)))
    if final_peak >= 1.0:
        raise ValueError(f"Human RMS scaling would clip: {in_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Round scaled samples to PCM16 integers with NumPy's round-to-even rule.
    pcm = np.round(np.clip(audio, -1.0, 1.0 - 1.0 / 32768.0) * 32768.0).astype("<i2")
    with wave.open(str(out_path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(target_sr)
        output.writeframes(pcm.tobytes())
    saved_rms = rms(pcm.astype(np.float64) / 32768.0)
    saved_dbfs = 20 * math.log10(saved_rms) if saved_rms > 0 else float("-inf")
    target_dbfs = 20 * math.log10(target_rms)
    return {
        "input_path": str(in_path), "output_path": str(out_path),
        "orig_sample_rate": target_sr, "target_sample_rate": target_sr,
        "orig_rms": orig_rms, "orig_dB_spl_equiv": 20 * math.log10(orig_rms) + ref_db if orig_rms > 0 else float("-inf"),
        "gain_applied": gain, "final_rms": rms(audio),
        "final_dB_spl_equiv": 20 * math.log10(rms(audio)) + ref_db,
        "peak_after_gain": final_peak, "clipping_avoided_by_rescale": False,
        "processing_profile": "historical-human", "requested_target_rms": target_rms,
        "requested_target_rms_dbfs": target_dbfs, "rms_gain_requested": gain,
        "peak_before_protection": final_peak, "peak_after_protection": final_peak,
        "actual_effective_gain": gain, "saved_file_rms_dbfs": saved_dbfs,
        "target_error_db": saved_dbfs - target_dbfs,
        "peak_protection_applied": False, "processing_status": "processed",
    }


# Expand the 80 manifest names across the ten speakers and compare exact filenames.
def validate_human_test80(paths: list[Path], manifest: Path) -> None:
    """Require exactly the 800 selected human-original source WAVs."""
    if not manifest.exists():
        raise ValueError(f"Missing selected test80 manifest: {manifest}")
    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        expected_names = [row["File Name"] for row in csv.DictReader(handle)]
    if len(expected_names) != 80 or len(set(expected_names)) != 80:
        raise ValueError("Selected test manifest must contain 80 unique filenames")
    expected = {f"{speaker}_{name}" for speaker in HUMAN_SPEAKERS for name in expected_names}
    actual = {path.name for path in paths}
    if len(paths) != 800 or actual != expected:
        raise ValueError(f"Human test80 mismatch: files={len(paths)}, missing={len(expected-actual)}, extra={len(actual-expected)}")


# Select the local TTS or explicit human profile and collect batch paths.
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True, help="Root dir to search for *.wav (recursive).")
    p.add_argument("--output-dir", type=Path, required=True, help="Root dir for preprocessed output (mirrors input structure). Must not equal --input-dir.")
    p.add_argument("--target-sr", type=int, default=22050)
    p.add_argument("--target-dB-spl", type=float, default=65.0)
    p.add_argument("--ref-pressure", type=float, default=REFERENCE_PRESSURE_PA)
    p.add_argument("--profile", choices=["local-tts", "historical-human"], default="local-tts")
    p.add_argument("--human-ref-db", type=float, default=94.0,
                   help="Human profile: numerical dB offset assigned to digital RMS 1.0.")
    p.add_argument("--test-manifest", type=Path,
                   help="Required with historical-human: selected_test_sentences.csv.")
    p.add_argument("--pattern", default="*.wav")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


# Process one clean condition per run and include reused outputs in the manifest.
def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir == input_dir or input_dir in output_dir.parents:
        raise SystemExit("[ERROR] --output-dir must be outside --input-dir.")
    if not input_dir.exists():
        raise SystemExit(f"[ERROR] Missing input dir: {input_dir}")

    wav_paths = sorted(input_dir.rglob(args.pattern))
    if not wav_paths:
        raise SystemExit(f"[ERROR] No files matching {args.pattern} found under {input_dir}")
    if args.profile == "historical-human":
        if args.test_manifest is None:
            raise SystemExit("[ERROR] historical-human requires --test-manifest")
        if (args.target_sr != 22050 or args.target_dB_spl != 65.0
                or args.human_ref_db != 94.0 or args.ref_pressure != REFERENCE_PRESSURE_PA):
            raise SystemExit("[ERROR] historical-human requires 22,050 Hz and the 65/94 digital RMS settings; --ref-pressure belongs to local-tts")
        validate_human_test80(wav_paths, args.test_manifest.expanduser().resolve())

    print(f"Input dir      : {input_dir}")
    print(f"Output dir     : {output_dir}")
    print(f"Target SR      : {args.target_sr} Hz")
    target_rms = (target_rms_for_dB_spl(args.target_dB_spl, args.ref_pressure)
                  if args.profile == "local-tts" else
                  10.0 ** ((args.target_dB_spl - args.human_ref_db) / 20.0))
    print(f"Profile        : {args.profile}")
    print(f"Target RMS     : {target_rms:.12g} ({20 * math.log10(target_rms):.6f} dBFS RMS)")
    print("Target settings determine digital RMS; no acoustic calibration is applied.")
    print(f"Files found    : {len(wav_paths)}")

    rows: list[dict[str, object]] = []
    manifest_path = output_dir / "preprocessing_manifest.csv"
    output_dir.mkdir(parents=True, exist_ok=True)
    incomplete_marker = output_dir / "RUN_INCOMPLETE"
    incomplete_marker.write_text("Preprocessing has not completed; do not treat this directory as a complete run.\n", encoding="utf-8")
    prior: dict[str, dict[str, str]] = {}
    if manifest_path.exists():
        with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
            prior = {row.get("relative_path", ""): row for row in csv.DictReader(handle)}
    skipped = 0
    for index, in_path in enumerate(wav_paths, start=1):
        rel = in_path.relative_to(input_dir)
        out_path = output_dir / rel
        if out_path.exists() and not args.overwrite:
            print(f"[{index:04d}/{len(wav_paths)}] skip existing {rel}")
            skipped += 1
            previous = prior.get(str(rel), {})
            saved, _ = sf.read(str(out_path), dtype="float64")
            saved_rms = rms(saved)
            saved_dbfs = 20 * math.log10(saved_rms) if saved_rms > 0 else float("-inf")
            row = {field: previous.get(field, "") for field in [
                "input_path", "output_path", "orig_sample_rate", "target_sample_rate",
                "orig_rms", "orig_dB_spl_equiv", "gain_applied", "final_rms",
                "final_dB_spl_equiv", "peak_after_gain", "clipping_avoided_by_rescale", *EXTRA_FIELDS,
            ]}
            row.update({"input_path": str(in_path), "output_path": str(out_path),
                        "relative_path": str(rel), "processing_profile": args.profile,
                        "requested_target_rms": target_rms,
                        "requested_target_rms_dbfs": 20 * math.log10(target_rms),
                        "saved_file_rms_dbfs": saved_dbfs,
                        "target_error_db": saved_dbfs - 20 * math.log10(target_rms),
                        "processing_status": "reused" if previous else "reused_without_prior_manifest"})
            rows.append(row)
            continue
        if args.profile == "local-tts":
            row = process_file(in_path, out_path, args.target_sr, args.target_dB_spl, args.ref_pressure)
        else:
            row = process_human_file(in_path, out_path, args.target_sr, args.target_dB_spl, args.human_ref_db)
        row["relative_path"] = str(rel)
        rows.append(row)
        print(f"[{index:04d}/{len(wav_paths)}] {rel} -> {row['saved_file_rms_dbfs']:.3f} dBFS RMS")

    if rows:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote manifest: {manifest_path}")
        n_clipped = sum(1 for r in rows if r["clipping_avoided_by_rescale"] is True or r["clipping_avoided_by_rescale"] == "True")
        if n_clipped:
            print(f"[WARN] {n_clipped} file(s) needed peak-rescaling to avoid clipping after gain.")
    incomplete_marker.unlink()
    print(f"Done. Processed {len(rows) - skipped} file(s); reused {skipped} existing.")


if __name__ == "__main__":
    main()
