#!/usr/bin/env python3
"""Mix all clean ARU/TTS/ElevenLabs stimuli with speech-shaped noise."""

from __future__ import annotations

import argparse
import csv
import math
import re
import shutil
import wave
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly


TTS_DIR = Path("<PROJECT_ROOT>")
DEFAULT_SSN_WAV = TTS_DIR / "data" / "noise" / "ssn" / "ssn.wav"
DEFAULT_OUTPUT_DIR = TTS_DIR / "stimuli" / "noisy_ssn"
DEFAULT_TRANSCRIPT_CSV = TTS_DIR / "global_aru_data_manifests" / "selected_test_sentences.csv"

CONDITIONS = [
    {
        "condition_id": "human_original",
        "condition_label": "Human original",
        "model": "Human original",
        "version": "human",
        "root": TTS_DIR / "ARU_22kHz_test",
    },
    {
        "condition_id": "xtts_v2_zeroshot",
        "condition_label": "XTTS-v2 zero-shot",
        "model": "XTTS-v2",
        "version": "zero-shot",
        "root": TTS_DIR / "xtts_aru_finetune" / "zeroshot_self_ref_preprocessed",
    },
    {
        "condition_id": "xtts_v2_finetune",
        "condition_label": "XTTS-v2 fine-tuned",
        "model": "XTTS-v2",
        "version": "fine-tuning",
        "root": TTS_DIR
        / "xtts_aru_finetune"
        / "outputs"
        / "final_test80_H_ref10_gcl15_20260601_all10speakers_preprocessed",
    },
    {
        "condition_id": "f5_tts_zeroshot",
        "condition_label": "F5-TTS zero-shot",
        "model": "F5-TTS",
        "version": "zero-shot",
        "root": TTS_DIR / "F5_TTS" / "F5_zeroshot" / "zeroshot_self_ref_preprocessed",
    },
    {
        "condition_id": "f5_tts_finetune",
        "condition_label": "F5-TTS fine-tuned",
        "model": "F5-TTS",
        "version": "fine-tuning",
        "root": TTS_DIR
        / "F5_TTS"
        / "F5_finetuning"
        / "outputs"
        / "final_test80_seed666_all_speakers_preprocessed",
    },
    {
        "condition_id": "fish_audio_zeroshot",
        "condition_label": "Fish Audio zero-shot",
        "model": "Fish Audio",
        "version": "zero-shot",
        "root": TTS_DIR / "Fish_Audio_S2_Pro" / "zero_shot" / "zeroshot_self_ref_preprocessed",
    },
    {
        "condition_id": "fish_audio_finetune",
        "condition_label": "Fish Audio fine-tuned",
        "model": "Fish Audio",
        "version": "fine-tuning",
        "root": TTS_DIR
        / "Fish_Audio_S2_Pro"
        / "test80"
        / "lora_r32_fast_ar_lr1e4_refA_job624202"
        / "test80_generations_preprocessed",
    },
    {
        "condition_id": "cosyvoice3_zeroshot",
        "condition_label": "CosyVoice3 zero-shot",
        "model": "CosyVoice3",
        "version": "zero-shot",
        "root": TTS_DIR / "Fun-CosyVoice3" / "zero_shot" / "zeroshot_self_ref_preprocessed",
    },
    {
        "condition_id": "cosyvoice3_finetune",
        "condition_label": "CosyVoice3 fine-tuned",
        "model": "CosyVoice3",
        "version": "fine-tuning",
        "root": TTS_DIR
        / "Fun-CosyVoice3"
        / "fine_tuning"
        / "outputs"
        / "generated_test80_ar_lora_preprocessed",
    },
    {
        "condition_id": "elevenlabs_clone",
        "condition_label": "ElevenLabs clone",
        "model": "ElevenLabs",
        "version": "clone",
        "root": TTS_DIR / "ElevenLabs_cloned_voice_test80_by_speaker",
    },
]

ARU_RE = re.compile(
    r"^(ID\d+)_ARU_Fs=65536Hz_Standard speech - List (\d+) - Sentence (\d+) - Version 1_0\.wav$",
    re.IGNORECASE,
)
KEY_PATTERNS = [
    re.compile(r"^(ID\d+).*?L(\d{1,2})S(\d{1,2}).*?\.wav$", re.IGNORECASE),
    re.compile(r"^(ID\d+).*?List[ _-]*(\d+).*?Sentence[ _-]*(\d+).*?\.wav$", re.IGNORECASE),
    re.compile(r"^(ID\d+).*?list(\d+).*?sent(?:ence)?(\d+).*?\.wav$", re.IGNORECASE),
]
ELEVEN_RE = re.compile(r"^voice_(\d{2})_clone_(\d{3})\.wav$", re.IGNORECASE)


# Parse command-line settings for the four-SNR SSN mixing run.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise-wav", type=Path, default=DEFAULT_SSN_WAV)
    parser.add_argument("--transcript-csv", type=Path, default=DEFAULT_TRANSCRIPT_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--snrs-db", type=float, nargs="+", default=[-6, -3, 0, 3])
    parser.add_argument("--seed", type=int, default=20260703)
    parser.add_argument("--target-sr", type=int, default=22050)
    parser.add_argument("--target-output-spl", type=float, default=65.0)
    parser.add_argument("--spl-ref-db", type=float, default=94.0)
    parser.add_argument("--remove-dc", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


# Compute linear RMS for a waveform, returning zero for empty arrays.
def rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0


# Return the maximum absolute sample value for clipping checks.
def peak(samples: np.ndarray) -> float:
    return float(np.max(np.abs(samples))) if samples.size else 0.0


# Convert a linear full-scale value to dBFS, preserving silence as -inf.
def dbfs_from_linear(value: float) -> float:
    if value <= 0.0 or not math.isfinite(value):
        return -math.inf
    return 20.0 * math.log10(value)


# Convert waveform RMS to the SPL convention used for this stimulus set.
def spl_from_rms(value: float, spl_ref_db: float) -> float:
    return dbfs_from_linear(value) + spl_ref_db


# Convert the target SPL convention back to a linear waveform RMS.
def linear_rms_for_spl(spl_db: float, spl_ref_db: float) -> float:
    return 10.0 ** ((spl_db - spl_ref_db) / 20.0)


# Format an SNR value for stable file and folder names.
def snr_label(snr_db: float) -> str:
    if abs(snr_db - round(snr_db)) < 1e-9:
        value = int(round(snr_db))
        return f"m{abs(value)}dB" if value < 0 else f"p{value}dB"
    text = f"{snr_db:.1f}".replace("-", "m").replace("+", "p").replace(".", "p")
    if not text.startswith("m") and not text.startswith("p"):
        text = "p" + text
    return f"{text}dB"


# Format an SNR value for human-readable CSV output.
def display_snr(snr_db: float) -> str:
    if abs(snr_db - round(snr_db)) < 1e-9:
        return f"{int(round(snr_db)):+d}"
    return f"{snr_db:+.1f}"


# Read a WAV file into normalized mono floating-point samples.
def read_wav_float(path: Path) -> tuple[np.ndarray, int, int, int]:
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        sample_width = wav.getsampwidth()
        frames = wav.getnframes()
        raw = wav.readframes(frames)

    if sample_width == 1:
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
        data = (data - 128.0) / 128.0
    elif sample_width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sample_width == 3:
        bytes_ = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            bytes_[:, 0].astype(np.int32)
            | (bytes_[:, 1].astype(np.int32) << 8)
            | (bytes_[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        data = signed.astype(np.float64) / 8388608.0
    elif sample_width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width: {sample_width} bytes")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, sample_rate, channels, sample_width


# Write mono floating-point samples as clipped PCM16 WAV.
def write_pcm16(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0 - (1.0 / 32768.0))
    pcm = np.round(clipped * 32768.0).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(sample_rate))
        wav.writeframes(pcm.tobytes())


# Resample a waveform to the target sample rate only when required.
def resample_if_needed(samples: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    if source_sr == target_sr:
        return samples
    gcd = math.gcd(int(source_sr), int(target_sr))
    return resample_poly(samples, target_sr // gcd, source_sr // gcd).astype(np.float64, copy=False)


# Apply the lightweight signal preparation used before SNR scaling.
def prepare_signal(samples: np.ndarray, remove_dc: bool) -> np.ndarray:
    samples = samples.astype(np.float64, copy=False)
    if remove_dc:
        samples = samples - float(np.mean(samples))
    return samples


# Parse ARU-style or TTS-style filenames into speaker and sentence metadata.
def parse_aru_or_tts_key(path: Path) -> dict[str, object]:
    match = ARU_RE.match(path.name)
    if match:
        speaker, list_id, sentence_id = match.groups()
        base_name = path.name[len(speaker) + 1 :]
        return {
            "speaker": speaker,
            "list": int(list_id),
            "sentence": int(sentence_id),
            "sentence_key": f"L{int(list_id):02d}S{int(sentence_id):02d}",
            "base_name": base_name,
        }
    for pattern in KEY_PATTERNS:
        match = pattern.search(path.name)
        if match:
            speaker, list_id, sentence_id = match.groups()
            return {
                "speaker": speaker,
                "list": int(list_id),
                "sentence": int(sentence_id),
                "sentence_key": f"L{int(list_id):02d}S{int(sentence_id):02d}",
                "base_name": f"ARU_Fs=65536Hz_Standard speech - List {int(list_id)} - Sentence {int(sentence_id)} - Version 1_0.wav",
            }
    raise ValueError(f"Could not parse speaker/list/sentence from {path.name}")


# Parse ElevenLabs filenames into the shared speaker/sentence metadata schema.
def parse_elevenlabs_key(path: Path) -> dict[str, object]:
    match = ELEVEN_RE.match(path.name)
    if not match:
        raise ValueError(f"Unexpected ElevenLabs clone filename: {path.name}")
    voice, sentence_index = match.groups()
    speaker = f"ID{voice}"
    if path.parent.name != speaker:
        raise ValueError(f"Folder/name speaker mismatch: {path}")
    sentence = int(sentence_index)
    return {
        "speaker": speaker,
        "list": 0,
        "sentence": sentence,
        "sentence_key": f"S{sentence:03d}",
        "base_name": path.name,
    }


# Load the selected test80 transcript table for manifest annotation.
def load_transcripts(path: Path) -> dict[tuple[int, int], str]:
    transcripts: dict[tuple[int, int], str] = {}
    if not path.exists():
        return transcripts
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            try:
                parsed = parse_aru_or_tts_key(Path("ID00_" + row["File Name"]))
            except Exception:
                continue
            transcripts[(int(parsed["list"]), int(parsed["sentence"]))] = row.get("Transcript", "")
    return transcripts


# Collect and validate the 800 clean WAVs for one speech condition.
def collect_condition_rows(
    condition: dict[str, object],
    transcripts: dict[tuple[int, int], str],
) -> list[dict[str, object]]:
    root = Path(condition["root"])
    if not root.exists():
        raise FileNotFoundError(root)
    rows: list[dict[str, object]] = []
    for wav_path in sorted(root.rglob("*.wav")):
        if condition["condition_id"] == "elevenlabs_clone":
            parsed = parse_elevenlabs_key(wav_path)
            transcript = ""
        else:
            parsed = parse_aru_or_tts_key(wav_path)
            transcript = transcripts.get((int(parsed["list"]), int(parsed["sentence"])), "")
        rows.append(
            {
                "condition_id": condition["condition_id"],
                "condition_label": condition["condition_label"],
                "model": condition["model"],
                "version": condition["version"],
                "condition_root": root.as_posix(),
                "speaker": parsed["speaker"],
                "list": parsed["list"],
                "sentence": parsed["sentence"],
                "sentence_key": parsed["sentence_key"],
                "base_name": parsed["base_name"],
                "transcript": transcript,
                "speech_wav": wav_path,
            }
        )

    rows.sort(key=lambda row: (str(row["speaker"]), int(row["list"]), int(row["sentence"]), str(row["speech_wav"])))
    counts = Counter(str(row["speaker"]) for row in rows)
    unique_keys = {(row["speaker"], row["list"], row["sentence"]) for row in rows}
    if len(rows) != 800 or any(counts[speaker] != 80 for speaker in counts):
        raise RuntimeError(
            f"{condition['condition_id']} expected 800 wavs and 80 per speaker; got {len(rows)}, {dict(sorted(counts.items()))}"
        )
    if len(unique_keys) != 800:
        raise RuntimeError(f"{condition['condition_id']} has duplicate speaker/sentence keys")
    return rows


# Slice a same-duration SSN segment, wrapping only if the segment exceeds the noise.
def get_noise_segment(noise: np.ndarray, length: int, start: int) -> np.ndarray:
    if length <= noise.size and start + length <= noise.size:
        return noise[start : start + length]
    indices = (np.arange(length) + start) % noise.size
    return noise[indices]


# Scale SSN to the requested SNR, mix it with speech, and normalize final level.
def mix_at_snr(
    speech: np.ndarray,
    noise_segment: np.ndarray,
    snr_db: float,
    target_output_rms: float,
) -> tuple[np.ndarray, dict[str, float]]:
    speech_rms = rms(speech)
    noise_rms = rms(noise_segment)
    if speech_rms <= 0.0:
        raise ValueError("Speech RMS is zero")
    if noise_rms <= 0.0:
        raise ValueError("Noise segment RMS is zero")
    desired_noise_rms = speech_rms / (10.0 ** (snr_db / 20.0))
    scaled_noise = noise_segment * (desired_noise_rms / noise_rms)
    mixed = speech + scaled_noise
    mixed_rms = rms(mixed)
    if mixed_rms <= 0.0:
        raise ValueError("Mixed RMS is zero")
    output = mixed * (target_output_rms / mixed_rms)
    achieved_snr = 20.0 * math.log10(speech_rms / rms(scaled_noise))
    return output, {
        "speech_rms": speech_rms,
        "noise_segment_rms_before_scale": noise_rms,
        "scaled_noise_rms": rms(scaled_noise),
        "mixed_rms_before_final_scale": mixed_rms,
        "achieved_snr_db_before_final_scale": achieved_snr,
        "output_rms": rms(output),
        "output_peak": peak(output),
    }


# Write a list of dictionaries to CSV with a stable column order.
def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# Run the full 10-condition x 4-SNR mixing job and write manifests/QC summaries.
def main() -> None:
    args = parse_args()
    if not args.noise_wav.exists():
        raise SystemExit(f"SSN wav does not exist: {args.noise_wav}")

    wav_root = args.output_dir / "mixed_wavs"
    manifests_dir = args.output_dir / "manifests"
    metadata_dir = args.output_dir / "metadata"
    logs_dir = args.output_dir / "logs"
    scripts_dir = args.output_dir / "scripts"
    existing_wavs = list(wav_root.rglob("*.wav")) if wav_root.exists() else []
    if existing_wavs and not args.overwrite:
        raise SystemExit(f"Output already contains {len(existing_wavs)} wavs. Re-run with --overwrite.")

    transcripts = load_transcripts(args.transcript_csv)
    rng = np.random.default_rng(args.seed)
    noise, noise_sr, noise_channels, noise_sample_width = read_wav_float(args.noise_wav)
    noise = resample_if_needed(noise, noise_sr, args.target_sr)
    noise = prepare_signal(noise, args.remove_dc)
    target_output_rms = linear_rms_for_spl(args.target_output_spl, args.spl_ref_db)

    manifest_rows: list[dict[str, object]] = []
    clean_summary_rows: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []
    total_clean = 0

    for condition in CONDITIONS:
        rows = collect_condition_rows(condition, transcripts)
        total_clean += len(rows)
        counts = Counter(str(row["speaker"]) for row in rows)
        clean_summary_rows.append(
            {
                "condition_id": condition["condition_id"],
                "condition_label": condition["condition_label"],
                "model": condition["model"],
                "version": condition["version"],
                "condition_root": Path(condition["root"]).as_posix(),
                "n_clean_wavs": len(rows),
                "speaker_counts": "; ".join(f"{speaker}:{count}" for speaker, count in sorted(counts.items())),
                "n_output_wavs_expected": len(rows) * len(args.snrs_db),
            }
        )

        for i, row in enumerate(rows, start=1):
            speech_path = Path(row["speech_wav"])
            try:
                speech, speech_sr, speech_channels, speech_sample_width = read_wav_float(speech_path)
                speech = resample_if_needed(speech, speech_sr, args.target_sr)
                speech = prepare_signal(speech, args.remove_dc)
                if speech.size > noise.size:
                    start_sample = int(rng.integers(0, noise.size))
                    noise_start_policy = "random_circular_start_noise_shorter_than_speech"
                else:
                    start_sample = int(rng.integers(0, noise.size - speech.size + 1))
                    noise_start_policy = "random_contiguous_segment"
                noise_segment = get_noise_segment(noise, speech.size, start_sample)
                duration_sec = speech.size / args.target_sr

                for snr_db in args.snrs_db:
                    label = snr_label(float(snr_db))
                    out_name = f"{speech_path.stem}__SSN_SNR{label}.wav"
                    out_path = (
                        wav_root
                        / str(row["condition_id"])
                        / f"SNR_{label}"
                        / str(row["speaker"])
                        / out_name
                    )
                    output, metrics = mix_at_snr(speech, noise_segment, float(snr_db), target_output_rms)
                    if peak(output) >= 1.0:
                        raise ValueError(f"Output would clip at SNR {snr_db:g} dB")
                    write_pcm16(out_path, output, args.target_sr)
                    manifest_rows.append(
                        {
                            "condition_id": row["condition_id"],
                            "condition_label": row["condition_label"],
                            "model": row["model"],
                            "version": row["version"],
                            "speaker": row["speaker"],
                            "list": row["list"],
                            "sentence": row["sentence"],
                            "sentence_key": row["sentence_key"],
                            "base_name": row["base_name"],
                            "transcript": row["transcript"],
                            "snr_db": float(snr_db),
                            "snr_label": display_snr(float(snr_db)),
                            "speech_wav": speech_path.as_posix(),
                            "noise_wav": args.noise_wav.as_posix(),
                            "noise_start_sample": start_sample,
                            "noise_start_sec": start_sample / args.target_sr,
                            "noise_start_policy": noise_start_policy,
                            "duration_sec": duration_sec,
                            "speech_source_sample_rate": speech_sr,
                            "speech_source_channels": speech_channels,
                            "speech_source_sample_width_bytes": speech_sample_width,
                            "noise_source_sample_rate": noise_sr,
                            "noise_source_channels": noise_channels,
                            "noise_source_sample_width_bytes": noise_sample_width,
                            "output_sample_rate": args.target_sr,
                            "speech_rms_dbfs": dbfs_from_linear(metrics["speech_rms"]),
                            "speech_spl_db": spl_from_rms(metrics["speech_rms"], args.spl_ref_db),
                            "noise_segment_rms_before_scale_dbfs": dbfs_from_linear(
                                metrics["noise_segment_rms_before_scale"]
                            ),
                            "scaled_noise_rms_dbfs": dbfs_from_linear(metrics["scaled_noise_rms"]),
                            "achieved_snr_db_before_final_scale": metrics["achieved_snr_db_before_final_scale"],
                            "mixed_rms_before_final_scale_dbfs": dbfs_from_linear(
                                metrics["mixed_rms_before_final_scale"]
                            ),
                            "output_rms_dbfs": dbfs_from_linear(metrics["output_rms"]),
                            "output_spl_db": spl_from_rms(metrics["output_rms"], args.spl_ref_db),
                            "output_peak_dbfs": dbfs_from_linear(metrics["output_peak"]),
                            "output_wav": out_path.as_posix(),
                        }
                    )
            except Exception as exc:  # noqa: BLE001
                errors.append(
                    {
                        "condition_id": condition["condition_id"],
                        "speech_wav": speech_path.as_posix(),
                        "error": repr(exc),
                    }
                )

            if i % 100 == 0:
                print(f"{condition['condition_id']}: processed {i}/{len(rows)} clean wavs...")

    if errors:
        write_csv(logs_dir / "ssn_mix_errors.csv", errors, ["condition_id", "speech_wav", "error"])
        raise SystemExit(f"Stopped with {len(errors)} errors; see {logs_dir / 'ssn_mix_errors.csv'}")

    manifest_fields = [
        "condition_id",
        "condition_label",
        "model",
        "version",
        "speaker",
        "list",
        "sentence",
        "sentence_key",
        "base_name",
        "transcript",
        "snr_db",
        "snr_label",
        "speech_wav",
        "noise_wav",
        "noise_start_sample",
        "noise_start_sec",
        "noise_start_policy",
        "duration_sec",
        "speech_source_sample_rate",
        "speech_source_channels",
        "speech_source_sample_width_bytes",
        "noise_source_sample_rate",
        "noise_source_channels",
        "noise_source_sample_width_bytes",
        "output_sample_rate",
        "speech_rms_dbfs",
        "speech_spl_db",
        "noise_segment_rms_before_scale_dbfs",
        "scaled_noise_rms_dbfs",
        "achieved_snr_db_before_final_scale",
        "mixed_rms_before_final_scale_dbfs",
        "output_rms_dbfs",
        "output_spl_db",
        "output_peak_dbfs",
        "output_wav",
    ]
    manifest_path = manifests_dir / "ssn_all_conditions_4snr_manifest.csv"
    write_csv(manifest_path, manifest_rows, manifest_fields)

    summary_rows: list[dict[str, object]] = []
    grouped: dict[tuple[str, float], list[dict[str, object]]] = defaultdict(list)
    for row in manifest_rows:
        grouped[(str(row["condition_id"]), float(row["snr_db"]))].append(row)
    for (condition_id, snr_db), rows in sorted(grouped.items()):
        first = rows[0]
        summary_rows.append(
            {
                "condition_id": condition_id,
                "condition_label": first["condition_label"],
                "model": first["model"],
                "version": first["version"],
                "snr_db": snr_db,
                "snr_label": display_snr(snr_db),
                "n_files": len(rows),
                "mean_speech_spl_db": float(np.mean([float(row["speech_spl_db"]) for row in rows])),
                "mean_achieved_snr_db": float(
                    np.mean([float(row["achieved_snr_db_before_final_scale"]) for row in rows])
                ),
                "mean_output_spl_db": float(np.mean([float(row["output_spl_db"]) for row in rows])),
                "max_output_peak_dbfs": float(np.max([float(row["output_peak_dbfs"]) for row in rows])),
                "min_output_peak_dbfs": float(np.min([float(row["output_peak_dbfs"]) for row in rows])),
                "n_random_contiguous_segments": sum(
                    row["noise_start_policy"] == "random_contiguous_segment" for row in rows
                ),
                "n_random_circular_segments": sum(
                    row["noise_start_policy"] == "random_circular_start_noise_shorter_than_speech" for row in rows
                ),
            }
        )
    write_csv(
        manifests_dir / "ssn_all_conditions_4snr_summary_by_condition_snr.csv",
        summary_rows,
        [
            "condition_id",
            "condition_label",
            "model",
            "version",
            "snr_db",
            "snr_label",
            "n_files",
            "mean_speech_spl_db",
            "mean_achieved_snr_db",
            "mean_output_spl_db",
            "max_output_peak_dbfs",
            "min_output_peak_dbfs",
            "n_random_contiguous_segments",
            "n_random_circular_segments",
        ],
    )
    write_csv(
        manifests_dir / "ssn_clean_input_summary.csv",
        clean_summary_rows,
        [
            "condition_id",
            "condition_label",
            "model",
            "version",
            "condition_root",
            "n_clean_wavs",
            "speaker_counts",
            "n_output_wavs_expected",
        ],
    )

    metadata_rows = [
        {"key": "noise_wav", "value": args.noise_wav.as_posix()},
        {"key": "output_dir", "value": args.output_dir.as_posix()},
        {"key": "n_conditions", "value": len(CONDITIONS)},
        {"key": "n_clean_wavs_total", "value": total_clean},
        {"key": "snrs_db", "value": ", ".join(str(float(snr)) for snr in args.snrs_db)},
        {"key": "n_output_wavs", "value": len(manifest_rows)},
        {"key": "random_seed", "value": args.seed},
        {"key": "target_sample_rate", "value": args.target_sr},
        {"key": "target_output_spl_db", "value": args.target_output_spl},
        {"key": "spl_ref_db_for_rms_1", "value": args.spl_ref_db},
        {"key": "remove_dc_before_mixing", "value": args.remove_dc},
        {"key": "noise_source_sample_rate", "value": noise_sr},
        {"key": "noise_source_channels", "value": noise_channels},
        {"key": "noise_source_sample_width_bytes", "value": noise_sample_width},
        {"key": "noise_duration_sec", "value": noise.size / args.target_sr},
        {
            "key": "noise_segment_policy",
            "value": (
                "one random same-duration SSN segment per clean wav; the same segment start is reused across SNRs; "
                "circular wrapping is available if any speech exceeds the noise length"
            ),
        },
        {
            "key": "mixing_steps",
            "value": (
                "read clean stimulus; remove DC; take same-duration SSN segment; scale noise to target SNR "
                "relative to clean speech RMS; add; scale mixed waveform to 65 dB SPL convention; save mono PCM16 WAV"
            ),
        },
    ]
    write_csv(metadata_dir / "ssn_all_conditions_4snr_metadata.csv", metadata_rows, ["key", "value"])

    scripts_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__), scripts_dir / "mix_all_conditions_with_ssn.py")

    print(f"conditions={len(CONDITIONS)}")
    print(f"clean_wavs_total={total_clean}")
    print(f"output_wavs={len(manifest_rows)}")
    print(f"manifest={manifest_path}")
    print(f"output_dir={args.output_dir}")


if __name__ == "__main__":
    main()
