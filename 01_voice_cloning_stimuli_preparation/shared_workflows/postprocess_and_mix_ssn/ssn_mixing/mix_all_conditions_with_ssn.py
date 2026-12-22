#!/usr/bin/env python3
"""Mix ten clean conditions with duration-matched speech-shaped noise.

For each utterance one random masker segment is used across -6/-3/0/+3 dB
SNR versions. Noise RMS is set relative to whole-waveform speech RMS. The
speech-plus-noise mixture is then scaled to 10**((65-94)/20) = 0.0354813 RMS
(-29 dBFS) at the default settings. WAV samples are dimensionless, and no
acoustic calibration is applied. --validate-only checks pairing/counts
without generating audio or writing to the output directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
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
DEFAULT_ELEVENLABS_MAP = Path(__file__).with_name("elevenlabs_sentence_order_map.csv")
EXPECTED_SPEAKERS = {"ID01", "ID03", "ID04", "ID06", "ID07", "ID08", "ID09", "ID10", "ID11", "ID12"}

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


# Read the ten-condition input mapping, SNRs, digital target, and QC settings.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, help="Root used to resolve relative condition/noise paths.")
    parser.add_argument("--condition-roots-json", type=Path,
                        help="JSON object mapping all ten condition IDs to clean input directories.")
    parser.add_argument("--human-clean-root", type=Path,
                        help="Human clean directory when using the built-in roots for other conditions.")
    parser.add_argument("--elevenlabs-map", type=Path, default=DEFAULT_ELEVENLABS_MAP)
    parser.add_argument("--validate-only", action="store_true",
                        help="Check ten-condition identity/counts and expected outputs; write no audio.")
    parser.add_argument("--qc-saved", action="store_true",
                        help="Re-read written PCM16 files and append saved-file RMS/peak/format QC.")
    parser.add_argument("--qc-rms-tolerance-db", type=float, default=0.01,
                        help="Saved PCM16 RMS warning threshold; no audio is changed.")
    parser.add_argument("--low-rms-dbfs", type=float, default=-60.0,
                        help="Flag, but do not alter, unusually quiet clean inputs.")
    parser.add_argument("--noise-wav", type=Path)
    parser.add_argument("--transcript-csv", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--snrs-db", type=float, nargs="+", default=[-6, -3, 0, 3])
    parser.add_argument("--seed", type=int, default=20260703)
    parser.add_argument("--target-sr", type=int, default=22050)
    parser.add_argument("--target-output-spl", type=float, default=65.0)
    parser.add_argument("--spl-ref-db", type=float, default=94.0)
    parser.add_argument("--remove-dc", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


# Resolve ten clean input roots from the JSON mapping or built-in condition paths.
def resolve_inputs(args: argparse.Namespace) -> tuple[list[dict[str, object]], Path, Path, Path]:
    """Return condition, noise, transcript, and output paths in condition order."""
    root = args.project_root.expanduser().resolve() if args.project_root else None
    if root is None:
        raise ValueError("Supply --project-root and either --condition-roots-json or --human-clean-root")
    conditions = []
    overrides: dict[str, str] = {}
    if args.condition_roots_json:
        with args.condition_roots_json.open(encoding="utf-8") as handle:
            overrides = json.load(handle)
        expected = {str(c["condition_id"]) for c in CONDITIONS}
        if set(overrides) != expected:
            raise ValueError(f"Condition-root IDs differ: missing={sorted(expected-set(overrides))}, extra={sorted(set(overrides)-expected)}")
    elif args.human_clean_root is None:
        raise ValueError("Supply --condition-roots-json or --human-clean-root; human clean input must be prepared for noise mixing")
    for condition in CONDITIONS:
        item = dict(condition)
        condition_id = str(item["condition_id"])
        if overrides:
            candidate = Path(overrides[condition_id]).expanduser()
        elif condition_id == "human_original":
            candidate = args.human_clean_root.expanduser()
        else:
            candidate = Path(item["root"]).relative_to(TTS_DIR)
        item["root"] = (candidate if candidate.is_absolute() else root / candidate).resolve()
        conditions.append(item)
    noise = args.noise_wav or Path("noise/ssn/ssn.wav")
    transcript = args.transcript_csv or Path(__file__).resolve().parents[3] / "global_aru_data_manifests/selected_test_sentences.csv"
    output = args.output_dir or root / "stimuli/noisy_ssn"
    return (conditions,
            (noise if noise.is_absolute() else root / noise).resolve(),
            (transcript if transcript.is_absolute() else root / transcript).resolve(),
            (output if output.is_absolute() else root / output).resolve())


# Check that sequence numbers 001-080 map uniquely to selected ARU sentences.
def load_elevenlabs_map(path: Path, transcripts: dict[tuple[int, int], str]) -> dict[int, tuple[str, str]]:
    if not path.exists():
        raise ValueError(f"Missing explicit ElevenLabs sequence mapping: {path}")
    mapping: dict[int, tuple[str, str]] = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            order = int(row["sentence_order"])
            key = row["aru_sentence_key"]
            match = re.fullmatch(r"L(\d{2})S(\d{2})", key)
            if not match or order in mapping:
                raise ValueError(f"Invalid/duplicate ElevenLabs mapping row: {row}")
            transcript = transcripts.get((int(match[1]), int(match[2])))
            if transcript is None or transcript != row["transcript"]:
                raise ValueError(f"ElevenLabs mapping disagrees with selected test transcript: {row}")
            mapping[order] = (key, transcript)
    if set(mapping) != set(range(1, 81)) or len({v[0] for v in mapping.values()}) != 80:
        raise ValueError("ElevenLabs mapping must contain 001-080 and 80 unique ARU identities")
    return mapping


# Use whole-waveform digital RMS for both SNR scaling and final mixture level.
def rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0


# Measure absolute sample peak before the PCM16 clipping check.
def peak(samples: np.ndarray) -> float:
    return float(np.max(np.abs(samples))) if samples.size else 0.0


# Express digital amplitudes relative to full scale; represent silence as -inf.
def dbfs_from_linear(value: float) -> float:
    if value <= 0.0 or not math.isfinite(value):
        return -math.inf
    return 20.0 * math.log10(value)


# Stream large WAV files in blocks when recording provenance hashes.
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# Calculate 20*log10(digital RMS) + spl_ref_db for the named manifest field.
def spl_from_rms(value: float, spl_ref_db: float) -> float:
    return dbfs_from_linear(value) + spl_ref_db


# Calculate target RMS as 10**((spl_db - spl_ref_db)/20).
def linear_rms_for_spl(spl_db: float, spl_ref_db: float) -> float:
    return 10.0 ** ((spl_db - spl_ref_db) / 20.0)


# Use m/p prefixes so negative and positive SNRs remain safe in filenames.
def snr_label(snr_db: float) -> str:
    if abs(snr_db - round(snr_db)) < 1e-9:
        value = int(round(snr_db))
        return f"m{abs(value)}dB" if value < 0 else f"p{value}dB"
    text = f"{snr_db:.1f}".replace("-", "m").replace("+", "p").replace(".", "p")
    if not text.startswith("m") and not text.startswith("p"):
        text = "p" + text
    return f"{text}dB"


# Show the SNR sign explicitly in human-readable manifest fields.
def display_snr(snr_db: float) -> str:
    if abs(snr_db - round(snr_db)) < 1e-9:
        return f"{int(round(snr_db)):+d}"
    return f"{snr_db:+.1f}"


# Decode integer PCM widths into mono float samples while retaining source format metadata.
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


# Round full-scale float samples to mono signed PCM16.
def write_pcm16(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0 - (1.0 / 32768.0))
    pcm = np.round(clipped * 32768.0).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(sample_rate))
        wav.writeframes(pcm.tobytes())


# Resample with a rational polyphase filter when sample rates differ.
def resample_if_needed(samples: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    if source_sr == target_sr:
        return samples
    gcd = math.gcd(int(source_sr), int(target_sr))
    return resample_poly(samples, target_sr // gcd, source_sr // gcd).astype(np.float64, copy=False)


# Optionally remove the mean before measuring RMS and mixing.
def prepare_signal(samples: np.ndarray, remove_dc: bool) -> np.ndarray:
    samples = samples.astype(np.float64, copy=False)
    if remove_dc:
        samples = samples - float(np.mean(samples))
    return samples


# Recover speaker and ARU sentence IDs from source or generated WAV names.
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


# Check that the ElevenLabs voice number agrees with its speaker folder.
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


# Read the selected test80 list and require 80 distinct ARU sentence identities.
def load_transcripts(path: Path) -> dict[tuple[int, int], str]:
    transcripts: dict[tuple[int, int], str] = {}
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            try:
                parsed = parse_aru_or_tts_key(Path("ID00_" + row["File Name"]))
            except Exception:
                continue
            transcripts[(int(parsed["list"]), int(parsed["sentence"]))] = row.get("Transcript", "")
    if len(transcripts) != 80:
        raise ValueError(f"Expected 80 unique selected-test transcripts, found {len(transcripts)}")
    return transcripts


# Collect one condition and verify 80 clean files for each of ten speakers.
def collect_condition_rows(
    condition: dict[str, object],
    transcripts: dict[tuple[int, int], str],
    elevenlabs_map: dict[int, tuple[str, str]] | None = None,
) -> list[dict[str, object]]:
    root = Path(condition["root"])
    if not root.exists():
        raise FileNotFoundError(root)
    rows: list[dict[str, object]] = []
    for wav_path in sorted(root.rglob("*.wav")):
        if condition["condition_id"] == "elevenlabs_clone":
            if ELEVEN_RE.match(wav_path.name):
                parsed = parse_elevenlabs_key(wav_path)
            else:
                # Map ARU-formatted release names to ElevenLabs sequence numbers.
                canonical = parse_aru_or_tts_key(wav_path)
                reverse = {value[0]: order for order, value in (elevenlabs_map or {}).items()}
                order = reverse.get(str(canonical["sentence_key"]))
                if order is None or wav_path.parent.name != canonical["speaker"]:
                    raise ValueError(f"Unmapped released ElevenLabs file: {wav_path}")
                parsed = {"speaker": canonical["speaker"], "list": 0,
                          "sentence": order, "sentence_key": f"S{order:03d}",
                          "base_name": wav_path.name}
            if elevenlabs_map is None or int(parsed["sentence"]) not in elevenlabs_map:
                raise ValueError(f"No verified ARU mapping for ElevenLabs file: {wav_path}")
            canonical_key, transcript = elevenlabs_map[int(parsed["sentence"])]
        else:
            parsed = parse_aru_or_tts_key(wav_path)
            transcript = transcripts.get((int(parsed["list"]), int(parsed["sentence"])), "")
            canonical_key = str(parsed["sentence_key"])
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
                "canonical_sentence_key": canonical_key,
                "base_name": parsed["base_name"],
                "transcript": transcript,
                "speech_wav": wav_path,
            }
        )

    rows.sort(key=lambda row: (str(row["speaker"]), int(row["list"]), int(row["sentence"]), str(row["speech_wav"])))
    counts = Counter(str(row["speaker"]) for row in rows)
    unique_keys = {(row["speaker"], row["list"], row["sentence"]) for row in rows}
    if len(rows) != 800 or set(counts) != EXPECTED_SPEAKERS or any(counts[speaker] != 80 for speaker in counts):
        raise RuntimeError(
            f"{condition['condition_id']} expected 800 wavs and 80 per speaker; got {len(rows)}, {dict(sorted(counts.items()))}"
        )
    if len(unique_keys) != 800:
        raise RuntimeError(f"{condition['condition_id']} has duplicate speaker/sentence keys")
    return rows


# Require every condition to cover the same 800 canonical speaker-sentence pairs.
def validate_condition_alignment(all_rows: dict[str, list[dict[str, object]]],
                                 transcripts: dict[tuple[int, int], str]) -> None:
    canonical = {f"L{list_id:02d}S{sentence_id:02d}" for list_id, sentence_id in transcripts}
    expected = {(speaker, key) for speaker in EXPECTED_SPEAKERS for key in canonical}
    for condition_id, rows in all_rows.items():
        actual = {(str(row["speaker"]), str(row["canonical_sentence_key"])) for row in rows}
        if len(actual) != 800 or actual != expected:
            raise ValueError(f"{condition_id} canonical pairing mismatch: missing={len(expected-actual)}, extra={len(actual-expected)}")


# Return a requested-length noise segment, wrapping at the file end when needed.
def get_noise_segment(noise: np.ndarray, length: int, start: int) -> np.ndarray:
    if length <= noise.size and start + length <= noise.size:
        return noise[start : start + length]
    indices = (np.arange(length) + start) % noise.size
    return noise[indices]


# Set masker RMS from the requested SNR, then scale the complete mixture to target RMS.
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


# Preserve column order when writing manifests and QC summaries.
def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# Validate input pairing before seeded mixing and record any incomplete generation.
def main() -> None:
    args = parse_args()
    try:
        conditions, noise_wav, transcript_csv, output_dir = resolve_inputs(args)
        transcripts = load_transcripts(transcript_csv)
        elevenlabs_map = load_elevenlabs_map(args.elevenlabs_map, transcripts)
        all_rows = {str(condition["condition_id"]): collect_condition_rows(condition, transcripts, elevenlabs_map)
                    for condition in conditions}
        validate_condition_alignment(all_rows, transcripts)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
    if args.validate_only:
        print(f"Validated {len(conditions)} conditions, {sum(map(len, all_rows.values()))} clean WAV paths, "
              f"{sum(map(len, all_rows.values())) * len(args.snrs_db)} expected mixtures; no WAVs written.")
        return
    if not noise_wav.exists():
        raise SystemExit(f"SSN wav does not exist: {noise_wav}")
    if args.output_dir is None:
        raise SystemExit("Generation requires an explicit --output-dir; --validate-only never needs one.")
    if any(output_dir == Path(c["root"]) or Path(c["root"]) in output_dir.parents
           for c in conditions):
        raise SystemExit("Output directory must be outside every clean input directory.")

    wav_root = output_dir / "mixed_wavs"
    manifests_dir = output_dir / "manifests"
    metadata_dir = output_dir / "metadata"
    logs_dir = output_dir / "logs"
    scripts_dir = output_dir / "scripts"
    existing_wavs = list(wav_root.rglob("*.wav")) if wav_root.exists() else []
    if existing_wavs and not args.overwrite:
        raise SystemExit(f"Output already contains {len(existing_wavs)} wavs. Re-run with --overwrite.")

    rng = np.random.default_rng(args.seed)
    noise, noise_sr, noise_channels, noise_sample_width = read_wav_float(noise_wav)
    noise = resample_if_needed(noise, noise_sr, args.target_sr)
    noise = prepare_signal(noise, args.remove_dc)
    target_output_rms = linear_rms_for_spl(args.target_output_spl, args.spl_ref_db)

    manifest_rows: list[dict[str, object]] = []
    clean_summary_rows: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []
    total_clean = 0
    low_rms_inputs: list[dict[str, object]] = []
    saved_qc_warnings: list[dict[str, object]] = []
    incomplete_marker = output_dir / "RUN_INCOMPLETE"
    output_dir.mkdir(parents=True, exist_ok=True)
    incomplete_marker.write_text("Audio generation has not completed; inspect errors before using this directory.\n", encoding="utf-8")

    for condition in conditions:
        rows = all_rows[str(condition["condition_id"])]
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
                speech_dbfs = dbfs_from_linear(rms(speech))
                if speech_dbfs < args.low_rms_dbfs:
                    low_rms_inputs.append({"condition_id": condition["condition_id"],
                                           "speech_wav": speech_path.as_posix(),
                                           "speech_rms_dbfs": speech_dbfs})
                if speech.size > noise.size:
                    start_sample = int(rng.integers(0, noise.size))
                    noise_start_policy = "random_circular_start_noise_shorter_than_speech"
                else:
                    start_sample = int(rng.integers(0, noise.size - speech.size + 1))
                    noise_start_policy = "random_contiguous_segment"
                # Draw once per utterance; its four SNR versions share this masker segment.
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
                    saved_qc: dict[str, object] = {}
                    if args.qc_saved:
                        saved, saved_sr, saved_channels, saved_width = read_wav_float(out_path)
                        saved_dbfs = dbfs_from_linear(rms(saved))
                        target_dbfs = dbfs_from_linear(target_output_rms)
                        saved_qc = {
                            "saved_file_rms_dbfs": saved_dbfs,
                            "saved_file_target_error_db": saved_dbfs - target_dbfs,
                            "saved_file_peak_dbfs": dbfs_from_linear(peak(saved)),
                            "saved_file_sample_rate": saved_sr,
                            "saved_file_channels": saved_channels,
                            "saved_file_sample_width_bytes": saved_width,
                            "saved_file_duration_sec": saved.size / saved_sr,
                        }
                        if (abs(saved_dbfs - target_dbfs) > args.qc_rms_tolerance_db
                                or saved_sr != args.target_sr or saved_channels != 1
                                or saved_width != 2 or saved.size != speech.size):
                            saved_qc_warnings.append({"output_wav": out_path.as_posix(),
                                                      "saved_file_target_error_db": saved_dbfs - target_dbfs,
                                                      "sample_rate": saved_sr, "channels": saved_channels,
                                                      "sample_width_bytes": saved_width,
                                                      "frames": saved.size})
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
                            "canonical_sentence_key": row["canonical_sentence_key"],
                            "base_name": row["base_name"],
                            "transcript": row["transcript"],
                            "snr_db": float(snr_db),
                            "snr_label": display_snr(float(snr_db)),
                            "speech_wav": speech_path.as_posix(),
                            "noise_wav": noise_wav.as_posix(),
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
                            **saved_qc,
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

    if low_rms_inputs:
        write_csv(logs_dir / "low_rms_clean_inputs.csv", low_rms_inputs,
                  ["condition_id", "speech_wav", "speech_rms_dbfs"])
    if saved_qc_warnings:
        write_csv(logs_dir / "saved_pcm16_qc_warnings.csv", saved_qc_warnings,
                  ["output_wav", "saved_file_target_error_db", "sample_rate",
                   "channels", "sample_width_bytes", "frames"])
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
        "canonical_sentence_key",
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
    if args.qc_saved:
        manifest_fields.extend(["saved_file_rms_dbfs", "saved_file_target_error_db",
                                "saved_file_peak_dbfs",
                                "saved_file_sample_rate", "saved_file_channels",
                                "saved_file_sample_width_bytes", "saved_file_duration_sec"])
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
                "mean_speech_rms_dbfs": float(np.mean([float(row["speech_rms_dbfs"]) for row in rows])),
                "mean_achieved_snr_db": float(
                    np.mean([float(row["achieved_snr_db_before_final_scale"]) for row in rows])
                ),
                "mean_output_spl_db": float(np.mean([float(row["output_spl_db"]) for row in rows])),
                "mean_output_rms_dbfs": float(np.mean([float(row["output_rms_dbfs"]) for row in rows])),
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
            "mean_speech_rms_dbfs",
            "mean_achieved_snr_db",
            "mean_output_spl_db",
            "mean_output_rms_dbfs",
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
        {"key": "noise_wav", "value": noise_wav.as_posix()},
        {"key": "noise_sha256", "value": sha256_file(noise_wav)},
        {"key": "elevenlabs_mapping_sha256", "value": sha256_file(args.elevenlabs_map)},
        {"key": "output_dir", "value": output_dir.as_posix()},
        {"key": "condition_roots_json", "value": json.dumps({str(c["condition_id"]): Path(c["root"]).as_posix() for c in conditions}, sort_keys=True)},
        {"key": "n_conditions", "value": len(conditions)},
        {"key": "n_clean_wavs_total", "value": total_clean},
        {"key": "snrs_db", "value": ", ".join(str(float(snr)) for snr in args.snrs_db)},
        {"key": "n_output_wavs", "value": len(manifest_rows)},
        {"key": "random_seed", "value": args.seed},
        {"key": "target_sample_rate", "value": args.target_sr},
        {"key": "target_output_spl_db", "value": args.target_output_spl},
        {"key": "target_output_rms", "value": target_output_rms},
        {"key": "target_output_rms_dbfs", "value": dbfs_from_linear(target_output_rms)},
        {"key": "spl_ref_db_for_rms_1", "value": args.spl_ref_db},
        {"key": "remove_dc_before_mixing", "value": args.remove_dc},
        {"key": "low_rms_clean_input_count", "value": len(low_rms_inputs)},
        {"key": "saved_pcm16_qc", "value": args.qc_saved},
        {"key": "saved_pcm16_qc_tolerance_db", "value": args.qc_rms_tolerance_db},
        {"key": "saved_pcm16_qc_warning_count", "value": len(saved_qc_warnings)},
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
                "relative to clean speech RMS; add; scale whole mixed waveform to -29 dBFS RMS; save mono PCM16 WAV"
            ),
        },
    ]
    write_csv(metadata_dir / "ssn_all_conditions_4snr_metadata.csv", metadata_rows, ["key", "value"])

    scripts_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__), scripts_dir / "mix_all_conditions_with_ssn.py")
    incomplete_marker.unlink()

    print(f"conditions={len(conditions)}")
    print(f"clean_wavs_total={total_clean}")
    print(f"output_wavs={len(manifest_rows)}")
    print(f"manifest={manifest_path}")
    print(f"output_dir={output_dir}")


if __name__ == "__main__":
    main()
