#!/usr/bin/env python3
"""Compute WavLM cosine similarity to same-speaker human centroids."""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}
DEFAULT_SPEAKERS = ("ID01", "ID03", "ID04", "ID06", "ID07", "ID08", "ID09", "ID10", "ID11", "ID12")
STAGE_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Condition:
    condition_id: str
    condition_label: str
    model: str
    version_group: str
    row_type: str
    clean_subdir: str


EVAL_CONDITIONS = (
    Condition("xtts_v2_zeroshot", "XTTS-v2 zero-shot", "XTTS-v2", "zero-shot", "tts", "xtts_v2_zeroshot"),
    Condition("xtts_v2_finetune", "XTTS-v2 fine-tuned", "XTTS-v2", "fine-tuning", "tts", "xtts_v2_finetune"),
    Condition("f5_tts_zeroshot", "F5-TTS zero-shot", "F5-TTS", "zero-shot", "tts", "f5_tts_zeroshot"),
    Condition("f5_tts_finetune", "F5-TTS fine-tuned", "F5-TTS", "fine-tuning", "tts", "f5_tts_finetune"),
    Condition("fish_audio_zeroshot", "Fish Audio zero-shot", "Fish Audio", "zero-shot", "tts", "fish_audio_zeroshot"),
    Condition("fish_audio_finetune", "Fish Audio fine-tuned", "Fish Audio", "fine-tuning", "tts", "fish_audio_finetune"),
    Condition("cosyvoice3_zeroshot", "CosyVoice3 zero-shot", "CosyVoice3", "zero-shot", "tts", "cosyvoice3_zeroshot"),
    Condition("cosyvoice3_finetune", "CosyVoice3 fine-tuned", "CosyVoice3", "fine-tuning", "tts", "cosyvoice3_finetune"),
    Condition("elevenlabs_clone", "ElevenLabs clone", "ElevenLabs", "clone", "tts", "elevenlabs_clone"),
)


# Read command-line arguments for the dataset roots and WavLM runtime options.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract WavLM x-vectors and compute cosine similarity to same-speaker human centroids.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--clean-root", type=Path, required=True, help="Downloaded stimuli dataset clean/ folder.")
    parser.add_argument(
        "--aru-library-root",
        type=Path,
        required=True,
        help="Local ARU_22kHz_by_speaker folder containing speaker subfolders such as ID01/.",
    )
    parser.add_argument(
        "--human-reference-manifest",
        type=Path,
        default=Path(__file__).with_name("human_reference_120_manifest.csv"),
        help="Manifest listing the 120 human-reference utterances per speaker.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).with_name("outputs"))
    parser.add_argument(
        "--score-output",
        type=Path,
        default=STAGE_ROOT
        / "02_ft_zs_within_model_paired_t_tests"
        / "analysis_inputs"
        / "wavlm_utterance_similarity_to_human_centroid.csv",
    )
    parser.add_argument("--model-name", default="microsoft/wavlm-base-plus-sv")
    parser.add_argument("--speakers", nargs="*", default=list(DEFAULT_SPEAKERS))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--target-sr", type=int, default=16000)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--limit-per-condition", type=int, default=None, help="Small smoke-test limit per condition.")
    parser.add_argument("--force-embeddings", action="store_true", help="Ignore cached embeddings and recompute.")
    parser.add_argument("--manifest-only", action="store_true", help="Build audio_manifest.csv and exit.")
    return parser.parse_args()


# Convert loose speaker tokens into the canonical ID01-style format.
def normalize_speaker(value: str) -> str:
    match = re.search(r"ID\s*0*(\d{1,2})(?!\d)", value, flags=re.IGNORECASE)
    if not match:
        return value.upper()
    return f"ID{int(match.group(1)):02d}"


# Parse the speaker and ARU sentence key from the filename or path.
def parse_audio_id(path: Path) -> tuple[str | None, str | None]:
    text = str(path)
    speaker_match = re.search(r"\bID\s*0*(\d{1,2})(?!\d)", text, flags=re.IGNORECASE)
    speaker = f"ID{int(speaker_match.group(1)):02d}" if speaker_match else None

    key_match = re.search(r"\bL0*(\d{1,3})S0*(\d{1,2})(?!\d)", path.name, flags=re.IGNORECASE)
    if key_match:
        return speaker, f"L{int(key_match.group(1)):02d}S{int(key_match.group(2)):02d}"

    verbose_match = re.search(
        r"List\s+0*(\d{1,3})\s*-\s*Sentence\s+0*(\d{1,2})",
        path.name,
        flags=re.IGNORECASE,
    )
    if verbose_match:
        return speaker, f"L{int(verbose_match.group(1)):02d}S{int(verbose_match.group(2)):02d}"

    return speaker, None


# Yield audio files in a stable order so manifest rows are reproducible.
def iter_audio_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
            yield path


# Write dictionaries to CSV while preserving a fixed column order.
def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# Read a CSV file into dictionaries for small manifests and metadata tables.
def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


# Build the evaluation manifest from clean stimuli and the ARU human-reference list.
def build_audio_manifest(args: argparse.Namespace) -> list[dict[str, object]]:
    wanted_speakers = {normalize_speaker(speaker) for speaker in args.speakers}
    manifest: list[dict[str, object]] = []

    human_root = args.clean_root / "human_original"
    if not human_root.exists():
        raise SystemExit(f"Missing human-original clean audio folder: {human_root}")

    for path in iter_audio_files(human_root):
        speaker, sentence_key = parse_audio_id(path)
        if speaker not in wanted_speakers or sentence_key is None:
            continue
        manifest.append(
            {
                "condition_id": "human_original",
                "condition_label": "Human original",
                "model": "Human",
                "version_group": "human",
                "row_type": "human_centroid",
                "speaker": speaker,
                "sentence_key": sentence_key,
                "source_set": "voice-cloning-tts-intelligibility-stimuli",
                "relative_audio_path": str(path.relative_to(args.clean_root.parent)),
                "audio_path": str(path),
            }
        )

    for condition in EVAL_CONDITIONS:
        root = args.clean_root / condition.clean_subdir
        if not root.exists():
            raise SystemExit(f"Missing clean-audio condition folder: {root}")
        count = 0
        for path in iter_audio_files(root):
            speaker, sentence_key = parse_audio_id(path)
            if speaker not in wanted_speakers or sentence_key is None:
                continue
            manifest.append(
                {
                    "condition_id": condition.condition_id,
                    "condition_label": condition.condition_label,
                    "model": condition.model,
                    "version_group": condition.version_group,
                    "row_type": condition.row_type,
                    "speaker": speaker,
                    "sentence_key": sentence_key,
                    "source_set": "voice-cloning-tts-intelligibility-stimuli",
                    "relative_audio_path": str(path.relative_to(args.clean_root.parent)),
                    "audio_path": str(path),
                }
            )
            count += 1
            if args.limit_per_condition and count >= args.limit_per_condition:
                break

    for row in read_csv(args.human_reference_manifest):
        speaker = normalize_speaker(row["speaker"])
        if speaker not in wanted_speakers:
            continue
        rel_path = Path(row["relative_audio_path"])
        audio_path = args.aru_library_root / rel_path
        if not audio_path.exists():
            raise SystemExit(f"Missing ARU human-reference audio: {audio_path}")
        manifest.append(
            {
                "condition_id": "human_upper",
                "condition_label": "Human natural within-speaker reference",
                "model": "Human",
                "version_group": "human_reference",
                "row_type": "reference",
                "speaker": speaker,
                "sentence_key": row["sentence_key"],
                "source_set": "ARU_reference_120",
                "relative_audio_path": row["relative_audio_path"],
                "audio_path": str(audio_path),
            }
        )

    order = {condition.condition_id: i + 1 for i, condition in enumerate(EVAL_CONDITIONS)}
    order["human_original"] = 0
    order["human_upper"] = len(order)
    manifest.sort(key=lambda r: (order[str(r["condition_id"])], str(r["speaker"]), str(r["sentence_key"])))
    return manifest


# Select the available accelerator, falling back to CPU for portability.
def select_device(name: str) -> str:
    if name != "auto":
        return name
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        return "cpu"
    return "cpu"


# Load audio as mono float32 and resample it to the WavLM sampling rate.
def load_audio(path: str, target_sr: int) -> np.ndarray:
    import soundfile as sf

    waveform, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    if waveform.size == 0:
        raise ValueError(f"Empty audio file: {path}")
    if not np.isfinite(waveform).all():
        waveform = np.nan_to_num(waveform)
    if sample_rate != target_sr:
        try:
            import librosa

            waveform = librosa.resample(waveform, orig_sr=sample_rate, target_sr=target_sr)
        except Exception:
            from math import gcd
            from scipy.signal import resample_poly

            factor = gcd(int(sample_rate), int(target_sr))
            waveform = resample_poly(waveform, target_sr // factor, sample_rate // factor).astype(np.float32)
    return np.asarray(waveform, dtype=np.float32)


# L2-normalize embedding vectors before cosine similarity is computed.
def l2_normalize(values: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    denominator = np.linalg.norm(values, axis=axis, keepdims=True)
    return values / np.maximum(denominator, eps)


# Extract one WavLM x-vector for each manifest row.
def extract_embeddings(args: argparse.Namespace, manifest: list[dict[str, object]]) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector

    device = select_device(args.device)
    print(f"Loading {args.model_name} on {device}")
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(args.model_name)
    model = WavLMForXVector.from_pretrained(args.model_name)
    model.to(device)
    model.eval()

    chunks: list[np.ndarray] = []
    for start in range(0, len(manifest), args.batch_size):
        batch = manifest[start : start + args.batch_size]
        audio = [load_audio(str(row["audio_path"]), args.target_sr) for row in batch]
        inputs = feature_extractor(audio, sampling_rate=args.target_sr, padding=True, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            embeddings = model(**inputs).embeddings.detach().cpu().numpy().astype(np.float32)
        chunks.append(embeddings)
        print(f"Embedded {min(start + args.batch_size, len(manifest))}/{len(manifest)}", flush=True)

    raw = np.vstack(chunks)
    normalized = l2_normalize(raw, axis=1).astype(np.float32)
    return raw, normalized


# Reuse cached embeddings when the manifest metadata and arrays already exist.
def load_or_extract_embeddings(
    args: argparse.Namespace,
    manifest: list[dict[str, object]],
    metadata_path: Path,
    embedding_path: Path,
) -> tuple[list[dict[str, object]], np.ndarray, np.ndarray]:
    if metadata_path.exists() and embedding_path.exists() and not args.force_embeddings:
        metadata = read_csv(metadata_path)
        arrays = np.load(embedding_path)
        return metadata, arrays["raw"], arrays["normalized"]

    raw, normalized = extract_embeddings(args, manifest)
    metadata: list[dict[str, object]] = []
    for index, row in enumerate(manifest):
        output_row = dict(row)
        output_row["embedding_index"] = index
        metadata.append(output_row)

    np.savez_compressed(embedding_path, raw=raw, normalized=normalized)
    write_csv(metadata_path, metadata, list(metadata[0].keys()))
    return metadata, raw, normalized


# Average vectors and normalize the resulting centroid vector.
def build_centroid(vectors: list[np.ndarray]) -> np.ndarray:
    return l2_normalize(np.mean(np.stack(vectors, axis=0), axis=0)[None, :], axis=1)[0].astype(np.float32)


# Compute cosine similarity between each evaluated utterance and its talker centroid.
def compute_similarity_scores(
    metadata: list[dict[str, object]],
    normalized_embeddings: np.ndarray,
) -> list[dict[str, object]]:
    by_speaker: dict[str, list[int]] = defaultdict(list)
    for row in metadata:
        if row["condition_id"] == "human_original":
            by_speaker[str(row["speaker"])].append(int(row["embedding_index"]))

    centroids = {
        speaker: build_centroid([normalized_embeddings[index] for index in indices])
        for speaker, indices in by_speaker.items()
    }
    missing = sorted({str(row["speaker"]) for row in metadata} - set(centroids))
    if missing:
        raise SystemExit(f"Missing human-original centroids for speakers: {', '.join(missing)}")

    score_rows: list[dict[str, object]] = []
    for row in metadata:
        if row["condition_id"] == "human_original":
            continue
        embedding = normalized_embeddings[int(row["embedding_index"])]
        centroid = centroids[str(row["speaker"])]
        similarity = float(np.dot(embedding, centroid))
        score_rows.append(
            {
                "condition_id": row["condition_id"],
                "condition_label": row["condition_label"],
                "model": row["model"],
                "version_group": row["version_group"],
                "row_type": row["row_type"],
                "speaker": row["speaker"],
                "sentence_key": row["sentence_key"],
                "source_set": row["source_set"],
                "relative_audio_path": row["relative_audio_path"],
                "wavlm_model": "microsoft/wavlm-base-plus-sv",
                "cosine_similarity_to_human_centroid": f"{max(-1.0, min(1.0, similarity)):.12f}",
            }
        )
    return score_rows


# Run the full manifest, embedding, centroid, and score-writing workflow.
def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_audio_manifest(args)
    if not manifest:
        raise SystemExit("No audio files found for WavLM similarity computation.")

    manifest_path = args.output_dir / "audio_manifest.csv"
    write_csv(manifest_path, manifest, list(manifest[0].keys()))
    print(f"Wrote audio manifest: {manifest_path}")

    if args.manifest_only:
        return

    metadata, raw, normalized = load_or_extract_embeddings(
        args,
        manifest,
        args.output_dir / "embeddings_metadata.csv",
        args.output_dir / "wavlm_embeddings.npz",
    )
    if len(metadata) != raw.shape[0] or raw.shape != normalized.shape:
        raise RuntimeError("Embedding metadata and embedding arrays are not aligned.")

    scores = compute_similarity_scores(metadata, normalized)
    write_csv(
        args.score_output,
        scores,
        [
            "condition_id",
            "condition_label",
            "model",
            "version_group",
            "row_type",
            "speaker",
            "sentence_key",
            "source_set",
            "relative_audio_path",
            "wavlm_model",
            "cosine_similarity_to_human_centroid",
        ],
    )
    print(f"Wrote sentence-level similarity scores: {args.score_output}")


if __name__ == "__main__":
    main()
