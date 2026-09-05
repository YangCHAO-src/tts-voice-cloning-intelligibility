#!/usr/bin/env python3
"""Generate XTTS-v2 test80 audio for zero-shot or fine-tuned conditions.

This is the single XTTS generation entry point used after the reference audio
and test80 sentence manifest have been prepared. In zero-shot mode it loads the
base XTTS-v2 checkpoint. In fine-tuned mode it loads the selected
speaker-specific checkpoint and then uses the same decoding/reference settings.

Required inputs:
- a speaker-specific test80 manifest containing sentence IDs and transcripts;
- a directory of the final 10 XTTS reference wavs for that speaker;
- the local XTTS-v2 base model files;
- optionally, the fine-tuned checkpoint or a run directory to search.

Outputs:
- one wav per held-out test80 sentence under ``<output-dir>/wavs``;
- ``generation_manifest.csv`` recording the generated files and parameters;
- ``generation_config.json`` storing the exact command-line arguments.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path
from typing import Iterable


# Base XTTS files also use the .pth extension; exclude them when
# auto-searching a run directory for a fine-tuned checkpoint.
BASE_MODEL_FILENAMES = {"model.pth", "dvae.pth"}
SENTENCE_RE = re.compile(r"^L(?P<list_id>\d+)S(?P<sentence_num>\d+)$")
# Coqui XTTS configs can contain machine-specific absolute paths. These
# attributes are rewritten at runtime so the exported script can run from a new
# local, institutional, or cluster workspace.
XTTS_BASE_PATH_ATTRS = {
    "dvae_checkpoint": "dvae.pth",
    "mel_norm_file": "mel_stats.pth",
    "tokenizer_file": "vocab.json",
    "xtts_checkpoint": "model.pth",
}


def parse_bool(value: str | bool) -> bool:
    """Parse flexible boolean values accepted by command-line arguments."""
    # Accept common text forms so shell scripts can pass true/false settings
    # without depending on Python boolean syntax.
    if isinstance(value, bool):
        return value
    return value.lower() in {"1", "true", "yes", "y", "on"}


def sentence_sort_key(row: dict[str, str]) -> tuple[int, int, str]:
    """Sort ARU sentence IDs by list number and sentence number."""
    # Prefer explicit list/sentence columns when present, then fall back to
    # parsing IDs such as L01S05 from compact manifests.
    try:
        return (int(row["list_id"]), int(row["sentence_num"]), row["sentence_id"])
    except (KeyError, TypeError, ValueError):
        match = SENTENCE_RE.match(row.get("sentence_id", ""))
        if match:
            return (int(match.group("list_id")), int(match.group("sentence_num")), row.get("sentence_id", ""))
        return (10_000, 10_000, row.get("sentence_id", ""))


def normalise_test_row(
    row: dict[str, str],
    manifest_path: Path,
    aru_audio_root: Path | None,
) -> dict[str, str]:
    """Return a test-manifest row with the fields expected downstream."""
    # Work on a copy so the caller can reuse the original DictReader row.
    normalised = dict(row)
    sentence_id = normalised.get("sentence_id", "")
    match = SENTENCE_RE.match(sentence_id)
    if "list_id" not in normalised or not normalised.get("list_id"):
        normalised["list_id"] = match.group("list_id") if match else ""
    if "sentence_num" not in normalised or not normalised.get("sentence_num"):
        normalised["sentence_num"] = match.group("sentence_num") if match else ""

    if "split" not in normalised or not normalised.get("split"):
        normalised["split"] = "test"

    # The exported manifests prefer portable relative paths. If the user
    # supplies an ARU audio root, expand the relative path for provenance in the
    # generation manifest; XTTS generation itself only needs the transcript.
    if "wav_path" not in normalised or not normalised.get("wav_path"):
        relative_audio_path = normalised.get("relative_audio_path") or normalised.get("relative_wav_path") or ""
        if relative_audio_path and aru_audio_root is not None:
            normalised["wav_path"] = str(aru_audio_root / relative_audio_path)
        else:
            normalised["wav_path"] = (
                normalised.get("library_audio_path")
                or normalised.get("original_wav_path")
                or relative_audio_path
                or ""
            )
    return normalised


def read_test_rows(
    manifest_path: Path,
    speaker: str,
    aru_audio_root: Path | None = None,
) -> list[dict[str, str]]:
    """Load the held-out test80 rows for one speaker."""
    # Read the public test manifest and keep only the requested speaker's held-out
    # test rows before generation starts.
    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = [
            normalise_test_row(row, manifest_path, aru_audio_root)
            for row in csv.DictReader(handle)
            if row.get("speaker") == speaker and row.get("split", "test") == "test"
        ]
    rows.sort(key=sentence_sort_key)
    if not rows:
        raise ValueError(f"No test rows found for {speaker} in {manifest_path}")
    return rows


def select_test_rows(rows: list[dict[str, str]], first: int, last: int) -> list[dict[str, str]]:
    """Optionally select a small deterministic subset for smoke tests."""
    # Support fast smoke tests by taking rows from the beginning and/or end of the
    # sorted test80 list without changing the full-generation default.
    if first <= 0 and last <= 0:
        return rows
    selected: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in rows[:first] + (rows[-last:] if last else []):
        if row["sentence_id"] not in seen:
            selected.append(row)
            seen.add(row["sentence_id"])
    selected.sort(key=sentence_sort_key)
    return selected


def collect_reference_wavs(reference_root: Path, speaker: str, limit: int) -> list[str]:
    """Collect the final XTTS reference wavs used for speaker conditioning."""
    # Locate the selected speaker-specific reference wavs prepared by the XTTS data
    # preparation script.
    speaker_dir = reference_root / speaker
    wavs = sorted(speaker_dir.glob("*.wav"))
    if limit > 0:
        wavs = wavs[:limit]
    if not wavs:
        raise FileNotFoundError(f"No reference wavs found under {speaker_dir}")
    return [str(path) for path in wavs]


def _is_base_model_file(path: Path) -> bool:
    """Return True for downloaded base-model files that are not run outputs."""
    # Prevent the fine-tuned checkpoint search from selecting XTTS-v2 base assets.
    return path.name in BASE_MODEL_FILENAMES and "XTTS_v2_original_model_files" in path.parts


def find_checkpoint(search_root: Path) -> Path:
    """Choose the most likely fine-tuned checkpoint from a run directory."""
    # Search a run directory for the selected speaker checkpoint, preferring the
    # explicit best-model file used by the final XTTS workflow.
    candidates = [path for path in search_root.rglob("*.pth") if not _is_base_model_file(path)]
    if not candidates:
        raise FileNotFoundError(f"No fine-tuned checkpoint found under {search_root}")

    def priority(path: Path) -> tuple[int, float]:
        """Rank candidate XTTS checkpoints for automatic selection."""
        # Prefer the explicit best-validation checkpoint, then other best-style
        # names, then ordinary checkpoints. Newer files break ties.
        name = path.name.lower()
        if name == "best_model.pth":
            rank = 0
        elif name.startswith("best_model") or "best" in name:
            rank = 1
        elif name.startswith("checkpoint"):
            rank = 2
        else:
            rank = 3
        return rank, -path.stat().st_mtime

    return sorted(candidates, key=priority)[0]


def find_config(search_roots: Iterable[Path]) -> Path:
    """Find the config.json associated with a fine-tuned XTTS run."""
    # Use the newest config near the selected checkpoint or run directory so
    # generation inherits the matching XTTS training configuration.
    candidates: list[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        if root.is_file() and root.name == "config.json":
            candidates.append(root)
        elif root.is_dir():
            candidates.extend(root.rglob("config.json"))
    if not candidates:
        raise FileNotFoundError("No config.json found.")
    return sorted(candidates, key=lambda path: -path.stat().st_mtime)[0]


def apply_base_model_paths(config: object, model_dir: Path) -> None:
    """Rewrite model-file paths inside an XTTS config for the current machine."""
    # Coqui configs can store absolute paths from the training machine; rewrite
    # those base-model file paths to the user's local XTTS model directory.
    model_args = getattr(config, "model_args", None)
    if model_args is None:
        return
    for attr, filename in XTTS_BASE_PATH_ATTRS.items():
        candidate = model_dir / filename
        if hasattr(model_args, attr) and candidate.exists():
            setattr(model_args, attr, str(candidate))


def write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    """Write a per-run manifest for generated test80 audio."""
    # Save one row per generated stimulus so downstream noise mixing and audits can
    # trace each wav back to its text, references, checkpoint, and decoding settings.
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "mode",
        "condition_tag",
        "speaker",
        "run_tag",
        "sentence_id",
        "list_id",
        "sentence_num",
        "transcript",
        "generated_wav_path",
        "relative_wav_path",
        "original_wav_path",
        "checkpoint_path",
        "config_path",
        "vocab_path",
        "reference_count",
        "gpt_cond_len",
        "gpt_cond_chunk_len",
        "max_ref_length",
        "language",
        "temperature",
        "length_penalty",
        "repetition_penalty",
        "top_k",
        "top_p",
        "sample_rate",
        "status",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(args: argparse.Namespace) -> None:
    """Run XTTS loading, speaker conditioning, and test80 audio generation."""
    # Keep generation reproducible for CPU/CUDA paths as far as XTTS allows.
    random.seed(args.seed)

    # Import heavy ML packages inside main so path/config checks can run in
    # lightweight environments until generation is actually requested.
    import torch
    import torchaudio
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Resolve all externally supplied paths up front. The exported repo
    # intentionally avoids hard-coded machine-specific paths.
    project_root = Path(args.project_root).expanduser().resolve()
    model_dir = Path(args.xtts_model_dir).expanduser()
    manifest_path = Path(args.manifest).expanduser()
    aru_audio_root = Path(args.aru_audio_root).expanduser().resolve() if args.aru_audio_root else None
    reference_root = Path(args.reference_root).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    wav_dir = output_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path: Path | None = None
    # Fine-tuned generation needs a speaker-specific checkpoint. Zero-shot
    # generation uses the base XTTS checkpoint from model_dir.
    if args.mode == "finetuned":
        run_root = Path(args.run_root).expanduser()
        checkpoint_path = Path(args.checkpoint_path).expanduser() if args.checkpoint_path else find_checkpoint(run_root)
        config_path = Path(args.config_path).expanduser() if args.config_path else find_config(
            [checkpoint_path.parent, checkpoint_path.parent.parent, run_root]
        )
    else:
        config_path = Path(args.config_path).expanduser() if args.config_path else model_dir / "config.json"

    vocab_path = Path(args.vocab_path).expanduser() if args.vocab_path else model_dir / "vocab.json"

    # Load the held-out sentence list and the selected 10 reference wavs
    # before loading the model, so missing data fails early.
    test_rows = select_test_rows(
        read_test_rows(manifest_path, args.speaker, aru_audio_root),
        args.limit_first,
        args.limit_last,
    )
    reference_wavs = collect_reference_wavs(reference_root, args.speaker, args.reference_count)

    # Default to CUDA when available, but allow CPU smoke tests on login
    # nodes or local machines with --device cpu --require-cuda false.
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.require_cuda and device != "cuda":
        raise SystemExit("CUDA is required but is not available.")

    print(f"Mode         : {args.mode}")
    print(f"Condition    : {args.condition_tag}")
    print(f"Project root : {project_root}")
    print(f"Output dir   : {output_dir}")
    print(f"Model dir    : {model_dir}")
    print(f"Checkpoint   : {checkpoint_path if checkpoint_path else '<base XTTS-v2>'}")
    print(f"Config       : {config_path}")
    print(f"Vocab        : {vocab_path}")
    print(f"References   : {len(reference_wavs)}")
    print(f"Test rows    : {len(test_rows)}")
    print(f"gpt_cond_len : {args.gpt_cond_len}")
    print(f"chunk len    : {args.gpt_cond_chunk_len}")
    print(f"max_ref_len  : {args.max_ref_length}")
    print(f"temperature  : {args.temperature}")
    print(f"top_p/top_k  : {args.top_p}/{args.top_k}")
    print(f"Device       : {device}")

    # Load the XTTS config, rewrite embedded model-file paths, and then
    # initialize the model from that portable configuration.
    config = XttsConfig()
    config.load_json(str(config_path))
    apply_base_model_paths(config, model_dir)
    model = Xtts.init_from_config(config)
    load_kwargs = dict(
        config=config,
        checkpoint_dir=str(model_dir),
        vocab_path=str(vocab_path),
        use_deepspeed=args.use_deepspeed,
        speaker_file_path=str(model_dir / "speakers_xtts.pth"),
    )
    # Coqui TTS versions differ slightly in the load_checkpoint signature;
    # the fallback keeps the script usable across nearby package versions.
    if args.mode == "finetuned":
        try:
            model.load_checkpoint(**load_kwargs, checkpoint_path=str(checkpoint_path), eval=True)
        except TypeError:
            model.load_checkpoint(**load_kwargs, checkpoint_path=str(checkpoint_path))
            model.eval()
    else:
        try:
            model.load_checkpoint(**load_kwargs, eval=True)
        except TypeError:
            model.load_checkpoint(**load_kwargs)
            model.eval()
    if device == "cuda":
        model.cuda()
    else:
        model.to(device)
    model.eval()

    # XTTS uses the selected reference wavs once to compute conditioning
    # latents, then reuses those latents for every held-out test sentence.
    print("Computing speaker conditioning latents...")
    with torch.inference_mode():
        gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
            audio_path=reference_wavs,
            max_ref_length=args.max_ref_length,
            gpt_cond_len=args.gpt_cond_len,
            gpt_cond_chunk_len=args.gpt_cond_chunk_len,
        )

    generated_rows: list[dict[str, object]] = []
    # Generate exactly one output wav for each selected held-out sentence.
    for index, row in enumerate(test_rows, start=1):
        sentence_id = row["sentence_id"]
        text = row["transcript"]
        out_path = wav_dir / f"{args.speaker}_{sentence_id}.wav"
        status = "generated"
        if out_path.exists() and not args.overwrite:
            status = "skipped_existing"
            print(f"[{index:02d}/{len(test_rows)}] skip existing {out_path.name}")
        else:
            print(f"[{index:02d}/{len(test_rows)}] generating {sentence_id}: {text}")
            torch.manual_seed(args.seed)
            with torch.inference_mode():
                out = model.inference(
                    text,
                    args.language,
                    gpt_cond_latent,
                    speaker_embedding,
                    temperature=args.temperature,
                    length_penalty=args.length_penalty,
                    repetition_penalty=args.repetition_penalty,
                    top_k=args.top_k,
                    top_p=args.top_p,
                )
            wav = torch.tensor(out["wav"]).unsqueeze(0).cpu()
            torchaudio.save(str(out_path), wav, args.sample_rate)

        generated_rows.append(
            {
                "mode": args.mode,
                "condition_tag": args.condition_tag,
                "speaker": args.speaker,
                "run_tag": args.run_tag,
                "sentence_id": sentence_id,
                "list_id": row["list_id"],
                "sentence_num": row["sentence_num"],
                "transcript": text,
                "generated_wav_path": str(out_path),
                "relative_wav_path": str(out_path.relative_to(output_dir)),
                "original_wav_path": row["wav_path"],
                "checkpoint_path": str(checkpoint_path) if checkpoint_path else "",
                "config_path": str(config_path),
                "vocab_path": str(vocab_path),
                "reference_count": len(reference_wavs),
                "gpt_cond_len": args.gpt_cond_len,
                "gpt_cond_chunk_len": args.gpt_cond_chunk_len,
                "max_ref_length": args.max_ref_length,
                "language": args.language,
                "temperature": args.temperature,
                "length_penalty": args.length_penalty,
                "repetition_penalty": args.repetition_penalty,
                "top_k": args.top_k,
                "top_p": args.top_p,
                "sample_rate": args.sample_rate,
                "status": status,
            }
        )

    # Store both a tabular manifest and the raw parsed arguments so the
    # generated stimuli can be traced back to the exact decoding settings.
    manifest_out = output_dir / "generation_manifest.csv"
    write_manifest(manifest_out, generated_rows)
    (output_dir / "generation_config.json").write_text(
        json.dumps(vars(args), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"Wrote {manifest_out}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse arguments shared by zero-shot and fine-tuned generation."""
    # Expose one interface for both XTTS conditions; the mode controls whether the
    # script loads the base model or a speaker-specific fine-tuned checkpoint.
    parser = argparse.ArgumentParser(description=__doc__)
    # Experiment identity.
    parser.add_argument("--mode", choices=["zeroshot", "finetuned"], required=True)
    parser.add_argument("--condition-tag", required=True)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--speaker", default="ID01")
    parser.add_argument("--run-tag", default="")
    parser.add_argument("--run-root", default="")
    parser.add_argument("--checkpoint-path", default="")
    parser.add_argument("--config-path", default="")
    parser.add_argument("--vocab-path", default="")
    # Required model and data paths.
    parser.add_argument("--xtts-model-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument(
        "--aru-audio-root",
        default="",
        help="Optional root for ARU audio when --manifest contains relative_audio_path rows.",
    )
    parser.add_argument("--reference-root", required=True)
    parser.add_argument("--output-dir", required=True)
    # Reference conditioning and optional smoke-test controls.
    parser.add_argument("--reference-count", type=int, default=10)
    parser.add_argument("--limit-first", type=int, default=0)
    parser.add_argument("--limit-last", type=int, default=0)
    parser.add_argument("--gpt-cond-len", type=int, default=15)
    parser.add_argument("--gpt-cond-chunk-len", type=int, default=5)
    parser.add_argument("--max-ref-length", type=int, default=5)
    parser.add_argument("--language", default="en")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--require-cuda", type=parse_bool, default=True)
    parser.add_argument("--use-deepspeed", type=parse_bool, default=False)
    # Decoding settings from the final XTTS condition.
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--length-penalty", type=float, default=1.0)
    parser.add_argument("--repetition-penalty", type=float, default=2.0)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.85)
    parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument("--seed", type=int, default=20260601)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
