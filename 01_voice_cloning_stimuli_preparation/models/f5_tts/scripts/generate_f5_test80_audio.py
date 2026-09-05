#!/usr/bin/env python3
"""Generate F5-TTS test80 audio for zero-shot or fine-tuned conditions.

This is the single F5-TTS generation entrypoint for the public export. It
matches the XTTS-v2 organization: zero-shot and fine-tuned generation use the
same held-out test80 sentence manifest and the same final ``ref2_concat``
speaker prompt, and differ only in the checkpoint/adaptation regime.

Required inputs:
- a speaker-specific test80 manifest from ``models/f5_tts/manifests`` or from a
  prepared runtime folder;
- the final F5 ``ref2_concat`` prompt wav for that speaker;
- in zero-shot mode, the public F5TTS_v1_Base checkpoint or network access to
  download/cache it;
- in fine-tuned mode, the selected speaker-specific checkpoint and matching
  F5 vocab file.

Outputs:
- one wav per held-out test80 sentence under ``<output-root>/<speaker>/<run-tag>/wavs``;
- ``generation_manifest.csv`` recording generated files and generation settings;
- ``generation_config.json`` storing the resolved command-line configuration.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


BASE_CHECKPOINT = "hf://SWivid/F5-TTS/F5TTS_v1_Base/model_1250000.safetensors"
# The project used the same ten ARU speakers across all open-source TTS models.
# Keeping this list fixed avoids accidentally generating stimuli for an
# unplanned speaker folder that happens to exist on disk.
SPEAKERS = ("ID01", "ID03", "ID04", "ID06", "ID07", "ID08", "ID09", "ID10", "ID11", "ID12")
MODES = ("zeroshot", "finetuned")


def default_model_root() -> Path:
    """Infer ``models/f5_tts`` from this script's export location."""
    # When the script is run from inside the exported repository, this branch
    # makes the default manifests/configs portable. If the file is copied
    # elsewhere for debugging, falling back to the current working directory
    # keeps the failure mode explicit rather than silently using a stale path.
    for parent in Path(__file__).resolve().parents:
        if parent.name == "f5_tts" and parent.parent.name == "models":
            return parent
    return Path.cwd()


def default_run_tag(mode: str, speaker: str) -> str:
    """Return the final run tag for the requested F5-TTS condition."""
    # The zero-shot condition is shared across all speakers. The fine-tuned
    # condition keeps the historical ID01 exception because its final selected
    # checkpoint came from the earlier seed-robustness run.
    if mode == "zeroshot":
        return "zeroshot_seed666"
    if speaker == "ID01":
        return "R4_C2600_lr1e5_seed666"
    return "C2600_lr1e5_seed666_e80"


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a standard comma-delimited CSV file into dictionaries."""
    # utf-8-sig tolerates files opened/saved by spreadsheet tools that add a
    # byte-order mark while still reading ordinary UTF-8 manifests normally.
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write a generation manifest with a stable column order."""
    # Save one row per planned/generated wav so downstream stimulus checks can
    # trace each file back to its prompt, checkpoint, and decoding settings.
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, object]) -> None:
    """Write a readable JSON sidecar for the generation run."""
    # Store run-level configuration once, separate from the per-utterance CSV.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def select_rows(rows: list[dict[str, str]], selection: str, first_n: int, last_n: int) -> list[dict[str, str]]:
    """Select either all test80 rows or a deterministic first/last smoke subset."""
    # Keep the full test80 set as the default, with a small deterministic subset
    # available for smoke-testing checkpoints.
    if selection == "all":
        return rows
    # The smoke-test subset preserves manifest order and deduplicates overlap,
    # which matters when first_n + last_n exceeds the number of available rows.
    first_rows = rows[:first_n]
    last_rows = rows[-last_n:] if last_n > 0 else []
    selected: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in first_rows + last_rows:
        sentence_id = row["sentence_id"]
        if sentence_id in seen:
            continue
        selected.append(row)
        seen.add(sentence_id)
    return selected


def planned_output_name(row: dict[str, str], speaker: str, mode: str) -> str:
    """Return a condition-specific wav filename for one generated sentence."""
    # Preserve speaker/sentence identity while ensuring zero-shot and fine-tuned
    # outputs cannot overwrite one another.
    suffix = "f5_zeroshot" if mode == "zeroshot" else "f5_finetuned"
    name = row.get("planned_output_name") or f"{speaker}_{row['sentence_id']}_{suffix}.wav"
    # F5 uses one exported test80 manifest for both adaptation regimes. If that
    # manifest was written with the fine-tuned filename pattern, rewrite only
    # the condition suffix while keeping speaker and sentence IDs identical.
    if mode == "zeroshot":
        return name.replace("_f5_finetuned.wav", "_f5_zeroshot.wav")
    return name.replace("_f5_zeroshot.wav", "_f5_finetuned.wav")


def resolve_test_manifest(args: argparse.Namespace, model_root: Path) -> Path:
    """Choose the test80 manifest from an explicit path, runtime root, or repo manifest."""
    # Priority order: an explicitly supplied manifest, a prepared runtime
    # manifest with absolute prompt paths, then the portable repository manifest.
    if args.test_manifest is not None:
        return args.test_manifest.expanduser().resolve()
    if args.runtime_root is not None:
        return args.runtime_root.expanduser().resolve() / args.speaker / "test" / "test80_manifest.csv"
    return model_root / "manifests" / args.speaker / "test" / "test80_manifest.csv"


def resolve_reference_prompt(raw_path: str, args: argparse.Namespace, model_root: Path) -> Path:
    """Resolve the speaker prompt wav used for F5 reference conditioning."""
    # Accept either a runtime absolute prompt path or a portable repository path
    # and return the concrete wav used by F5 inference.
    prompt = Path(raw_path)
    if prompt.is_absolute() and prompt.exists():
        return prompt

    # Repository manifests may store a relative prompt path, while runtime
    # manifests should contain an absolute path created by the preparation
    # script. Try the user-supplied prompt root and runtime root before falling
    # back to repo-relative locations.
    candidates: list[Path] = []
    if args.reference_audio_root is not None:
        candidates.append(args.reference_audio_root.expanduser().resolve() / prompt.name)
    if args.runtime_root is not None:
        candidates.append(args.runtime_root.expanduser().resolve() / args.speaker / "reference_audio" / prompt.name)
    candidates.append(model_root / raw_path)
    candidates.append(model_root / "reference_audio" / prompt.name)

    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Missing reference prompt for {args.speaker}: {raw_path}")


def cached_file_or_local_path(raw_path: str) -> Path:
    """Resolve a local file, ``hf://`` URI, or HTTP(S) checkpoint through cached_path."""
    # Normalize checkpoint inputs so the F5 API receives a local filesystem path
    # regardless of whether the user supplied a cached path or remote URI.
    if raw_path.startswith(("hf://", "http://", "https://")):
        from cached_path import cached_path

        # F5 examples commonly address pretrained checkpoints through cached_path
        # URLs. Returning the cached local file keeps the provenance manifest
        # concrete and makes repeated runs avoid re-downloading.
        return Path(cached_path(raw_path))

    path = Path(raw_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def resolve_checkpoint(args: argparse.Namespace) -> Path:
    """Resolve the base or fine-tuned F5-TTS checkpoint for generation."""
    # Select the public base checkpoint for zero-shot runs and require an explicit
    # speaker-specific checkpoint for fine-tuned generation.
    if args.mode == "zeroshot":
        # Zero-shot generation deliberately uses the unadapted public base
        # checkpoint unless the user supplies an equivalent local copy.
        return cached_file_or_local_path(args.checkpoint or BASE_CHECKPOINT)

    if not args.checkpoint:
        raise ValueError("Fine-tuned generation requires --checkpoint.")
    return cached_file_or_local_path(args.checkpoint)


def resolve_vocab(args: argparse.Namespace, run_tag: str) -> Path:
    """Resolve the F5 vocab file for zero-shot or fine-tuned generation."""
    # Use the package vocab for the base model, or the speaker/run-specific vocab
    # produced by fine-tuning when available.
    if args.vocab_file is not None:
        vocab = args.vocab_file.expanduser().resolve()
        if not vocab.exists():
            raise FileNotFoundError(f"Missing F5 vocab file: {vocab}")
        return vocab

    if args.mode == "finetuned" and args.runtime_root is not None:
        # The fine-tuning preparation step creates a speaker/run-specific pinyin
        # vocab. Use it automatically when the standard runtime layout is given.
        runtime_root = args.runtime_root.expanduser().resolve()
        inferred = runtime_root / "prepared" / f"ARU_{args.speaker}_{run_tag}_pinyin" / "vocab.txt"
        if inferred.exists():
            return inferred

    if args.mode == "zeroshot":
        from importlib.resources import files

        # The base F5 package ships the vocabulary used by the public checkpoint.
        return Path(files("f5_tts").joinpath("infer/examples/vocab.txt"))

    raise ValueError("Fine-tuned generation requires --vocab-file, unless it can be inferred from --runtime-root.")


def parse_args() -> argparse.Namespace:
    """Parse F5-TTS test80 generation arguments."""
    # Keep generation settings, checkpoint selection, and output location explicit
    # so zero-shot and fine-tuned runs are reproducible from the command line.
    parser = argparse.ArgumentParser(description=__doc__)

    # `--mode` is the main design choice: one script handles both conditions so
    # the test80 pairing, prompt handling, decoding parameters, and manifest
    # outputs stay identical across zero-shot and fine-tuned generation.
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--model-root", type=Path, default=default_model_root())
    parser.add_argument("--runtime-root", type=Path, default=None)
    parser.add_argument("--speaker", choices=SPEAKERS, required=True)
    parser.add_argument("--run-tag", default="")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--vocab-file", type=Path, default=None)
    parser.add_argument("--test-manifest", type=Path, default=None)
    parser.add_argument("--reference-audio-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--selection", choices=["all", "first_last"], default="all")
    parser.add_argument("--first-n", type=int, default=10)
    parser.add_argument("--last-n", type=int, default=10)
    parser.add_argument("--nfe-step", type=int, default=32)
    parser.add_argument("--cfg-strength", type=float, default=2.0)
    parser.add_argument("--sway-sampling-coef", type=float, default=-1.0)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=666)
    parser.set_defaults(remove_silence=True)
    # The dissertation stimuli used F5's silence-removal behavior. A reverse
    # switch is provided for audit runs without changing the default condition.
    parser.add_argument("--remove-silence", dest="remove_silence", action="store_true")
    parser.add_argument("--keep-silence", dest="remove_silence", action="store_false")
    return parser.parse_args()


def main() -> None:
    """Load F5-TTS, generate the selected test80 rows, and record provenance."""
    # Resolve manifests/checkpoints, run F5 inference for each selected sentence,
    # and write both row-level and run-level provenance.
    args = parse_args()
    model_root = args.model_root.expanduser().resolve()
    run_tag = args.run_tag or default_run_tag(args.mode, args.speaker)
    output_root = args.output_root.expanduser().resolve()
    manifest_path = resolve_test_manifest(args, model_root)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing test80 manifest: {manifest_path}")

    # Resolve heavyweight files before importing the F5 runtime. This gives
    # users early, readable errors for missing checkpoints, vocabs, or manifests.
    checkpoint = resolve_checkpoint(args)
    vocab_file = resolve_vocab(args, run_tag)

    # Import F5 only after CLI parsing and path validation so `--help` remains
    # usable on machines where the full TTS environment has not been installed.
    import soundfile as sf
    from tqdm import tqdm
    from f5_tts.api import F5TTS

    rows = select_rows(read_csv(manifest_path), args.selection, args.first_n, args.last_n)
    out_dir = output_root / args.speaker / run_tag / "wavs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Both adaptation regimes use the same F5 model architecture and prompt
    # format; the checkpoint is what distinguishes zero-shot from fine-tuning.
    model = F5TTS(
        model="F5TTS_v1_Base",
        ckpt_file=str(checkpoint),
        vocab_file=str(vocab_file),
        device=args.device,
    )

    generated: list[dict[str, object]] = []
    for row in tqdm(rows, desc=f"{args.speaker} F5-TTS {args.mode} test80", unit="utt"):
        reference_prompt = resolve_reference_prompt(row["reference_prompt"], args, model_root)
        out_path = out_dir / planned_output_name(row, args.speaker, args.mode)

        # The final project design pairs each condition with the same held-out
        # sentence and speaker prompt. Reusing the manifest keeps those pairs
        # explicit in the generated provenance CSV.
        if out_path.exists() and not args.overwrite:
            # Do not overwrite existing wavs by default. The manifest still
            # records the expected path so partially completed runs can be
            # audited and resumed.
            status = "exists"
            duration_s = ""
        else:
            wav, sr, _ = model.infer(
                ref_file=str(reference_prompt),
                ref_text=row["reference_text"],
                gen_text=row["gen_text"],
                nfe_step=args.nfe_step,
                cfg_strength=args.cfg_strength,
                sway_sampling_coef=args.sway_sampling_coef,
                speed=args.speed,
                seed=args.seed,
                remove_silence=args.remove_silence,
            )
            sf.write(out_path, wav, sr, subtype="PCM_16")
            status = "ok"
            duration_s = round(len(wav) / sr, 3)

        generated.append(
            {
                "mode": args.mode,
                "condition": f"f5_tts_{args.mode}",
                "speaker": args.speaker,
                "run_tag": run_tag,
                "sentence_id": row["sentence_id"],
                "transcript": row["transcript"],
                "gen_text": row["gen_text"],
                "checkpoint": str(checkpoint),
                "vocab_file": str(vocab_file),
                "reference_prompt": str(reference_prompt),
                "output_path": str(out_path),
                "duration_s": duration_s,
                "status": status,
                "param_nfe_step": args.nfe_step,
                "param_cfg_strength": args.cfg_strength,
                "param_sway_sampling_coef": args.sway_sampling_coef,
                "param_speed": args.speed,
                "param_seed": args.seed,
                "param_remove_silence": args.remove_silence,
            }
        )

    run_dir = output_root / args.speaker / run_tag
    # The CSV is row-level provenance; the JSON is run-level provenance. Keeping
    # both mirrors the XTTS export and makes downstream stimulus checks simpler.
    write_csv(run_dir / "generation_manifest.csv", generated)
    write_json(
        run_dir / "generation_config.json",
        {
            "mode": args.mode,
            "speaker": args.speaker,
            "run_tag": run_tag,
            "model_root": str(model_root),
            "runtime_root": str(args.runtime_root.expanduser().resolve()) if args.runtime_root else "",
            "test_manifest": str(manifest_path),
            "checkpoint": str(checkpoint),
            "vocab_file": str(vocab_file),
            "output_root": str(output_root),
            "device": args.device,
            "selection": args.selection,
            "first_n": args.first_n,
            "last_n": args.last_n,
            "nfe_step": args.nfe_step,
            "cfg_strength": args.cfg_strength,
            "sway_sampling_coef": args.sway_sampling_coef,
            "speed": args.speed,
            "seed": args.seed,
            "remove_silence": args.remove_silence,
        },
    )
    print(f"Generated/checked {len(generated)} files under {out_dir}")


if __name__ == "__main__":
    main()
