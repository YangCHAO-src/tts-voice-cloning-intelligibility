#!/usr/bin/env python3
"""Run XTTS-v2 speaker-specific fine-tuning for one ARU speaker.

This script consumes the XTTS runtime dataset created by
``prepare_xtts_finetuning_data.py``. It adapts Coqui's public XTTS-v2 GPT
fine-tuning recipe to the final ARU speaker-specific manifests and selected
hyperparameters, while leaving all machine-specific paths as command-line
arguments. See ``docs/model_sources_and_citations.md`` for source provenance.

Expected inputs:
- ``<dataset-root>/<speaker>/metadata_train.csv`` and ``metadata_val.csv``;
- matching wav files under ``<dataset-root>/<speaker>/wavs``;
- selected reference wavs under ``<reference-root>/<speaker>`` for optional
  training-time monitor generation;
- local XTTS-v2 base model files, or an output directory where they can be
  downloaded.

Output:
- a Coqui Trainer run directory containing checkpoints, config files, logs, and
  optional diagnostic plots.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
from pathlib import Path


# Files required by the Coqui XTTS-v2 training recipe. These can be
# supplied through --xtts-model-dir or downloaded into the run output folder.
XTTS_FILES = {
    "dvae_checkpoint": "dvae.pth",
    "mel_norm_file": "mel_stats.pth",
    "tokenizer_file": "vocab.json",
    "xtts_checkpoint": "model.pth",
}
# Upstream XTTS-v2 file locations used only if a file is missing locally.
XTTS_LINKS = {
    "dvae.pth": "https://coqui.gateway.scarf.sh/hf-coqui/XTTS-v2/main/dvae.pth",
    "mel_stats.pth": "https://coqui.gateway.scarf.sh/hf-coqui/XTTS-v2/main/mel_stats.pth",
    "vocab.json": "https://coqui.gateway.scarf.sh/hf-coqui/XTTS-v2/main/vocab.json",
    "model.pth": "https://coqui.gateway.scarf.sh/hf-coqui/XTTS-v2/main/model.pth",
}

# Coqui Trainer logs include ANSI terminal codes and interleaved training/eval
# metric blocks. These patterns recover the loss history without depending on
# a separate plotting script.
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
EPOCH_RE = re.compile(r">\s*EPOCH:\s*(\d+)/(\d+)")
STEP_RE = re.compile(r"STEP:\s*(\d+)/(\d+)\s*--\s*GLOBAL_STEP:\s*(\d+)")
GLOBAL_STEP_RE = re.compile(r"GLOBAL_STEP:\s*(\d+)")
METRIC_RE = re.compile(r"\|\s*>\s*([a-zA-Z0-9_]+):\s*([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)")


def parse_bool(value: str | bool) -> bool:
    """Parse flexible boolean values accepted by command-line arguments."""
    # Accept common shell-friendly boolean strings for trainer options.
    if isinstance(value, bool):
        return value
    return value.lower() in {"1", "true", "yes", "y", "on"}


def strip_ansi(text: str) -> str:
    """Remove terminal colour/control sequences from a Trainer log line."""
    # Coqui logs can include terminal styling; strip it before applying metric
    # regular expressions.
    return ANSI_RE.sub("", text)


def mean(values: list[float]) -> float:
    """Return the arithmetic mean for a non-empty list of floats."""
    # Keep epoch-level aggregation explicit without adding an external dependency.
    return sum(values) / len(values)


def write_metric_csv(path: Path, rows: list[dict[str, float]], fieldnames: list[str]) -> None:
    """Write numeric diagnostic rows with a stable column order."""
    # Diagnostics are easier to compare across speakers when every CSV uses the
    # same ordered set of columns.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def parse_xtts_trainer_log(
    log_path: Path,
    fallback_steps_per_epoch: int | None = None,
) -> tuple[list[dict[str, float]], list[dict[str, float]], int | None]:
    """Parse Coqui XTTS training/evaluation loss values from ``trainer_0_log.txt``."""
    # Recover step-level training loss and validation-loss blocks from Coqui's
    # plain text trainer log after fine-tuning completes.
    train_rows: list[dict[str, float]] = []
    eval_rows: list[dict[str, float]] = []
    current_train: dict[str, float] | None = None
    current_eval: dict[str, float] | None = None
    current_epoch: int | None = None
    steps_per_epoch = fallback_steps_per_epoch
    in_eval_block = False

    for raw_line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = strip_ansi(raw_line)

        epoch_match = EPOCH_RE.search(line)
        if epoch_match:
            current_epoch = int(epoch_match.group(1))
            continue

        step_match = STEP_RE.search(line)
        global_step_match = GLOBAL_STEP_RE.search(line)
        if step_match or global_step_match:
            if current_train and "loss" in current_train:
                train_rows.append(current_train)
            if step_match:
                step_in_epoch = int(step_match.group(1))
                steps_per_epoch = int(step_match.group(2))
                global_step = int(step_match.group(3))
            else:
                step_in_epoch = None
                global_step = int(global_step_match.group(1))
            current_train = {
                "global_step": float(global_step),
                "epoch_from_log": float(current_epoch) if current_epoch is not None else float("nan"),
            }
            if step_in_epoch is not None:
                current_train["step_in_epoch"] = float(step_in_epoch)
            current_eval = None
            in_eval_block = False
            continue

        if "EVAL PERFORMANCE" in line:
            if current_train and "loss" in current_train:
                train_rows.append(current_train)
            current_train = None
            current_eval = {
                "epoch_from_log": float(current_epoch) if current_epoch is not None else float("nan"),
            }
            eval_rows.append(current_eval)
            in_eval_block = True
            continue

        metric_match = METRIC_RE.search(line)
        if not metric_match:
            continue
        metric_name = metric_match.group(1)
        metric_value = float(metric_match.group(2))

        if in_eval_block and current_eval is not None and metric_name.startswith("avg_"):
            current_eval[metric_name] = metric_value
        elif current_train is not None and metric_name in {"loss", "loss_text_ce", "loss_mel_ce", "current_lr"}:
            current_train[metric_name] = metric_value

    if current_train and "loss" in current_train:
        train_rows.append(current_train)

    if steps_per_epoch:
        for row in train_rows:
            if "loss_text_ce" in row and "loss_mel_ce" in row:
                row["raw_total_loss"] = row["loss_text_ce"] + row["loss_mel_ce"]
            else:
                row["raw_total_loss"] = row.get("loss", float("nan"))
            row["x_epoch"] = row["global_step"] / steps_per_epoch
            row["epoch_bin"] = max(1, int(math.floor(row["x_epoch"])) + 1)

        validation_count = 0
        for row in eval_rows:
            if "avg_loss" not in row:
                continue
            validation_count += 1
            row["validation_check"] = float(validation_count)
            row["epoch"] = float(validation_count)
            row["global_step"] = float(validation_count * steps_per_epoch)
            row["x_epoch"] = row["global_step"] / steps_per_epoch
    else:
        for idx, row in enumerate(train_rows, start=1):
            if "loss_text_ce" in row and "loss_mel_ce" in row:
                row["raw_total_loss"] = row["loss_text_ce"] + row["loss_mel_ce"]
            else:
                row["raw_total_loss"] = row.get("loss", float("nan"))
            row["x_epoch"] = float(idx)
            row["epoch_bin"] = float(idx)
        for idx, row in enumerate(eval_rows, start=1):
            if "avg_loss" in row:
                row["validation_check"] = float(idx)
                row["epoch"] = float(idx)
                row["x_epoch"] = float(idx)

    eval_rows = [row for row in eval_rows if "avg_loss" in row]
    return train_rows, eval_rows, steps_per_epoch


def build_epoch_history(
    train_rows: list[dict[str, float]],
    eval_rows: list[dict[str, float]],
) -> list[dict[str, float]]:
    """Aggregate step-level XTTS training loss and align it with validation loss."""
    # Reduce raw trainer-log points to the epoch-level table used by the loss-only
    # diagnostic plot.
    train_groups: dict[int, dict[str, list[float]]] = {}
    for row in train_rows:
        if "raw_total_loss" not in row or math.isnan(row["raw_total_loss"]):
            continue
        epoch = int(row.get("epoch_bin", row.get("epoch_from_log", 0)))
        if epoch <= 0:
            continue
        group = train_groups.setdefault(epoch, {"loss": [], "x_epoch": []})
        group["loss"].append(row["raw_total_loss"])
        group["x_epoch"].append(row.get("x_epoch", float(epoch)))

    val_by_epoch: dict[int, dict[str, float]] = {}
    for row in eval_rows:
        epoch = int(row.get("epoch", row.get("validation_check", 0)))
        if epoch <= 0:
            continue
        val_by_epoch[epoch] = row

    epoch_rows: list[dict[str, float]] = []
    for epoch in sorted(set(train_groups) | set(val_by_epoch)):
        group = train_groups.get(epoch)
        val_row = val_by_epoch.get(epoch)
        epoch_rows.append(
            {
                "epoch": float(epoch),
                "x_epoch": mean(group["x_epoch"]) if group else float(epoch),
                "train_loss": mean(group["loss"]) if group else float("nan"),
                "validation_loss": val_row["avg_loss"] if val_row else float("nan"),
                "n_train_points": float(len(group["loss"])) if group else 0.0,
            }
        )
    return epoch_rows


def save_training_validation_plot(
    epoch_rows: list[dict[str, float]],
    out_dir: Path,
    title: str,
) -> tuple[Path, Path]:
    """Save an Appendix-style XTTS train/validation loss plot for one speaker."""
    # Generate one static PNG/PDF loss figure from the epoch-level diagnostic table.
    os.environ.setdefault("MPLCONFIGDIR", str(out_dir / ".matplotlib"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train_rows = [row for row in epoch_rows if not math.isnan(row["train_loss"])]
    val_rows = [row for row in epoch_rows if not math.isnan(row["validation_loss"])]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    if train_rows:
        ax.plot(
            [row["x_epoch"] for row in train_rows],
            [row["train_loss"] for row in train_rows],
            color="#2563eb",
            linewidth=1.6,
            marker="o",
            markersize=3.2,
            label="Training loss",
        )
    if val_rows:
        ax.plot(
            [row["epoch"] for row in val_rows],
            [row["validation_loss"] for row in val_rows],
            color="#c2410c",
            linewidth=1.6,
            marker="s",
            markersize=3.2,
            label="Validation loss",
        )
        best_row = min(val_rows, key=lambda row: row["validation_loss"])
        ax.scatter(
            [best_row["epoch"]],
            [best_row["validation_loss"]],
            s=44,
            color="#111111",
            zorder=5,
            label="Best validation loss",
        )

    ax.set_title(title, fontsize=13, pad=8)
    ax.set_xlabel("Epoch", fontsize=10)
    ax.set_ylabel("Loss", fontsize=10)
    ax.grid(True, alpha=0.24, linewidth=0.6)
    ax.tick_params(labelsize=9)
    ax.legend(frameon=False, fontsize=9, loc="best")
    fig.tight_layout()

    png_path = out_dir / "training_validation_loss.png"
    pdf_path = out_dir / "training_validation_loss.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path


def create_xtts_training_diagnostics(
    log_path: Path,
    out_dir: Path,
    *,
    title: str,
    fallback_steps_per_epoch: int | None,
) -> None:
    """Create XTTS training/validation loss CSVs and plots after fine-tuning."""
    # Bundle parsed training points, validation points, epoch summaries, and the
    # loss-only figure into the Coqui run diagnostics folder.
    out_dir.mkdir(parents=True, exist_ok=True)
    train_rows, eval_rows, steps_per_epoch = parse_xtts_trainer_log(
        log_path,
        fallback_steps_per_epoch=fallback_steps_per_epoch,
    )
    epoch_rows = build_epoch_history(train_rows, eval_rows)

    write_metric_csv(
        out_dir / "training_loss_points.csv",
        train_rows,
        [
            "global_step",
            "step_in_epoch",
            "epoch_from_log",
            "x_epoch",
            "epoch_bin",
            "loss",
            "raw_total_loss",
            "loss_text_ce",
            "loss_mel_ce",
            "current_lr",
        ],
    )
    write_metric_csv(
        out_dir / "eval_loss_points.csv",
        eval_rows,
        [
            "validation_check",
            "epoch",
            "global_step",
            "x_epoch",
            "avg_loss",
            "avg_loss_text_ce",
            "avg_loss_mel_ce",
            "avg_loader_time",
        ],
    )
    write_metric_csv(
        out_dir / "training_validation_epoch_history.csv",
        epoch_rows,
        ["epoch", "x_epoch", "train_loss", "validation_loss", "n_train_points"],
    )

    summary = {
        "source_log": str(log_path),
        "steps_per_epoch": steps_per_epoch,
        "n_training_points": len(train_rows),
        "n_validation_points": len(eval_rows),
        "n_epoch_rows": len(epoch_rows),
    }
    (out_dir / "training_diagnostics_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    if not train_rows or not eval_rows:
        print("[WARN] Training diagnostics CSVs were written, but plotting needs both train and validation loss.")
        return

    try:
        png_path, pdf_path = save_training_validation_plot(epoch_rows, out_dir, title)
    except Exception as exc:  # pragma: no cover - plotting should not fail training
        print(f"[WARN] Training diagnostics CSVs were written, but plot creation failed: {exc}")
        return

    print(f"Wrote XTTS training diagnostics to {out_dir}")
    print(f"Wrote {png_path}")
    print(f"Wrote {pdf_path}")


def read_monitor_sentences(path: Path, max_count: int) -> list[dict[str, str]]:
    """Load short validation sentences for optional training-time audio checks."""
    # Select a small set of validation sentences for Coqui's optional monitor
    # synthesis during training.
    if max_count <= 0 or not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    return [
        {"text": row["transcript"], "sentence_id": row["sentence_id"]}
        for row in rows[:max_count]
    ]


def collect_reference_wavs(reference_root: Path, speaker: str) -> list[str]:
    """Collect the selected reference wavs for one speaker."""
    # Locate the XTTS reference wavs that condition monitor generation during
    # fine-tuning.
    speaker_dir = reference_root / speaker
    if not speaker_dir.exists():
        return []
    return [str(path) for path in sorted(speaker_dir.glob("*.wav"))]


def resolve_xtts_files(model_dir: Path | None, download_dir: Path) -> dict[str, str]:
    """Return local paths for all XTTS base files, downloading missing files."""
    # Ensure the Coqui trainer can find all base XTTS-v2 assets before building the
    # GPT fine-tuning configuration.
    if model_dir is None:
        model_dir = download_dir
    model_dir.mkdir(parents=True, exist_ok=True)

    missing = [name for name in XTTS_LINKS if not (model_dir / name).exists()]
    if missing:
        from TTS.utils.manage import ModelManager

        print(f"Missing XTTS files in {model_dir}: {missing}")
        print("Downloading missing XTTS-v2 files...")
        ModelManager._download_model_files(
            [XTTS_LINKS[name] for name in missing],
            str(model_dir),
            progress_bar=True,
        )

    resolved = {key: str(model_dir / filename) for key, filename in XTTS_FILES.items()}
    for key, path in resolved.items():
        if not Path(path).exists():
            raise FileNotFoundError(f"Missing {key}: {path}")
    return resolved


def build_test_sentences(args: argparse.Namespace) -> list[dict[str, object]]:
    """Build optional monitor sentences passed to the Coqui Trainer config."""
    # Convert prepared monitor rows and reference wavs into the structure expected
    # by GPTTrainerConfig.test_sentences.
    if args.disable_test_sentences:
        return []

    monitor_rows = read_monitor_sentences(Path(args.monitor_sentences).expanduser(), args.monitor_count)
    reference_wavs = collect_reference_wavs(Path(args.reference_root).expanduser(), args.speaker)
    if not monitor_rows or not reference_wavs:
        print("Monitor generation disabled: no monitor rows or reference wavs found.")
        return []

    print(f"Using {len(reference_wavs)} reference wavs for monitor generation.")
    return [
        {
            "text": row["text"],
            "speaker_wav": reference_wavs,
            "language": args.language,
        }
        for row in monitor_rows
    ]


def main(args: argparse.Namespace) -> None:
    """Configure and launch one XTTS speaker-specific fine-tuning run."""
    # Fix Python-level randomness for reproducible data loading and run naming.
    random.seed(args.seed)
    os.environ.setdefault("PYTHONHASHSEED", str(args.seed))

    # Import training dependencies inside main so metadata/path validation
    # can be inspected without importing the full Coqui training stack.
    from trainer import Trainer, TrainerArgs
    from TTS.config.shared_configs import BaseDatasetConfig
    from TTS.tts.datasets import load_tts_samples
    from TTS.tts.layers.xtts.trainer.gpt_trainer import (
        GPTArgs,
        GPTTrainer,
        GPTTrainerConfig,
        XttsAudioConfig,
    )

    # The preparation script creates one self-contained LJSpeech-style
    # folder per speaker. Validate the expected files before configuring XTTS.
    speaker_dir = Path(args.dataset_root).expanduser() / args.speaker
    if not speaker_dir.exists():
        raise FileNotFoundError(f"Missing speaker dataset: {speaker_dir}")
    for metadata_name in ("metadata_train.csv", "metadata_val.csv"):
        if not (speaker_dir / metadata_name).exists():
            raise FileNotFoundError(speaker_dir / metadata_name)

    # Keep the final run tag in the output path so checkpoints can be
    # traced back to the selected hyperparameter condition.
    run_name = args.run_name or (
        f"XTTS_ARU_{args.speaker}_{args.run_tag}_"
        f"bs{args.batch_size}_ga{args.grad_accum}_lr{args.learning_rate}"
    )
    out_path = Path(args.output_root).expanduser() / args.speaker / args.run_tag
    out_path.mkdir(parents=True, exist_ok=True)

    xtts_paths = resolve_xtts_files(
        Path(args.xtts_model_dir).expanduser() if args.xtts_model_dir else None,
        out_path / "XTTS_v2_original_model_files",
    )

    # Coqui's LJSpeech formatter reads headerless rows:
    # wav_stem|text|normalized_text, with wavs stored under speaker_dir/wavs.
    dataset_config = BaseDatasetConfig(
        formatter="ljspeech",
        dataset_name=f"aru_{args.speaker.lower()}",
        path=str(speaker_dir),
        meta_file_train="metadata_train.csv",
        meta_file_val="metadata_val.csv",
        language=args.language,
    )

    # Fine-tuning follows the XTTS GPT encoder recipe while pointing all
    # base-model assets to the current workspace.
    model_args = GPTArgs(
        max_conditioning_length=args.max_conditioning_length,
        min_conditioning_length=args.min_conditioning_length,
        debug_loading_failures=False,
        max_wav_length=args.max_wav_length,
        max_text_length=args.max_text_length,
        mel_norm_file=xtts_paths["mel_norm_file"],
        dvae_checkpoint=xtts_paths["dvae_checkpoint"],
        xtts_checkpoint=xtts_paths["xtts_checkpoint"],
        tokenizer_file=xtts_paths["tokenizer_file"],
        gpt_num_audio_tokens=1026,
        gpt_start_audio_token=1024,
        gpt_stop_audio_token=1025,
        gpt_use_masking_gt_prompt_approach=True,
        gpt_use_perceiver_resampler=True,
    )
    # Input ARU audio is prepared at 22.05 kHz; generated XTTS outputs use
    # the 24 kHz setting expected by the XTTS-v2 pipeline.
    audio_config = XttsAudioConfig(
        sample_rate=22050,
        dvae_sample_rate=22050,
        output_sample_rate=24000,
    )
    test_sentences = build_test_sentences(args)

    # These defaults are the final selected XTTS fine-tuning condition:
    # batch_size=3, gradient accumulation=38, lr=2e-6, epochs=80.
    config = GPTTrainerConfig(
        output_path=str(out_path),
        model_args=model_args,
        run_name=run_name,
        project_name=args.project_name,
        run_description=f"ARU speaker-specific XTTS-v2 fine-tuning: {args.speaker} {args.run_tag}",
        dashboard_logger=args.dashboard_logger,
        logger_uri=args.logger_uri if args.logger_uri else None,
        audio=audio_config,
        epochs=args.epochs,
        batch_size=args.batch_size,
        batch_group_size=args.batch_group_size,
        eval_batch_size=args.eval_batch_size or args.batch_size,
        num_loader_workers=args.num_workers,
        num_eval_loader_workers=args.num_eval_workers,
        eval_split_max_size=60,
        mixed_precision=args.mixed_precision,
        precision="fp16" if args.mixed_precision else "fp32",
        allow_tf32=args.allow_tf32,
        print_step=args.print_step,
        plot_step=args.plot_step,
        log_model_step=args.log_model_step,
        save_step=args.save_step,
        save_n_checkpoints=args.save_n_checkpoints,
        save_checkpoints=True,
        save_best_after=args.save_best_after,
        save_all_best=args.save_all_best,
        print_eval=args.print_eval,
        optimizer="AdamW",
        optimizer_wd_only_on_weights=True,
        optimizer_params={"betas": [0.9, 0.96], "eps": 1e-8, "weight_decay": args.weight_decay},
        lr=args.learning_rate,
        lr_scheduler="MultiStepLR",
        lr_scheduler_params={
            "milestones": [args.lr_milestone_1, args.lr_milestone_2, args.lr_milestone_3],
            "gamma": args.lr_gamma,
            "last_epoch": -1,
        },
        test_sentences=test_sentences,
    )

    # Save a compact run config next to the checkpoint outputs for later
    # auditing and manuscript-method cross-checking.
    run_config = {
        "speaker": args.speaker,
        "run_tag": args.run_tag,
        "run_name": run_name,
        "dataset_root": str(Path(args.dataset_root).expanduser()),
        "speaker_dir": str(speaker_dir),
        "output_path": str(out_path),
        "xtts_model_dir": str(Path(args.xtts_model_dir).expanduser()) if args.xtts_model_dir else None,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "learning_rate": args.learning_rate,
        "epochs": args.epochs,
        "save_best_after": args.save_best_after,
        "monitor_count": len(test_sentences),
    }
    (out_path / "aru_run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    print(json.dumps(run_config, indent=2))

    # Let Coqui load the final materialized train/validation metadata.
    model = GPTTrainer.init_from_config(config)
    train_samples, eval_samples = load_tts_samples(
        [dataset_config],
        eval_split=True,
        eval_split_max_size=config.eval_split_max_size,
        eval_split_size=config.eval_split_size,
    )
    print(f"Loaded train samples: {len(train_samples)}")
    print(f"Loaded eval samples : {len(eval_samples)}")

    # The Trainer applies gradient accumulation through TrainerArgs while
    # the model/training recipe is defined in GPTTrainerConfig above.
    trainer = Trainer(
        TrainerArgs(
            restore_path=None,
            skip_train_epoch=False,
            start_with_eval=args.start_with_eval,
            grad_accum_steps=args.grad_accum,
        ),
        config,
        output_path=str(out_path),
        model=model,
        train_samples=train_samples,
        eval_samples=eval_samples,
    )
    trainer.fit()

    # Diagnostics are useful for a reproducibility package but should not
    # make a completed training job fail if a log format changes.
    if not args.disable_diagnostics:
        try:
            run_dirs = sorted(
                [path for path in out_path.iterdir() if path.is_dir() and path.name.startswith(run_name)],
                key=lambda path: path.stat().st_mtime,
            )
            if not run_dirs:
                raise FileNotFoundError(f"No Coqui run directory found under {out_path}")
            run_dir = run_dirs[-1]
            log_path = run_dir / "trainer_0_log.txt"
            if not log_path.exists():
                raise FileNotFoundError(log_path)
            steps_per_epoch = (len(train_samples) + args.batch_size - 1) // args.batch_size
            create_xtts_training_diagnostics(
                log_path,
                run_dir / "diagnostics",
                title=f"{args.run_tag} XTTS Total Loss",
                fallback_steps_per_epoch=steps_per_epoch,
            )
        except Exception as exc:  # pragma: no cover - diagnostics must not kill a training job
            print(f"[WARN] Failed to create training diagnostics: {exc}")


def parse_args() -> argparse.Namespace:
    """Parse one-speaker XTTS fine-tuning arguments."""
    # Keep all machine-specific paths and final XTTS hyperparameters visible at
    # the command line instead of hiding them in a cluster submit script.
    parser = argparse.ArgumentParser(description=__doc__)
    # Experiment identity and required runtime paths.
    parser.add_argument("--speaker", required=True)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--reference-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--xtts-model-dir", default="")
    parser.add_argument("--monitor-sentences", required=True)
    parser.add_argument("--monitor-count", type=int, default=3)
    parser.add_argument("--disable-test-sentences", action="store_true")
    # Logging and monitor-generation controls.
    parser.add_argument("--language", default="en")
    parser.add_argument("--project-name", default="XTTS_ARU_speaker_finetune")
    parser.add_argument("--dashboard-logger", default="tensorboard")
    parser.add_argument("--logger-uri", default="")
    # Final selected optimization settings.
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--grad-accum", type=int, default=38)
    parser.add_argument("--learning-rate", type=float, default=2e-6)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--eval-batch-size", type=int, default=0)
    parser.add_argument("--batch-group-size", type=int, default=48)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-eval-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260601)
    # Checkpointing and trainer reporting settings.
    parser.add_argument("--save-step", type=int, default=999999)
    parser.add_argument("--save-n-checkpoints", type=int, default=1)
    parser.add_argument("--save-best-after", type=int, default=0)
    parser.add_argument("--save-all-best", action="store_true")
    parser.add_argument("--print-step", type=int, default=25)
    parser.add_argument("--plot-step", type=int, default=100)
    parser.add_argument("--log-model-step", type=int, default=1000)
    parser.add_argument("--print-eval", action="store_true")
    parser.add_argument("--start-with-eval", action="store_true", default=True)
    parser.add_argument("--disable-diagnostics", action="store_true")
    parser.add_argument("--mixed-precision", type=parse_bool, default=False)
    parser.add_argument("--allow-tf32", type=parse_bool, default=True)
    # Scheduler and audio/text length limits inherited from the final
    # XTTS training recipe.
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--lr-milestone-1", type=int, default=900000)
    parser.add_argument("--lr-milestone-2", type=int, default=2700000)
    parser.add_argument("--lr-milestone-3", type=int, default=5400000)
    parser.add_argument("--lr-gamma", type=float, default=0.5)
    parser.add_argument("--max-conditioning-length", type=int, default=132300)
    parser.add_argument("--min-conditioning-length", type=int, default=66150)
    parser.add_argument("--max-wav-length", type=int, default=255995)
    parser.add_argument("--max-text-length", type=int, default=200)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
