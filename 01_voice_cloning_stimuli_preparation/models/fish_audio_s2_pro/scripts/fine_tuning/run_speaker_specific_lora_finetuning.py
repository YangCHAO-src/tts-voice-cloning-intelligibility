#!/usr/bin/env python3
"""Run Fish Audio S2-Pro speaker-specific Fast-AR LoRA fine-tuning.

This entrypoint packages the final Fish Audio S2-Pro training recipe used in
the ARU voice-cloning study. It uses the Fish Audio S2-Pro checkpoint/runtime
but implements the final Fast-AR-only LoRA strategy based on Enucatl's public
Fish-Speech report, rather than the default official Fish-Speech LoRA recipe.
It keeps cluster scheduling out of the repository: run this script inside a
Fish-Speech/Fish Audio environment, or call it from your own scheduler script.
See ``docs/model_sources_and_citations.md`` for source provenance.

The script performs the model-side steps that Fish-Speech needs after the ARU
wav/lab runtime folders have been materialized:
- create or reuse codec-token proto datasets from the wav/lab folders;
- install the Fast-AR-only LoRA patch and native Hydra LoRA YAML;
- launch ``fish_speech/train.py`` with the final selected hyperparameters;
- export loss-only train/validation diagnostics from TensorBoard event files;
- select ``best_val_loss.ckpt`` and merge it into a standalone inference model.

Use ``prepare_fish_finetuning_data.py`` first if the Fish wav/lab folders do not
already exist.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path


# The final experiment used this fixed ten-speaker subset. Restricting the CLI
# choices here keeps the public training workflow aligned with the documented
# manifests rather than any extra local speaker folders.
SPEAKERS = ("ID01", "ID03", "ID04", "ID06", "ID07", "ID08", "ID09", "ID10", "ID11", "ID12")

# Defaults below mirror the selected Fish Audio S2-Pro fine-tuning condition.
# They remain CLI arguments so another user can inspect or override them, but a
# plain run of the script reproduces the final documented recipe.
DEFAULT_RUN_LABEL = "lr1e4_fast_ar_cosine_es"
DEFAULT_LORA_CONFIG_NAME = "r_32_alpha_16"
DEFAULT_LEARNING_RATE = "1e-4"
DEFAULT_MAX_STEPS = 1000
DEFAULT_BATCH_SIZE = 1
DEFAULT_GRAD_ACCUM = 9
DEFAULT_STEPS_PER_EPOCH = 60
DEFAULT_VAL_CHECK_INTERVAL = 540
DEFAULT_LIMIT_VAL_BATCHES = 60
DEFAULT_WARMUP_STEPS = 100
DEFAULT_ES_PATIENCE = 5
DEFAULT_ES_MIN_DELTA = 0.001


def default_repo_root() -> Path:
    """Return the root of this exported reproducibility repository."""
    # Derive the package root from the script path so users can clone the repo to
    # any location without editing constants.
    return Path(__file__).resolve().parents[4]


def default_fast_ar_lora_patch() -> Path:
    """Return the bundled Fish-Speech LoRA patch source."""
    # Keep the patch beside the runner so the default path remains valid after
    # repository moves or checkouts on another machine.
    return Path(__file__).with_name("fast_ar_lora_patch.py")


def default_run_tag(speaker: str) -> str:
    """Return the final run tag used for the Fish Audio S2-Pro condition."""
    # Recreate the naming convention used for the final speaker-specific Fish
    # LoRA runs.
    return f"{speaker}_s2pro_lora_r32_fast_ar_lr1e4_cosine_es_bs1_ga9"


def parse_args() -> argparse.Namespace:
    """Parse portable inputs and final hyperparameters for Fish LoRA fine-tuning."""
    # Define the training entrypoint interface: portable repository inputs,
    # upstream Fish-Speech locations, final hyperparameters, and skip/dry-run flags.
    parser = argparse.ArgumentParser(description=__doc__)
    # Keep the portable repository and the runtime workspace separate. The
    # repository provides configs/manifests; the project root receives prepared
    # data, checkpoints, logs, diagnostics, and merged models.
    parser.add_argument("--repo-root", type=Path, default=default_repo_root())
    parser.add_argument(
        "--project-root",
        type=Path,
        required=True,
        help="User workspace root. Fish outputs are written under Fish_Audio_S2_Pro/ by default.",
    )
    parser.add_argument(
        "--fish-project-root",
        type=Path,
        default=None,
        help="Optional Fish project root. Defaults to <project-root>/Fish_Audio_S2_Pro.",
    )
    parser.add_argument(
        "--fish-speech-root",
        type=Path,
        required=True,
        help="Upstream Fish-Speech/Fish Audio checkout containing fish_speech/train.py.",
    )
    parser.add_argument(
        "--base-model-root",
        type=Path,
        required=True,
        help="Fish Audio S2-Pro pretrained model directory, including codec.pth.",
    )
    parser.add_argument("--speaker", choices=SPEAKERS, required=True)
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--run-label", default=DEFAULT_RUN_LABEL)
    parser.add_argument("--lora-config-name", default=DEFAULT_LORA_CONFIG_NAME)
    parser.add_argument(
        "--fast-ar-lora-patch",
        type=Path,
        default=default_fast_ar_lora_patch(),
        help="Bundled Python module copied over Fish-Speech fish_speech/models/text2semantic/lora.py.",
    )
    parser.add_argument(
        "--lora-config-yaml",
        type=Path,
        default=None,
        help="Native Fish-Speech Hydra YAML. Defaults to models/fish_audio_s2_pro/configs/r_32_alpha_16.yaml.",
    )
    parser.add_argument("--learning-rate", default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=DEFAULT_GRAD_ACCUM)
    parser.add_argument("--steps-per-epoch", type=float, default=DEFAULT_STEPS_PER_EPOCH)
    parser.add_argument("--validation-check-interval", type=int, default=DEFAULT_VAL_CHECK_INTERVAL)
    parser.add_argument("--limit-validation-batches", type=int, default=DEFAULT_LIMIT_VAL_BATCHES)
    parser.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    parser.add_argument("--early-stopping-patience", type=int, default=DEFAULT_ES_PATIENCE)
    parser.add_argument("--early-stopping-min-delta", type=float, default=DEFAULT_ES_MIN_DELTA)
    parser.add_argument("--precision", default="bf16-true")
    # The final jobs used conservative worker counts to avoid
    # overloading shared storage while extracting codec tokens.
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--vq-batch-size", type=int, default=16)
    parser.add_argument("--overwrite-protos", action="store_true")
    parser.add_argument("--skip-proto-preparation", action="store_true")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-merge", action="store_true")
    # Diagnostics-only mode is useful when a training run has already completed
    # and only the loss tables/figures need to be regenerated.
    parser.add_argument("--diagnostics-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def command_text(command: list[str]) -> str:
    """Format a command in a shell-readable way for logs and dry runs."""
    # Render argv tokens as a readable multi-line command without requiring the
    # training code to go through a shell.
    separator = " \\" + "\n  "
    return separator.join(shlex.quote(part) for part in command)


def run_and_log(command: list[str], cwd: Path, log_path: Path, env: dict[str, str], dry_run: bool) -> None:
    """Run a subprocess while streaming output to both terminal and a log file."""
    # Execute one upstream Fish-Speech command and keep a permanent log beside the
    # run outputs for later inspection.
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if dry_run:
        log_path.write_text(command_text(command) + "\n", encoding="utf-8")
        print(f"[dry-run] {command_text(command)}")
        return

    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log_handle.write(line)
        return_code = process.wait()

    if return_code != 0:
        raise RuntimeError(f"Command failed with exit code {return_code}: {command_text(command)}")


def directory_has_files(path: Path) -> bool:
    """Return True when a directory exists and contains at least one file."""
    # Use this to decide whether prepared proto data already exists and can be
    # reused.
    return path.is_dir() and any(item.is_file() for item in path.rglob("*"))


def ensure_checkpoint_link(fish_speech_root: Path, base_model_root: Path, dry_run: bool) -> None:
    """Make Fish-Speech's conventional checkpoints/s2-pro path point at the base model."""
    # Fish-Speech configs expect checkpoints/s2-pro; this links that conventional
    # path to the user's downloaded S2-Pro base model directory.
    checkpoint_dir = fish_speech_root / "checkpoints"
    link_path = checkpoint_dir / "s2-pro"
    if dry_run:
        print(f"[dry-run] would link {link_path} -> {base_model_root}")
        return
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink() or link_path.is_file():
        # Replace stale links/files so Fish-Speech resolves the intended base
        # model when the Hydra command uses checkpoints/s2-pro.
        link_path.unlink()
    elif link_path.exists():
        if link_path.resolve() == base_model_root.resolve():
            return
        raise FileExistsError(f"{link_path} exists and is not a symlink to {base_model_root}")
    os.symlink(base_model_root, link_path)


def install_fast_ar_lora_patch(
    fish_speech_root: Path,
    patch_source: Path,
    lora_yaml: Path,
    lora_config_name: str,
    dry_run: bool,
) -> None:
    """Install the project LoRA module and Hydra config into the Fish-Speech checkout."""
    # Replace Fish-Speech's LoRA module with the bundled Fast-AR-only patch and
    # install the matching native Hydra YAML used by the trainer.
    lora_py = fish_speech_root / "fish_speech" / "models" / "text2semantic" / "lora.py"
    lora_config_dest = fish_speech_root / "fish_speech" / "configs" / "lora" / f"{lora_config_name}.yaml"
    if not patch_source.exists():
        raise FileNotFoundError(f"Cannot find bundled Fast-AR LoRA patch: {patch_source}")
    if dry_run:
        print(f"[dry-run] would copy Fast-AR LoRA patch from {patch_source} to {lora_py}")
        print(f"[dry-run] would copy LoRA YAML to {lora_config_dest}")
        return
    if not lora_py.exists():
        raise FileNotFoundError(f"Cannot find Fish-Speech LoRA module path: {lora_py}")
    if not lora_yaml.exists():
        raise FileNotFoundError(f"Cannot find LoRA YAML: {lora_yaml}")

    # Fish-Speech discovers LoRA behavior by importing this module. The backup
    # makes the operation reversible for users working in an existing checkout.
    backup = lora_py.with_suffix(f".py.bak_aru_{time.strftime('%Y%m%d_%H%M%S')}")
    shutil.copy2(lora_py, backup)
    shutil.copy2(patch_source, lora_py)
    lora_config_dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(lora_yaml, lora_config_dest)

    # Guard against accidentally adapting the slow AR layers, which would no
    # longer match the selected dissertation condition.
    patched_text = lora_py.read_text(encoding="utf-8")
    if 'hasattr(model, "fast_layers")' not in patched_text:
        raise RuntimeError("Fast-AR LoRA patch validation failed: fast_layers block is missing.")
    if "for layer in model.layers:" in patched_text:
        raise RuntimeError("Fast-AR LoRA patch validation failed: slow AR model.layers would be adapted.")


def validate_runtime_inputs(raw_train: Path, raw_val: Path) -> None:
    """Check that Fish wav/lab folders have been prepared before training."""
    # Confirm the preparation script has produced paired wav/lab files before any
    # expensive codec extraction or GPU training starts.
    for raw_dir in (raw_train, raw_val):
        if not raw_dir.is_dir():
            raise FileNotFoundError(f"Missing Fish raw data directory: {raw_dir}")
        wav_count = len(list(raw_dir.glob("*.wav")))
        lab_count = len(list(raw_dir.glob("*.lab")))
        # Fish-Speech pairs wav and lab files by stem when building the proto
        # dataset; a mismatch here would become a less obvious error downstream.
        if wav_count == 0 or wav_count != lab_count:
            raise ValueError(f"{raw_dir} has {wav_count} wav files and {lab_count} lab files.")


def prepare_proto_split(
    split_name: str,
    raw_dir: Path,
    proto_dir: Path,
    fish_speech_root: Path,
    env: dict[str, str],
    args: argparse.Namespace,
    log_dir: Path,
) -> None:
    """Run Fish-Speech codec-token extraction and proto dataset creation."""
    # Convert one prepared wav/lab split into the protobuf dataset format consumed
    # by Fish-Speech fine-tuning.
    if directory_has_files(proto_dir) and not args.overwrite_protos:
        print(f"{split_name}: reusing existing proto directory {proto_dir}")
        return

    if proto_dir.exists() and args.overwrite_protos and not args.dry_run:
        # Keep previous proto datasets rather than deleting them. This is safer
        # for long-running cluster work where a completed proto pass is valuable.
        backup = proto_dir.with_name(f"{proto_dir.name}.bak_aru_{time.strftime('%Y%m%d_%H%M%S')}")
        shutil.move(str(proto_dir), str(backup))
        print(f"{split_name}: moved existing proto directory to {backup}")
    if not args.dry_run:
        proto_dir.mkdir(parents=True, exist_ok=True)

    # Fish-Speech first extracts codec-token .npy files beside the wav/lab data,
    # then packs those files into protobuf shards read by the trainer.
    extract_command = [
        sys.executable,
        "tools/vqgan/extract_vq.py",
        str(raw_dir),
        "--num-workers",
        str(args.num_workers),
        "--batch-size",
        str(args.vq_batch_size),
        "--config-name",
        "modded_dac_vq",
        "--checkpoint-path",
        "checkpoints/s2-pro/codec.pth",
    ]
    build_command = [
        sys.executable,
        "tools/llama/build_dataset.py",
        "--input",
        str(raw_dir),
        "--output",
        str(proto_dir),
        "--text-extension",
        ".lab",
        "--num-workers",
        str(args.num_workers),
    ]
    run_and_log(extract_command, fish_speech_root, log_dir / f"extract_{split_name}.log", env, args.dry_run)
    run_and_log(build_command, fish_speech_root, log_dir / f"build_{split_name}_protos.log", env, args.dry_run)


def build_training_command(
    args: argparse.Namespace,
    train_run_dir: Path,
    ckpt_dir: Path,
    protos_train: Path,
    protos_val: Path,
) -> list[str]:
    """Create the exact Fish-Speech Hydra command for the final selected recipe."""
    # Assemble Fish-Speech training as argv tokens so all final hyperparameters
    # are visible and reproducible without a cluster-specific shell script.
    # Hydra overrides are expressed as individual argv tokens instead of a shell
    # string. This avoids quoting bugs when paths contain spaces.
    command = [
        sys.executable,
        "fish_speech/train.py",
        "--config-name",
        "text2semantic_finetune",
        f"project={args.run_tag}",
        f"paths.run_dir={train_run_dir}",
        "pretrained_ckpt_path=checkpoints/s2-pro",
        "tokenizer.model_path=checkpoints/s2-pro",
        "model.model.path=checkpoints/s2-pro",
        f"train_dataset.proto_files=[{protos_train}]",
        f"val_dataset.proto_files=[{protos_val}]",
        f"data.batch_size={args.batch_size}",
        f"data.num_workers={args.num_workers}",
    ]

    # Lightning trainer settings reproduce the final GPU training schedule:
    # one device, bf16 precision, 1000-step cap, and one full validation pass per
    # nominal epoch.
    command.extend([
        "trainer.devices=1",
        "trainer.strategy=auto",
        f"trainer.max_steps={args.max_steps}",
        f"trainer.accumulate_grad_batches={args.gradient_accumulation_steps}",
        f"trainer.val_check_interval={args.validation_check_interval}",
        f"trainer.limit_val_batches={args.limit_validation_batches}",
        "+trainer.num_sanity_val_steps=0",
        f"trainer.precision={args.precision}",
        f"model.optimizer.lr={args.learning_rate}",
    ])

    # Fish-Speech loads LoRA settings through the native Hydra config group, so
    # the YAML file must be installed before this command is launched.
    command.extend([
        f"+lora@model.model.lora_config={args.lora_config_name}",
        "model.lr_scheduler.lr_lambda._target_=fish_speech.scheduler.get_cosine_schedule_with_warmup_lr_lambda",
        f"model.lr_scheduler.lr_lambda.num_warmup_steps={args.warmup_steps}",
        f"++model.lr_scheduler.lr_lambda.num_training_steps={args.max_steps}",
    ])

    # Early stopping and best-checkpoint callbacks are added by override so the
    # public script does not need to edit upstream Fish-Speech config files.
    command.extend([
        "++callbacks.early_stopping._target_=pytorch_lightning.callbacks.EarlyStopping",
        "++callbacks.early_stopping.monitor=val/loss",
        f"++callbacks.early_stopping.patience={args.early_stopping_patience}",
        "++callbacks.early_stopping.mode=min",
        f"++callbacks.early_stopping.min_delta={args.early_stopping_min_delta}",
        "++callbacks.best_ckpt._target_=lightning.pytorch.callbacks.ModelCheckpoint",
        f"++callbacks.best_ckpt.dirpath={ckpt_dir}",
        "++callbacks.best_ckpt.filename=best_val_loss",
        "++callbacks.best_ckpt.monitor=val/loss",
        "++callbacks.best_ckpt.mode=min",
        "++callbacks.best_ckpt.save_top_k=1",
        "++callbacks.best_ckpt.auto_insert_metric_name=false",
    ])
    return command


def select_checkpoint(ckpt_dir: Path) -> Path:
    """Prefer the best validation-loss checkpoint, with a last-step fallback."""
    # Select the same checkpoint type used for the final experiment while still
    # allowing older or interrupted runs to be inspected.
    best = ckpt_dir / "best_val_loss.ckpt"
    if best.exists():
        return best
    # The fallback is present for interrupted or older runs. The final selected
    # runs should normally have best_val_loss.ckpt.
    candidates = sorted(
        ckpt_dir.glob("step_*.ckpt"),
        key=lambda path: int(re.search(r"step_(\d+)", path.stem).group(1)) if re.search(r"step_(\d+)", path.stem) else -1,
    )
    if not candidates:
        raise FileNotFoundError(f"No Fish LoRA checkpoint found in {ckpt_dir}")
    return candidates[-1]


def merge_lora_checkpoint(
    args: argparse.Namespace,
    fish_speech_root: Path,
    lora_checkpoint: Path,
    merged_model_dir: Path,
    env: dict[str, str],
    log_dir: Path,
) -> None:
    """Merge the selected LoRA checkpoint into a standalone model directory."""
    # Call the upstream merge utility so later generation can load one merged model
    # directory rather than a base model plus separate adapter checkpoint.
    command = [
        sys.executable,
        "tools/llama/merge_lora.py",
        "--lora-config",
        args.lora_config_name,
        "--base-weight",
        "checkpoints/s2-pro",
        "--lora-weight",
        str(lora_checkpoint),
        "--output",
        str(merged_model_dir),
    ]
    run_and_log(command, fish_speech_root, log_dir / "merge_lora.log", env, args.dry_run)


def load_tensorboard_scalars(run_root: Path) -> list[dict[str, object]]:
    """Load scalar points from the newest TensorBoard event directory."""
    # Read raw scalar events from the Fish-Speech Lightning logs before reducing
    # them to the loss-only tables and plots used in the dissertation.
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError as exc:
        raise RuntimeError("tensorboard is required for Fish loss diagnostics.") from exc

    tb_root = run_root / "fish_train" / "tensorboard"
    version_dirs = sorted(
        [path for path in tb_root.glob("version_*") if path.is_dir()],
        key=lambda path: int(path.name.split("_")[-1]) if path.name.split("_")[-1].isdigit() else -1,
    ) if tb_root.is_dir() else []
    # Lightning may leave older version_* directories after failed retries. Use
    # the newest version first, then fall back to a recursive run-root search.
    search_root = version_dirs[-1] if version_dirs else run_root
    event_dirs = sorted({event_file.parent for event_file in search_root.rglob("events.out.tfevents.*")})
    if not event_dirs:
        event_dirs = sorted({event_file.parent for event_file in run_root.rglob("events.out.tfevents.*")})
    if not event_dirs:
        raise FileNotFoundError(f"No TensorBoard event files found under {run_root}")

    rows: list[dict[str, object]] = []
    seen: set[tuple[str, int, float]] = set()
    for event_dir in event_dirs:
        accumulator = EventAccumulator(str(event_dir))
        accumulator.Reload()
        for tag in accumulator.Tags().get("scalars", []):
            for point in accumulator.Scalars(tag):
                key = (tag, point.step, point.wall_time)
                if key in seen:
                    # Multiple event files can repeat the same scalar point.
                    continue
                seen.add(key)
                rows.append(
                    {
                        "tag": tag,
                        "step": int(point.step),
                        "value": float(point.value),
                        "wall_time": float(point.wall_time),
                        "event_dir": str(event_dir),
                    }
                )
    rows.sort(key=lambda row: (str(row["tag"]), int(row["step"]), float(row["wall_time"])))
    return rows


def find_tag(rows: list[dict[str, object]], candidates: tuple[str, ...]) -> str | None:
    """Find the train or validation loss tag despite minor logger naming changes."""
    # Prefer exact scalar tag matches, then tolerate suffix matches from different
    # Lightning or TensorBoard logger versions.
    tags = {str(row["tag"]) for row in rows}
    for candidate in candidates:
        if candidate in tags:
            return candidate
    for candidate in candidates:
        for tag in sorted(tags):
            if tag.endswith(candidate):
                return tag
    return None


def epoch_index(step: int, steps_per_epoch: float) -> int:
    """Convert a global step to the nominal epoch definition used in the study."""
    # Map optimizer-step logging back onto the nominal epoch scale used in the
    # loss figures.
    if steps_per_epoch <= 0:
        return 0
    return max(1, int(math.floor((max(step, 1) - 1) / steps_per_epoch)) + 1)


def build_loss_rows(rows: list[dict[str, object]], steps_per_epoch: float) -> tuple[list[dict[str, object]], str | None, str | None]:
    """Collapse TensorBoard scalar points into epoch-level train/validation loss rows."""
    # Aggregate raw TensorBoard points into one compact row per nominal epoch for
    # the public loss diagnostics.
    train_tag = find_tag(rows, ("train/loss", "loss/train", "train_loss"))
    val_tag = find_tag(rows, ("val/loss", "validation/loss", "loss/val", "val_loss"))
    train_by_epoch: dict[int, list[float]] = {}
    val_by_epoch: dict[int, list[float]] = {}
    val_step_by_epoch: dict[int, int] = {}

    for row in rows:
        tag = str(row["tag"])
        step = int(row["step"])
        epoch = epoch_index(step, steps_per_epoch)
        if tag == train_tag:
            # Training loss can be logged multiple times within an epoch; the
            # figure uses the epoch mean for readability.
            train_by_epoch.setdefault(epoch, []).append(float(row["value"]))
        elif tag == val_tag:
            # Validation was run once per nominal epoch in the final recipe, but
            # averaging keeps the table robust to logger/version differences.
            val_by_epoch.setdefault(epoch, []).append(float(row["value"]))
            val_step_by_epoch[epoch] = step

    epochs = sorted(set(train_by_epoch) | set(val_by_epoch))
    loss_rows: list[dict[str, object]] = []
    for epoch in epochs:
        train_values = train_by_epoch.get(epoch, [])
        val_values = val_by_epoch.get(epoch, [])
        loss_rows.append(
            {
                "epoch": epoch,
                "train_loss": sum(train_values) / len(train_values) if train_values else "",
                "validation_loss": sum(val_values) / len(val_values) if val_values else "",
                "train_points": len(train_values),
                "validation_points": len(val_values),
                "validation_step": val_step_by_epoch.get(epoch, ""),
            }
        )
    return loss_rows, train_tag, val_tag


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    """Write a CSV diagnostic table."""
    # Keep diagnostic CSV output consistent for raw scalar exports and summarized
    # loss tables.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_loss_only(path: Path, loss_rows: list[dict[str, object]], speaker: str) -> None:
    """Create the dissertation-style loss-only Fish training plot."""
    # Plot only training and validation loss so the figure remains comparable to
    # the other TTS model diagnostics.
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; loss CSV was written without a plot.")
        return

    train_points = [
        (int(row["epoch"]), float(row["train_loss"]))
        for row in loss_rows
        if row["train_loss"] != ""
    ]
    val_points = [
        (int(row["epoch"]), float(row["validation_loss"]))
        for row in loss_rows
        if row["validation_loss"] != ""
    ]
    if not train_points and not val_points:
        print("No train or validation loss points were available for plotting.")
        return

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    if train_points:
        ax.plot(
            [point[0] for point in train_points],
            [point[1] for point in train_points],
            marker="o",
            linewidth=2.0,
            markersize=3.5,
            label="Training loss",
        )
    if val_points:
        ax.plot(
            [point[0] for point in val_points],
            [point[1] for point in val_points],
            marker="s",
            linewidth=2.0,
            markersize=4.0,
            label="Validation loss",
        )
    ax.set_title(f"Fish Audio S2-Pro Speaker {speaker.removeprefix('ID')} LoRA fine-tuning")
    ax.set_xlabel("Nominal epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def write_loss_diagnostics(run_root: Path, diagnostics_dir: Path, speaker: str, steps_per_epoch: float) -> None:
    """Export TensorBoard scalars and loss-only plots after training."""
    # Bundle the raw TensorBoard scalar export, epoch-level loss CSV, summary JSON,
    # and loss-only figure in one diagnostics folder.
    rows = load_tensorboard_scalars(run_root)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        diagnostics_dir / "scalars_long.csv",
        rows,
        ["tag", "step", "value", "wall_time", "event_dir"],
    )
    loss_rows, train_tag, val_tag = build_loss_rows(rows, steps_per_epoch)
    write_csv(
        diagnostics_dir / "training_validation_loss.csv",
        loss_rows,
        ["epoch", "train_loss", "validation_loss", "train_points", "validation_points", "validation_step"],
    )
    summary = {
        "speaker": speaker,
        "train_loss_tag": train_tag,
        "validation_loss_tag": val_tag,
        "n_scalar_points": len(rows),
        "n_loss_epochs": len(loss_rows),
        "steps_per_epoch": steps_per_epoch,
    }
    (diagnostics_dir / "training_diagnostics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    plot_loss_only(diagnostics_dir / "training_validation_loss.png", loss_rows, speaker)


def main() -> None:
    """Run the Fish Audio Fast-AR LoRA fine-tuning workflow."""
    # Run the full Fish fine-tuning workflow in order, with optional switches for
    # diagnostics-only, proto reuse, training skip, and merge skip.
    args = parse_args()
    repo_root = args.repo_root.expanduser().resolve()
    project_root = args.project_root.expanduser().resolve()
    fish_project_root = (args.fish_project_root or project_root / "Fish_Audio_S2_Pro").expanduser().resolve()
    fish_speech_root = args.fish_speech_root.expanduser().resolve()
    base_model_root = args.base_model_root.expanduser().resolve()
    lora_yaml = (
        args.lora_config_yaml
        or repo_root / "models" / "fish_audio_s2_pro" / "configs" / f"{args.lora_config_name}.yaml"
    ).expanduser().resolve()
    lora_patch_source = args.fast_ar_lora_patch.expanduser().resolve()
    args.run_tag = args.run_tag or default_run_tag(args.speaker)

    # Runtime paths follow the public repository layout but live under the user's
    # project root. prepare_fish_finetuning_data.py creates raw_train/raw_val;
    # this script creates protos, run logs, checkpoints, diagnostics, and merged
    # inference models.
    raw_train = fish_project_root / "fine_tuning" / "data" / "raw" / "train" / args.speaker
    raw_val = fish_project_root / "fine_tuning" / "data" / "raw" / "val" / args.speaker
    protos_train = fish_project_root / "fine_tuning" / "data" / "protos_train" / args.speaker
    protos_val = fish_project_root / "fine_tuning" / "data" / "protos_val" / args.speaker
    run_root = fish_project_root / "fine_tuning" / "runs" / args.speaker / args.run_tag
    train_run_dir = run_root / "fish_train"
    ckpt_dir = train_run_dir / "checkpoints"
    log_dir = run_root / "logs"
    diagnostics_dir = run_root / "diagnostics"
    merged_model_dir = fish_project_root / "fine_tuning" / "merged_models" / args.speaker / args.run_label

    env = os.environ.copy()
    # These defaults match the conservative settings used in the original
    # cluster runs and can be overridden by the user's shell environment.
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")

    run_root.mkdir(parents=True, exist_ok=True)
    # Write a compact provenance file before running anything expensive. This is
    # helpful even for dry runs because it records the exact paths and settings
    # that would be used.
    run_config = {
        "speaker": args.speaker,
        "run_tag": args.run_tag,
        "run_label": args.run_label,
        "fish_project_root": str(fish_project_root),
        "fish_speech_root": str(fish_speech_root),
        "base_model_root": str(base_model_root),
        "fast_ar_lora_patch": str(lora_patch_source),
        "lora_config_yaml": str(lora_yaml),
        "lora_scope": "fast_AR_only_slow_AR_frozen",
        "learning_rate": args.learning_rate,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "steps_per_epoch": args.steps_per_epoch,
        "validation_check_interval": args.validation_check_interval,
        "limit_validation_batches": args.limit_validation_batches,
        "lr_scheduler": "cosine_with_warmup",
        "warmup_steps": args.warmup_steps,
        "early_stopping_monitor": "val/loss",
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_delta": args.early_stopping_min_delta,
        "checkpoint_selection": "best_val_loss.ckpt",
    }
    (run_root / "run_config.json").write_text(json.dumps(run_config, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    if args.diagnostics_only:
        write_loss_diagnostics(run_root, diagnostics_dir, args.speaker, args.steps_per_epoch)
        print(f"Wrote diagnostics to {diagnostics_dir}")
        return

    # Stages are intentionally linear: validate materialized wav/lab data, make
    # Fish-Speech resolve the base model, install the LoRA recipe, prepare protos,
    # train, export diagnostics, then merge the selected checkpoint.
    validate_runtime_inputs(raw_train, raw_val)
    ensure_checkpoint_link(fish_speech_root, base_model_root, args.dry_run)
    install_fast_ar_lora_patch(
        fish_speech_root,
        lora_patch_source,
        lora_yaml,
        args.lora_config_name,
        args.dry_run,
    )

    scheduler_check = [
        sys.executable,
        "-c",
        "from fish_speech.scheduler import get_cosine_schedule_with_warmup_lr_lambda; print('cosine scheduler OK')",
    ]
    run_and_log(scheduler_check, fish_speech_root, log_dir / "scheduler_check.log", env, args.dry_run)

    if not args.skip_proto_preparation:
        prepare_proto_split("train", raw_train, protos_train, fish_speech_root, env, args, log_dir)
        prepare_proto_split("val", raw_val, protos_val, fish_speech_root, env, args, log_dir)
    elif not directory_has_files(protos_train) or not directory_has_files(protos_val):
        raise FileNotFoundError("Proto directories are missing; rerun without --skip-proto-preparation.")

    training_command = build_training_command(args, train_run_dir, ckpt_dir, protos_train, protos_val)
    if args.skip_training:
        print("Skipping training by request.")
        print(command_text(training_command))
    else:
        run_and_log(training_command, fish_speech_root, log_dir / "train.log", env, args.dry_run)

    if not args.dry_run:
        try:
            write_loss_diagnostics(run_root, diagnostics_dir, args.speaker, args.steps_per_epoch)
            print(f"Wrote diagnostics to {diagnostics_dir}")
        except (FileNotFoundError, RuntimeError) as exc:
            print(f"Loss diagnostics were skipped: {exc}")

    if args.skip_merge:
        return
    if args.dry_run:
        print(f"[dry-run] would select checkpoint from {ckpt_dir} and merge to {merged_model_dir}")
        return

    lora_checkpoint = select_checkpoint(ckpt_dir)
    merge_lora_checkpoint(args, fish_speech_root, lora_checkpoint, merged_model_dir, env, log_dir)
    print(f"Selected LoRA checkpoint: {lora_checkpoint}")
    print(f"Merged model directory: {merged_model_dir}")
    print("Generate test80 audio with models/fish_audio_s2_pro/scripts/generate_fish_test80_audio.py.")


if __name__ == "__main__":
    main()
