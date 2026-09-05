#!/usr/bin/env python3
"""Run CosyVoice3 speaker-specific AR/LLM LoRA fine-tuning.

This entrypoint packages the final CosyVoice3 training recipe used in the ARU
voice-cloning study. It keeps the upstream CosyVoice training/data flow, freezes
the base LLM/AR model, inserts PEFT LoRA adapters into the selected Qwen-style
attention and MLP projection modules, and saves PEFT adapter directories rather
than full model checkpoints.

Run this script with ``torchrun --nproc_per_node=1`` inside a CosyVoice3
environment. Use ``prepare_cosyvoice3_finetuning_data.py`` first to materialize
the Kaldi-style train/validation files. This script can then run the upstream
feature-extraction tools to create ``parquet/data.list`` before training.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import logging
import math
import os
import random
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import deepspeed
import torch
import torch.distributed as dist
import yaml
from hyperpyyaml import load_hyperpyyaml
from torch.distributed.elastic.multiprocessing.errors import record

from cosyvoice.utils.executor import Executor
import cosyvoice.utils.executor as executor_mod
import cosyvoice.utils.train_utils as train_utils
from cosyvoice.utils.losses import DPOLoss
from cosyvoice.utils.train_utils import (
    check_modify_and_save_config,
    init_dataset_and_dataloader,
    init_distributed,
    init_optimizer_and_scheduler,
    init_summarywriter,
    wrap_cuda_model,
)


SPEAKERS = ("ID01", "ID03", "ID04", "ID06", "ID07", "ID08", "ID09", "ID10", "ID11", "ID12")
DEFAULT_RUN_TAG = "ARL7_attnmlp_r4_a8_lr5e6_acc4_drop10"
DEFAULT_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
DEFAULT_MAX_EPOCH = 80
DEFAULT_LR = 5e-6
DEFAULT_WARMUP_STEPS = 0
DEFAULT_ACCUM_GRAD = 4
DEFAULT_SCHEDULER = "constantlr"
DEFAULT_GRAD_CLIP = 1.0
DEFAULT_TRAIN_SEED = 42
DEFAULT_LORA_RANK = 4
DEFAULT_LORA_ALPHA = 8
DEFAULT_LORA_DROPOUT = 0.10

logging.getLogger("matplotlib").setLevel(logging.WARNING)


def parse_args() -> argparse.Namespace:
    """Parse one-speaker CosyVoice3 AR/LLM LoRA fine-tuning arguments."""
    # Define the public training interface around final study defaults and
    # user-supplied runtime paths.
    # The interface keeps final study hyperparameters as Python defaults while
    # leaving runtime paths explicit for local or cluster execution.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cosyvoice-repo", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument(
        "--cosyvoice-project-root",
        type=Path,
        default=None,
        help="CosyVoice3 runtime project root. Defaults to <project-root>/Fun-CosyVoice3.",
    )
    parser.add_argument("--speaker", choices=SPEAKERS, required=True)
    parser.add_argument("--run-tag", default=DEFAULT_RUN_TAG)
    parser.add_argument("--run-root", type=Path, default=None)
    parser.add_argument("--train_data", "--train-data", dest="train_data", type=Path, default=None)
    parser.add_argument("--cv_data", "--cv-data", dest="cv_data", type=Path, default=None)
    parser.add_argument("--config", type=Path, required=True, help="Upstream CosyVoice3 YAML config.")
    parser.add_argument("--model_dir", "--model-dir", dest="model_dir", type=Path, default=None)
    parser.add_argument("--tensorboard_dir", "--tensorboard-dir", dest="tensorboard_dir", type=Path, default=None)
    parser.add_argument("--model", default="llm")
    parser.add_argument("--ref_model", "--ref-model", dest="ref_model", required=False)
    parser.add_argument("--qwen_pretrain_path", "--qwen-pretrain-path", dest="qwen_pretrain_path", type=Path, default=None)
    parser.add_argument("--onnx_path", "--onnx-path", dest="onnx_path", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--train_engine", "--train-engine", dest="train_engine", default="torch_ddp", choices=("torch_ddp", "deepspeed"))
    parser.add_argument("--ddp.dist_backend", dest="dist_backend", default="nccl", choices=("nccl", "gloo"))
    parser.add_argument("--num_workers", "--num-workers", dest="num_workers", default=2, type=int)
    parser.add_argument("--prefetch", default=100, type=int)
    parser.add_argument("--pin_memory", "--pin-memory", dest="pin_memory", action="store_true", default=True)
    parser.add_argument("--no-pin-memory", dest="pin_memory", action="store_false")
    parser.add_argument("--use_amp", "--use-amp", dest="use_amp", action="store_true", default=True)
    parser.add_argument("--no-use-amp", dest="use_amp", action="store_false")
    parser.add_argument("--dpo", action="store_true", default=False)
    parser.add_argument(
        "--deepspeed.save_states",
        dest="save_states",
        default="model_only",
        choices=("model_only", "model+optimizer"),
    )
    parser.add_argument("--timeout", default=60, type=int)

    parser.add_argument("--max-epoch", type=int, default=DEFAULT_MAX_EPOCH)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LR)
    parser.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    parser.add_argument("--accum-grad", type=int, default=DEFAULT_ACCUM_GRAD)
    parser.add_argument("--scheduler", default=DEFAULT_SCHEDULER)
    parser.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP)
    parser.add_argument("--train-seed", type=int, default=DEFAULT_TRAIN_SEED)
    parser.add_argument("--lora_rank", "--lora-rank", dest="lora_rank", type=int, default=DEFAULT_LORA_RANK)
    parser.add_argument("--lora_alpha", "--lora-alpha", dest="lora_alpha", type=int, default=DEFAULT_LORA_ALPHA)
    parser.add_argument("--lora_dropout", "--lora-dropout", dest="lora_dropout", type=float, default=DEFAULT_LORA_DROPOUT)
    parser.add_argument("--lora_target_modules", "--lora-target-modules", dest="lora_target_modules", nargs="+", default=list(DEFAULT_LORA_TARGETS))

    parser.add_argument("--skip-feature-extraction", action="store_true")
    parser.add_argument("--force-feature-extraction", action="store_true")
    parser.add_argument("--num-processes", type=int, default=4)
    parser.add_argument("--num-utts-per-parquet", type=int, default=1000)
    parser.add_argument("--disable-diagnostics", action="store_true")
    parser.add_argument("--smooth-window", type=int, default=50)

    parser = deepspeed.add_config_arguments(parser)
    return parser.parse_args()


def yaml_safe(value: Any) -> Any:
    """Convert tensors and Paths into YAML-serializable values."""
    # Normalize training metadata before saving it beside adapter checkpoints.
    # Adapter metadata is stored as YAML beside the PEFT weights, so values copied
    # from training configs need to be converted into plain Python types.
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.numel() == 1:
            return value.item()
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): yaml_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [yaml_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Return the underlying module when the model is wrapped by DDP."""
    # Hide distributed-training wrappers from later save logic.
    # CosyVoice wraps the model for distributed training; PEFT save_pretrained must
    # be called on the wrapped module's underlying model.
    return model.module if hasattr(model, "module") else model


def configure_seed(seed: int) -> int:
    """Set Python, NumPy, and PyTorch random seeds for the training run."""
    # Apply the selected training seed across common random-number libraries.
    # The final CosyVoice3 LoRA runs used seed 42. This improves repeatability of
    # initialization and data ordering, while exact GPU determinism still depends
    # on the runtime stack.
    os.environ["TRAIN_SEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logging.info("TRAIN_SEED=%d", seed)
    return seed


def save_lora_model(model: torch.nn.Module, model_name: str, info_dict: dict[str, Any]) -> None:
    """Save PEFT adapters rather than a full CosyVoice3 LLM checkpoint."""
    # Act as the save hook called by CosyVoice's Executor after each epoch.
    # Replace the upstream full-checkpoint save hook. The public final artifacts are
    # lightweight PEFT adapter folders containing adapter_model and adapter_config.
    rank = int(os.environ.get("RANK", 0))
    if rank != 0:
        return

    model_dir = Path(info_dict["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = model_dir / f"lora_{model_name}"
    marker_path = model_dir / f"lora_{model_name}.pt"

    peft_model = unwrap_model(model)
    if not hasattr(peft_model, "save_pretrained"):
        raise TypeError("Expected a PEFT model with save_pretrained().")

    peft_model.save_pretrained(str(adapter_dir))
    metadata = yaml_safe(deepcopy(info_dict))
    metadata.update(
        {
            "adapter_dir": str(adapter_dir),
            "marker_path": str(marker_path),
            "save_time": datetime.datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
            "checkpoint_type": "peft_lora_adapter",
            "adapted_component": "llm",
        }
    )
    with (adapter_dir / "adapter_info.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(metadata, handle, sort_keys=False, allow_unicode=False)

    torch.save(
        {
            "adapter_dir": str(adapter_dir),
            "epoch": metadata.get("epoch"),
            "step": metadata.get("step"),
            "loss_dict": metadata.get("loss_dict", {}),
            "checkpoint_type": "peft_lora_adapter",
            "adapted_component": "llm",
        },
        marker_path,
    )
    logging.info("[Rank %s] LoRA adapter saved to %s", rank, adapter_dir)


def apply_lora(model: torch.nn.Module, args: argparse.Namespace) -> torch.nn.Module:
    """Freeze the base LLM and attach the final PEFT LoRA modules."""
    # Convert the upstream CosyVoice3 LLM into a PEFT LoRA model for speaker-
    # specific adaptation.
    # The selected CosyVoice3 condition adapts the AR/LLM component only. It targets
    # both attention projections and MLP projections with rank 4, alpha 8, and
    # dropout 0.10.
    from peft import LoraConfig, get_peft_model

    for param in model.parameters():
        param.requires_grad = False

    config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.lora_target_modules,
        bias="none",
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()

    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    total = sum(param.numel() for param in model.parameters())
    if trainable <= 0:
        raise RuntimeError("No trainable LoRA parameters. Check --lora-target-modules names.")
    logging.info("LoRA trainable params: %d / %d", trainable, total)
    return model


def add_missing_instruct_token_fallback(model: torch.nn.Module) -> torch.nn.Module:
    """Allow flow-prepared parquet batches to train CosyVoice3LM."""
    # Patch the loaded model forward method to match the fields produced by the
    # public ARU runtime preparation step.
    # The prepared parquet batches do not carry instruct_token fields. Supplying an
    # empty instruction preserves the target text-to-speech-token objective while
    # keeping compatibility with CosyVoice3LM.forward.
    original_forward = model.forward

    def forward_with_empty_instruct(batch: dict, device: torch.device):
        """Inject an empty instruction token field when a batch lacks one."""
        # This small wrapper keeps CosyVoice3LM.forward compatible with ordinary
        # text-to-speech parquet batches.
        # Add empty instruction tensors only when the upstream dataset did not
        # provide them.
        if "instruct_token" not in batch:
            text_token = batch["text_token"]
            batch = dict(batch)
            batch["instruct_token"] = text_token.new_zeros((text_token.size(0), 0))
            batch["instruct_token_len"] = text_token.new_zeros((text_token.size(0),))
        return original_forward(batch, device)

    model.forward = forward_with_empty_instruct
    logging.info("Enabled empty instruct_token fallback for batches without instruct_token.")
    return model


def run_command(command: list[str], cwd: Path, log_path: Path) -> None:
    """Run an upstream utility while teeing output to a log file."""
    # Execute one CosyVoice helper command and preserve its terminal output.
    # Feature extraction can take long enough that a persistent log is useful for
    # diagnosing missing wavs, ONNX runtime issues, or parquet conversion failures.
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=os.environ.copy(),
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log_handle.write(line)
        return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"Command failed with exit code {return_code}: {' '.join(command)}")


def validate_kaldi_dir(data_dir: Path) -> None:
    """Check that one CosyVoice Kaldi split has the required files."""
    # Verify the intermediate data format before launching the heavier upstream
    # feature-extraction stages.
    # The upstream feature-extraction tools expect these four files. Missing files
    # are caught here before ONNX extraction begins.
    for name in ("wav.scp", "text", "utt2spk", "spk2utt"):
        path = data_dir / name
        if not path.exists():
            raise FileNotFoundError(f"Missing CosyVoice3 Kaldi file: {path}")
    if not (data_dir / "wav.scp").read_text(encoding="utf-8").strip():
        raise ValueError(f"Empty wav.scp: {data_dir / 'wav.scp'}")


def prepare_feature_split(
    split: str,
    data_dir: Path,
    cosyvoice_repo: Path,
    model_dir: Path,
    log_dir: Path,
    num_processes: int,
    num_utts_per_parquet: int,
    force: bool,
) -> Path:
    """Run CosyVoice speaker embeddings, speech-token extraction, and parquet export."""
    # Convert one prepared Kaldi-style split into the parquet/data.list file that
    # CosyVoice uses during LLM training.
    # This is the Python equivalent of the original extract_cv3_features.sh stages.
    validate_kaldi_dir(data_dir)
    parquet_list = data_dir / "parquet" / "data.list"
    if parquet_list.exists() and not force:
        print(f"{split}: reusing existing {parquet_list}")
        return parquet_list

    for path in (
        cosyvoice_repo / "tools" / "extract_embedding.py",
        cosyvoice_repo / "tools" / "extract_speech_token.py",
        cosyvoice_repo / "tools" / "make_parquet_list.py",
        model_dir / "campplus.onnx",
        model_dir / "speech_tokenizer_v3.onnx",
    ):
        if not path.exists():
            raise FileNotFoundError(f"Missing required feature-extraction file: {path}")

    # Extract speaker embeddings from the prepared wav.scp files.
    run_command(
        [
            sys.executable,
            str(cosyvoice_repo / "tools" / "extract_embedding.py"),
            "--dir",
            str(data_dir),
            "--onnx_path",
            str(model_dir / "campplus.onnx"),
        ],
        cosyvoice_repo,
        log_dir / f"extract_embedding_{split}.log",
    )
    # Extract CosyVoice speech tokens, which are required before parquet export.
    run_command(
        [
            sys.executable,
            str(cosyvoice_repo / "tools" / "extract_speech_token.py"),
            "--dir",
            str(data_dir),
            "--onnx_path",
            str(model_dir / "speech_tokenizer_v3.onnx"),
        ],
        cosyvoice_repo,
        log_dir / f"extract_speech_token_{split}.log",
    )

    parquet_dir = data_dir / "parquet"
    if parquet_dir.exists() and force:
        shutil.rmtree(parquet_dir)
    parquet_dir.mkdir(parents=True, exist_ok=True)
    # Package the extracted features into CosyVoice's native training list.
    run_command(
        [
            sys.executable,
            str(cosyvoice_repo / "tools" / "make_parquet_list.py"),
            "--num_utts_per_parquet",
            str(num_utts_per_parquet),
            "--num_processes",
            str(num_processes),
            "--src_dir",
            str(data_dir),
            "--des_dir",
            str(parquet_dir),
        ],
        cosyvoice_repo,
        log_dir / f"make_parquet_{split}.log",
    )
    if not parquet_list.exists():
        raise FileNotFoundError(f"Feature extraction did not create {parquet_list}")
    return parquet_list


def configure_train_conf(configs: dict[str, Any], args: argparse.Namespace) -> None:
    """Apply the final selected CosyVoice3 training hyperparameters."""
    # Patch the loaded upstream YAML config with the exact ARU study condition.
    # The original cluster runner patched the official YAML before training.
    # Here the same selected values are applied after loading, keeping the final
    # recipe inside the Python entrypoint.
    train_conf = configs["train_conf"]
    train_conf.update(vars(args))
    train_conf["max_epoch"] = args.max_epoch
    train_conf["lr"] = args.learning_rate
    train_conf["warmup_steps"] = args.warmup_steps
    train_conf["accum_grad"] = args.accum_grad
    train_conf["scheduler"] = args.scheduler
    train_conf["grad_clip"] = args.grad_clip
    train_conf["lora_rank"] = args.lora_rank
    train_conf["lora_alpha"] = args.lora_alpha
    train_conf["lora_dropout"] = args.lora_dropout
    train_conf["lora_target_modules"] = args.lora_target_modules
    train_conf["train_seed"] = args.train_seed
    train_conf["adapted_component"] = "llm"
    train_conf["final_condition"] = DEFAULT_RUN_TAG


def select_best_adapter(exp_dir: Path) -> Path:
    """Select the LoRA adapter directory with the lowest recorded validation loss."""
    # Inspect saved adapter metadata and return the adapter selected for test80
    # synthesis.
    # The final workflow selected the saved lora_epoch_*_whole adapter with
    # the lowest loss in adapter_info.yaml, falling back to the last adapter if a
    # loss value is missing.
    best_dir: Path | None = None
    best_loss: float | None = None
    last_dir: Path | None = None
    for meta_path in sorted(exp_dir.glob("lora_epoch_*_whole/adapter_info.yaml")):
        adapter_dir = meta_path.parent
        if "_init" in adapter_dir.name:
            continue
        last_dir = adapter_dir
        info = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
        loss_dict = info.get("loss_dict") or {}
        loss = loss_dict.get("loss")
        if loss is None:
            continue
        loss = float(loss)
        if best_loss is None or loss < best_loss:
            best_loss = loss
            best_dir = adapter_dir
    selected = best_dir or last_dir
    if selected is None:
        raise FileNotFoundError(f"No LoRA adapter folders found under {exp_dir}")
    return selected


def load_tensorboard_scalars(tb_dir: Path) -> list[dict[str, object]]:
    """Load scalar points from the newest TensorBoard event directory."""
    # Read the raw scalar event stream written by CosyVoice training.
    # CosyVoice logs TRAIN/loss and CV/loss to TensorBoard. These tags are converted
    # into a small loss-only table and figure for the repository outputs.
    from tensorboard.backend.event_processing import event_accumulator

    event_files = sorted(tb_dir.rglob("events.out.tfevents.*"), key=lambda path: path.stat().st_mtime)
    if not event_files:
        raise FileNotFoundError(f"No TensorBoard event files found under {tb_dir}")
    event_dir = event_files[-1].parent
    accumulator = event_accumulator.EventAccumulator(str(event_dir))
    accumulator.Reload()

    rows: list[dict[str, object]] = []
    for tag in accumulator.Tags().get("scalars", []):
        for point in accumulator.Scalars(tag):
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
    """Find a scalar tag across minor CosyVoice logger naming differences."""
    # Resolve train/validation loss tag names without assuming a single exact
    # capitalization.
    # Prefer exact tags from the final run, then tolerate lowercase variants from
    # older local experiments.
    tags = {str(row["tag"]) for row in rows}
    for candidate in candidates:
        if candidate in tags:
            return candidate
    lower = {tag.lower(): tag for tag in tags}
    for candidate in candidates:
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    return None


def epoch_index(step: int, steps_per_epoch: float) -> int:
    """Map a TensorBoard step to a nominal training epoch."""
    # Convert update-step logging into an epoch coordinate for the loss figure.
    # CosyVoice training loss is logged at update-step resolution. The figure uses
    # an approximate epoch scale so it can be compared with validation loss.
    if steps_per_epoch <= 0:
        return 0
    return max(1, int(math.floor((max(step, 1) - 1) / steps_per_epoch)) + 1)


def build_loss_rows(rows: list[dict[str, object]], steps_per_epoch: float | None) -> tuple[list[dict[str, object]], str | None, str | None]:
    """Collapse raw scalar points into epoch-level train/validation loss rows."""
    # Build the compact diagnostics table used by the loss-only figure.
    # Validation loss is logged once per epoch in the final run. Training loss may
    # have many points per epoch, so it is averaged within each nominal epoch.
    train_tag = find_tag(rows, ("TRAIN/loss", "train/loss"))
    val_tag = find_tag(rows, ("CV/loss", "cv/loss", "val_loss", "validation/loss"))
    train_points = [row for row in rows if row["tag"] == train_tag]
    val_points = [row for row in rows if row["tag"] == val_tag]
    if steps_per_epoch is None:
        steps_per_epoch = len(train_points) / len(val_points) if train_points and val_points else 1.0

    train_by_epoch: dict[int, list[float]] = {}
    val_by_epoch: dict[int, list[float]] = {}
    for row in train_points:
        train_by_epoch.setdefault(epoch_index(int(row["step"]), steps_per_epoch), []).append(float(row["value"]))
    for index, row in enumerate(val_points, start=1):
        val_by_epoch.setdefault(index, []).append(float(row["value"]))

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
            }
        )
    return loss_rows, train_tag, val_tag


def write_csv_rows(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    """Write diagnostic rows to CSV."""
    # Write TensorBoard-derived diagnostics in a stable, comparison-friendly
    # schema.
    # Use explicit fieldnames so empty rows in one loss column do not change the
    # schema across speakers.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def rolling_mean(values: list[float], window: int) -> list[float]:
    """Compute a centered rolling mean with boundary correction."""
    # Smooth raw scalar values while preserving the number of points.
    # The raw step-level training loss is noisy. The saved plot uses epoch means,
    # but this helper is kept for raw step diagnostics if needed.
    if not values:
        return []
    window = max(1, min(window, len(values)))
    smoothed: list[float] = []
    half = window // 2
    for index in range(len(values)):
        start = max(0, index - half)
        stop = min(len(values), index + half + 1)
        smoothed.append(sum(values[start:stop]) / (stop - start))
    return smoothed


def save_loss_only_plot(path: Path, loss_rows: list[dict[str, object]], speaker: str) -> tuple[Path, Path]:
    """Save a loss-only train/validation figure for CosyVoice3."""
    # Render the final training diagnostic figure from the compact loss table.
    # The figure intentionally excludes learning rate so it matches the dissertation
    # style used for the other TTS fine-tuning diagnostics.
    os.environ.setdefault("MPLCONFIGDIR", str(path.parent / ".matplotlib"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train_points = [(int(row["epoch"]), float(row["train_loss"])) for row in loss_rows if row["train_loss"] != ""]
    val_points = [(int(row["epoch"]), float(row["validation_loss"])) for row in loss_rows if row["validation_loss"] != ""]
    if not train_points and not val_points:
        raise ValueError("No loss points available for plotting.")

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    if train_points:
        ax.plot(
            [point[0] for point in train_points],
            [point[1] for point in train_points],
            marker="o",
            linewidth=1.6,
            markersize=3.2,
            label="Training loss",
        )
    if val_points:
        ax.plot(
            [point[0] for point in val_points],
            [point[1] for point in val_points],
            marker="s",
            linewidth=1.6,
            markersize=3.2,
            label="Validation loss",
        )
        best_epoch, best_loss = min(val_points, key=lambda point: point[1])
        ax.scatter([best_epoch], [best_loss], s=44, color="#111111", zorder=5, label="Best validation loss")
    ax.set_title(f"CosyVoice3 Speaker {speaker.removeprefix('ID')} AR/LLM LoRA fine-tuning", fontsize=13, pad=8)
    ax.set_xlabel("Epoch", fontsize=10)
    ax.set_ylabel("Loss", fontsize=10)
    ax.grid(True, alpha=0.24, linewidth=0.6)
    ax.tick_params(labelsize=9)
    ax.legend(frameon=False, fontsize=9, loc="best")
    fig.tight_layout()

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    pdf_path = path.with_suffix(".pdf")
    fig.savefig(pdf_path)
    plt.close(fig)
    return path, pdf_path


def write_loss_diagnostics(tb_dir: Path, diagnostics_dir: Path, speaker: str, run_tag: str, steps_per_epoch: float | None) -> None:
    """Export TensorBoard scalars and loss-only CosyVoice3 diagnostics."""
    # Produce all human-readable loss diagnostics after training has finished.
    # Write both raw scalar exports and a compact train/validation loss history so
    # each fine-tuning run folder is self-contained.
    rows = load_tensorboard_scalars(tb_dir)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    write_csv_rows(diagnostics_dir / "scalars_long.csv", rows, ["tag", "step", "value", "wall_time", "event_dir"])
    loss_rows, train_tag, val_tag = build_loss_rows(rows, steps_per_epoch)
    write_csv_rows(
        diagnostics_dir / "training_validation_loss.csv",
        loss_rows,
        ["epoch", "train_loss", "validation_loss", "train_points", "validation_points"],
    )
    png_path, pdf_path = save_loss_only_plot(diagnostics_dir / "training_validation_loss.png", loss_rows, speaker)
    summary = {
        "speaker": speaker,
        "run_tag": run_tag,
        "tensorboard_dir": str(tb_dir),
        "train_loss_tag": train_tag,
        "validation_loss_tag": val_tag,
        "n_scalar_points": len(rows),
        "n_loss_epochs": len(loss_rows),
        "plot_png": str(png_path),
        "plot_pdf": str(pdf_path),
    }
    (diagnostics_dir / "training_diagnostics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


@record
def main() -> None:
    """Prepare features if needed, run AR/LLM LoRA training, and write diagnostics."""
    # Coordinate the full CosyVoice3 fine-tuning run for a single target speaker.
    # This follows the final CosyVoice3 flow: materialized Kaldi data becomes
    # parquet data, the LLM is wrapped with LoRA, adapters are saved after epochs,
    # and the best validation-loss adapter is identified for later generation.
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(levelname)s %(message)s")
    configure_seed(args.train_seed)

    # Resolve runtime roots and default output locations before any upstream
    # CosyVoice utilities are called.
    cosyvoice_repo = args.cosyvoice_repo.expanduser().resolve()
    project_root = args.project_root.expanduser().resolve()
    cosyvoice_project_root = (args.cosyvoice_project_root or project_root / "Fun-CosyVoice3").expanduser().resolve()
    model_dir_base = args.model_dir or cosyvoice_project_root / "fine_tuning" / "runs_ar_lora" / args.speaker / args.run_tag / "exp"
    tensorboard_dir_base = args.tensorboard_dir or cosyvoice_project_root / "fine_tuning" / "runs_ar_lora" / args.speaker / args.run_tag / "tb"
    run_root = args.run_root or cosyvoice_project_root / "fine_tuning" / "runs_ar_lora" / args.speaker / args.run_tag
    run_root = run_root.expanduser().resolve()
    log_dir = run_root / "logs"

    train_data = args.train_data or cosyvoice_project_root / "fine_tuning" / "data" / args.speaker / "train" / "parquet" / "data.list"
    cv_data = args.cv_data or cosyvoice_project_root / "fine_tuning" / "data" / args.speaker / "val" / "parquet" / "data.list"
    args.train_data = train_data.expanduser().resolve()
    args.cv_data = cv_data.expanduser().resolve()
    args.model_dir = model_dir_base.expanduser().resolve()
    args.tensorboard_dir = tensorboard_dir_base.expanduser().resolve()
    args.config = args.config.expanduser().resolve()
    args.qwen_pretrain_path = args.qwen_pretrain_path.expanduser().resolve() if args.qwen_pretrain_path else None
    args.onnx_path = args.onnx_path.expanduser().resolve() if args.onnx_path else None
    args.checkpoint = args.checkpoint.expanduser().resolve() if args.checkpoint else None

    os.environ["onnx_path"] = str(args.onnx_path or "")

    # Keep this public entrypoint focused on the final AR/LLM LoRA condition.
    if args.model != "llm":
        raise ValueError("This AR/LLM LoRA entrypoint is intended for --model llm only.")
    if args.train_engine != "torch_ddp":
        raise ValueError("CosyVoice3 AR/LLM LoRA export currently supports torch_ddp only.")

    if not args.skip_feature_extraction:
        # CosyVoice training consumes parquet/data.list. Generate it from the
        # prepared Kaldi files when it is missing or when the user requests a refresh.
        data_root = cosyvoice_project_root / "fine_tuning" / "data" / args.speaker
        feature_model_dir = args.onnx_path
        if feature_model_dir is None and args.qwen_pretrain_path is not None:
            feature_model_dir = args.qwen_pretrain_path.parent
        if feature_model_dir is None:
            raise ValueError("Provide --onnx-path pointing to the Fun-CosyVoice3 model directory before feature extraction.")
        prepare_feature_split(
            "train",
            data_root / "train",
            cosyvoice_repo,
            feature_model_dir,
            log_dir,
            args.num_processes,
            args.num_utts_per_parquet,
            args.force_feature_extraction,
        )
        prepare_feature_split(
            "val",
            data_root / "val",
            cosyvoice_repo,
            feature_model_dir,
            log_dir,
            args.num_processes,
            args.num_utts_per_parquet,
            args.force_feature_extraction,
        )

    for path in (args.config, args.train_data, args.cv_data, args.model_dir.parent):
        if not path.exists():
            raise FileNotFoundError(f"Missing required path: {path}")
    if args.checkpoint is not None and not args.checkpoint.exists():
        raise FileNotFoundError(f"Missing base LLM checkpoint: {args.checkpoint}")

    # Route CosyVoice's ordinary model-saving calls to the PEFT adapter saver
    # defined above, so epochs produce adapter folders rather than full models.
    train_utils.save_model = save_lora_model
    executor_mod.save_model = save_lora_model

    # Load the upstream YAML and apply the final experiment hyperparameters.
    gan = False
    override_dict = {key: None for key in ("llm", "flow", "hift", "hifigan") if key != args.model}
    if args.qwen_pretrain_path is not None:
        override_dict["qwen_pretrain_path"] = str(args.qwen_pretrain_path)
    with args.config.open("r", encoding="utf-8") as handle:
        configs = load_hyperpyyaml(handle, overrides=override_dict)
    configure_train_conf(configs, args)

    run_config = {
        "speaker": args.speaker,
        "run_tag": args.run_tag,
        "run_root": str(run_root),
        "train_data": str(args.train_data),
        "cv_data": str(args.cv_data),
        "config": str(args.config),
        "model_dir": str(args.model_dir),
        "tensorboard_dir": str(args.tensorboard_dir),
        "checkpoint": str(args.checkpoint) if args.checkpoint else "",
        "qwen_pretrain_path": str(args.qwen_pretrain_path) if args.qwen_pretrain_path else "",
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lora_target_modules": args.lora_target_modules,
        "max_epoch": args.max_epoch,
        "learning_rate": args.learning_rate,
        "warmup_steps": args.warmup_steps,
        "accum_grad": args.accum_grad,
        "scheduler": args.scheduler,
        "grad_clip": args.grad_clip,
        "train_seed": args.train_seed,
    }
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "run_config.json").write_text(json.dumps(run_config, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    # Initialize CosyVoice's native distributed/data/optimizer stack, then attach
    # the final LoRA configuration to the LLM.
    init_distributed(args)
    train_dataset, cv_dataset, train_data_loader, cv_data_loader = init_dataset_and_dataloader(args, configs, gan, args.dpo)
    configs = check_modify_and_save_config(args, configs)
    writer = init_summarywriter(args)

    if args.dpo:
        configs[args.model].forward = configs[args.model].forward_dpo
    model = configs[args.model]
    start_step, start_epoch = 0, -1

    if args.checkpoint is not None:
        state_dict = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(state_dict, strict=False)
        start_step = int(state_dict.get("step", 0)) if isinstance(state_dict, dict) else 0
        start_epoch = int(state_dict.get("epoch", -1)) if isinstance(state_dict, dict) else -1
        logging.info("Loaded base LLM checkpoint: %s", args.checkpoint)

    model = add_missing_instruct_token_fallback(model)
    model = apply_lora(model, args)
    model = wrap_cuda_model(args, model)
    model, optimizer, scheduler, optimizer_d, scheduler_d = init_optimizer_and_scheduler(args, configs, model, gan)
    scheduler.set_step(start_step)
    if scheduler_d is not None:
        scheduler_d.set_step(start_step)

    info_dict = deepcopy(configs["train_conf"])
    info_dict["step"] = start_step
    info_dict["epoch"] = start_epoch
    save_lora_model(model, "init", info_dict)

    # DPO support is retained from the upstream trainer, though the final ARU
    # CosyVoice3 condition uses ordinary supervised fine-tuning.
    if args.dpo:
        ref_model = deepcopy(configs[args.model])
        state_dict = torch.load(args.ref_model, map_location="cpu")
        ref_model.load_state_dict(state_dict, strict=False)
        dpo_loss = DPOLoss(beta=0.01, label_smoothing=0.0, ipo=False)
        ref_model = wrap_cuda_model(args, ref_model)
    else:
        ref_model, dpo_loss = None, None

    executor = Executor(gan=gan, ref_model=ref_model, dpo_loss=dpo_loss)
    executor.step = start_step
    scaler = torch.cuda.amp.GradScaler() if args.use_amp else None
    print(f"start step {start_step} start epoch {start_epoch}")

    # Run the epoch loop with CosyVoice's Executor so batching, validation, and
    # TensorBoard logging stay aligned with the upstream training recipe.
    for epoch in range(start_epoch + 1, info_dict["max_epoch"]):
        executor.epoch = epoch
        train_dataset.set_epoch(epoch)
        dist.barrier()
        group_join = dist.new_group(backend="gloo", timeout=datetime.timedelta(seconds=args.timeout))
        executor.train_one_epoc(
            model,
            optimizer,
            scheduler,
            train_data_loader,
            cv_data_loader,
            writer,
            info_dict,
            scaler,
            group_join,
            ref_model=ref_model,
        )
        dist.destroy_process_group(group_join)

    # On rank 0, record the selected adapter path and export the loss-only
    # diagnostics used for inspection and dissertation figures.
    if int(os.environ.get("RANK", 0)) == 0:
        best_adapter = select_best_adapter(args.model_dir)
        (run_root / "selected_lora_adapter.txt").write_text(str(best_adapter) + "\n", encoding="utf-8")
        print(f"Selected LoRA adapter: {best_adapter}")
        if not args.disable_diagnostics:
            try:
                write_loss_diagnostics(
                    args.tensorboard_dir,
                    run_root / "diagnostics",
                    args.speaker,
                    args.run_tag,
                    None,
                )
                print(f"Wrote diagnostics to {run_root / 'diagnostics'}")
            except Exception as exc:
                print(f"Loss diagnostics were skipped: {exc}")


if __name__ == "__main__":
    main()
