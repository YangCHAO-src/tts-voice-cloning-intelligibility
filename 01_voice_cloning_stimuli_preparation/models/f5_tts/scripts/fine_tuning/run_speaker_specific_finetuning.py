#!/usr/bin/env python3
"""Run F5-TTS speaker-specific fine-tuning for one ARU speaker.

This public entrypoint folds the final project-specific F5-TTS training logic
into one script. It adapts the official SWivid/F5-TTS fine-tuning and
data-preparation workflow to ARU speaker-specific train/validation manifests,
launches the validation-aware fine-tuning loop, saves the best-validation
checkpoint, and writes loss-only train/validation diagnostics after training.
See ``docs/model_sources_and_citations.md`` for source provenance.

Expected inputs:
- a pipe-delimited training CSV with columns ``audio_file|text``;
- a pipe-delimited validation CSV with columns ``audio_file|text``;
- the F5TTS_v1_Base pretrained checkpoint, or network access for downloading it;
- an output root where checkpoints, prepared runtime data, and diagnostics can
  be written.

Output:
- speaker-specific checkpoints, including ``best_val.pt``;
- ``epoch_metrics.csv`` with one train/validation row per epoch;
- ``diagnostics/training_validation_loss.png`` and matching CSV/JSON files.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
from importlib.resources import files
from pathlib import Path


TARGET_SAMPLE_RATE = 24000
N_MEL_CHANNELS = 100
HOP_LENGTH = 256
WIN_LENGTH = 1024
N_FFT = 1024
MEL_SPEC_TYPE = "vocos"
DEFAULT_MODEL = "F5TTS_v1_Base"
DEFAULT_BASE_CHECKPOINT = "hf://SWivid/F5-TTS/F5TTS_v1_Base/model_1250000.safetensors"
# All four open-source TTS models in the project used this same ten-speaker
# subset. Restricting the choices here keeps accidental extra folders out of
# the documented F5 fine-tuning workflow.
SPEAKERS = ("ID01", "ID03", "ID04", "ID06", "ID07", "ID08", "ID09", "ID10", "ID11", "ID12")
GLOBAL_TRAIN_SEED = 666


def default_run_tag(speaker: str) -> str:
    """Return the final run tag used for one speaker in the dissertation."""
    # F5-TTS has one documented asymmetry: ID01 used the final checkpoint from
    # the earlier seed-robustness run, while the other nine speakers used the
    # later 9-speaker batch with the same selected hyperparameters.
    if speaker == "ID01":
        return "R4_C2600_lr1e5_seed666"
    return "C2600_lr1e5_seed666_e80"


def speaker_number(speaker: str) -> str:
    """Format an ARU speaker ID for figure titles."""
    # Convert IDs such as ID01 into compact speaker labels used in diagnostics.
    return speaker.removeprefix("ID")


def parse_bool(value: str | bool) -> bool:
    """Parse flexible command-line boolean values."""
    # Accept common shell-friendly boolean strings for public CLI options.
    if isinstance(value, bool):
        return value
    return value.lower() in {"1", "true", "yes", "y", "on"}


def expand_path(path: Path | None) -> Path | None:
    """Expand a possibly missing user path."""
    # Normalize optional filesystem arguments before downstream validation.
    if path is None:
        return None
    return path.expanduser().resolve()


def check_pipe_csv(path: Path, required: set[str]) -> int:
    """Validate a pipe-delimited F5 manifest and return its row count."""
    # Confirm the prepared train/validation CSV is usable by F5 before importing
    # the full training stack.
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, delimiter="|")
        columns = set(reader.fieldnames or [])
        missing = required.difference(columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        row_count = 0
        for row in reader:
            # By this point the portable repository manifest should already
            # have been expanded into an F5 runtime CSV with absolute audio
            # paths. Failing here is clearer than letting F5 crash deep inside
            # its dataset loader.
            audio_path = Path(row["audio_file"])
            if not audio_path.exists():
                raise FileNotFoundError(f"Missing audio file listed in {path}: {audio_path}")
            row_count += 1
    if row_count == 0:
        raise ValueError(f"No rows found in {path}")
    return row_count


def safe_unlink(path: Path) -> None:
    """Remove a file or symlink if it already exists."""
    # Clean only replaceable filesystem entries used for symlinks and best-checkpoint
    # pointers.
    if path.is_symlink() or path.is_file():
        path.unlink()


def make_symlink(target: Path, link_path: Path) -> None:
    """Create or replace a symlink used by the F5 package data loader."""
    # Expose user-controlled prepared data through the installed F5 data directory
    # without copying the whole dataset.
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.exists() and link_path.is_dir() and not link_path.is_symlink():
        if link_path.resolve() == target.resolve():
            return
        # Avoid deleting a real directory that may belong to another F5 run or a
        # manually prepared dataset. The caller can choose a different dataset
        # name or clean that directory explicitly.
        raise FileExistsError(
            f"Cannot replace existing directory with symlink: {link_path}. "
            "Remove it manually or choose a different dataset name."
        )
    safe_unlink(link_path)
    link_path.symlink_to(target)


def f5_package_data_root() -> Path:
    """Resolve the data root used by the installed ``f5_tts`` package."""
    # F5 load_dataset resolves dataset names relative to the package data folder.
    return Path(files("f5_tts").joinpath("../../data")).resolve()


def f5_prepare_script() -> Path:
    """Return the official F5 CSV/wav preparation script."""
    # Reuse the upstream preparation script so tokenization and metadata generation
    # match the installed F5 package.
    return Path(files("f5_tts").joinpath("train/datasets/prepare_csv_wavs.py"))


def f5_example_vocab() -> Path:
    """Return the pinyin vocabulary shipped with F5-TTS."""
    # The final F5 condition used the package pinyin vocabulary as the starting
    # vocabulary for prepared speaker datasets.
    return Path(files("f5_tts").joinpath("infer/examples/vocab.txt"))


def prepare_f5_dataset(
    csv_path: Path,
    prepared_dir: Path,
    dataset_name: str,
    *,
    tokenizer: str,
    workers: int,
    f5_data_root: Path,
    overwrite: bool,
) -> Path:
    """Run the official F5 data preparation script and expose its output."""
    # Convert one absolute audio_file|text CSV into an F5 prepared dataset folder
    # and make it discoverable by F5's dataset loader.
    if tokenizer != "pinyin":
        # The final experiments used the pinyin tokenizer. Other tokenizers may
        # be valid F5 options, but using them here would not reproduce this
        # project's selected condition.
        raise ValueError("This project used the F5-TTS pinyin tokenizer.")

    if prepared_dir.exists() and overwrite:
        shutil.rmtree(prepared_dir)
    prepared_dir.parent.mkdir(parents=True, exist_ok=True)
    if not prepared_dir.exists():
        # Reuse the official F5 preprocessing script rather than duplicating its
        # text/audio preparation behavior. This keeps the public script aligned
        # with the installed F5-TTS package.
        command = [
            sys.executable,
            str(f5_prepare_script()),
            str(csv_path),
            str(prepared_dir),
            "--workers",
            str(workers),
        ]
        subprocess.run(command, check=True)

    # F5 load_dataset(name, "pinyin") expects data under the installed package
    # data root. A symlink keeps the prepared data in the user-controlled
    # runtime folder while satisfying that convention.
    make_symlink(prepared_dir, f5_data_root / f"{dataset_name}_pinyin")

    # The official recipe expects a vocabulary file in the prepared folder.
    vocab_path = prepared_dir / "vocab.txt"
    if not vocab_path.exists():
        shutil.copy2(f5_example_vocab(), vocab_path)
    return vocab_path


def configure_determinism(seed: int) -> None:
    """Set deterministic training controls before CUDA work begins."""
    # Seed Python, NumPy, PyTorch, and relevant CUDA flags for the selected F5
    # training condition.
    global GLOBAL_TRAIN_SEED
    GLOBAL_TRAIN_SEED = seed
    # These settings reproduce the project training setup as closely as the F5
    # stack allows. They improve repeatability of data ordering and CUDA kernels
    # but should still be interpreted together with hardware/software versions.
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    warn_only = os.environ.get("STRICT_DETERMINISM_WARN_ONLY", "1") != "0"
    try:
        torch.use_deterministic_algorithms(True, warn_only=warn_only)
    except TypeError:
        torch.use_deterministic_algorithms(True)

    print(f"Train seed                 : {seed}")
    print(f"PYTHONHASHSEED             : {os.environ.get('PYTHONHASHSEED')}")
    print(f"CUBLAS_WORKSPACE_CONFIG    : {os.environ.get('CUBLAS_WORKSPACE_CONFIG')}")
    print(f"cuDNN deterministic        : {torch.backends.cudnn.deterministic}")
    print(f"cuDNN benchmark            : {torch.backends.cudnn.benchmark}")
    print(f"Deterministic warn only    : {warn_only}")


def seed_worker(worker_id: int) -> None:
    """Seed each DataLoader worker from the run-level training seed."""
    # Give each worker a deterministic but distinct seed derived from the run seed.
    import numpy as np
    import torch

    worker_seed = (GLOBAL_TRAIN_SEED + worker_id) % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def save_rng_state():
    """Save CPU/CUDA RNG state before deterministic validation passes."""
    # Capture the training RNG state so validation can use fixed seeds without
    # changing the subsequent training trajectory.
    import torch

    # Validation deliberately resets the RNG for repeatable stochastic paths.
    # Saving the state first prevents those validation passes from changing the
    # subsequent training randomness.
    cpu_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    return cpu_state, cuda_states


def restore_rng_state(state) -> None:
    """Restore RNG state after validation so training randomness continues."""
    # Put CPU and CUDA generators back where training left them before validation.
    import torch

    # Restore both CPU and CUDA RNG streams when CUDA was present at save time.
    cpu_state, cuda_states = state
    torch.random.set_rng_state(cpu_state)
    if cuda_states is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_states)


def set_validation_seed(seed: int) -> None:
    """Set the fixed validation seed used before each validation repeat."""
    # Reset PyTorch RNGs for one validation repeat to stabilize checkpoint
    # selection under F5's stochastic loss path.
    import torch

    # Repeated validation passes use consecutive seeds, then the previous
    # training RNG state is restored by `restore_rng_state`.
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def append_epoch_metrics(path: Path, row: dict[str, float | int]) -> None:
    """Append one epoch-level train/validation row."""
    # Maintain a stable epoch-level CSV that becomes the primary source for F5 loss
    # diagnostics.
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        # Keep this CSV small and epoch-level. Step-level values remain in
        # TensorBoard, while this file is the stable source for Appendix plots.
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "epoch",
                "global_update",
                "train_epoch_loss",
                "val_loss",
                "val_repeats",
                "lr",
                "train_updates",
                "val_batches",
            ],
        )
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def write_best_val_metadata(path: Path, row: dict[str, float | int | str]) -> None:
    """Write a one-row manifest for the selected best-validation checkpoint."""
    # Record which update produced best_val.pt so checkpoint selection remains
    # auditable after files are moved or uploaded.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def build_trainer_with_validation():
    """Create the project-specific F5 Trainer subclass after importing F5."""
    # The F5 package import is delayed until training actually starts so users
    # can run `--help` or inspect the file without a full GPU/TTS environment.
    import torch
    from torch.utils.data import DataLoader, SequentialSampler
    from tqdm import tqdm

    from f5_tts.model import Trainer
    from f5_tts.model.dataset import DynamicBatchSampler, collate_fn

    class TrainerWithValidation(Trainer):
        """F5 trainer with fixed-seed validation and best-val checkpointing."""

        def _make_dataloader(self, dataset, num_workers: int, shuffle: bool, seed: int | None):
            """Build an F5 dataloader with deterministic seeding."""
            # Build either sample-count or frame-budget dataloaders with deterministic
            # worker seeding.
            dataloader_seed = GLOBAL_TRAIN_SEED if seed is None else seed
            generator = torch.Generator()
            generator.manual_seed(dataloader_seed)

            if self.batch_size_type == "sample":
                # Sample-count batching is kept for completeness, although the
                # final selected F5 condition used frame-based dynamic batching.
                return DataLoader(
                    dataset,
                    collate_fn=collate_fn,
                    num_workers=num_workers,
                    pin_memory=True,
                    persistent_workers=num_workers > 0,
                    batch_size=self.batch_size_per_gpu,
                    shuffle=shuffle,
                    generator=generator,
                    worker_init_fn=seed_worker,
                )

            if self.batch_size_type == "frame":
                # The final condition used `batch_size_type=frame` with
                # `batch_size_per_gpu=2600`. DynamicBatchSampler groups examples
                # by approximate frame budget instead of a fixed item count.
                sampler = SequentialSampler(dataset)
                batch_sampler = DynamicBatchSampler(
                    sampler,
                    self.batch_size_per_gpu,
                    max_samples=self.max_samples,
                    random_seed=dataloader_seed if shuffle else None,
                    drop_residual=False,
                )
                return DataLoader(
                    dataset,
                    collate_fn=collate_fn,
                    num_workers=num_workers,
                    pin_memory=True,
                    persistent_workers=num_workers > 0,
                    batch_sampler=batch_sampler,
                    generator=generator,
                    worker_init_fn=seed_worker,
                )

            raise ValueError(f"Unsupported batch_size_type: {self.batch_size_type}")

        @torch.no_grad()
        def validate(self, val_dataloader, epoch: int, repeats: int, seed: int) -> tuple[float, int]:
            """Estimate validation loss with repeated fixed-seed passes."""
            # Run fixed-seed validation repeats and return the mean loss used for
            # checkpoint selection.
            rng_state = save_rng_state()
            self.model.eval()
            losses: list[float] = []
            batches_seen = 0
            try:
                for repeat_idx in range(repeats):
                    # F5 training involves stochastic noise schedules. Averaging
                    # several fixed-seed validation passes gives a more stable
                    # checkpoint-selection signal for the same validation set.
                    set_validation_seed(seed + repeat_idx)
                    for batch in val_dataloader:
                        text_inputs = batch["text"]
                        mel_spec = batch["mel"].permute(0, 2, 1)
                        mel_lengths = batch["mel_lengths"]
                        loss, _, _ = self.model(
                            mel_spec,
                            text=text_inputs,
                            lens=mel_lengths,
                            noise_scheduler=self.noise_scheduler,
                        )
                        gathered = self.accelerator.gather(loss.detach().float().reshape(1))
                        # Gather losses from all accelerator processes so the
                        # saved validation loss is the run-level mean, not just
                        # the local process value.
                        losses.extend(float(x) for x in gathered.cpu().tolist())
                        batches_seen += 1
            finally:
                restore_rng_state(rng_state)
                self.model.train()

            if not losses:
                raise RuntimeError(f"No validation losses collected at epoch {epoch}")
            return sum(losses) / len(losses), batches_seen

        def save_best_val_checkpoint(self, update: int, epoch: int, val_loss: float) -> None:
            """Expose the current update as the best validation checkpoint."""
            # Save the current update, expose it as best_val.pt, and write a compact
            # metadata pointer.
            self.save_checkpoint(update)
            if not self.is_main:
                return

            checkpoint_dir = Path(self.checkpoint_path)
            source = checkpoint_dir / f"model_{update}.pt"
            target = checkpoint_dir / "best_val.pt"
            if not source.exists():
                raise FileNotFoundError(f"Expected checkpoint not found after save_checkpoint: {source}")

            safe_unlink(target)
            try:
                # Hard-link when possible so `best_val.pt` does not duplicate a
                # multi-gigabyte checkpoint on the same filesystem.
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)

            # Store a tiny machine-readable pointer explaining which update was
            # selected. This is easier to inspect than inferring it from file
            # timestamps after the run has been moved or uploaded.
            write_best_val_metadata(
                checkpoint_dir / "best_val_checkpoint.csv",
                {
                    "epoch": epoch,
                    "global_update": update,
                    "val_loss": val_loss,
                    "checkpoint": str(target),
                    "source_checkpoint": str(source),
                },
            )
            print(
                "Saved best validation checkpoint at "
                f"epoch {epoch}, update {update}, val_loss={val_loss:.6f} -> {target}"
            )

        def train(
            self,
            train_dataset,
            val_dataset,
            num_workers: int = 2,
            validation_num_workers: int = 2,
            resumable_with_seed: int | None = None,
            validation_seed: int = 20260525,
            validation_repeats: int = 3,
        ):
            """Run speaker-specific F5 fine-tuning with validation checkpointing."""
            # Train for the selected number of epochs while validating after each
            # epoch and updating the best-validation checkpoint.
            # Training uses shuffled dynamic batches; validation uses a stable
            # non-shuffled traversal. Both are created before accelerator.prepare
            # so distributed wrapping is handled consistently.
            train_dataloader = self._make_dataloader(
                train_dataset,
                num_workers=num_workers,
                shuffle=True,
                seed=resumable_with_seed,
            )
            val_dataloader = self._make_dataloader(
                val_dataset,
                num_workers=validation_num_workers,
                shuffle=False,
                seed=None,
            )

            warmup_updates = self.num_warmup_updates * self.accelerator.num_processes
            total_updates = math.ceil(len(train_dataloader) / self.grad_accumulation_steps) * self.epochs
            decay_updates = max(total_updates - warmup_updates, 1)
            # The project used a simple warmup followed by linear decay. The
            # scheduler is recreated here so the public script does not depend
            # on a private shell/YAML wrapper for learning-rate behavior.
            warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=1e-8,
                end_factor=1.0,
                total_iters=warmup_updates,
            )
            decay_scheduler = torch.optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=1e-8,
                total_iters=decay_updates,
            )
            self.scheduler = torch.optim.lr_scheduler.SequentialLR(
                self.optimizer,
                schedulers=[warmup_scheduler, decay_scheduler],
                milestones=[warmup_updates],
            )

            self.accelerator.even_batches = False
            train_dataloader, val_dataloader, self.scheduler = self.accelerator.prepare(
                train_dataloader,
                val_dataloader,
                self.scheduler,
            )

            start_update = self.load_checkpoint()
            global_update = start_update
            skipped_epoch = 0
            skipped_batch = 0
            skipped_dataloader = None
            if resumable_with_seed is not None and start_update > 0:
                # Resume deterministically by skipping the batches represented
                # by the loaded update count. This mirrors F5's resumable data
                # traversal while keeping the public script self-contained.
                orig_epoch_step = len(train_dataloader)
                start_step = start_update * self.grad_accumulation_steps
                skipped_epoch = int(start_step // orig_epoch_step)
                skipped_batch = start_step % orig_epoch_step
                skipped_dataloader = self.accelerator.skip_first_batches(
                    train_dataloader,
                    num_batches=skipped_batch,
                )

            metrics_path = Path(self.checkpoint_path) / "epoch_metrics.csv"
            if self.is_main and skipped_epoch == 0 and metrics_path.exists():
                # A fresh run should not append onto metrics from an older run
                # with the same folder name.
                metrics_path.unlink()
            best_val_loss = float("inf")

            for epoch in range(skipped_epoch, self.epochs):
                self.model.train()
                if hasattr(train_dataloader, "batch_sampler") and hasattr(train_dataloader.batch_sampler, "set_epoch"):
                    # DynamicBatchSampler supports epoch-specific shuffling.
                    train_dataloader.batch_sampler.set_epoch(epoch)

                if resumable_with_seed is not None and epoch == skipped_epoch and skipped_dataloader is not None:
                    progress_bar_initial = math.ceil(skipped_batch / self.grad_accumulation_steps)
                    current_dataloader = skipped_dataloader
                else:
                    progress_bar_initial = 0
                    current_dataloader = train_dataloader

                progress_bar = tqdm(
                    range(math.ceil(len(train_dataloader) / self.grad_accumulation_steps)),
                    desc=f"Epoch {epoch + 1}/{self.epochs}",
                    unit="update",
                    disable=not self.accelerator.is_local_main_process,
                    initial=progress_bar_initial,
                )
                epoch_losses: list[float] = []

                for batch in current_dataloader:
                    with self.accelerator.accumulate(self.model):
                        # F5's CFM model expects mel tensors as
                        # (batch, frames, mel_channels), hence the permutation
                        # from the dataset loader's output layout.
                        text_inputs = batch["text"]
                        mel_spec = batch["mel"].permute(0, 2, 1)
                        mel_lengths = batch["mel_lengths"]
                        loss, _, _ = self.model(
                            mel_spec,
                            text=text_inputs,
                            lens=mel_lengths,
                            noise_scheduler=self.noise_scheduler,
                        )
                        self.accelerator.backward(loss)

                        if self.max_grad_norm > 0 and self.accelerator.sync_gradients:
                            self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

                        self.optimizer.step()
                        self.scheduler.step()
                        self.optimizer.zero_grad()

                    if self.accelerator.sync_gradients:
                        if self.is_main:
                            # The EMA weights are what F5 inference usually
                            # prefers, so keep them updated in the main process.
                            self.ema_model.update()
                        global_update += 1
                        loss_value = float(loss.detach().item())
                        epoch_losses.append(loss_value)
                        progress_bar.update(1)
                        progress_bar.set_postfix(update=str(global_update), loss=loss_value)

                        if self.accelerator.is_local_main_process:
                            self.accelerator.log(
                                {"loss": loss_value, "lr": self.scheduler.get_last_lr()[0]},
                                step=global_update,
                            )
                        if self.logger == "tensorboard" and self.accelerator.is_main_process:
                            self.writer.add_scalar("loss", loss_value, global_update)
                            self.writer.add_scalar("lr", self.scheduler.get_last_lr()[0], global_update)

                        if global_update % self.last_per_updates == 0:
                            self.save_checkpoint(global_update, last=True)
                        if global_update % self.save_per_updates == 0:
                            # Periodic checkpoints are retained for recovery;
                            # `best_val.pt` is selected separately below.
                            self.save_checkpoint(global_update)

                train_epoch_loss = sum(epoch_losses) / len(epoch_losses) if epoch_losses else float("nan")
                # Validation is run after every epoch to match the final
                # checkpoint-selection procedure used for the reported stimuli.
                val_loss, val_batches = self.validate(
                    val_dataloader,
                    epoch=epoch + 1,
                    repeats=validation_repeats,
                    seed=validation_seed,
                )
                lr = float(self.scheduler.get_last_lr()[0])

                if self.accelerator.is_local_main_process:
                    self.accelerator.log(
                        {"train_epoch_loss": train_epoch_loss, "val_loss": val_loss, "epoch_lr": lr},
                        step=epoch + 1,
                    )
                if self.logger == "tensorboard" and self.accelerator.is_main_process:
                    self.writer.add_scalar("train_epoch_loss", train_epoch_loss, epoch + 1)
                    self.writer.add_scalar("val_loss", val_loss, epoch + 1)
                    self.writer.add_scalar("epoch_lr", lr, epoch + 1)
                    self.writer.flush()

                if self.is_main:
                    # This file is intentionally written during training rather
                    # than reconstructed afterward from TensorBoard, because it
                    # gives a stable table even if event tags differ by version.
                    append_epoch_metrics(
                        metrics_path,
                        {
                            "epoch": epoch + 1,
                            "global_update": global_update,
                            "train_epoch_loss": train_epoch_loss,
                            "val_loss": val_loss,
                            "val_repeats": validation_repeats,
                            "lr": lr,
                            "train_updates": len(epoch_losses),
                            "val_batches": val_batches,
                        },
                    )
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        self.save_best_val_checkpoint(global_update, epoch + 1, val_loss)

                progress_bar.close()

            # Keep the final last checkpoint for recovery/audit purposes even
            # when the best-validation checkpoint occurred earlier.
            self.save_checkpoint(global_update, last=True)
            self.accelerator.end_training()
            gc.collect()

    return TrainerWithValidation


def model_settings(exp_name: str, finetune: bool, pretrain: str | None):
    """Return the F5 model class, architecture config, and checkpoint path."""
    # Map F5 experiment names to their architecture definitions and optional
    # pretrained checkpoints.
    from cached_path import cached_path
    from f5_tts.model import DiT, UNetT

    if exp_name == "F5TTS_v1_Base":
        model_cls = DiT
        model_cfg = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)
        default_ckpt = DEFAULT_BASE_CHECKPOINT
    elif exp_name == "F5TTS_Base":
        model_cls = DiT
        model_cfg = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_mask_padding=False, conv_layers=4, pe_attn_head=1)
        default_ckpt = "hf://SWivid/F5-TTS/F5TTS_Base/model_1200000.pt"
    elif exp_name == "E2TTS_Base":
        model_cls = UNetT
        model_cfg = dict(dim=1024, depth=24, heads=16, ff_mult=4, text_mask_padding=False, pe_attn_head=1)
        default_ckpt = "hf://SWivid/E2-TTS/E2TTS_Base/model_1200000.pt"
    else:
        raise ValueError(f"Unsupported exp_name: {exp_name}")

    ckpt_path = None
    if finetune:
        ckpt_path = pretrain if pretrain else str(cached_path(default_ckpt))
    return model_cls, model_cfg, ckpt_path


def read_epoch_metrics(path: Path) -> list[dict[str, float]]:
    """Read the epoch-level metrics written by ``TrainerWithValidation``."""
    # Load the canonical F5 loss-history CSV produced during training.
    if not path.exists():
        raise FileNotFoundError(path)
    rows: list[dict[str, float]] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "epoch": float(row["epoch"]),
                    "global_update": float(row["global_update"]),
                    "train_epoch_loss": float(row["train_epoch_loss"]),
                    "val_loss": float(row["val_loss"]),
                    "val_repeats": float(row["val_repeats"]),
                    "lr": float(row["lr"]),
                    "train_updates": float(row["train_updates"]),
                    "val_batches": float(row["val_batches"]),
                }
            )
    if not rows:
        raise ValueError(f"No epoch metrics found in {path}")
    return rows


def write_csv_rows(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    """Write rows as a standard comma-delimited CSV."""
    # Shared writer for diagnostics files generated after training.
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def export_tensorboard_scalars(event_root: Path, out_dir: Path) -> dict[str, object]:
    """Optionally export F5 TensorBoard scalar histories when events exist."""
    # Copy selected TensorBoard scalar tags into CSV sidecars for users who want to
    # compare event logs with epoch_metrics.csv.
    event_files = sorted(event_root.rglob("events.out.tfevents.*"), key=lambda path: path.stat().st_mtime)
    if not event_files:
        return {"event_dir": "", "exported_tags": []}

    try:
        from tensorboard.backend.event_processing import event_accumulator
    except ImportError:
        return {"event_dir": str(event_files[-1].parent), "exported_tags": [], "warning": "tensorboard is not installed"}

    event_dir = event_files[-1].parent
    accumulator = event_accumulator.EventAccumulator(str(event_dir))
    accumulator.Reload()
    scalar_tags = set(accumulator.Tags().get("scalars", []))
    tag_to_file = {
        "loss": "tensorboard_training_loss_points.csv",
        "lr": "tensorboard_learning_rate_points.csv",
        "train_epoch_loss": "tensorboard_train_epoch_loss_points.csv",
        "val_loss": "tensorboard_validation_loss_points.csv",
        "epoch_lr": "tensorboard_epoch_learning_rate_points.csv",
    }
    exported: list[str] = []
    for tag, filename in tag_to_file.items():
        if tag not in scalar_tags:
            continue
        points = [
            {"step": event.step, "value": event.value, "wall_time": event.wall_time}
            for event in accumulator.Scalars(tag)
        ]
        write_csv_rows(out_dir / filename, points, ["step", "value", "wall_time"])
        exported.append(tag)
    return {"event_dir": str(event_dir), "exported_tags": exported}


def save_loss_only_plot(rows: list[dict[str, object]], out_dir: Path, title: str) -> tuple[Path, Path]:
    """Save an Appendix-style loss-only train/validation curve for F5-TTS."""
    # Configure Matplotlib inside the diagnostics folder so headless cluster
    # jobs do not need to write into a shared or user-level config directory.
    os.environ.setdefault("MPLCONFIGDIR", str(out_dir / ".matplotlib"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [float(row["epoch"]) for row in rows]
    train = [float(row["train_loss"]) for row in rows]
    val = [float(row["validation_loss"]) for row in rows]
    best_index = min(range(len(rows)), key=lambda idx: val[idx])

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(
        epochs,
        train,
        color="#2563eb",
        linewidth=1.6,
        marker="o",
        markersize=3.2,
        label="Training loss",
    )
    ax.plot(
        epochs,
        val,
        color="#c2410c",
        linewidth=1.6,
        marker="s",
        markersize=3.2,
        label="Validation loss",
    )
    ax.scatter(
        [epochs[best_index]],
        [val[best_index]],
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


def create_f5_training_diagnostics(
    metrics_path: Path,
    out_dir: Path,
    *,
    speaker: str,
    run_tag: str,
    tensorboard_event_root: Path | None,
) -> None:
    """Create F5 train/validation loss CSVs and plots from training outputs."""
    # Convert epoch_metrics.csv into the public loss-history table, plot, and
    # compact JSON summary.
    out_dir.mkdir(parents=True, exist_ok=True)

    # `epoch_metrics.csv` is the canonical loss history written by this training
    # script. TensorBoard events are treated as an optional extra export rather
    # than the primary source, because event tags can vary across F5 versions.
    metrics = read_epoch_metrics(metrics_path)
    history_rows: list[dict[str, object]] = [
        {
            "epoch": row["epoch"],
            "x_epoch": row["epoch"],
            "train_loss": row["train_epoch_loss"],
            "validation_loss": row["val_loss"],
            "global_update": row["global_update"],
            "learning_rate": row["lr"],
            "train_updates": row["train_updates"],
            "val_batches": row["val_batches"],
            "val_repeats": row["val_repeats"],
        }
        for row in metrics
    ]
    write_csv_rows(
        out_dir / "training_validation_epoch_history.csv",
        history_rows,
        [
            "epoch",
            "x_epoch",
            "train_loss",
            "validation_loss",
            "global_update",
            "learning_rate",
            "train_updates",
            "val_batches",
            "val_repeats",
        ],
    )

    best_row = min(history_rows, key=lambda row: float(row["validation_loss"]))
    title = f"F5-TTS Speaker {speaker_number(speaker)} training/validation history"
    png_path, pdf_path = save_loss_only_plot(history_rows, out_dir, title)

    tensorboard_summary = {"event_dir": "", "exported_tags": []}
    if tensorboard_event_root is not None and tensorboard_event_root.exists():
        tensorboard_summary = export_tensorboard_scalars(tensorboard_event_root, out_dir)

    summary = {
        "speaker": speaker,
        "run_tag": run_tag,
        "source_epoch_metrics": str(metrics_path),
        "n_epoch_rows": len(history_rows),
        "best_validation_epoch": best_row["epoch"],
        "best_validation_loss": best_row["validation_loss"],
        "final_validation_loss": history_rows[-1]["validation_loss"],
        "plot_png": str(png_path),
        "plot_pdf": str(pdf_path),
        "tensorboard": tensorboard_summary,
    }
    (out_dir / "training_diagnostics_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote F5-TTS training diagnostics to {out_dir}")
    print(f"Wrote {png_path}")
    print(f"Wrote {pdf_path}")


def parse_args() -> argparse.Namespace:
    """Parse one-speaker F5-TTS fine-tuning arguments."""
    # Keep all final F5 hyperparameters and machine-specific paths visible at the
    # command line rather than hiding them in scheduler scripts.
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--speaker", required=True, choices=SPEAKERS)
    parser.add_argument("--run-tag", "--run_tag", dest="run_tag", default="")
    parser.add_argument("--train-csv", "--train_csv", dest="train_csv", type=Path, required=True)
    parser.add_argument("--val-csv", "--val_csv", dest="val_csv", type=Path, required=True)
    parser.add_argument("--output-root", "--output_root", dest="output_root", type=Path, required=True)
    parser.add_argument("--runtime-root", "--runtime_root", dest="runtime_root", type=Path, required=True)
    parser.add_argument("--work-root", "--work_root", dest="work_root", type=Path, default=None)
    parser.add_argument("--pretrain", type=Path, default=None)
    parser.add_argument("--overwrite-prepared-data", action="store_true")
    parser.add_argument("--skip-dataset-preparation", action="store_true")
    parser.add_argument("--prepare-workers", "--prepare_workers", dest="prepare_workers", type=int, default=2)
    parser.add_argument("--disable-diagnostics", action="store_true")

    parser.add_argument("--exp-name", "--exp_name", dest="exp_name", default=DEFAULT_MODEL)
    parser.add_argument("--dataset-name", "--dataset_name", dest="dataset_name", default="")
    parser.add_argument("--val-dataset-name", "--val_dataset_name", dest="val_dataset_name", default="")
    parser.add_argument("--tokenizer", default="pinyin", choices=["pinyin", "char", "custom"])
    parser.add_argument("--tokenizer-path", "--tokenizer_path", dest="tokenizer_path", default=None)
    parser.add_argument("--logger", default="tensorboard", choices=["tensorboard", "wandb", "none", "None"])
    parser.add_argument("--log-samples", "--log_samples", dest="log_samples", action="store_true")
    parser.add_argument("--bnb-optimizer", "--bnb_optimizer", dest="bnb_optimizer", action="store_true")

    # Final selected F5-TTS fine-tuning condition.
    parser.add_argument("--learning-rate", "--learning_rate", dest="learning_rate", type=float, default=1e-5)
    parser.add_argument("--batch-size-per-gpu", "--batch_size_per_gpu", dest="batch_size_per_gpu", type=int, default=2600)
    parser.add_argument("--batch-size-type", "--batch_size_type", dest="batch_size_type", default="frame", choices=["frame", "sample"])
    parser.add_argument("--max-samples", "--max_samples", dest="max_samples", type=int, default=64)
    parser.add_argument("--grad-accumulation-steps", "--grad_accumulation_steps", dest="grad_accumulation_steps", type=int, default=1)
    parser.add_argument("--max-grad-norm", "--max_grad_norm", dest="max_grad_norm", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--num-warmup-updates", "--num_warmup_updates", dest="num_warmup_updates", type=int, default=50)
    parser.add_argument("--save-per-updates", "--save_per_updates", dest="save_per_updates", type=int, default=250)
    parser.add_argument("--last-per-updates", "--last_per_updates", dest="last_per_updates", type=int, default=100)
    parser.add_argument("--keep-last-n-checkpoints", "--keep_last_n_checkpoints", dest="keep_last_n_checkpoints", type=int, default=4)
    parser.add_argument("--train-seed", "--train_seed", dest="train_seed", type=int, default=666)
    parser.add_argument("--validation-seed", "--validation_seed", dest="validation_seed", type=int, default=20260525)
    parser.add_argument("--validation-repeats", "--validation_repeats", dest="validation_repeats", type=int, default=3)
    parser.add_argument("--train-num-workers", "--train_num_workers", dest="train_num_workers", type=int, default=2)
    parser.add_argument("--validation-num-workers", "--validation_num_workers", dest="validation_num_workers", type=int, default=2)
    parser.add_argument("--mixed-precision", "--mixed_precision", dest="mixed_precision", default="", help="Documentary field for accelerate launch settings; training uses the current accelerate process.")
    return parser.parse_args()


def main() -> None:
    """Prepare F5 runtime data, fine-tune one speaker, and write diagnostics."""
    # Run the full one-speaker F5 workflow: validate CSVs, prepare package data,
    # instantiate the model/trainer, train, save best_val.pt, and plot losses.
    args = parse_args()
    run_tag = args.run_tag or default_run_tag(args.speaker)
    dataset_name = args.dataset_name or f"ARU_{args.speaker}_{run_tag}"
    val_dataset_name = args.val_dataset_name or f"{dataset_name}_val"

    train_csv = expand_path(args.train_csv)
    val_csv = expand_path(args.val_csv)
    output_root = expand_path(args.output_root)
    runtime_root = expand_path(args.runtime_root)
    work_root = expand_path(args.work_root) if args.work_root else output_root / "workdirs"
    pretrain = expand_path(args.pretrain)

    # Validate the user-expanded runtime CSVs before importing the heavier F5
    # stack, so path or manifest problems fail early with readable messages.
    train_rows = check_pipe_csv(train_csv, {"audio_file", "text"})
    val_rows = check_pipe_csv(val_csv, {"audio_file", "text"})

    configure_determinism(args.train_seed)

    import torch
    from f5_tts.model import CFM
    from f5_tts.model.dataset import load_dataset
    from f5_tts.model.utils import get_tokenizer

    model_cls, model_cfg, ckpt_path = model_settings(args.exp_name, finetune=True, pretrain=str(pretrain) if pretrain else None)
    checkpoint_dir = output_root / "checkpoints" / args.speaker / run_tag
    prepared_root = runtime_root / "prepared"
    prepared_train = prepared_root / f"{dataset_name}_pinyin"
    prepared_val = prepared_root / f"{val_dataset_name}_pinyin"
    work_dir = work_root / args.speaker / run_tag
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    f5_data_root = f5_package_data_root()
    if not args.skip_dataset_preparation:
        # The official F5 loader expects prepared data inside the package data
        # directory. We prepare into the user runtime root and symlink it there,
        # keeping generated files out of the installed package whenever possible.
        train_vocab = prepare_f5_dataset(
            train_csv,
            prepared_train,
            dataset_name,
            tokenizer=args.tokenizer,
            workers=args.prepare_workers,
            f5_data_root=f5_data_root,
            overwrite=args.overwrite_prepared_data,
        )
        prepare_f5_dataset(
            val_csv,
            prepared_val,
            val_dataset_name,
            tokenizer=args.tokenizer,
            workers=args.prepare_workers,
            f5_data_root=f5_data_root,
            overwrite=args.overwrite_prepared_data,
        )
    else:
        make_symlink(prepared_train, f5_data_root / f"{dataset_name}_pinyin")
        make_symlink(prepared_val, f5_data_root / f"{val_dataset_name}_pinyin")
        train_vocab = prepared_train / "vocab.txt"

    tokenizer_path = args.tokenizer_path or dataset_name
    vocab_char_map, vocab_size = get_tokenizer(tokenizer_path, args.tokenizer)
    print("\nvocab :", vocab_size)
    print("\nvocoder :", MEL_SPEC_TYPE)

    mel_spec_kwargs = dict(
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        n_mel_channels=N_MEL_CHANNELS,
        target_sample_rate=TARGET_SAMPLE_RATE,
        mel_spec_type=MEL_SPEC_TYPE,
    )
    model = CFM(
        transformer=model_cls(**model_cfg, text_num_embeds=vocab_size, mel_dim=N_MEL_CHANNELS),
        mel_spec_kwargs=mel_spec_kwargs,
        vocab_char_map=vocab_char_map,
    )

    if ckpt_path:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        file_checkpoint = Path(ckpt_path).name
        if not file_checkpoint.startswith("pretrained_"):
            file_checkpoint = "pretrained_" + file_checkpoint
        local_pretrain = checkpoint_dir / file_checkpoint
        if not local_pretrain.exists():
            shutil.copy2(ckpt_path, local_pretrain)
        print(f"Copied pretrained checkpoint for fine-tuning: {local_pretrain}")

    logger = None if args.logger in {"none", "None"} else args.logger
    run_config = {
        "speaker": args.speaker,
        "run_tag": run_tag,
        "model": args.exp_name,
        "dataset_name": dataset_name,
        "val_dataset_name": val_dataset_name,
        "train_csv": str(train_csv),
        "val_csv": str(val_csv),
        "train_rows": train_rows,
        "val_rows": val_rows,
        "prepared_train": str(prepared_train),
        "prepared_val": str(prepared_val),
        "vocab_file": str(train_vocab),
        "checkpoint_dir": str(checkpoint_dir),
        "work_dir": str(work_dir),
        "pretrain": str(pretrain) if pretrain else DEFAULT_BASE_CHECKPOINT,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "batch_size_per_gpu": args.batch_size_per_gpu,
        "batch_size_type": args.batch_size_type,
        "max_samples": args.max_samples,
        "gradient_accumulation_steps": args.grad_accumulation_steps,
        "num_warmup_updates": args.num_warmup_updates,
        "save_per_updates": args.save_per_updates,
        "last_per_updates": args.last_per_updates,
        "keep_last_n_checkpoints": args.keep_last_n_checkpoints,
        "train_seed": args.train_seed,
        "validation_seed": args.validation_seed,
        "validation_repeats": args.validation_repeats,
        "train_num_workers": args.train_num_workers,
        "validation_num_workers": args.validation_num_workers,
        "logger": logger,
    }
    (checkpoint_dir / "aru_run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    print(json.dumps(run_config, indent=2))

    original_cwd = Path.cwd()
    os.chdir(work_dir)
    try:
        # The custom trainer below mirrors the final validation-aware project
        # training loop: one epoch-level validation estimate is written after
        # each training epoch, and the best-validation checkpoint is saved.
        trainer_cls = build_trainer_with_validation()
        trainer = trainer_cls(
            model,
            args.epochs,
            args.learning_rate,
            num_warmup_updates=args.num_warmup_updates,
            save_per_updates=args.save_per_updates,
            keep_last_n_checkpoints=args.keep_last_n_checkpoints,
            checkpoint_path=str(checkpoint_dir),
            batch_size_per_gpu=args.batch_size_per_gpu,
            batch_size_type=args.batch_size_type,
            max_samples=args.max_samples,
            grad_accumulation_steps=args.grad_accumulation_steps,
            max_grad_norm=args.max_grad_norm,
            logger=logger,
            wandb_project=dataset_name,
            wandb_run_name=args.exp_name,
            wandb_resume_id=None,
            log_samples=args.log_samples,
            last_per_updates=args.last_per_updates,
            bnb_optimizer=args.bnb_optimizer,
        )

        train_dataset = load_dataset(dataset_name, args.tokenizer, mel_spec_kwargs=mel_spec_kwargs)
        val_dataset = load_dataset(val_dataset_name, args.tokenizer, mel_spec_kwargs=mel_spec_kwargs)
        print(f"Loaded F5 training rows   : {len(train_dataset)}")
        print(f"Loaded F5 validation rows : {len(val_dataset)}")
        if not torch.cuda.is_available():
            print("[WARN] CUDA is not available. F5 fine-tuning is expected to require a GPU.")

        trainer.train(
            train_dataset,
            val_dataset,
            num_workers=args.train_num_workers,
            validation_num_workers=args.validation_num_workers,
            resumable_with_seed=args.train_seed,
            validation_seed=args.validation_seed,
            validation_repeats=args.validation_repeats,
        )
        if not args.disable_diagnostics and trainer.is_main:
            # Write the loss-only Appendix-style figure immediately after
            # training so the checkpoint folder contains its own provenance.
            create_f5_training_diagnostics(
                checkpoint_dir / "epoch_metrics.csv",
                checkpoint_dir / "diagnostics",
                speaker=args.speaker,
                run_tag=run_tag,
                tensorboard_event_root=work_dir / "runs",
            )
    finally:
        os.chdir(original_cwd)


if __name__ == "__main__":
    main()
