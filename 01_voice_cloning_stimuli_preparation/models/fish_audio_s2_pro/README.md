# Fish Audio S2-Pro Notes

## Environment

Use `../../environments/fish_audio_s2_pro_environment.yml` for Fish Audio S2-Pro zero-shot generation, Fast-AR LoRA fine-tuning, and test80 generation. The file is a reproduction template and assumes an upstream Fish-Speech/Fish Audio checkout is installed or available on `PYTHONPATH`.

Final zero-shot condition: base Fish Audio S2-Pro with reference condition `A`.

Final fine-tuned condition: `s2pro_lora_r32_fast_ar_lr1e4_cosine_es_bs1_ga9`.

Configuration files:

- `configs/zero_shot.json`: final zero-shot generation settings.
- `configs/fine_tuning.json`: final data-preparation, LoRA fine-tuning, and fine-tuned generation settings.
- `configs/r_32_alpha_16.yaml`: required native Fish-Speech/Hydra LoRA config.

The YAML file is kept because Fish-Speech reads LoRA settings through its Hydra config group during training. The JSON files are project-level summaries; the YAML is the runtime config consumed by the upstream training command.

## Final Settings

Generation settings:

- Reference condition: `A`.
- Reference utterances: `L50S03`, `L50S04`, `L50S07`, `L51S01`.
- Seed: `42`.
- `chunk_length`: 300.
- `max_new_tokens`: 1024.
- `top_p`: 0.8.
- Temperature: 0.8.
- Repetition penalty: 1.1.
- Latency: `normal`.

Fine-tuning settings:

- LoRA scope: fast AR only; slow AR frozen.
- LoRA rank: 32.
- LoRA alpha: 16.
- LoRA dropout: 0.01.
- Learning rate: `1e-4`.
- Batch size: 1.
- Gradient accumulation: 9.
- Max steps: 1000.
- Steps per epoch: 60.
- Validation check interval: 540.
- Validation batches: 60.
- Scheduler: cosine with warmup.
- Warmup steps: 100.
- Early stopping: validation loss, patience 5, min delta 0.001.
- Final training rows: 576 per speaker, consisting of the 540 base-training rows plus the 36 reference-pool utterances not used in the final four-utterance refA prompt.
- Validation rows: 60 per speaker.

## Folder Contents

- `configs/`: final zero-shot and fine-tuning parameter summaries, plus the required Fish-Speech/Hydra LoRA YAML.
- `manifests/<speaker>/reference/`: final refA prompt material.
- `manifests/<speaker>/train/`: final Fish train manifest for that speaker.
- `manifests/<speaker>/val/`: final Fish validation manifest for that speaker.
- `manifests/<speaker>/test/`: held-out test80 generation manifest.
- `scripts/generate_fish_test80_audio.py`: test80 generation script used by both Fish Audio S2-Pro conditions.
- `scripts/fine_tuning/prepare_fish_finetuning_data.py`: converts exported manifests plus a user-supplied ARU audio root into Fish wav/lab runtime files.
- `scripts/fine_tuning/run_speaker_specific_lora_finetuning.py`: builds Fish proto datasets, applies the Fast-AR-only LoRA patch, runs speaker-specific LoRA fine-tuning, writes loss diagnostics, and merges the selected LoRA checkpoint.
- `scripts/fine_tuning/fast_ar_lora_patch.py`: LoRA patch module installed into Fish-Speech by the fine-tuning script.

## Script Relationships

The Fish Audio S2-Pro workflow uses three public entry points:

1. `scripts/fine_tuning/prepare_fish_finetuning_data.py` reads this stage folder's frozen `models/fish_audio_s2_pro/manifests/<speaker>/` files plus `global_aru_data_manifests/aru_audio_library_manifest.csv`. It materializes the licensed ARU source wavs into Fish wav/lab folders under a user-provided project root and writes resolved runtime manifest copies under `Fish_Audio_S2_Pro/manifests/<speaker>/`.
2. `scripts/fine_tuning/run_speaker_specific_lora_finetuning.py` reads the materialized Fish wav/lab folders, builds codec-token proto datasets with the upstream Fish-Speech tools, copies `fast_ar_lora_patch.py` and `r_32_alpha_16.yaml` into the upstream checkout, runs the final Hydra training command, saves the best validation-loss checkpoint, writes loss-only diagnostics, and merges the LoRA model for inference.
3. `scripts/generate_fish_test80_audio.py` generates held-out test80 audio. Run it with `--mode zeroshot` for the base model or `--mode finetuned` for the merged speaker-specific LoRA model.

This keeps test80 audio generation in one model-level script, while keeping fine-tuning hyperparameters and LoRA-specific operations inside the fine-tuning entry point.

The fine-tuning script writes self-contained loss diagnostics after training:

- `diagnostics/scalars_long.csv`: exported TensorBoard scalar points.
- `diagnostics/training_validation_loss.csv`: epoch-level training and validation loss table.
- `diagnostics/training_validation_loss.png`: retained loss-only train/validation figure for the speaker.
- `diagnostics/training_diagnostics_summary.json`: scalar tag names and plotting provenance.

## Runtime Manifest Files

Each speaker folder contains only the final Fish Audio S2-Pro inputs:

- `reference/reference_chunks.csv` and `reference/reference_text.lab`: the final refA prompt material.
- `train/train_manifest.csv`: final Fish training wav/lab rows. The paths contain the generic `<PROJECT_ROOT>` placeholder and become direct runtime paths after `prepare_fish_finetuning_data.py` is run.
- `val/val_manifest.csv`: final Fish validation wav/lab rows.
- `test/test80_manifest.csv`: held-out test80 generation manifest.

These manifests are not bundled audio datasets. They record the final split decisions, sentence IDs, text, and Fish runtime path templates. The ARU source wav files must be supplied separately according to the dataset license. After materialization, Fish-Speech training itself reads the proto datasets created from the wav/lab folders, not the repository CSV files directly.

## Citation Notes

Model/checkpoint provenance and citation notes are documented in `../../docs/model_sources_and_citations.md`.

Built with Fish Audio. Fish-Speech source and S2-Pro weights retain their respective upstream licenses. See the repository `NOTICE`, `third_party_licenses/`, and `LICENSE_SCOPE.md` for attribution, license scope, and the Fast-AR LoRA modification.
