# CosyVoice3 Notes

## Environment

Use `../../environments/cosyvoice3_environment.yml` for CosyVoice3 zero-shot generation, AR/LLM-LoRA fine-tuning, feature extraction, and test80 generation. The file is a reproduction template and assumes an upstream Fun-CosyVoice3 checkout is installed or available on `PYTHONPATH`.

Final zero-shot condition: base CosyVoice3 with `ref7_lt30s`.

Final fine-tuned condition: `ARL7_attnmlp_r4_a8_lr5e6_acc4_drop10`, using AR/LLM LoRA adaptation.

## Final Settings

Generation settings:

- Reference condition: `ref7_lt30s`.
- Reference utterances: `L50S03`, `L50S04`, `L50S07`, `L51S01`, `L52S05`, `L52S08`, `L53S01`.
- Speed: 1.0.
- Generation seed: `42`.

Fine-tuning settings:

- Adapted component: CosyVoice3 LLM/AR module.
- LoRA target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.
- LoRA rank: 4.
- LoRA alpha: 8.
- LoRA dropout: 0.10.
- Max epoch: 80.
- Learning rate: `5e-6`.
- Warmup steps: 0.
- Gradient accumulation: 4.
- Scheduler: `constantlr`.
- Gradient clipping: 1.
- Train seed: `42`.
- Final training rows: 573 per speaker, consisting of the 540 base-training rows plus the 33 reference-pool utterances not used in the final seven-utterance `ref7_lt30s` prompt.
- Validation rows: 60 per speaker.

## Folder Contents

- `configs/`: final zero-shot and fine-tuning parameter summaries.
- `manifests/<speaker>/reference/`: final `ref7_lt30s` prompt material.
- `manifests/<speaker>/train/`: final CosyVoice3 Kaldi-style training inputs.
- `manifests/<speaker>/val/`: final CosyVoice3 Kaldi-style validation inputs.
- `manifests/<speaker>/test/`: held-out test80 generation manifest.
- `scripts/generate_cosyvoice3_test80_audio.py`: test80 generation script used by both CosyVoice3 conditions.
- `scripts/fine_tuning/prepare_cosyvoice3_finetuning_data.py`: materializes Kaldi-style train/validation files, final reference prompt audio/text, and runtime manifest copies.
- `scripts/fine_tuning/run_speaker_specific_lora_finetuning.py`: runs CosyVoice3 feature extraction when needed, performs AR/LLM LoRA fine-tuning, selects the best validation-loss adapter, and writes loss-only diagnostics.

## Script Relationships

The CosyVoice3 workflow uses three public entry points:

1. `scripts/fine_tuning/prepare_cosyvoice3_finetuning_data.py` reads this stage folder's frozen `models/cosyvoice3/manifests/<speaker>/` files plus a user-supplied ARU audio root. It writes CosyVoice3 runtime data under `<project-root>/Fun-CosyVoice3/`, including Kaldi-style train/validation files and the final `ref7_lt30s` prompt wav/text.
2. `scripts/fine_tuning/run_speaker_specific_lora_finetuning.py` reads the materialized Kaldi files, creates CosyVoice3 `parquet/data.list` files with the upstream feature-extraction tools when needed, runs the final AR/LLM LoRA training recipe, records the selected adapter, and writes loss-only training diagnostics.
3. `scripts/generate_cosyvoice3_test80_audio.py` generates held-out test80 audio. Run it with `--mode zeroshot` for the base model or `--mode finetuned` with `--lora-adapter` for the speaker-specific AR/LLM LoRA condition.

This keeps test80 audio generation in one model-level script, while keeping fine-tuning hyperparameters and LoRA-specific operations inside the fine-tuning entry point.

The fine-tuning script writes self-contained loss diagnostics after training:

- `diagnostics/scalars_long.csv`: exported TensorBoard scalar points.
- `diagnostics/training_validation_loss.csv`: epoch-level training and validation loss table.
- `diagnostics/training_validation_loss.png`: retained loss-only train/validation figure for the speaker.
- `diagnostics/training_diagnostics_summary.json`: scalar tag names and plotting provenance.

## Runtime Manifest Files

Each speaker folder contains only the final CosyVoice3 inputs:

- `reference/prompt.csv`: the final `ref7_lt30s` prompt audio/text plan.
- `train/`: Kaldi-style `wav.scp`, `text`, `utt2spk`, and `spk2utt` files.
- `val/`: Kaldi-style validation files in the same format.
- `test/test80_manifest.csv`: the held-out test80 generation manifest.

The CosyVoice3 `train/text` and `val/text` files intentionally include the
upstream chat-template prefix and `<|endofprompt|>` delimiter required by the
CosyVoice3 runtime text format.

These manifests are not bundled audio datasets. They record the final split decisions, sentence IDs, text, and CosyVoice3 runtime path templates. The ARU source wav files must be supplied separately according to the dataset license. After materialization, CosyVoice3 training itself reads `parquet/data.list` files produced from the Kaldi folders by the upstream feature-extraction tools.

## Citation Notes

Model/checkpoint provenance and dissertation citation notes are documented in `../../docs/model_sources_and_citations.md`.
