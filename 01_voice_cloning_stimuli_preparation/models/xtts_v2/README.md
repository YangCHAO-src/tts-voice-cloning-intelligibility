# XTTS-v2 Notes

## Environment

Use `../../environments/xtts_v2_environment.yml` for XTTS-v2 data preparation, speaker-specific fine-tuning, and test80 generation. The file is a reproduction template; pin exact package versions after validating the target CUDA/PyTorch setup.

Final fine-tuned condition: `H_bs3_ga38_lr2e6_ref10_gcl15_20260601`.

Zero-shot and fine-tuned test80 generation used the same XTTS reference-conditioning and decoding settings; they differ in whether the base XTTS-v2 checkpoint or the speaker-specific fine-tuned checkpoint is loaded.

- Reference count: 10.
- `gpt_cond_len`: 15.
- `gpt_cond_chunk_len`: 5.
- `max_ref_length`: 5.
- Temperature: 0.7.
- `top_p`: 0.85.
- `top_k`: 50.
- Repetition penalty: 2.0.
- Length penalty: 1.0.
- Generation seed: `20260601`.

Fine-tuning settings:

- Batch size: 3.
- Gradient accumulation: 38.
- Effective batch size: 114.
- Learning rate: `2e-6`.
- Epochs: 80.
- Training seed: `20260601`.
- Final training rows: 570 per speaker, consisting of the 540 base-training rows plus the 30 reference-pool utterances not used for final XTTS reference conditioning.

## Folder Contents

- `configs/`: final zero-shot and fine-tuning parameter summaries.
- `manifests/<speaker>/reference/`: final reference material.
- `manifests/<speaker>/train/`: final fine-tuning training inputs.
- `manifests/<speaker>/val/`: final validation inputs.
- `manifests/<speaker>/test/`: held-out test80 generation manifest.
- `scripts/generate_xtts_test80_audio.py`: test80 audio generation script used by both XTTS conditions.
- `scripts/fine_tuning/`: data preparation and speaker-specific fine-tuning scripts. The fine-tuning script also writes train/validation loss diagnostics after training unless `--disable-diagnostics` is set.

## Script Relationships

The XTTS fine-tuning workflow has two training-side steps:

1. `scripts/fine_tuning/prepare_xtts_finetuning_data.py` reads `global_aru_data_manifests/aru_audio_library_manifest.csv` plus the user's ARU audio root, then materializes an XTTS LJSpeech-style runtime dataset and speaker-specific reference wavs.
2. `scripts/fine_tuning/run_speaker_specific_finetuning.py` reads the materialized `metadata_train.csv` and `metadata_val.csv` files for one speaker and trains the final XTTS GPT encoder condition. After `trainer.fit()` completes, it parses the Coqui `trainer_0_log.txt` file and writes self-contained training diagnostics in the latest run directory.

The training diagnostics include:

- `diagnostics/training_loss_points.csv`: step-level XTTS training loss values parsed from the Coqui log.
- `diagnostics/eval_loss_points.csv`: validation loss values parsed from evaluation blocks in the Coqui log.
- `diagnostics/training_validation_epoch_history.csv`: epoch-level training and validation loss table used for plotting.
- `diagnostics/training_validation_loss.png`: retained train/validation loss figure for the speaker.
- `diagnostics/training_diagnostics_summary.json`: source log path and parsed point counts.

Test80 stimulus generation is handled by one model-level script, `scripts/generate_xtts_test80_audio.py`.

- For zero-shot generation, run it with `--mode zeroshot` and the base XTTS-v2 model files.
- For fine-tuned generation, run it with `--mode finetuned` and provide `--checkpoint-path` or `--run-root` for the selected speaker-specific checkpoint.

This keeps fine-tuning hyperparameters in the training script/config, and keeps test80 audio generation in one generation script.

## Runtime Manifest Files

Runtime manifests are under `models/xtts_v2/manifests/<speaker>/`. These files freeze the final XTTS-specific train, validation, reference, and test80 selections. They are not a bundled audio dataset: the ARU wav files must be supplied separately and materialized into the XTTS runtime layout by `scripts/fine_tuning/prepare_xtts_finetuning_data.py`.

Each speaker folder contains only the final runtime inputs:

- `reference/reference_manifest.csv`: the 10 selected XTTS reference utterances.
- `train/metadata_train.csv`: LJSpeech-style training metadata consumed by XTTS.
- `val/metadata_val.csv`: LJSpeech-style validation metadata consumed by XTTS.
- `test/test80_manifest.csv`: the held-out test80 sentences generated for that speaker.

XTTS uses the LJSpeech convention: the first metadata field is the wav stem, and audio is expected under the corresponding `wavs/` directory when the dataset is materialized. Therefore `metadata_train.csv` and `metadata_val.csv` are direct XTTS training inputs only after the preparation step has created or linked the matching `wavs/*.wav` files.

`metadata_train.csv` and `metadata_val.csv` are headerless LJSpeech-style files with columns `wav_stem|text|normalized_text`. Duplicate text columns are expected because no separate transcript normalization was applied.

## Path Inputs

The public scripts do not assume a specific local or cluster path layout. Provide paths explicitly:

- `--global-manifest`: this stage folder's `global_aru_data_manifests/aru_audio_library_manifest.csv`.
- `--aru-audio-root`: your local or cluster root containing `IDxx/IDxx_LxxSxx.wav` files.
- `--dataset-root`: materialized XTTS dataset root written by the preparation script.
- `--reference-root`: materialized XTTS reference wav root written by the preparation script.
- `--xtts-model-dir`: local base XTTS-v2 model files.
- `--mode`: `zeroshot` for the base model or `finetuned` for a speaker-specific checkpoint.
- `--checkpoint-path` or `--run-root`: fine-tuned checkpoint location for the fine-tuned condition.

## Citation Notes

Model/checkpoint provenance and dissertation citation notes are documented in `../../docs/model_sources_and_citations.md`.
