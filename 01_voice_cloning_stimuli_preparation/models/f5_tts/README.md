# F5-TTS Notes

## Environment

Use `../../environments/f5_tts_environment.yml` for F5-TTS zero-shot generation, fine-tuning, and test80 generation. The file is a reproduction template; pin exact package versions after validating the target CUDA/PyTorch setup.

Final zero-shot condition: `zeroshot_seed666`.

Final fine-tuned condition:

- ID01: `R4_C2600_lr1e5_seed666`.
- ID03, ID04, ID06, ID07, ID08, ID09, ID10, ID11, ID12: `C2600_lr1e5_seed666_e80`.

Generation settings:

- Seed: `666`.
- `nfe_step`: 32.
- `cfg_strength`: 2.0.
- `sway_sampling_coef`: -1.0.
- Speed: 1.0.
- Remove silence: true.
- Reference condition: `ref2_concat`.

Fine-tuning settings:

- Epochs: 80.
- Learning rate: `1e-5`.
- Batch size type: frame.
- Batch size per GPU: 2600.
- Max samples: 64.
- Gradient accumulation: 1.
- Warmup updates: 50.
- Save every 250 updates.
- Keep last 4 checkpoints.
- Train seed: `666`.
- Validation seed: `20260525`.
- Validation repeats: 3.
- Final training rows: 578 per speaker, consisting of the 540 base-training rows plus the 38 reference-pool utterances not used in the final two-utterance F5 prompt.

Runtime manifests are under `models/f5_tts/manifests/<speaker>/`. These files freeze the final F5-TTS-specific train, validation, reference, and test80 selections. They are not a bundled audio dataset: the ARU wav files must be supplied separately, and the preparation script expands the relative training/validation paths into absolute `audio_file|text` rows for the local runtime. ID01 uses its own final run tag, while the other nine speakers share `C2600_lr1e5_seed666_e80`.

## Folder Contents

- `configs/`: final zero-shot and fine-tuning parameter summaries.
- `manifests/<speaker>/reference/`: final reference or prompt material.
- `manifests/<speaker>/train/`: final fine-tuning training inputs.
- `manifests/<speaker>/val/`: final validation inputs.
- `manifests/<speaker>/test/`: held-out test80 generation manifest.
- `scripts/generate_f5_test80_audio.py`: test80 audio generation script used by both F5-TTS conditions.
- `scripts/fine_tuning/prepare_f5_finetuning_data.py`: converts exported manifests plus a user-supplied ARU audio root into F5 runtime files.
- `scripts/fine_tuning/run_speaker_specific_finetuning.py`: prepares F5 package data, runs speaker-specific fine-tuning, saves `best_val.pt`, and writes loss diagnostics.

## Script Relationships

The F5-TTS fine-tuning workflow has two training-side steps:

1. `scripts/fine_tuning/prepare_f5_finetuning_data.py` reads this stage folder's frozen `models/f5_tts/manifests/<speaker>/` files plus `global_aru_data_manifests/aru_audio_library_manifest.csv`, then writes runtime `train.csv`, `val.csv`, `prompt.csv`, and `test80_manifest.csv` files under a user-chosen runtime root.
2. `scripts/fine_tuning/run_speaker_specific_finetuning.py` reads the runtime `train/train.csv` and `val/val.csv` files for one speaker, runs the final F5-TTS fine-tuning condition, writes `epoch_metrics.csv`, and selects `best_val.pt`.

Test80 stimulus generation is handled by one model-level script, `scripts/generate_f5_test80_audio.py`.

- For zero-shot generation, run it with `--mode zeroshot`; it uses the base F5TTS_v1_Base checkpoint with the final `ref2_concat` speaker prompt.
- For fine-tuned generation, run it with `--mode finetuned` and provide `--checkpoint` plus the matching `--vocab-file`, or provide a runtime root where the vocab can be inferred.

This keeps fine-tuning hyperparameters in the training script/config, and keeps test80 audio generation in one generation script.

The fine-tuning script writes self-contained training diagnostics after training unless `--disable-diagnostics` is set:

- `epoch_metrics.csv`: one epoch-level train/validation row written during training.
- `diagnostics/training_validation_epoch_history.csv`: normalized epoch-level table used for plotting.
- `diagnostics/training_validation_loss.png`: retained loss-only train/validation figure for the speaker.
- `diagnostics/training_diagnostics_summary.json`: source metrics path, best-validation epoch, and TensorBoard export summary.
- Optional `diagnostics/tensorboard_*_points.csv` files when TensorBoard event files are available.

## Runtime Manifest Files

Each speaker folder contains only the final runtime inputs. The train/validation files become direct F5 fine-tuning inputs after they are expanded or staged against the user's own ARU audio root:

- `reference/prompt.csv`: the final `ref2_concat` prompt audio and text.
- `train/train.csv`: headered pipe-delimited `relative_audio_file|text` rows for F5 fine-tuning.
- `val/val.csv`: headered pipe-delimited `relative_audio_file|text` validation rows.
- `test/test80_manifest.csv`: the held-out test80 generation manifest.

The train/validation CSVs are relative-path files. Use
`models/f5_tts/scripts/fine_tuning/prepare_f5_finetuning_data.py` to expand them
against your own ARU audio root when F5 requires absolute `audio_file|text` rows.

## Citation Notes

Model/checkpoint provenance and dissertation citation notes are documented in `../../docs/model_sources_and_citations.md`.
