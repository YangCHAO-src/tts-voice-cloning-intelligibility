# TTS Voice Cloning Intelligibility

This repository contains the reproducible code, manifests, configuration files, analysis inputs, retained CSV outputs, and PNG figures for a voice-cloning intelligibility study. It is organized as a staged research pipeline: stimulus preparation first, then objective intelligibility scoring, validation against human-listener data, predicted-naturalness assessment, and human–clone speaker similarity assessment.

The final clean/noisy stimuli are stored in the Hugging Face dataset [`yang-chao/voice-cloning-tts-intelligibility-stimuli`](https://huggingface.co/datasets/yang-chao/voice-cloning-tts-intelligibility-stimuli). The selected speaker-specific fine-tuned checkpoints and adapters are stored in the Hugging Face model repository [`yang-chao/voice-cloning-tts-fine-tuned-checkpoints`](https://huggingface.co/yang-chao/voice-cloning-tts-fine-tuned-checkpoints). Access notes are documented in `data_registry/`.

## Stage Layout

- `01_voice_cloning_stimuli_preparation/`: ARU data preparation, zero-shot and fine-tuned TTS generation, clean-audio post-processing, and SSN mixing.
- `02_whisper_intelligibility/`: Whisper large-v3 transcription, keyword scoring, scoring audit, descriptive summaries, GLMMs, and talker-level correspondence.
- `03_stoi_intelligibility/`: STOI computation for the final four-SNR noisy stimuli and retained descriptive analysis.
- `04_whisper_stoi_human_validity/`: talker-level alignment between objective intelligibility metrics and the available human-listener data.
- `05_nisqa_tts_naturalness/`: NISQA-TTS predicted-naturalness scoring, low-score quality control, and within-system fine-tuned versus zero-shot tests.
- `06_wavlm_speaker_similarity/`: WavLM human–clone speaker similarity scoring and within-system fine-tuned versus zero-shot tests.

Each numbered stage has its own `README.md` with runnable commands, expected inputs, retained outputs, and environment notes.

## Top-Level Folders

- `data_registry/`: locations and usage notes for external datasets, Hugging Face assets, checkpoints, and listener-data inputs.
- `docs/`: cross-stage guidance for data access, reproduction order, naming conventions, and citation/license provenance.
- `environments/`: a top-level index pointing to the stage-specific environment files.

## Large Assets

The final clean and noisy stimuli are stored in the Hugging Face dataset documented in `data_registry/huggingface_datasets.md`. The selected speaker-specific fine-tuned checkpoints and adapters are stored in the Hugging Face model repository documented in `data_registry/huggingface_checkpoints.md`.

The ARU Speech Corpus source audio is not redistributed wholesale in this repository. The repository instead records selected speakers, sentence IDs, split decisions, portable relative paths, and model-specific runtime manifests so that authorized users can reconstruct the working data layout from a licensed ARU copy.

For human-listener data, this repository includes only the analysis-ready derived tables needed by `04_whisper_stoi_human_validity/`; raw participant-level listener-data exports are not part of this repository.

## Reproduction

1. Prepare clean and noisy stimuli using `01_voice_cloning_stimuli_preparation/`.
2. Run Whisper keyword-intelligibility scoring and STOI computation on the final noisy stimuli.
3. Compare Whisper/STOI outputs with the available human-listener data.
4. Run NISQA-TTS predicted-naturalness assessment on the clean stimuli.
5. Run WavLM human–clone speaker similarity assessment on the clean stimuli.

See `docs/reproduction_order.md` for the stage-by-stage input/output chain.

## Conventions

Repository-facing condition names use stable machine-readable labels such as `human_original`, `elevenlabs_clone`, `xtts_v2_zeroshot`, and `xtts_v2_finetune`. See `docs/variable_naming_conventions.md` before adding new tables or scripts.

## License

The study-authored code is available under the MIT license, with copyright held by Yang CHAO. See [`LICENSE`](LICENSE) and [`LICENSE_SCOPE.md`](LICENSE_SCOPE.md) for its scope. Upstream software, model weights, audio, and datasets retain their own terms; source-specific references are in [`docs/citations_and_licenses.md`](docs/citations_and_licenses.md).
