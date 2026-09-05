# Citation And License Index

This file is a cross-stage index for source, citation, and license provenance. Detailed implementation notes live close to the stage that uses each resource.

## Stage-Specific Source Notes

- ARU corpus, IEEE sentence materials, and SSN provenance: `01_voice_cloning_stimuli_preparation/docs/data_and_noise_sources.md`.
- Open-source TTS base checkpoints, model code, fine-tuning strategies, and model-license status: `01_voice_cloning_stimuli_preparation/docs/model_sources_and_citations.md`.
- Whisper large-v3 implementation and decoding settings: `02_whisper_intelligibility/README.md` and `02_whisper_intelligibility/configs/whisper_large_v3_keyword_intelligibility_config.json`.
- STOI implementation details: `03_stoi_intelligibility/README.md` and `03_stoi_intelligibility/configs/stoi_4snr_config.json`.
- Human-listener validity source notes: `04_whisper_stoi_human_validity/README.md` and `data_registry/human_listener_data_notes.md`.
- NISQA-TTS runtime/checkpoint notes: `05_nisqa_tts_naturalness/README.md` and `05_nisqa_tts_naturalness/configs/nisqa_tts_config.json`.
- WavLM speaker-verification model notes: `06_wavlm_speaker_similarity/README.md` and `06_wavlm_speaker_similarity/configs/wavlm_speaker_similarity_config.json`.

## License Handling

This repository is a research reproducibility package. It includes project-specific scripts, lightweight manifests, retained CSV outputs, and PNG figures. The access-controlled audio stimuli and model assets used by the package are documented in `data_registry/`.

When reusing or redistributing any asset, check the license or access terms for the corresponding upstream corpus, model, software package, or collaborator-provided material. Keep attribution and license notices with any redistributed derived checkpoints, adapters, audio datasets, or analysis package.
