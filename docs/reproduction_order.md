# Reproduction Order

The workflow is staged so that each stage either produces inputs for the next stage or rebuilds the retained dissertation-facing outputs from existing analysis inputs.

1. `01_voice_cloning_stimuli_preparation/`: reconstruct the ARU data layout, generate clean TTS stimuli, standardize clean audio, and mix SSN at `-6`, `-3`, `0`, and `+3` dB.
2. `02_whisper_intelligibility/`: transcribe the final noisy stimuli with Whisper large-v3, score five-keyword correctness, audit the scoring pipeline, and run Whisper KCR analyses.
3. `03_stoi_intelligibility/`: compute classical STOI for the same four-SNR noisy stimuli against their paired clean references, then rebuild the retained descriptive table and figure.
4. `04_whisper_stoi_human_validity/`: compare Whisper KCR and STOI with human-listener KCR for the two shared conditions, human-original speech and ElevenLabs cloned speech.
5. `05_nisqa_tts_naturalness/`: compute NISQA-TTS predicted MOS for clean stimuli, retain the low-score quality-control sample, and run within-model fine-tuned versus zero-shot paired tests.
6. `06_wavlm_speaker_similarity/`: compute WavLM x-vector similarity to same-speaker human centroids and run within-model fine-tuned versus zero-shot paired tests.

The final clean/noisy audio assets are stored in the private Hugging Face dataset [`yang-chao/tts-intelligibility-stimuli`](https://huggingface.co/datasets/yang-chao/tts-intelligibility-stimuli). The selected fine-tuned checkpoints and adapters are stored in the private Hugging Face model repository [`yang-chao/tts-speaker-specific-fine-tuning`](https://huggingface.co/yang-chao/tts-speaker-specific-fine-tuning). See `data_registry/` before running stages that need those large files. Each stage keeps its own README, configs, environment notes, scripts, analysis inputs, retained results, and figures so that it can be checked independently.
