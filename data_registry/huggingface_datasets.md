# Hugging Face Datasets

## Final Stimuli

- Repository: [`yang-chao/voice-cloning-tts-intelligibility-stimuli`](https://huggingface.co/datasets/yang-chao/voice-cloning-tts-intelligibility-stimuli)
- Type: Hugging Face dataset
- Contents: final clean test80 stimuli, SSN-mixed noisy stimuli at `-6`, `-3`, `0`, and `+3` dB SNR, and dataset-level manifests.
- Key paths: `clean/`, `noisy_4snr/`, and dataset-level `manifests/`.
- Used by: Whisper scoring, STOI scoring, WavLM similarity, NISQA-TTS naturalness, and future listening-experiment preparation.

The ARU source corpus and any external noise materials must be obtained under their respective access terms. Downstream CSV files in this GitHub repository use paths relative to the downloaded dataset root.
