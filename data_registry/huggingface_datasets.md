# Hugging Face Datasets

## Final Stimuli

- Repository: [`yang-chao/tts-intelligibility-stimuli`](https://huggingface.co/datasets/yang-chao/tts-intelligibility-stimuli)
- Type: private Hugging Face dataset
- Contents: final clean test80 stimuli, SSN-mixed noisy stimuli at `-6`, `-3`, `0`, and `+3` dB SNR, dataset-level manifests, and the SSN waveform used for mixing.
- Key paths: `clean/`, `noisy_4snr/`, `noise/ssn/ssn.wav`, and dataset-level `manifests/`.
- Used by: Whisper scoring, STOI scoring, WavLM similarity, NISQA-TTS naturalness, and future listening-experiment preparation.

Access should be granted only to authorized collaborators. Downstream CSV files in this GitHub repository use paths relative to the downloaded dataset root.
