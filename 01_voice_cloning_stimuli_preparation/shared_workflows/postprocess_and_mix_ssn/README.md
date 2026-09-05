# Audio Post-Processing And SSN Mixing

These shared scripts prepare generated clean speech for the final listening
stimuli and mix it with the speech-shaped noise used in the listening
experiment.

Environment:

- Use `../../environments/audio_preprocessing_noise_mixing_environment.yml`.

Scripts:

- `preprocess_cloned_for_noise.py`: standardizes generated clean TTS audio before
  noise mixing.
- `ssn_mixing/mix_all_conditions_with_ssn.py`: mixes the clean human, cloned, and
  TTS conditions with SSN at the four final SNR levels: `-6`, `-3`, `0`, and
  `+3` dB.

The mixing script expects the SSN wav at `<project-root>/data/noise/ssn/ssn.wav`
by default. The private stimuli dataset stores the same file as
`noise/ssn/ssn.wav`; after downloading it, either place it at the default
project path or pass its location with `--noise-wav`.

This environment is separate from the model-specific TTS environments because
post-processing only needs a lightweight audio/scientific stack, not the full
training dependencies for XTTS-v2, F5-TTS, CosyVoice3, or Fish Audio S2-Pro.

The SSN source and corpus references are documented in
`../../docs/data_and_noise_sources.md`.
