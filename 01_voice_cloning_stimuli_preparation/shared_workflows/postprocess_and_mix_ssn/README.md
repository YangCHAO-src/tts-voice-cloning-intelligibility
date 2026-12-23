# Audio Post-Processing And SSN Mixing

These shared scripts prepare clean speech and mix it with speech-shaped noise
for the computational evaluation. Level calculations use dimensionless WAV
samples; acoustic playback calibration is outside this pipeline.

Environment:

- Use `../../environments/audio_preprocessing_noise_mixing_environment.yml`.

Scripts:

- `preprocess_clean_speech_for_noise.py`: prepares one selected input directory
  per run. `--profile local-tts` (default) applies SoXR HQ resampling, scales
  whole-waveform RMS to `2e-5*10**(65/20) = 0.0355656` (-28.9794 dBFS RMS),
  applies peak protection if needed, and writes mono PCM16.
  `--profile historical-human` requires `--test-manifest` and exactly the
  800 held-out human test WAVs. It requires 22.05-kHz mono PCM16 input,
  removes DC, scales RMS to `10**((65-94)/20) = 0.0354813` (-29 dBFS RMS),
  rejects outputs with peaks at or above full scale, and writes rounded PCM16
  samples to a separate directory.
- `preprocess_cloned_for_noise.py`: invokes the clean preprocessing script;
  its default profile is `local-tts`.
- `ssn_mixing/mix_all_conditions_with_ssn.py`: mixes the clean human, cloned, and
  TTS conditions with SSN at the four final SNR levels: `-6`, `-3`, `0`, and
  `+3` dB. It requires a project root and either an explicit ten-condition
  roots JSON or a verified human clean root. The JSON example under
  `ssn_mixing/condition_roots.dataset_example.json` maps the released dataset's
  `clean/` directories. `--validate-only` verifies 8,000 paired clean paths
  and 32,000 expected mixtures without writing WAVs. Actual generation
  additionally requires an explicit `--output-dir`.

Run the clean processing script once per local TTS condition, or once for the
selected 800 human test WAVs. For example:

```sh
python preprocess_clean_speech_for_noise.py \
  --profile local-tts --input-dir /path/to/generated-clean \
  --output-dir /path/to/processed-tts-clean
python preprocess_clean_speech_for_noise.py \
  --profile historical-human --input-dir /path/to/human-test80 \
  --output-dir /path/to/processed-human-test80 \
  --test-manifest ../../global_aru_data_manifests/selected_test_sentences.csv
```

These commands create separate output directories. For ElevenLabs clean WAVs,
the mixer resamples as needed, removes DC by default, and measures the
resulting speech RMS when setting the noise level.

The mixing script looks for `<project-root>/noise/ssn/ssn.wav` by default;
`--noise-wav` selects a separately sourced local masker. A different masker
reproduces the mixing procedure, not the exact released noisy waveforms. The
`ssn_mixing/elevenlabs_sentence_order_map.csv` maps the 001-080
ElevenLabs sequence to selected ARU sentence IDs for all ten speakers.
CSV fields named `*_spl_db` contain
`20*log10(digital RMS)+94` at the default offset. Fields named `*_rms_dbfs`
contain `20*log10(digital RMS)`, and saved-PCM16 QC fields report levels
measured after writing the WAV. Generated manifests contain absolute paths
to local runtime data.

For example, a read-only validation against a local copy of the
stimuli dataset can use:

```sh
python ssn_mixing/mix_all_conditions_with_ssn.py \
  --project-root /path/to/voice-cloning-tts-intelligibility-stimuli \
  --condition-roots-json ssn_mixing/condition_roots.dataset_example.json \
  --validate-only
```

This stage uses the audio/scientific packages listed in the environment file;
model training uses its respective model environment.

The SSN source and corpus references are documented in
`../../docs/data_and_noise_sources.md`.
