# Prepare ARU Data

These shared utilities support the licensed ARU source audio used before any
model-specific cloning or fine-tuning step.

- `preprocess_aru_audio_for_cloning.py`: preprocesses the licensed official ARU
  WAV files into a separate clean corpus with the same filenames. It averages
  channels to mono, resamples to 22.05 kHz with SoXR HQ, scales whole-waveform
  RMS to `10**((70-94)/20) = 0.0630957` (-24 dBFS RMS) by default, applies
  peak protection if needed, and writes PCM16 WAVs. The numbers 70 and 94
  determine digital gain; the script does not apply acoustic calibration.
  It writes `preprocessing_manifest.csv` for all output files, including files
  reused during a resumed run, and reports levels measured from the saved
  PCM16 files. The train/validation/reference/test split is handled by the
  global ARU manifests and model-specific runtime files.
- `validate_global_aru_data_manifests.py`: checks the committed
  `global_aru_data_manifests/` files, including the ten-speaker split counts,
  selected test80 list, and reference40 pool. It can also validate a local
  materialized ARU audio root when `--audio-root` is provided.
- `materialize_aru_audio_library.py`: uses the committed
  `aru_audio_library_manifest.csv` to link, hardlink, or copy preprocessed ARU
  wavs into `<project-root>/data/ARU_22kHz_by_speaker/`.

The scripts do not redistribute the ARU corpus. They assume the user has access
to the official ARU audio files and uses the repository manifests to recreate
the same sentence split and by-speaker runtime layout.

Recommended order:

1. Run `preprocess_aru_audio_for_cloning.py` on the licensed official ARU corpus.
2. Run `materialize_aru_audio_library.py` on the preprocessed output folder.
3. Run `validate_global_aru_data_manifests.py --audio-root <project-root>/data/ARU_22kHz_by_speaker`
   to check the manifest and materialized audio library.
