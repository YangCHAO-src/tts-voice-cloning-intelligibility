# Prepare ARU Data

These shared utilities support the licensed ARU source audio used before any
model-specific cloning or fine-tuning step.

- `preprocess_aru_audio_for_cloning.py`: preprocesses the licensed official ARU
  wav files into a separate clean corpus, preserving original filenames while
  converting audio to mono, 22.05 kHz, 70 dB SPL-equivalent RMS, and PCM16 WAV.
  It writes `preprocessing_manifest.csv` as a light QC log for newly processed
  wavs; the actual train/validation/reference/test split is handled by the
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
