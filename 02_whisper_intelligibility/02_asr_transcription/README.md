# Whisper ASR Transcription

`run_whisper_transcribe.py` runs OpenAI Whisper large-v3 on the 32,000 noisy-stimulus rows listed in `../01_manifest_preparation/whisper_input_manifest_32000.csv`.

The default output is `../05_data_analysis/analysis_inputs/whisper_large_v3_transcriptions_32000.csv`. Audio paths in the manifest are relative to the downloaded private Hugging Face stimuli dataset root, supplied with `--audio-root`.
