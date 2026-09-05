# Variable Naming Conventions

Use stable, machine-readable labels in CSV files and scripts, and reserve display labels for plots or manuscript text.

## Condition IDs

- `human_original`: original ARU human test80 speech.
- `elevenlabs_clone`: ElevenLabs cloned-speech condition.
- `<model>_zeroshot`: zero-shot generation from the selected speaker reference condition.
- `<model>_finetune`: generation from the speaker-specific fine-tuned checkpoint or adapter.

Open-source model prefixes are `xtts_v2`, `f5_tts`, `cosyvoice3`, and `fish_audio`.

## Common Columns

- `condition_id`: full machine-readable speech condition, for example `f5_tts_finetune`.
- `model`: display-oriented model family, for example `F5-TTS` or `Human`.
- `version`: display-oriented adaptation level, for example `zero-shot`, `fine-tuning`, `clone`, or `original`.
- `speaker`: ARU speaker identifier, for example `ID01`.
- `sentence_key`: ARU source sentence identifier, for example `L01S05`.
- `canonical_sentence_id`: stable 80-item test-set identifier, for example `S001`.
- `snr_db`: signal-to-noise ratio in dB for noisy stimuli; retained levels are `-6`, `-3`, `0`, and `3`.

When reporting results in prose, use `zero-shot` and `fine-tuned`/`fine-tuning`. When naming condition IDs, use the repository convention `zeroshot` and `finetune` without punctuation.
