# Step 01: Manifest Preparation

`whisper_input_manifest_32000.csv` is the manifest used to transcribe the final 10-condition, 4-SNR noisy stimulus set. The `audio_path` column is relative to the downloaded Hugging Face stimuli dataset root.

The `sentence_key` column is the stable ARU sentence identifier (`LxxSyy`). The later scoring output adds `canonical_sentence_id`, which is the 80-level sentence identifier used in statistical models.
