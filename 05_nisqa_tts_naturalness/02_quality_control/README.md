# Naturalness Quality Control

The quality-control sample follows the dissertation rule: within each of the eight open-source cloned conditions, select the lowest-scoring 20% of NISQA-TTS utterances for listening-based screening of major synthesis failures.

The retained CSV is intentionally compact. `condition_id` encodes both the model family and whether the item came from the zero-shot or fine-tuned condition; the remaining columns identify the speaker, sentence, predicted MOS rank, audition outcome, and dataset-relative audio path.

The reported outcome was that no major failures were identified. This check was used only for failure screening, not for repeated resynthesis or selective test-set improvement.
