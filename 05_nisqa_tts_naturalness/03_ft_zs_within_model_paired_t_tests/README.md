# Fine-Tuned Versus Zero-Shot Paired Tests Within Systems

This folder contains the speaker-level NISQA-TTS naturalness comparison used for the results table and figure.

The analysis averages the 80 sentence-level predicted MOS values within each speaker and condition. Fine-tuned and zero-shot versions of each open-source system are then compared with paired-samples t-tests across the ten speakers, followed by Holm correction across the four systems.

- `analysis_inputs/nisqa_tts_file_scores.csv`: sentence-level NISQA-TTS predicted MOS for 8,000 clean stimuli.
- `scripts/analyze_nisqa_naturalness.py`: recomputes speaker-level means, condition summaries, paired tests, and the retained PNG figure.
- `results/speaker_condition_means.csv`: one mean predicted MOS per condition and speaker.
- `results/naturalness_results_table.csv`: final naturalness table with condition means and fine-tuned versus zero-shot test results.
- `results/finetuned_vs_zeroshot_paired_ttests_holm.csv`: paired-samples t-tests with Holm correction.
- `figures/nisqa_tts_predicted_naturalness_by_condition.png`: NISQA-TTS predicted naturalness by speech condition.
