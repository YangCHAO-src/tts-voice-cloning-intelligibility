# NISQA-TTS Naturalness

This stage contains the NISQA-TTS predicted-naturalness workflow for the final clean stimuli. NISQA-TTS outputs a predicted mean opinion score (MOS) for each clean utterance. In the dissertation, these scores are used as a synthesis-quality monitoring measure rather than as a direct behavioural naturalness experiment.

The retained stage is intentionally narrow: it contains the NISQA-TTS sentence-level scores, the low-score quality-control sample, the speaker-level fine-tuned versus zero-shot paired tests, and the dissertation-facing figure/table outputs.

## Structure

- `01_nisqa_computation/`: runs NISQA-TTS on the clean-stimulus manifest and writes sentence-level predicted MOS.
- `02_quality_control/`: reconstructs the lowest-scoring 20% sample from each open-source cloned condition for listening-based failure screening.
- `03_ft_zs_within_model_paired_t_tests/`: stores the sentence-level NISQA-TTS scores, speaker-level summaries, paired tests, final CSV table, and retained PNG figure.
- `configs/`: fixed NISQA-TTS analysis configuration.
- `environments/`: software environment notes for running NISQA-TTS and the analysis scripts.

Clean audio files are stored in the private Hugging Face dataset documented in `../data_registry/huggingface_datasets.md`. Paths in the NISQA-TTS CSVs are relative to the downloaded dataset root.

The numbered folders are the runnable workflow steps. The unnumbered folders provide configuration and environment information.

## Method Notes

Predicted naturalness was assessed on the clean, post-processed test80 stimuli. Each utterance received a NISQA-TTS predicted MOS on a five-point scale.

The statistical analysis uses speaker-level means as the inferential unit: the 80 utterance-level scores are averaged within each talker and speech condition. Fine-tuned and zero-shot versions of each open-source system are compared with paired-samples t-tests across the ten talkers, followed by Holm correction across the four systems. The human-original test80 utterances are included as a natural-speech reference, and the ElevenLabs condition is included as a standalone cloned-speech reference; neither is part of the fine-tuned versus zero-shot paired tests.

For failure screening, the lowest-scoring 20% of utterances in each open-source cloned condition were auditioned for major synthesis failures such as unusually long pauses and incomplete or truncated sentences. No major failures were identified.

## Workflow

1. Compute sentence-level NISQA-TTS predicted MOS from clean stimuli:

   ```bash
   python 01_nisqa_computation/run_nisqa_tts_on_clean_stimuli.py \
     --dataset-root /path/to/downloaded/tts-intelligibility-stimuli \
     --nisqa-root /path/to/NISQA
   ```

2. Rebuild the quality-control sample:

   ```bash
   python 02_quality_control/select_low_nisqa_items_for_audition.py
   ```

3. Regenerate the speaker-level paired tests, final table, and figure:

   ```bash
   python 03_ft_zs_within_model_paired_t_tests/scripts/analyze_nisqa_naturalness.py
   ```

## Retained Outputs

- `03_ft_zs_within_model_paired_t_tests/analysis_inputs/nisqa_tts_file_scores.csv`: sentence-level predicted MOS for 8,000 clean stimuli.
- `02_quality_control/low_nisqa_quality_check_items.csv`: lowest-scoring 20% sample from each open-source cloned condition, with the reported screening outcome.
- `03_ft_zs_within_model_paired_t_tests/results/speaker_condition_means.csv`: one speaker-level mean per condition and talker.
- `03_ft_zs_within_model_paired_t_tests/results/naturalness_results_table.csv`: dissertation-facing naturalness table.
- `03_ft_zs_within_model_paired_t_tests/results/finetuned_vs_zeroshot_paired_ttests_holm.csv`: paired-samples t-tests with Holm correction across the four open-source systems.
- `03_ft_zs_within_model_paired_t_tests/figures/nisqa_tts_predicted_naturalness_by_condition.png`: retained naturalness figure.
