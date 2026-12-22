# Whisper/STOI Human Validity

This stage compares the two objective intelligibility measures with the available human-listener data for the two shared speech conditions: human-original speech and ElevenLabs cloned speech.

This stage contains talker-level input data, regression and R-squared results, a same-scale Whisper absolute-agreement check, and a figure.

## Structure

- `metric_human_alignment/`: rebuilds the talker-level alignment analysis between objective scores and human-listener keyword recognition accuracy.
- `configs/`: fixed analysis configuration for the shared conditions, SNRs, inputs, and retained outputs.
- `environments/`: Python environment notes for reproducing the CSV outputs and PNG figure.

The analysis folder is the runnable analysis step. The unnumbered folders provide configuration and environment information.

## Method Notes

This stage validates the objective intelligibility measures against human-listener data only for the two shared speech conditions: human-original speech and ElevenLabs cloned speech. Scores are first averaged within each talker across the four shared SNRs (`-6`, `-3`, `0`, and `+3` dB). The script then fits simple talker-level regressions separately for each shared speech condition and objective metric. The reported R-squared values quantify how much between-talker variance in human-listener keyword recognition accuracy is preserved by the objective measure.

Whisper keyword recognition accuracy and human-listener keyword recognition accuracy are in the same keyword recognition accuracy units, so the repository also retains a small absolute-agreement check comparing the Whisper GLMM equal-SNR estimate with the human-listener value reported in the human-listener study. STOI is retained for relative talker-level alignment only; its raw values are not interpreted as same-scale keyword recognition accuracy estimates.

Human-listener data source: Adank, P., & Wang, H. (2026). Voice clones are easier to understand in noise than their human originals: The voice cloning intelligibility benefit. The Journal of the Acoustical Society of America, 159(4), 3476-3488. https://doi.org/10.1121/10.0043094

## Workflow

Regenerate the retained table, absolute-agreement check, and figure:

```bash
python metric_human_alignment/scripts/analyze_whisper_stoi_human_validity.py
```

## Retained Outputs

- `metric_human_alignment/analysis_inputs/talker_level_objective_human_scores.csv`: 10 talkers x 2 shared speech conditions x 2 objective metrics, averaged across the four shared SNRs.
- `metric_human_alignment/analysis_inputs/whisper_absolute_agreement_by_snr.csv`: raw SNR-level Whisper and human-listener keyword recognition accuracy values retained for transparency.
- `metric_human_alignment/analysis_inputs/whisper_absolute_agreement_summary_inputs.csv`: condition-level values used for the same-scale absolute-agreement check.
- `metric_human_alignment/results/talker_level_alignment_table.csv`: talker-level regression/R-squared results for Whisper keyword recognition accuracy and STOI against human-listener keyword recognition accuracy.
- `metric_human_alignment/results/whisper_absolute_agreement_check.csv`: pooled same-scale comparison between Whisper GLMM equal-SNR keyword recognition accuracy and human-listener keyword recognition accuracy.
- `metric_human_alignment/figures/talker_level_objective_human_alignment.png`: retained validity figure.

The human-listener values come from the two speech conditions shared with Adank and Wang (2026). Whisper is interpreted as an ASR-based keyword intelligibility proxy, not as a direct substitute for human-listener intelligibility.
