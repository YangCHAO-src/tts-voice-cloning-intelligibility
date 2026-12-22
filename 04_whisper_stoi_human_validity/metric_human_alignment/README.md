# Metric-Human Alignment

This folder contains the validity analysis. The analysis asks whether objective intelligibility scores preserve talker-level differences in human-listener keyword correctness for the two shared speech conditions.

## Inputs

- `analysis_inputs/talker_level_objective_human_scores.csv`: one row per speaker, shared condition, and objective metric. Scores are averaged across -6, -3, 0, and +3 dB SNR.
- `analysis_inputs/whisper_absolute_agreement_by_snr.csv`: raw SNR-level Whisper and human-listener keyword recognition accuracy values retained for transparency.
- `analysis_inputs/whisper_absolute_agreement_summary_inputs.csv`: condition-level Whisper GLMM equal-SNR estimates and human-listener values used for the same-scale absolute-agreement check.

## Script

- `scripts/analyze_whisper_stoi_human_validity.py`: recomputes talker-level Pearson correlations, simple regression R-squared values, the Whisper GLMM equal-SNR absolute-agreement check, and the PNG figure.

## Outputs

- `results/talker_level_alignment_table.csv`: talker-level alignment results. R-squared values are from simple talker-level regressions with human-listener keyword recognition accuracy as the predictor and the objective score as the response.
- `results/whisper_absolute_agreement_check.csv`: the supplementary same-scale check for Whisper keyword recognition accuracy. It is not computed for STOI because STOI is not on the keyword recognition accuracy scale.
- In that CSV, signed difference columns ending in `_percent` equal 100 times the difference between the two accuracy proportions.
- `figures/talker_level_objective_human_alignment.png`: a four-panel scatterplot showing the two shared conditions and the two objective metrics.
