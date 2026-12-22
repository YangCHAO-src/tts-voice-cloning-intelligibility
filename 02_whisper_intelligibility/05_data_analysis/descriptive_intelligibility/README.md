# Descriptive Intelligibility

This folder contains the descriptive Whisper keyword recognition accuracy summaries and figures.

- `summaries/`: condition/SNR and condition/speaker/SNR summary CSVs produced by `../../03_keyword_scoring/score_whisper_keyword_intelligibility.py`.
- `figures/`: retained PNG figures for descriptive keyword recognition accuracy trends.
- `scripts/plot_whisper_keyword_intelligibility.py`: plots the all-condition keyword recognition accuracy-by-SNR figure and heatmap.
- `scripts/plot_whisper_model_descriptive_intelligibility_4panel.R`: four-panel open-source-system descriptive figure. Within each SNR, grey lines connect human-original, zero-shot, and fine-tuned means in that order.
