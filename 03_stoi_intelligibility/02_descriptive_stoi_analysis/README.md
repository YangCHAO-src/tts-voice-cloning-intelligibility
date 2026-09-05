# Descriptive STOI Analysis

This folder contains only the dissertation-facing STOI summaries and figure.

- `analysis_inputs/stoi_scores_4snr.csv`: sentence-level STOI scores produced by `../01_stoi_computation/compute_stoi_scores.py`.
- `scripts/summarize_and_plot_stoi.py`: regenerates the retained CSV summaries and PNG figure from `analysis_inputs/stoi_scores_4snr.csv`.
- `summaries/summary_by_condition_snr.csv`: mean, standard deviation, standard error, and 95% confidence intervals by speech condition and SNR.
- `summaries/stoi_range_by_snr.csv`: lowest mean, highest mean, and range across speech conditions within each SNR.
- `figures/stoi_by_speech_condition_and_snr.png`: STOI by speech condition and SNR.
