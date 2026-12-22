# Talker-Level Correspondence

This folder contains the pooled talker-level correspondence analysis used for the figure comparing human-original and cloned-speech keyword recognition accuracy across talkers.

- `scripts/run_whisper_talker_level_correspondence.R`: reproduces the pooled talker-level summaries and retained figure from the sentence-level Whisper scored CSV.
- `results/talker_level_kcr_pooled.csv`: talker-level keyword recognition accuracy values pooled over the four SNRs.
- `results/talker_correspondence_metrics_pooled.csv`: per-model correspondence metrics.
- `figures/talker_level_correspondence_pooled_by_model.png`: final pooled-by-model figure.

The pooled figure displays human-original and cloned-speech keyword recognition accuracy and annotates each voice-cloning system with r and the fitted slope β.
