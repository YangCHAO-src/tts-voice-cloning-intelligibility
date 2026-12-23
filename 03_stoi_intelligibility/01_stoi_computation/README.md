# STOI Computation

`compute_stoi_scores.py` computes classical STOI values for the final four-SNR noisy-stimulus set. For each noisy file, it finds the clean counterpart from the same condition, speaker, and sentence before passing the two waveforms to `pystoi`.

Example:

```bash
python compute_stoi_scores.py \
  --dataset-root /path/to/downloaded/voice-cloning-tts-intelligibility-stimuli \
  --workers 8
```

The default output is `../02_descriptive_stoi_analysis/analysis_inputs/stoi_scores_4snr.csv`.
