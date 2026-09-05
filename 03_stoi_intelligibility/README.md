# STOI Intelligibility

This stage contains the Short-Time Objective Intelligibility (STOI) analysis for the final speech-shaped-noise stimuli. STOI is used here as a descriptive objective intelligibility benchmark on the four SNRs reported in the dissertation.

The retained stage is intentionally narrow: it contains the sentence-level STOI scores, the condition-by-SNR summaries, the SNR range table, and the retained PNG figure.

## Structure

- `01_stoi_computation/`: computes classical STOI values from paired clean/noisy waveform manifests.
- `02_descriptive_stoi_analysis/`: stores the sentence-level STOI scores, descriptive summary CSVs, SNR range table, and retained PNG figure.
- `configs/`: fixed STOI computation and analysis configuration.
- `environments/`: software environment notes for STOI computation and plotting.

Clean and noisy audio files are stored in the private Hugging Face dataset documented in `../data_registry/huggingface_datasets.md`. Paths in the STOI CSVs are relative to the downloaded dataset root.

The numbered folders are the runnable workflow steps. The unnumbered folders provide configuration and environment information.

## Method Notes

STOI is computed between a clean reference signal and a degraded signal; higher values indicate greater predicted intelligibility. Each noisy stimulus is compared with the clean no-noise version from the same speech condition, speaker, and sentence.

The retained analysis uses classical STOI (`extended=False`) at a target sampling rate of 22,050 Hz. The dissertation reports STOI descriptively across the same four SSN SNRs used for the Whisper intelligibility analysis: `-6`, `-3`, `0`, and `+3` dB. The SNR range table reports the highest condition mean minus the lowest condition mean within each SNR.

## Workflow

1. Compute sentence-level STOI scores from the downloaded stimuli:

   ```bash
   python 01_stoi_computation/compute_stoi_scores.py \
     --dataset-root /path/to/downloaded/tts-intelligibility-stimuli \
     --workers 8
   ```

2. Rebuild the retained descriptive summaries and figure:

   ```bash
   python 02_descriptive_stoi_analysis/scripts/summarize_and_plot_stoi.py
   ```

## Retained Outputs

- `02_descriptive_stoi_analysis/analysis_inputs/stoi_scores_4snr.csv`: one STOI score per condition, speaker, sentence, and SNR.
- `02_descriptive_stoi_analysis/summaries/summary_by_condition_snr.csv`: mean STOI and 95% confidence intervals by speech condition and SNR.
- `02_descriptive_stoi_analysis/summaries/stoi_range_by_snr.csv`: lowest mean, highest mean, and range across conditions at each SNR.
- `02_descriptive_stoi_analysis/figures/stoi_by_speech_condition_and_snr.png`: retained STOI line plot.
