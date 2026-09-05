# Whisper GLMM

This folder contains the binomial GLMM scripts and retained outputs used for the dissertation inferential analysis of Whisper-estimated keyword intelligibility.

The model input is `../analysis_inputs/whisper_large_v3_keyword_intelligibility_scored.csv`.

- `scripts/run_whisper_glmm_intelligibility.R`: fits the by-SNR all-condition model and the by-SNR fine-tuning versus zero-shot model.
- `scripts/run_whisper_equal_snr_glmm_contrasts.R`: fits equal-SNR contrasts for all-condition human-vs-clone comparisons and open-source fine-tuning versus zero-shot comparisons.
- `scripts/make_whisper_glmm_final_tables.R`: converts retained GLMM outputs into the final CSV tables.
- `scripts/whisper_glmm_common.R`: shared data-loading, validation, model-fitting, fallback, and diagnostics utilities used by the two GLMM fitting scripts.
- `results/glmm_outputs/`: core outputs from the GLMM scripts, including omnibus fixed-effect tests, estimated marginal means, planned contrasts, diagnostics, and model summaries.
- `results/tables/`: final CSV tables prepared for dissertation reporting.
