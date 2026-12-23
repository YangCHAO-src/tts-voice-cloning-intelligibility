#!/usr/bin/env Rscript

# Fit the primary Whisper keyword-intelligibility GLMMs.
#
# This script uses sentence-level keyword counts as a binomial response:
# correct target keywords versus incorrect target keywords out of five scored
# keyword slots. It writes the by-SNR estimated marginal means and planned
# contrasts used by the final GLMM tables.

suppressPackageStartupMessages({
  library(car)
  library(dplyr)
  library(emmeans)
  library(lme4)
  library(readr)
  library(tibble)
})

# Locate this script so the analysis can be run from any working directory.
get_this_script_dir <- function() {
  file_arg <- grep('^--file=', commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg) == 0) return(getwd())
  dirname(normalizePath(sub('^--file=', '', file_arg)))
}

script_dir <- get_this_script_dir()
source(file.path(script_dir, "whisper_glmm_common.R"))

stage_root <- get_stage_root(script_dir)
input_file <- file.path(stage_root, "05_data_analysis", "analysis_inputs", "whisper_large_v3_keyword_intelligibility_scored.csv")
output_dir <- file.path(stage_root, "05_data_analysis", "glmm", "results", "glmm_outputs")

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

# Read and validate the scored Whisper data before fitting any models.
loaded <- load_whisper_scored_data(input_file)
dat_raw <- loaded$raw
dat <- loaded$scored
write_data_checks(dat_raw, dat, input_file, output_dir)

# The all-condition model tests human-original speech, four open-source systems
# in fine-tuned and zero-shot forms, and the ElevenLabs commercial clone.
main_formula_m1 <- cbind(n_keywords_correct, n_keywords_incorrect) ~
  condition_id * snr_f + (1 | speaker) + (1 | canonical_sentence_id)
main_formula_m2 <- cbind(n_keywords_correct, n_keywords_incorrect) ~
  condition_id * snr_f + (1 | speaker)

main_models <- fit_with_fallback(
  analysis = "overall_condition",
  primary_name = "M1_condition_snr_speaker_sentence",
  primary_formula = main_formula_m1,
  fallback_name = "M2_condition_snr_speaker_only",
  fallback_formula = main_formula_m2,
  data = dat
)
main_fit <- main_models$selected$fit
message("Selected main model: ", main_models$selected$name)

write_glmm_summary(
  path = file.path(output_dir, "main_model_summary.txt"),
  title = "Whisper ASR intelligibility (Whisper keyword-correct rate) binomial GLMM",
  selected_result = main_models$selected,
  diagnostics = main_models$diagnostics
)

# Save the omnibus fixed-effect tests for the all-condition GLMM.
main_fixed_tests <- fixed_effect_tests_to_tibble(main_fit)
readr::write_csv(main_fixed_tests, file.path(output_dir, "main_model_fixed_effect_tests.csv"))

# Estimate condition means separately at each SNR on the response scale.
emm_main <- emmeans(main_fit, ~ condition_id | snr_f, type = "response")
overall_emmeans <- as.data.frame(emm_main)
readr::write_csv(overall_emmeans, file.path(output_dir, "overall_emmeans_condition_by_snr.csv"))

# Compare each synthetic condition with the matched human-original reference.
human_ref <- which(levels(dat$condition_id) == "human_original")
overall_vs_human <- as.data.frame(
  contrast(emm_main, method = "trt.vs.ctrl", ref = human_ref, adjust = "holm")
)
readr::write_csv(overall_vs_human, file.path(output_dir, "overall_vs_human_by_snr_holm.csv"))

# Keep only open-source systems that have both fine-tuned and zero-shot versions.
version_models <- dat %>%
  filter(model != "Human", version %in% c("fine-tuning", "zero-shot")) %>%
  distinct(model, version) %>%
  count(model, name = "n_versions") %>%
  filter(n_versions == 2L) %>%
  pull(model) %>%
  as.character()

dat_version <- dat %>%
  filter(model %in% version_models, version %in% c("fine-tuning", "zero-shot")) %>%
  mutate(
    model = factor(as.character(model)),
    version = factor(as.character(version), levels = c("zero-shot", "fine-tuning")),
    speaker = factor(as.character(speaker)),
    canonical_sentence_id = factor(as.character(canonical_sentence_id)),
    snr_f = factor(as.character(snr_f), levels = levels(dat$snr_f))
  )

if (nrow(dat_version) == 0) {
  stop("No synthetic models contain both fine-tuning and zero-shot versions.")
}

# The version model tests whether fine-tuning changes Whisper KCR relative to
# zero-shot generation, allowing that effect to vary by model and SNR.
version_formula_m1 <- cbind(n_keywords_correct, n_keywords_incorrect) ~
  model * version * snr_f + (1 | speaker) + (1 | canonical_sentence_id)
version_formula_m2 <- cbind(n_keywords_correct, n_keywords_incorrect) ~
  model * version * snr_f + (1 | speaker)

version_fit_result <- fit_with_fallback(
  analysis = "version_comparison",
  primary_name = "V1_model_version_snr_speaker_sentence",
  primary_formula = version_formula_m1,
  fallback_name = "V2_model_version_snr_speaker_only",
  fallback_formula = version_formula_m2,
  data = dat_version
)
version_fit <- version_fit_result$selected$fit
message("Selected version model: ", version_fit_result$selected$name)

write_glmm_summary(
  path = file.path(output_dir, "version_model_summary.txt"),
  title = "Whisper ASR fine-tuning versus zero-shot binomial GLMM",
  selected_result = version_fit_result$selected,
  diagnostics = version_fit_result$diagnostics,
  included_models = version_models
)

# Save omnibus tests and SNR-specific EMMs for the fine-tuning versus zero-shot model.
version_fixed_tests <- fixed_effect_tests_to_tibble(version_fit)
readr::write_csv(version_fixed_tests, file.path(output_dir, "version_model_fixed_effect_tests.csv"))

emm_version <- emmeans(version_fit, ~ version | model * snr_f, type = "response")
version_emmeans <- as.data.frame(emm_version)
readr::write_csv(version_emmeans, file.path(output_dir, "version_emmeans_by_model_snr.csv"))

version_ft_vs_zs <- as.data.frame(
  contrast(
    emm_version,
    method = list("fine-tuning / zero-shot" = c(-1, 1)),
    adjust = "none"
  )
)
# Adjust the 16 system-by-SNR contrasts as one family.
version_ft_vs_zs$p.value <- p.adjust(version_ft_vs_zs$p.value, method = "holm")
readr::write_csv(version_ft_vs_zs, file.path(output_dir, "version_finetuning_vs_zeroshot_by_model_snr_holm.csv"))

# Combine selected and fallback diagnostics from both GLMM families.
diagnostics <- bind_rows(main_models$diagnostics, version_fit_result$diagnostics)
readr::write_csv(diagnostics, file.path(output_dir, "model_diagnostics.csv"))

message("Done. GLMM outputs written to: ", output_dir)
