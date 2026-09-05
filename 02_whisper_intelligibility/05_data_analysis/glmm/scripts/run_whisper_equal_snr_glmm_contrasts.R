#!/usr/bin/env Rscript

# Fit equal-SNR GLMM contrasts for the Whisper keyword-intelligibility analysis.
#
# The by-SNR GLMM script reports condition effects at each noise level. This
# companion script averages over the four experimental SNRs with equal weights
# on the response scale, producing the overall contrast CSVs used in the final
# GLMM tables.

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

# Read and validate the same sentence-level scored data used by the by-SNR GLMMs.
loaded <- load_whisper_scored_data(input_file)
dat <- loaded$scored
condition_lookup <- make_condition_lookup(dat)

# Fit the all-condition model before computing equal-SNR condition means.
main_formula_m1 <- cbind(n_keywords_correct, n_keywords_incorrect) ~
  condition_id * snr_f + (1 | speaker) + (1 | canonical_sentence_id)
main_formula_m2 <- cbind(n_keywords_correct, n_keywords_incorrect) ~
  condition_id * snr_f + (1 | speaker)

main_models <- fit_with_fallback(
  analysis = "overall_equal_snr_condition",
  primary_name = "M1_condition_snr_speaker_sentence",
  primary_formula = main_formula_m1,
  fallback_name = "M2_condition_snr_speaker_only",
  fallback_formula = main_formula_m2,
  data = dat
)
main_fit <- main_models$selected$fit
message("Selected main model: ", main_models$selected$name)

human_ref <- which(levels(dat$condition_id) == "human_original")

# Regrid to the response scale before averaging so the equal-SNR summaries are
# arithmetic averages of predicted keyword-correct probabilities.
emm_overall <- emmeans(
  main_fit,
  ~ condition_id,
  weights = "equal",
  regrid = "response"
)

overall_emmeans <- as.data.frame(summary(emm_overall, infer = c(TRUE, TRUE))) %>%
  mutate(condition_id = as.character(condition_id)) %>%
  left_join(condition_lookup, by = "condition_id") %>%
  arrange(desc(prob)) %>%
  mutate(
    rank = row_number(),
    accuracy_percent = 100 * prob,
    ci_lower_percent = 100 * asymp.LCL,
    ci_upper_percent = 100 * asymp.UCL
  ) %>%
  select(
    rank, condition_id, speech_condition, model, version,
    prob, SE, df, asymp.LCL, asymp.UCL,
    accuracy_percent, ci_lower_percent, ci_upper_percent
  )

readr::write_csv(
  overall_emmeans,
  file.path(output_dir, "overall_equal_snr_emmeans_condition.csv")
)

# Compare each synthetic condition with human-original speech after equal-SNR averaging.
make_vs_human <- function(adjust_method) {
  contrast_grid <- contrast(
    emm_overall,
    method = "trt.vs.ctrl",
    ref = human_ref
  )
  contrast_df <- as.data.frame(
    summary(contrast_grid, infer = c(TRUE, TRUE), adjust = adjust_method)
  ) %>%
    mutate(
      condition_id = parse_treatment_condition(contrast),
      p_adjust_method = adjust_method
    )

  human_prob <- overall_emmeans$prob[overall_emmeans$condition_id == "human_original"]
  human_ci_lwr <- overall_emmeans$asymp.LCL[overall_emmeans$condition_id == "human_original"]
  human_ci_upr <- overall_emmeans$asymp.UCL[overall_emmeans$condition_id == "human_original"]

  contrast_df %>%
    left_join(
      overall_emmeans %>%
        select(
          condition_id, speech_condition,
          condition_prob = prob,
          condition_ci_lwr = asymp.LCL,
          condition_ci_upr = asymp.UCL
        ),
      by = "condition_id"
    ) %>%
    mutate(
      human_prob = human_prob,
      human_ci_lwr = human_ci_lwr,
      human_ci_upr = human_ci_upr,
      prob_diff = estimate,
      prob_diff_percentage_points = 100 * prob_diff,
      ci_lower_percentage_points = 100 * asymp.LCL,
      ci_upper_percentage_points = 100 * asymp.UCL,
      significant = p.value < 0.05,
      direction = case_when(
        significant & prob_diff > 0 ~ "significantly higher than human",
        significant & prob_diff < 0 ~ "significantly lower than human",
        TRUE ~ "not significantly different from human"
      )
    ) %>%
    arrange(desc(condition_prob)) %>%
    select(
      condition_id, speech_condition,
      human_prob, condition_prob, prob_diff, prob_diff_percentage_points,
      SE, df, asymp.LCL, asymp.UCL,
      ci_lower_percentage_points, ci_upper_percentage_points,
      z.ratio, p.value, p_adjust_method, significant, direction,
      contrast
    )
}

overall_vs_human_holm <- make_vs_human("holm")

readr::write_csv(
  overall_vs_human_holm,
  file.path(output_dir, "overall_equal_snr_vs_human_holm.csv")
)

# Fit the open-source fine-tuning versus zero-shot model for equal-SNR contrasts.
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

version_formula_m1 <- cbind(n_keywords_correct, n_keywords_incorrect) ~
  model * version * snr_f + (1 | speaker) + (1 | canonical_sentence_id)
version_formula_m2 <- cbind(n_keywords_correct, n_keywords_incorrect) ~
  model * version * snr_f + (1 | speaker)

version_fit_result <- fit_with_fallback(
  analysis = "version_equal_snr_comparison",
  primary_name = "V1_model_version_snr_speaker_sentence",
  primary_formula = version_formula_m1,
  fallback_name = "V2_model_version_snr_speaker_only",
  fallback_formula = version_formula_m2,
  data = dat_version
)
version_fit <- version_fit_result$selected$fit
message("Selected version model: ", version_fit_result$selected$name)

# Average the fine-tuned and zero-shot EMMs equally over SNR for each model.
emm_version_equal <- emmeans(
  version_fit,
  ~ version | model,
  weights = "equal",
  regrid = "response"
)

version_equal_emmeans <- as.data.frame(summary(emm_version_equal, infer = c(TRUE, TRUE))) %>%
  mutate(
    version = as.character(version),
    model = as.character(model),
    prob_percent = 100 * prob,
    ci_lwr_percent = 100 * asymp.LCL,
    ci_upr_percent = 100 * asymp.UCL
  )

readr::write_csv(
  version_equal_emmeans,
  file.path(output_dir, "version_equal_snr_emmeans_by_model.csv")
)

# Compute one fine-tuning minus zero-shot contrast per open-source model, then
# apply Holm correction across the four model-level contrasts.
version_equal_contrasts <- as.data.frame(
  summary(
    contrast(
      emm_version_equal,
      method = list("fine-tuning - zero-shot" = c(-1, 1))
    ),
    infer = c(TRUE, TRUE),
    adjust = "none"
  )
) %>%
  mutate(
    model = as.character(model),
    diff_pp = 100 * estimate,
    diff_ci_lwr_pp = 100 * asymp.LCL,
    diff_ci_upr_pp = 100 * asymp.UCL,
    p_raw = p.value,
    p_holm_across_4 = p.adjust(p_raw, method = "holm"),
    p_holm_formatted = format_p_for_report(p_holm_across_4),
    significant_holm = p_holm_across_4 < 0.05,
    direction_holm = case_when(
      significant_holm & diff_pp > 0 ~ "fine-tuning significantly higher than zero-shot",
      significant_holm & diff_pp < 0 ~ "fine-tuning significantly lower than zero-shot",
      TRUE ~ "not significantly different"
    ),
    adjusted_p_method = "Holm across four model-level FT-vs-ZS contrasts",
    contrast_family = "Equal-SNR FT-vs-ZS contrasts across four open-source TTS models"
  ) %>%
  select(
    contrast, model, estimate, SE, df, asymp.LCL, asymp.UCL, z.ratio, p.value,
    diff_pp, diff_ci_lwr_pp, diff_ci_upr_pp,
    p_raw, p_holm_across_4, p_holm_formatted, significant_holm,
    direction_holm, adjusted_p_method, contrast_family
  )

readr::write_csv(
  version_equal_contrasts,
  file.path(output_dir, "version_equal_snr_finetuning_vs_zeroshot_holm.csv")
)

message("Done. Equal-SNR GLMM outputs written to: ", output_dir)
