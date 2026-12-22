#!/usr/bin/env Rscript

# Make concise final CSV tables for the two Whisper GLMMs.

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(tidyr)
})

# Locate this script so the table builder can be run from any working directory.
get_script_dir <- function() {
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg) == 0) return(getwd())
  dirname(normalizePath(sub("^--file=", "", file_arg)))
}

script_dir <- get_script_dir()
stage_root <- normalizePath(file.path(script_dir, "..", "..", ".."), mustWork = FALSE)
stats_dir <- file.path(stage_root, "05_data_analysis", "glmm", "results", "glmm_outputs")
out_dir <- file.path(stage_root, "05_data_analysis", "glmm", "results", "tables")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# Read one required GLMM output CSV and stop early if it is missing.
read_required <- function(path) {
  if (!file.exists(path)) {
    stop("Missing required file: ", path)
  }
  readr::read_csv(path, show_col_types = FALSE)
}

# Format p values consistently for report-facing CSV tables.
fmt_p_from_numeric <- function(p) {
  case_when(
    is.na(p) ~ "--",
    p < 0.001 ~ "<.001",
    TRUE ~ sub("^0", "", sprintf("%.3f", p))
  )
}

# Format estimated probabilities to three decimal places.
fmt_prob <- function(x) {
  ifelse(is.na(x), "--", sprintf("%.3f", as.numeric(x)))
}

# Format a probability difference already expressed as 100 times an absolute probability difference.
fmt_pp <- function(x) {
  x <- as.numeric(x)
  ifelse(is.na(x), "--", sprintf("%+.1f%%", x))
}

# Convert a probability-scale difference to an absolute percentage difference for reporting.
fmt_pp_from_prob <- function(x) {
  fmt_pp(100 * as.numeric(x))
}

# Format lower and upper confidence limits expressed as 100 times an absolute probability difference.
fmt_ci_pp <- function(lwr, upr) {
  ifelse(
    is.na(lwr) | is.na(upr),
    "--",
    sprintf("[%+.1f%%, %+.1f%%]", as.numeric(lwr), as.numeric(upr))
  )
}

# Add the plus sign for positive SNR labels in final tables.
fmt_snr <- function(x) {
  x <- as.integer(x)
  ifelse(x > 0, paste0("+", x, " dB"), paste0(x, " dB"))
}

# Recover the synthetic condition name from a treatment-vs-control contrast.
parse_vs_human_condition <- function(x) {
  trimws(sub("\\s*/\\s*human_original$", "", x))
}

# Convert a contrast estimate and significance flag into a compact text result.
result_label <- function(diff_pp, significant, positive_text, negative_text) {
  diff_pp <- as.numeric(diff_pp)
  significant <- as.logical(significant)
  case_when(
    is.na(significant) ~ "--",
    !significant ~ "n.s.",
    diff_pp > 0 ~ positive_text,
    diff_pp < 0 ~ negative_text,
    TRUE ~ "n.s."
  )
}

# Convert condition IDs into display labels for the result tables.
condition_label <- function(x) {
  recode(
    x,
    "human_original" = "Human original",
    "cosyvoice3_finetune" = "Fun-CosyVoice3 fine-tuning",
    "cosyvoice3_zeroshot" = "Fun-CosyVoice3 zero-shot",
    "elevenlabs_clone" = "ElevenLabs clone",
    "f5_tts_finetune" = "F5-TTS fine-tuning",
    "f5_tts_zeroshot" = "F5-TTS zero-shot",
    "fish_audio_finetune" = "Fish Audio fine-tuning",
    "fish_audio_zeroshot" = "Fish Audio zero-shot",
    "xtts_v2_finetune" = "XTTS-v2 fine-tuning",
    "xtts_v2_zeroshot" = "XTTS-v2 zero-shot",
    .default = x
  )
}

term_label_main <- c(
  condition_id = "Speech condition",
  snr_f = "SNR",
  "condition_id:snr_f" = "Speech condition x SNR"
)

term_label_version <- c(
  model = "Voice-cloning system",
  version = "Cloning strategy",
  snr_f = "SNR",
  "model:version" = "Voice-cloning system x cloning strategy",
  "model:snr_f" = "Voice-cloning system x SNR",
  "version:snr_f" = "Cloning strategy x SNR",
  "model:version:snr_f" = "Voice-cloning system x cloning strategy x SNR"
)

# Write one final table CSV to the retained table directory.
write_table_csv <- function(df, stem) {
  names(df)[names(df) == "Model"] <- "Voice-cloning system"
  df <- df %>%
    mutate(across(where(is.character), ~ sub("^CosyVoice3", "Fun-CosyVoice3", .x)))
  readr::write_csv(df, file.path(out_dir, paste0(stem, ".csv")))
}

message("Writing GLMM1 final CSV tables...")
# GLMM1 table 1 reports the omnibus fixed-effect tests for all 10 conditions.
table1 <- read_required(file.path(stats_dir, "main_model_fixed_effect_tests.csv")) %>%
  mutate(
    term_label = unname(term_label_main[term]),
    term_label = if_else(is.na(term_label), term, term_label)
  ) %>%
  transmute(
    Effect = term_label,
    `Chi-square` = sprintf("%.2f", Chisq),
    df = Df,
    p = fmt_p_from_numeric(`Pr(>Chisq)`)
  )
write_table_csv(table1, "glmm1_table1_omnibus_effects")

# GLMM1 table 2 combines SNR-specific EMMs with planned human-vs-clone contrasts.
overall_emm_by_snr <- read_required(file.path(stats_dir, "overall_emmeans_condition_by_snr.csv")) %>%
  mutate(
    snr_f = as.integer(as.character(snr_f)),
    condition_id = as.character(condition_id)
  )

human_emm_by_snr <- overall_emm_by_snr %>%
  filter(condition_id == "human_original") %>%
  transmute(snr_f, human_prob = prob)

synthetic_emm_by_snr <- overall_emm_by_snr %>%
  filter(condition_id != "human_original") %>%
  transmute(snr_f, condition_id, condition_prob = prob)

table2 <- read_required(file.path(stats_dir, "overall_vs_human_by_snr_holm.csv")) %>%
  mutate(
    snr_f = as.integer(as.character(snr_f)),
    condition_id = parse_vs_human_condition(contrast),
    `Synthetic condition` = condition_label(condition_id)
  ) %>%
  left_join(human_emm_by_snr, by = "snr_f") %>%
  left_join(synthetic_emm_by_snr, by = c("snr_f", "condition_id")) %>%
  mutate(
    diff_pp_num = 100 * (condition_prob - human_prob),
    significant = p.value < 0.05
  ) %>%
  transmute(
    SNR = fmt_snr(snr_f),
    `Synthetic condition`,
    `Human EMM (prob.)` = fmt_prob(human_prob),
    `Synthetic EMM (prob.)` = fmt_prob(condition_prob),
    `Difference vs human (%)` = fmt_pp(diff_pp_num),
    `Holm p` = fmt_p_from_numeric(p.value),
    Result = result_label(
      diff_pp_num,
      significant,
      "synthetic higher",
      "synthetic lower"
    )
  )
write_table_csv(table2, "glmm1_table2_by_snr_vs_human_contrasts")

# GLMM1 table 3 reports equal-SNR predicted accuracy and human-vs-clone contrasts.
overall_equal_emm <- read_required(file.path(stats_dir, "overall_equal_snr_emmeans_condition.csv")) %>%
  mutate(condition_id = as.character(condition_id))

overall_equal_contrasts <- read_required(file.path(stats_dir, "overall_equal_snr_vs_human_holm.csv")) %>%
  select(condition_id, prob_diff, asymp.LCL, asymp.UCL, p.value)

table3 <- overall_equal_emm %>%
  left_join(overall_equal_contrasts, by = "condition_id") %>%
  transmute(
    Rank = rank,
    `Speech condition` = speech_condition,
    `Overall predicted accuracy` = paste0(sprintf("%.1f", accuracy_percent), "%"),
    `95% CI` = sprintf("[%.1f%%, %.1f%%]", ci_lower_percent, ci_upper_percent),
    `Difference vs human (%)` = if_else(condition_id == "human_original", "Reference", fmt_pp_from_prob(prob_diff)),
    `Holm p` = if_else(condition_id == "human_original", "--", fmt_p_from_numeric(p.value))
  )
write_table_csv(table3, "glmm1_table3_equal_snr_vs_human_contrasts")

message("Writing GLMM2 final CSV tables...")
# GLMM2 table 1 reports omnibus tests for system, cloning strategy, SNR, and interactions.
table4 <- read_required(file.path(stats_dir, "version_model_fixed_effect_tests.csv")) %>%
  mutate(
    term_label = unname(term_label_version[term]),
    term_label = if_else(is.na(term_label), term, term_label)
  ) %>%
  transmute(
    Effect = term_label,
    `Chi-square` = sprintf("%.2f", Chisq),
    df = Df,
    p = fmt_p_from_numeric(`Pr(>Chisq)`)
  )
write_table_csv(table4, "glmm2_table1_omnibus_effects")

# GLMM2 table 2 reports SNR-specific fine-tuning versus zero-shot contrasts.
version_emm_by_snr <- read_required(file.path(stats_dir, "version_emmeans_by_model_snr.csv")) %>%
  mutate(
    version = as.character(version),
    model = as.character(model),
    snr_f = as.integer(as.character(snr_f))
  ) %>%
  select(model, snr_f, version, prob) %>%
  tidyr::pivot_wider(names_from = version, values_from = prob, names_repair = "minimal") %>%
  rename(
    prob_zero_shot = `zero-shot`,
    prob_fine_tuning = `fine-tuning`
  )

table5 <- read_required(file.path(stats_dir, "version_finetuning_vs_zeroshot_by_model_snr_holm.csv")) %>%
  mutate(
    model = as.character(model),
    snr_f = as.integer(as.character(snr_f))
  ) %>%
  left_join(version_emm_by_snr, by = c("model", "snr_f")) %>%
  mutate(
    diff_pp_num = 100 * (prob_fine_tuning - prob_zero_shot),
    significant = p.value < 0.05
  ) %>%
  transmute(
    Model = model,
    SNR = fmt_snr(snr_f),
    `Zero-shot EMM (prob.)` = fmt_prob(prob_zero_shot),
    `Fine-tuning EMM (prob.)` = fmt_prob(prob_fine_tuning),
    `FT - ZS (%)` = fmt_pp(diff_pp_num),
    `Holm p` = fmt_p_from_numeric(p.value),
    Result = result_label(
      diff_pp_num,
      significant,
      "fine-tuning higher",
      "fine-tuning lower"
    )
  )
write_table_csv(table5, "glmm2_table2_by_snr_ft_vs_zs_contrasts")

# GLMM2 table 3 reports equal-SNR fine-tuning versus zero-shot contrasts.
version_equal_emm <- read_required(file.path(stats_dir, "version_equal_snr_emmeans_by_model.csv"))
version_equal_contrasts <- read_required(file.path(stats_dir, "version_equal_snr_finetuning_vs_zeroshot_holm.csv"))

zero_shot <- version_equal_emm %>%
  filter(version == "zero-shot") %>%
  transmute(model, prob_zero_shot = prob)

fine_tuning <- version_equal_emm %>%
  filter(version == "fine-tuning") %>%
  transmute(model, prob_fine_tuning = prob)

table6 <- version_equal_contrasts %>%
  left_join(zero_shot, by = "model") %>%
  left_join(fine_tuning, by = "model") %>%
  mutate(
    diff_pp_num = as.numeric(diff_pp),
    significant = as.logical(significant_holm)
  ) %>%
  transmute(
    Model = model,
    Contrast = "Fine-tuning vs zero-shot",
    `Zero-shot EMM (prob.)` = fmt_prob(prob_zero_shot),
    `Fine-tuning EMM (prob.)` = fmt_prob(prob_fine_tuning),
    Difference = fmt_pp(diff_pp_num),
    `95% CI` = fmt_ci_pp(diff_ci_lwr_pp, diff_ci_upr_pp),
    `Holm p` = p_holm_formatted,
    Result = result_label(
      diff_pp_num,
      significant,
      "fine-tuning higher",
      "fine-tuning lower"
    )
  )
write_table_csv(table6, "glmm2_table3_equal_snr_ft_vs_zs_contrasts")

message("Done. Final CSV tables written to: ", out_dir)
