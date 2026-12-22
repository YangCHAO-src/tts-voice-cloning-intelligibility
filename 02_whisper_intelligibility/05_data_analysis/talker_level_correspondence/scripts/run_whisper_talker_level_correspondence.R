#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(patchwork)
  library(readr)
})

# Rebuild the pooled-across-SNR talker-level analysis and figure.

# Locate this script so the analysis can be run from any working directory.
get_script_dir <- function() {
  file_arg <- grep('^--file=', commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg) == 0) return(getwd())
  dirname(normalizePath(sub('^--file=', '', file_arg)))
}

script_dir <- get_script_dir()
stage_root <- normalizePath(file.path(script_dir, '..', '..', '..'), mustWork = FALSE)
input_file <- file.path(stage_root, '05_data_analysis', 'analysis_inputs', 'whisper_large_v3_keyword_intelligibility_scored.csv')
output_dir <- file.path(stage_root, '05_data_analysis', 'talker_level_correspondence', 'results')
plot_dir <- file.path(stage_root, '05_data_analysis', 'talker_level_correspondence', 'figures')

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(plot_dir, recursive = TRUE, showWarnings = FALSE)

set.seed(20260804)
bootstrap_n <- 5000L

required_columns <- c(
  "condition_id", "model", "version", "speaker", "snr_db", "status",
  "canonical_sentence_id", "n_keywords_correct"
)

condition_order <- c(
  "cosyvoice3_finetune",
  "cosyvoice3_zeroshot",
  "fish_audio_finetune",
  "fish_audio_zeroshot",
  "xtts_v2_finetune",
  "xtts_v2_zeroshot",
  "f5_tts_finetune",
  "f5_tts_zeroshot",
  "elevenlabs_clone"
)

condition_label_lookup <- c(
  cosyvoice3_finetune = "Fun-CosyVoice3 fine-tuning",
  cosyvoice3_zeroshot = "Fun-CosyVoice3 zero-shot",
  fish_audio_finetune = "Fish Audio fine-tuning",
  fish_audio_zeroshot = "Fish Audio zero-shot",
  xtts_v2_finetune = "XTTS-v2 fine-tuning",
  xtts_v2_zeroshot = "XTTS-v2 zero-shot",
  f5_tts_finetune = "F5-TTS fine-tuning",
  f5_tts_zeroshot = "F5-TTS zero-shot",
  elevenlabs_clone = "ElevenLabs clone"
)

# Convert internal condition IDs into labels used in the pooled figure.
condition_label <- function(x) {
  out <- unname(condition_label_lookup[x])
  ifelse(is.na(out), x, out)
}

condition_facet_levels <- unname(condition_label_lookup[condition_order])

message("Reading: ", input_file)
dat_raw <- read_csv(input_file, show_col_types = FALSE, guess_max = 100000)

missing_columns <- setdiff(required_columns, names(dat_raw))
if (length(missing_columns) > 0) {
  stop("Input CSV is missing required columns: ", paste(missing_columns, collapse = ", "))
}

dat <- dat_raw %>%
  filter(status == "ok") %>%
  mutate(
    n_keywords_correct = as.integer(n_keywords_correct),
    snr_db = as.integer(snr_db),
    speaker = as.character(speaker),
    condition_id = as.character(condition_id)
  )

if (!"human_original" %in% dat$condition_id) {
  stop("No human_original condition found in the input data.")
}

bad_keyword_counts <- dat %>%
  filter(is.na(n_keywords_correct) | n_keywords_correct < 0L | n_keywords_correct > 5L)
if (nrow(bad_keyword_counts) > 0) {
  stop("Found ", nrow(bad_keyword_counts), " rows with n_keywords_correct outside 0..5.")
}

# Aggregate each condition to one pooled keyword recognition accuracy value per talker.
speaker_kcr_pooled <- dat %>%
  group_by(condition_id, model, version, speaker) %>%
  summarise(
    n_utterances = n(),
    total_keywords = 5L * n(),
    correct_keywords = sum(n_keywords_correct),
    kcr = correct_keywords / total_keywords,
    .groups = "drop"
  )

# Use the human-original talker keyword recognition accuracy as the x-axis reference for every clone condition.
human_pooled <- speaker_kcr_pooled %>%
  filter(condition_id == "human_original") %>%
  select(speaker, human_kcr = kcr)

speaker_order <- human_pooled %>%
  arrange(desc(human_kcr)) %>%
  pull(speaker)

speaker_delta_pooled <- speaker_kcr_pooled %>%
  filter(condition_id != "human_original") %>%
  inner_join(human_pooled, by = "speaker") %>%
  mutate(
    delta = kcr - human_kcr,
    speaker = factor(speaker, levels = speaker_order)
  ) %>%
  arrange(condition_id, desc(human_kcr))

# Return a correlation only when both variables have at least two unique values.
safe_cor <- function(x, y, method = "pearson") {
  if (length(unique(x)) < 2 || length(unique(y)) < 2) return(NA_real_)
  suppressWarnings(cor(x, y, method = method))
}

# Return a correlation-test p value, guarding against degenerate vectors.
safe_cor_p <- function(x, y, method = "pearson") {
  if (length(unique(x)) < 2 || length(unique(y)) < 2) return(NA_real_)
  suppressWarnings(cor.test(x, y, method = method, exact = FALSE)$p.value)
}

# Estimate the linear slope of cloned keyword recognition accuracy as a function of human-original keyword recognition accuracy.
safe_lm_slope <- function(y, x) {
  if (length(unique(x)) < 2 || length(unique(y)) < 2) return(NA_real_)
  as.numeric(coef(lm(y ~ x))[2])
}

# Return the p value for the linear slope used in the talker-preservation summary.
safe_lm_p <- function(y, x) {
  if (length(unique(x)) < 2 || length(unique(y)) < 2) return(NA_real_)
  as.numeric(summary(lm(y ~ x))$coefficients[2, 4])
}

# Compare the between-talker keyword recognition accuracy range in cloned speech with the human range.
safe_range_ratio <- function(synth, human) {
  human_range <- diff(range(human))
  synth_range <- diff(range(synth))
  if (!is.finite(human_range) || human_range == 0) return(NA_real_)
  synth_range / human_range
}

# Compare the between-talker keyword recognition accuracy standard deviation in cloned speech with the human standard deviation.
safe_sd_ratio <- function(synth, human) {
  human_sd <- sd(human)
  synth_sd <- sd(synth)
  if (!is.finite(human_sd) || human_sd == 0) return(NA_real_)
  synth_sd / human_sd
}

# Bootstrap a confidence interval over the ten matched talkers.
bootstrap_ci <- function(human, synth, stat_fun, n_boot = bootstrap_n) {
  n <- length(human)
  vals <- replicate(n_boot, {
    idx <- sample.int(n, size = n, replace = TRUE)
    stat_fun(human[idx], synth[idx])
  })
  vals <- vals[is.finite(vals)]
  if (length(vals) < 100) {
    return(c(NA_real_, NA_real_))
  }
  as.numeric(quantile(vals, probs = c(0.025, 0.975), na.rm = TRUE, names = FALSE))
}

# Assign a compact descriptive label to the talker-level preservation pattern.
pattern_label <- function(spearman, slope, range_ratio) {
  if (is.na(spearman) || is.na(slope)) return("unclassified")
  if (spearman < -0.3 || slope < 0) return("reversal")
  if (abs(spearman) < 0.3 || abs(slope) < 0.1) return("neutralisation / weak preservation")
  if (slope < 0.9 || (!is.na(range_ratio) && range_ratio < 0.9)) return("preservation + attenuation")
  "preservation"
}

# Compute all retained talker-level metrics for one cloned condition.
metric_one <- function(df) {
  human <- df$human_kcr
  synth <- df$kcr
  delta <- df$delta

  pearson <- safe_cor(human, synth, "pearson")
  spearman <- safe_cor(human, synth, "spearman")
  slope <- safe_lm_slope(synth, human)
  intercept <- as.numeric(coef(lm(synth ~ human))[1])
  range_ratio <- safe_range_ratio(synth, human)
  sd_ratio <- safe_sd_ratio(synth, human)
  delta_slope <- safe_lm_slope(delta, human)
  delta_cor <- safe_cor(human, delta, "pearson")

  ci_pearson <- bootstrap_ci(human, synth, function(h, s) safe_cor(h, s, "pearson"))
  ci_spearman <- bootstrap_ci(human, synth, function(h, s) safe_cor(h, s, "spearman"))
  ci_slope <- bootstrap_ci(human, synth, function(h, s) safe_lm_slope(s, h))
  ci_range <- bootstrap_ci(human, synth, function(h, s) safe_range_ratio(s, h))
  ci_delta_slope <- bootstrap_ci(human, synth, function(h, s) safe_lm_slope(s - h, h))
  ci_mean_delta <- bootstrap_ci(human, synth, function(h, s) mean(s - h))

  tibble(
    n_speakers = length(unique(df$speaker)),
    human_mean_kcr = mean(human),
    synthetic_mean_kcr = mean(synth),
    mean_delta = mean(delta),
    mean_delta_ci_lwr = ci_mean_delta[1],
    mean_delta_ci_upr = ci_mean_delta[2],
    pearson = pearson,
    pearson_p = safe_cor_p(human, synth, "pearson"),
    pearson_ci_lwr = ci_pearson[1],
    pearson_ci_upr = ci_pearson[2],
    spearman = spearman,
    spearman_p = safe_cor_p(human, synth, "spearman"),
    spearman_ci_lwr = ci_spearman[1],
    spearman_ci_upr = ci_spearman[2],
    slope = slope,
    slope_p = safe_lm_p(synth, human),
    slope_ci_lwr = ci_slope[1],
    slope_ci_upr = ci_slope[2],
    intercept = intercept,
    range_ratio = range_ratio,
    range_ratio_ci_lwr = ci_range[1],
    range_ratio_ci_upr = ci_range[2],
    sd_ratio = sd_ratio,
    delta_slope = delta_slope,
    delta_slope_p = safe_lm_p(delta, human),
    delta_slope_ci_lwr = ci_delta_slope[1],
    delta_slope_ci_upr = ci_delta_slope[2],
    delta_cor_with_human = delta_cor,
    n_improved_vs_human = sum(delta > 0),
    n_worse_vs_human = sum(delta < 0),
    pattern = pattern_label(spearman, slope, range_ratio)
  )
}

metrics_pooled <- speaker_delta_pooled %>%
  group_by(condition_id, model, version) %>%
  group_modify(~ metric_one(.x)) %>%
  ungroup() %>%
  mutate(condition_id = factor(condition_id, levels = condition_order)) %>%
  arrange(condition_id) %>%
  mutate(condition_id = as.character(condition_id))

write_csv(speaker_kcr_pooled, file.path(output_dir, "talker_level_kcr_pooled.csv"))
write_csv(metrics_pooled, file.path(output_dir, "talker_correspondence_metrics_pooled.csv"))

# Prepare plotting factors after writing the analysis tables, so table outputs
# are not affected by display-only labels or ordering choices.
speaker_delta_pooled_plot <- speaker_delta_pooled %>%
  mutate(
    condition_facet = factor(condition_label(condition_id), levels = condition_facet_levels),
    model_facet = factor(recode(model, "CosyVoice3" = "Fun-CosyVoice3"), levels = c("Fun-CosyVoice3", "Fish Audio", "XTTS-v2", "F5-TTS", "ElevenLabs")),
    version_plot = case_when(
      version == "fine-tuning" ~ "Fine-tuned",
      version == "zero-shot" ~ "Zero-shot",
      TRUE ~ "ElevenLabs"
    ),
    version_plot = factor(version_plot, levels = c("Fine-tuned", "Zero-shot", "ElevenLabs"))
  )

overlay_colors <- c(
  "Fine-tuned" = "#1B9E77",
  "Zero-shot" = "#7570B3",
  "ElevenLabs" = "#666666"
)
overlay_shapes <- c(
  "Fine-tuned" = 16,
  "Zero-shot" = 17,
  "ElevenLabs" = 15
)
overlay_linetypes <- c(
  "Fine-tuned" = "solid",
  "Zero-shot" = "longdash",
  "ElevenLabs" = "solid"
)

# Shared visual style for each model panel in the pooled correspondence figure.
overlay_panel_theme <- theme_bw(base_size = 16) +
  theme(
    strip.background = element_rect(fill = "grey85", color = "grey35", linewidth = 0.6),
    strip.text = element_text(size = 16.5, color = "#222222"),
    panel.grid.major = element_line(color = "grey90", linewidth = 0.45),
    panel.grid.minor = element_line(color = "grey94", linewidth = 0.35),
    axis.text = element_text(size = 14, color = "#555555"),
    axis.title = element_text(size = 18, color = "#222222"),
    legend.position = "none",
    plot.margin = margin(3, 4, 3, 4)
  )

annotation_data <- metrics_pooled %>%
  mutate(
    model_plot = recode(model, "CosyVoice3" = "Fun-CosyVoice3"),
    version_plot = case_when(version == "zero-shot" ~ "Zero-shot",
                             version == "fine-tuning" ~ "Fine-tuned",
                             TRUE ~ "ElevenLabs"),
    label = paste0(version_plot, ": r = ", sprintf("%.2f", pearson),
                   ", β = ", sprintf("%.2f", slope)),
    x = 0.885,
    y = if_else(version_plot == "Zero-shot", 0.437, 0.382)
  )

# Draw one panel comparing cloned-speech talker keyword recognition accuracy with human-original talker keyword recognition accuracy.
plot_preservation_model_panel <- function(model_name, show_y_title = FALSE, show_y_text = FALSE, show_x_title = FALSE) {
  panel_data <- speaker_delta_pooled_plot %>%
    filter(model_facet == model_name)

  ggplot(panel_data, aes(x = human_kcr, y = kcr, color = version_plot, shape = version_plot)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey50", linewidth = 0.65) +
    geom_smooth(aes(group = version_plot, linetype = version_plot), method = "lm", se = FALSE, linewidth = 0.95) +
    geom_point(size = 2.65, alpha = 0.92) +
    geom_text(data = annotation_data %>% filter(model_plot == model_name),
              aes(x = x, y = y, label = label, color = version_plot),
              inherit.aes = FALSE, hjust = 1, vjust = 0.5, size = 5,
              show.legend = FALSE) +
    coord_cartesian(xlim = c(0.35, 0.9), ylim = c(0.35, 0.9)) +
    scale_x_continuous(breaks = seq(0.4, 0.9, by = 0.1)) +
    scale_y_continuous(breaks = seq(0.4, 0.9, by = 0.1)) +
    scale_color_manual(values = overlay_colors, drop = FALSE) +
    scale_shape_manual(values = overlay_shapes, drop = FALSE) +
    scale_linetype_manual(values = overlay_linetypes, drop = FALSE) +
    labs(
      title = model_name,
      x = if (show_x_title) "Human-original keyword\nrecognition accuracy" else NULL,
      y = if (show_y_title) "Cloned-speech keyword\nrecognition accuracy" else NULL
    ) +
    overlay_panel_theme +
    theme(
      plot.title = element_text(
        size = 16.5,
        hjust = 0.5,
        margin = margin(b = 5),
        color = "#222222"
      ),
      axis.text.y = if (show_y_text) element_text(size = 14, color = "#555555") else element_blank(),
      axis.ticks.y = if (show_y_text) element_line(color = "#555555") else element_blank()
    )
}

# Build a panel-style legend so the exported figure has a stable 2-by-3 layout.
legend_data <- tibble(
  version_plot = factor(c("Fine-tuned", "Zero-shot", "ElevenLabs"), levels = names(overlay_colors)),
  x = c(0.18, 0.18, 0.18),
  y = c(0.68, 0.50, 0.32),
  label = c("Fine-tuned", "Zero-shot", "ElevenLabs")
)

legend_panel <- ggplot(legend_data, aes(x = x, y = y, color = version_plot, shape = version_plot, linetype = version_plot)) +
  annotate("rect", xmin = -Inf, xmax = Inf, ymin = 0.88, ymax = Inf, fill = "grey85", color = "grey35", linewidth = 0.6) +
  annotate("text", x = 0.5, y = 0.94, label = "Legend", size = 6.1, color = "#222222") +
  geom_segment(aes(x = x, xend = x + 0.16, y = y, yend = y), linewidth = 1.15) +
  geom_point(aes(x = x + 0.08), size = 3.5, alpha = 0.92) +
  geom_text(aes(x = x + 0.22, label = label), hjust = 0, size = 5.6, color = "#222222") +
  scale_color_manual(values = overlay_colors, drop = FALSE) +
  scale_shape_manual(values = overlay_shapes, drop = FALSE) +
  scale_linetype_manual(values = overlay_linetypes, drop = FALSE) +
  coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), clip = "off") +
  theme_bw(base_size = 16) +
  theme(
    panel.grid = element_blank(),
    axis.title = element_blank(),
    axis.text = element_blank(),
    axis.ticks = element_blank(),
    legend.position = "none",
    plot.margin = margin(3, 4, 3, 4)
  )

p_preservation_overlay <- (
  plot_preservation_model_panel("Fun-CosyVoice3", show_y_title = TRUE, show_y_text = TRUE) |
    plot_preservation_model_panel("Fish Audio") |
    plot_preservation_model_panel("XTTS-v2")
) / (
  plot_preservation_model_panel("F5-TTS", show_y_title = TRUE, show_y_text = TRUE, show_x_title = TRUE) |
    plot_preservation_model_panel("ElevenLabs", show_x_title = TRUE) |
    legend_panel
)

ggsave(file.path(plot_dir, "talker_level_correspondence_pooled_by_model.png"), p_preservation_overlay, width = 13.2, height = 9, dpi = 300)

message("Done. Outputs written to: ", output_dir)
