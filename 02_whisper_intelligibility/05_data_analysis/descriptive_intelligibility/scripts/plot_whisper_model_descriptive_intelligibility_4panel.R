#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(patchwork)
  library(readr)
  library(tibble)
})

get_script_dir <- function() {
  file_arg <- grep('^--file=', commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg) == 0) return(getwd())
  dirname(normalizePath(sub('^--file=', '', file_arg)))
}
analysis_root <- normalizePath(file.path(get_script_dir(), '..'), mustWork = FALSE)
speaker_summary_file <- file.path(analysis_root, 'summaries', 'summary_by_condition_speaker_snr.csv')
condition_summary_file <- file.path(analysis_root, 'summaries', 'summary_by_condition_snr.csv')
plot_dir <- file.path(analysis_root, 'figures')
output_file <- file.path(plot_dir, 'whisper_large_v3_keyword_intelligibility_descriptive_4_open_source_models.png')

dir.create(plot_dir, recursive = TRUE, showWarnings = FALSE)

snr_levels <- c(-6, -3, 0, 3)
snr_labels <- c("-6", "-3", "0", "+3")

condition_groups <- c(
  human_original = "Human",
  xtts_v2_finetune = "Fine-tuned",
  xtts_v2_zeroshot = "Zero-shot",
  f5_tts_finetune = "Fine-tuned",
  f5_tts_zeroshot = "Zero-shot",
  fish_audio_finetune = "Fine-tuned",
  fish_audio_zeroshot = "Zero-shot",
  cosyvoice3_finetune = "Fine-tuned",
  cosyvoice3_zeroshot = "Zero-shot",
  elevenlabs_clone = "Clone"
)

condition_colors <- c(
  human_original = "#3F3F3F",
  xtts_v2_zeroshot = "#56B4E9",
  xtts_v2_finetune = "#08519C",
  f5_tts_zeroshot = "#FF7F7F",
  f5_tts_finetune = "#B2182B",
  fish_audio_zeroshot = "#66C2A5",
  fish_audio_finetune = "#006D2C",
  cosyvoice3_zeroshot = "#B784D7",
  cosyvoice3_finetune = "#54278F",
  elevenlabs_clone = "#F0A202"
)

condition_shapes <- c(
  human_original = 23,
  xtts_v2_zeroshot = 21,
  xtts_v2_finetune = 22,
  f5_tts_zeroshot = 21,
  f5_tts_finetune = 22,
  fish_audio_zeroshot = 21,
  fish_audio_finetune = 22,
  cosyvoice3_zeroshot = 21,
  cosyvoice3_finetune = 22,
  elevenlabs_clone = 24
)

model_specs <- tribble(
  ~model_slug, ~model_title, ~condition_id, ~condition_group,
  "xtts_v2", "XTTS-v2", "human_original", "Human",
  "xtts_v2", "XTTS-v2", "xtts_v2_zeroshot", "Zero-shot",
  "xtts_v2", "XTTS-v2", "xtts_v2_finetune", "Fine-tuned",
  "f5_tts", "F5-TTS", "human_original", "Human",
  "f5_tts", "F5-TTS", "f5_tts_zeroshot", "Zero-shot",
  "f5_tts", "F5-TTS", "f5_tts_finetune", "Fine-tuned",
  "fish_audio", "Fish Audio", "human_original", "Human",
  "fish_audio", "Fish Audio", "fish_audio_zeroshot", "Zero-shot",
  "fish_audio", "Fish Audio", "fish_audio_finetune", "Fine-tuned",
  "cosyvoice3", "Fun-CosyVoice3", "human_original", "Human",
  "cosyvoice3", "Fun-CosyVoice3", "cosyvoice3_zeroshot", "Zero-shot",
  "cosyvoice3", "Fun-CosyVoice3", "cosyvoice3_finetune", "Fine-tuned"
)

speaker_data <- read_csv(speaker_summary_file, show_col_types = FALSE) %>%
  mutate(
    snr_db = as.integer(snr_db),
    snr_label = factor(snr_db, levels = snr_levels, labels = snr_labels),
    condition_group = unname(condition_groups[condition_id])
  ) %>%
  filter(!is.na(snr_label), !is.na(condition_group))

condition_means <- read_csv(condition_summary_file, show_col_types = FALSE) %>%
  mutate(
    snr_db = as.integer(snr_db),
    snr_label = factor(snr_db, levels = snr_levels, labels = snr_labels),
    condition_group = unname(condition_groups[condition_id])
  ) %>%
  filter(!is.na(snr_label), !is.na(condition_group))

panel_theme <- theme_bw(base_size = 12.5) +
  theme(
    panel.grid.major.x = element_blank(),
    panel.grid.minor = element_blank(),
    axis.text = element_text(color = "black", size = 12),
    axis.title = element_text(size = 14),
    plot.title = element_text(face = "bold", size = 16, hjust = 0.5, margin = margin(b = 5)),
    legend.position = "none",
    plot.margin = margin(4, 5, 4, 5)
  )

plot_model_panel <- function(model_slug, model_title, show_y = FALSE, show_x_title = FALSE) {
  model_conditions <- model_specs %>%
    filter(model_slug == !!model_slug) %>%
    mutate(condition_group = factor(condition_group, levels = unique(condition_group)))

  speaker_plot_data <- speaker_data %>%
    semi_join(model_conditions, by = "condition_id") %>%
    left_join(select(model_conditions, condition_id, condition_group), by = "condition_id", suffix = c("_raw", "")) %>%
    mutate(
      condition_id = factor(condition_id, levels = model_conditions$condition_id),
      condition_group = factor(condition_group, levels = levels(model_conditions$condition_group))
    )

  mean_plot_data <- condition_means %>%
    semi_join(model_conditions, by = "condition_id") %>%
    left_join(select(model_conditions, condition_id, condition_group), by = "condition_id", suffix = c("_raw", "")) %>%
    mutate(
      condition_id = factor(condition_id, levels = model_conditions$condition_id),
      condition_group = factor(condition_group, levels = levels(model_conditions$condition_group))
    )

  # Three dodged groups have centers x - .24, x, and x + .24.
  # Connect each SNR's means in Human -> Zero-shot -> Fine-tuned order.
  link_data <- mean_plot_data %>%
    mutate(
      condition_order = as.integer(condition_group),
      x = as.numeric(snr_label) + c("Human" = -0.24, "Zero-shot" = 0, "Fine-tuned" = 0.24)[as.character(condition_group)]
    ) %>%
    arrange(snr_db, condition_order)
  stopifnot(nrow(link_data) == 12, all(table(link_data$snr_db) == 3))
  link_layer <- geom_path(
    data = link_data,
    aes(x = x, y = mean_keyword_correct_rate, group = snr_label),
    inherit.aes = FALSE, color = "#888888", linewidth = 0.85,
    lineend = "round", show.legend = FALSE
  )

  p <- ggplot(
    speaker_plot_data,
    aes(x = snr_label, y = mean_keyword_correct_rate, fill = condition_id, color = condition_id)
  ) +
    geom_boxplot(
      aes(group = interaction(snr_label, condition_group)),
      width = 0.62,
      alpha = 0.20,
      outlier.shape = NA,
      linewidth = 0.38,
      position = position_dodge(width = 0.72),
      show.legend = FALSE
    ) +
    geom_point(
      aes(group = condition_id),
      shape = 16,
      position = position_jitterdodge(jitter.width = 0.10, jitter.height = 0, dodge.width = 0.72, seed = 20250806),
      alpha = 0.60,
      size = 1.10,
      stroke = 0,
      show.legend = FALSE
    ) +
    link_layer +
    geom_point(
      data = mean_plot_data,
      aes(group = condition_id, color = condition_id, shape = condition_id),
      fill = "white",
      size = 1.95,
      stroke = 0.78,
      position = position_dodge(width = 0.72),
      show.legend = FALSE
    ) +
    scale_fill_manual(values = condition_colors, drop = FALSE) +
    scale_color_manual(values = condition_colors, drop = FALSE) +
    scale_shape_manual(values = condition_shapes, drop = FALSE) +
    scale_y_continuous(
      limits = c(0, 1),
      breaks = seq(0, 1, by = 0.2),
      labels = scales::label_number(accuracy = 0.1),
      expand = expansion(mult = c(0.01, 0.03))
    ) +
    labs(
      title = model_title,
      x = if (show_x_title) "SNR (dB)" else NULL,
      y = if (show_y) "Keyword recognition accuracy" else NULL
    ) +
    coord_cartesian(ylim = c(0, 1), clip = "off") +
    panel_theme

  built_layers <- ggplot_build(p)$data
  line_points <- built_layers[[3]][order(built_layers[[3]]$x), c("x", "y")]
  mean_points <- built_layers[[4]][order(built_layers[[4]]$x), c("x", "y")]
  stopifnot(
    nrow(line_points) == 12,
    nrow(mean_points) == 12,
    max(abs(line_points$x - mean_points$x)) < 1e-10,
    max(abs(line_points$y - mean_points$y)) < 1e-10
  )

  if (!show_y) {
    p <- p +
      theme(
        axis.text.y = element_blank(),
        axis.ticks.y = element_blank()
      )
  }

  p
}

legend_plot <- function() {
  legend_text_size <- 5.0
  legend_marker_size <- 4.7

  condition_key <- tribble(
    ~x, ~y, ~label, ~shape,
    0.18, 0.72, "Human original mean", 23,
    0.54, 0.72, "Zero-shot mean", 21,
    0.18, 0.28, "Fine-tuned mean", 22
  )
  speaker_key <- tibble(
    x = 0.54,
    y = 0.28,
    label = "Talker-level means"
  )

  ggplot() +
    geom_point(
      data = condition_key,
      aes(x = x, y = y, shape = factor(shape)),
      color = "#333333",
      fill = "white",
      size = legend_marker_size,
      stroke = 0.95
    ) +
    geom_text(
      data = condition_key,
      aes(x = x + 0.045, y = y, label = label),
      hjust = 0,
      size = legend_text_size,
      color = "#222222"
    ) +
    geom_point(
      data = speaker_key,
      aes(x = x, y = y),
      shape = 16,
      color = "#6B7280",
      alpha = 0.65,
      size = 3.60
    ) +
    geom_text(
      data = speaker_key,
      aes(x = x + 0.045, y = y, label = label),
      hjust = 0,
      size = legend_text_size,
      color = "#222222"
    ) +
    scale_shape_manual(values = setNames(condition_key$shape, condition_key$shape)) +
    coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), clip = "off") +
    theme_void() +
    theme(
      legend.position = "none",
      plot.margin = margin(0, 4, 0, 4)
    )
}

top_row <- plot_model_panel("xtts_v2", "XTTS-v2", show_y = TRUE) |
  plot_model_panel("f5_tts", "F5-TTS")

bottom_row <- plot_model_panel("fish_audio", "Fish Audio", show_y = TRUE, show_x_title = TRUE) |
  plot_model_panel("cosyvoice3", "Fun-CosyVoice3", show_x_title = TRUE)

combined <- (top_row / bottom_row / legend_plot()) +
  plot_layout(heights = c(1.08, 1.08, 0.25))

ggsave(output_file, combined, width = 10.8, height = 9.6, dpi = 300)
message("Wrote ", output_file)
