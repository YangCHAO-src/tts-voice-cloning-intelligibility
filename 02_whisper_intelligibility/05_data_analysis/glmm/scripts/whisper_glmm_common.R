# Common utilities for the Whisper keyword-intelligibility GLMM scripts.
#
# The two GLMM scripts use the same input file, response coding, convergence
# diagnostics, and fallback logic. Keeping those shared pieces here avoids
# having two diverging copies of the same modelling code.

# Convert a GLMM script directory into the root of 02_whisper_intelligibility.
get_stage_root <- function(script_dir) {
  normalizePath(file.path(script_dir, '..', '..', '..'), mustWork = FALSE)
}

# Read the sentence-level Whisper KCR CSV and prepare the variables used by lme4.
load_whisper_scored_data <- function(input_file) {
  required_columns <- c(
    "condition_id", "model", "version", "speaker", "snr_db", "status",
    "canonical_sentence_id", "n_keywords_correct"
  )

  message("Reading: ", input_file)
  dat_raw <- readr::read_csv(input_file, show_col_types = FALSE, guess_max = 100000)

  missing_columns <- setdiff(required_columns, names(dat_raw))
  if (length(missing_columns) > 0) {
    stop("Input CSV is missing required columns: ", paste(missing_columns, collapse = ", "))
  }

  # The binomial response is stored as a two-column success/failure matrix:
  # correct target keywords and incorrect target keywords out of five slots.
  dat <- dat_raw %>%
    dplyr::filter(status == "ok") %>%
    dplyr::mutate(
      n_keywords_correct = as.integer(n_keywords_correct),
      n_keywords_incorrect = 5L - n_keywords_correct,
      snr_f = factor(snr_db, levels = c(-6, -3, 0, 3)),
      condition_id = factor(condition_id),
      speaker = factor(speaker),
      canonical_sentence_id = factor(canonical_sentence_id),
      model = factor(model),
      version = factor(version)
    )

  if (!"human_original" %in% levels(dat$condition_id)) {
    stop("condition_id does not contain the required reference level: human_original")
  }
  dat <- dat %>%
    dplyr::mutate(condition_id = stats::relevel(condition_id, ref = "human_original"))

  bad_keyword_counts <- dat %>%
    dplyr::filter(is.na(n_keywords_correct) | n_keywords_correct < 0L | n_keywords_correct > 5L)
  if (nrow(bad_keyword_counts) > 0) {
    stop("Found ", nrow(bad_keyword_counts), " rows with n_keywords_correct outside 0..5.")
  }

  bad_snr <- dat %>% dplyr::filter(is.na(snr_f))
  if (nrow(bad_snr) > 0) {
    stop("Found ", nrow(bad_snr), " rows with snr_db outside expected values: -6, -3, 0, 3.")
  }

  list(raw = dat_raw, scored = dat)
}

# Write a small data-check file that documents the design read by the GLMM.
write_data_checks <- function(dat_raw, dat, input_file, output_dir) {
  input_relpath <- paste(
    "02_whisper_intelligibility", "05_data_analysis",
    "analysis_inputs", basename(input_file), sep = "/"
  )
  data_checks <- tibble::tibble(
    metric = c(
      "input_file",
      "n_rows_raw",
      "n_rows_status_ok",
      "n_conditions",
      "n_models",
      "n_versions",
      "n_speakers",
      "n_sentences",
      "snr_levels"
    ),
    value = c(
      input_relpath,
      as.character(nrow(dat_raw)),
      as.character(nrow(dat)),
      as.character(nlevels(dat$condition_id)),
      as.character(nlevels(dat$model)),
      as.character(nlevels(dat$version)),
      as.character(nlevels(dat$speaker)),
      as.character(nlevels(dat$canonical_sentence_id)),
      paste(levels(dat$snr_f), collapse = ", ")
    )
  )
  readr::write_csv(data_checks, file.path(output_dir, "data_checks.csv"))
}

# Build report-facing condition labels used by the equal-SNR summary outputs.
make_condition_lookup <- function(dat) {
  dat %>%
    dplyr::distinct(condition_id, model, version) %>%
    dplyr::mutate(
      condition_id = as.character(condition_id),
      speech_condition = dplyr::case_when(
        condition_id == "human_original" ~ "Human original",
        model == "ElevenLabs" ~ "ElevenLabs clone",
        TRUE ~ paste(model, version)
      )
    )
}

# Collapse warnings or convergence messages into a single diagnostics cell.
collapse_messages <- function(x) {
  x <- x[!is.na(x) & nzchar(x)]
  if (length(x) == 0) "" else paste(unique(x), collapse = " | ")
}

# Extract optimizer and lme4 convergence messages from a fitted glmer object.
extract_convergence_messages <- function(fit) {
  messages <- character()
  optinfo <- fit@optinfo
  opt_code <- optinfo$conv$opt
  if (!is.null(opt_code) && !is.na(opt_code) && opt_code != 0) {
    messages <- c(messages, paste0("optimizer convergence code: ", opt_code))
  }
  lme4_messages <- optinfo$conv$lme4$messages
  if (!is.null(lme4_messages)) {
    messages <- c(messages, unlist(lme4_messages, use.names = FALSE))
  }
  messages
}

# Calculate a Pearson overdispersion check for a fitted binomial GLMM.
overdispersion <- function(fit) {
  rdf <- stats::df.residual(fit)
  pearson_chisq <- sum(stats::residuals(fit, type = "pearson")^2)
  ratio <- pearson_chisq / rdf
  p_value <- stats::pchisq(pearson_chisq, df = rdf, lower.tail = FALSE)
  list(ratio = ratio, pearson_chisq = pearson_chisq, rdf = rdf, p_value = p_value)
}

# Fit one binomial GLMM while capturing warnings as structured diagnostics.
fit_glmer <- function(model_name, formula, data) {
  captured_warnings <- character()
  started_at <- Sys.time()
  fit <- tryCatch(
    withCallingHandlers(
      lme4::glmer(
        formula = formula,
        data = data,
        family = stats::binomial(link = "logit"),
        control = lme4::glmerControl(
          optimizer = "bobyqa",
          optCtrl = list(maxfun = 2e5),
          calc.derivs = TRUE
        )
      ),
      warning = function(w) {
        captured_warnings <<- c(captured_warnings, conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    ),
    error = function(e) e
  )
  elapsed_sec <- as.numeric(difftime(Sys.time(), started_at, units = "secs"))

  if (inherits(fit, "error")) {
    return(list(
      name = model_name,
      formula = formula,
      fit = NULL,
      warnings = captured_warnings,
      error = conditionMessage(fit),
      elapsed_sec = elapsed_sec
    ))
  }

  list(
    name = model_name,
    formula = formula,
    fit = fit,
    warnings = captured_warnings,
    error = "",
    elapsed_sec = elapsed_sec
  )
}

# Decide whether the fitted model should fall back to a simpler random structure.
model_has_problem <- function(result) {
  if (is.null(result$fit)) {
    return(TRUE)
  }
  conv_messages <- extract_convergence_messages(result$fit)
  singular <- lme4::isSingular(result$fit, tol = 1e-4)
  convergence_warning <- any(grepl(
    "failed to converge|unable to evaluate scaled gradient|degenerate|Hessian|convergence",
    c(result$warnings, conv_messages),
    ignore.case = TRUE
  ))
  singular || length(conv_messages) > 0 || convergence_warning
}

# Convert a fitted or failed GLMM attempt into one row of model diagnostics.
diagnostic_row <- function(analysis, result, selected = FALSE) {
  if (is.null(result$fit)) {
    return(tibble::tibble(
      analysis = analysis,
      model_name = result$name,
      selected = selected,
      formula = paste(deparse(result$formula), collapse = " "),
      n_obs = NA_integer_,
      n_speakers = NA_integer_,
      n_sentences = NA_integer_,
      is_singular = NA,
      convergence_messages = "",
      warning_messages = collapse_messages(result$warnings),
      error_message = result$error,
      overdispersion_ratio = NA_real_,
      overdispersion_p = NA_real_,
      AIC = NA_real_,
      BIC = NA_real_,
      logLik = NA_real_,
      elapsed_sec = result$elapsed_sec
    ))
  }

  od <- overdispersion(result$fit)
  tibble::tibble(
    analysis = analysis,
    model_name = result$name,
    selected = selected,
    formula = paste(deparse(stats::formula(result$fit)), collapse = " "),
    n_obs = stats::nobs(result$fit),
    n_speakers = nlevels(result$fit@frame$speaker),
    n_sentences = if ("canonical_sentence_id" %in% names(result$fit@frame)) {
      nlevels(result$fit@frame$canonical_sentence_id)
    } else {
      NA_integer_
    },
    is_singular = lme4::isSingular(result$fit, tol = 1e-4),
    convergence_messages = collapse_messages(extract_convergence_messages(result$fit)),
    warning_messages = collapse_messages(result$warnings),
    error_message = result$error,
    overdispersion_ratio = od$ratio,
    overdispersion_p = od$p_value,
    AIC = stats::AIC(result$fit),
    BIC = stats::BIC(result$fit),
    logLik = as.numeric(stats::logLik(result$fit)),
    elapsed_sec = result$elapsed_sec
  )
}

# Fit the maximal planned model, then use a simpler sentence-free fallback if needed.
fit_with_fallback <- function(analysis, primary_name, primary_formula, fallback_name, fallback_formula, data) {
  message("Fitting ", primary_name, "...")
  primary <- fit_glmer(primary_name, primary_formula, data)
  diagnostics <- diagnostic_row(analysis, primary, selected = FALSE)

  if (!model_has_problem(primary)) {
    diagnostics$selected[diagnostics$model_name == primary_name] <- TRUE
    return(list(selected = primary, all = list(primary), diagnostics = diagnostics))
  }

  message(primary_name, " had convergence/singularity/error issues. Fitting ", fallback_name, "...")
  fallback <- fit_glmer(fallback_name, fallback_formula, data)
  diagnostics <- dplyr::bind_rows(diagnostics, diagnostic_row(analysis, fallback, selected = FALSE))

  if (is.null(fallback$fit)) {
    stop("Both ", primary_name, " and ", fallback_name, " failed. Fallback error: ", fallback$error)
  }

  diagnostics$selected[diagnostics$model_name == fallback_name] <- TRUE
  list(selected = fallback, all = list(primary, fallback), diagnostics = diagnostics)
}

# Convert a car::Anova table into a regular tibble with the effect name as a column.
fixed_effect_tests_to_tibble <- function(fit) {
  tab <- as.data.frame(car::Anova(fit, type = "II", test.statistic = "Chisq"))
  tab$term <- rownames(tab)
  rownames(tab) <- NULL
  tab %>% dplyr::relocate(term)
}

# Write the full model summary, diagnostics, and session info to a text file.
write_glmm_summary <- function(path, title, selected_result, diagnostics, included_models = NULL) {
  sink(path)
  cat(title, "\n")
  cat("Generated:", format(Sys.time()), "\n\n")
  if (!is.null(included_models)) {
    cat("Included models:", paste(included_models, collapse = ", "), "\n")
  }
  cat("Selected model:", selected_result$name, "\n")
  cat("Formula:\n")
  print(stats::formula(selected_result$fit))
  cat("\nDiagnostics:\n")
  print(diagnostics)
  cat("\nSummary:\n")
  print(summary(selected_result$fit))
  cat("\nSession info:\n")
  print(sessionInfo())
  sink()
}

# Parse the condition name from an emmeans treatment-vs-control contrast label.
parse_treatment_condition <- function(contrast_name) {
  out <- sub("\\s*/\\s*human_original$", "", contrast_name)
  out <- sub("\\s*-\\s*human_original$", "", out)
  trimws(out)
}

# Format p values for final report-ready CSV outputs.
format_p_for_report <- function(p) {
  dplyr::case_when(
    is.na(p) ~ "--",
    p < 0.001 ~ "<.001",
    TRUE ~ sub("^0", "", sprintf("%.3f", p))
  )
}
