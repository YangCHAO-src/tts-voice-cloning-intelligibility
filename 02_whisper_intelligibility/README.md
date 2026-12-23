# Whisper Keyword Intelligibility

This stage contains the Whisper-based keyword-intelligibility workflow for the final four-SNR noisy stimuli. Whisper large-v3 is used as an ASR-based intelligibility proxy: each transcription is scored against the fixed five-keyword answer sheet, producing sentence-level keyword recognition accuracy (keyword recognition accuracy).

This stage follows this workflow: build the noisy-stimulus manifest, transcribe the 32,000 noisy utterances, score the fixed keywords, audit the scoring output, and run the analyses.

## Structure

- `01_manifest_preparation/`: builds the 32,000-row Whisper input manifest for the noisy four-SNR stimulus set.
- `02_asr_transcription/`: runs deterministic Whisper large-v3 transcription over the manifest rows.
- `03_keyword_scoring/`: converts raw Whisper text into five-keyword sentence-level keyword recognition accuracy scores and keyword-level match decisions.
- `04_scoring_audit/`: audits row counts, design balance, normalization, keyword-slot consistency, and scoring-rule outputs.
- `05_data_analysis/`: stores analysis inputs, descriptive figures, binomial GLMMs, and talker-level correspondence outputs.
- `configs/`: fixed Whisper decoding and keyword-scoring configuration.
- `environments/`: Python and R environment records.

Noisy audio files are stored in the Hugging Face dataset documented in `../data_registry/huggingface_datasets.md`. Audio paths in this stage are relative to the downloaded dataset root.

The numbered folders are the runnable workflow steps. The unnumbered folders provide configuration and environment information.

## Method Notes

The final run used OpenAI Whisper large-v3 to transcribe all 32,000 noisy stimuli from the 10-condition, 10-talker, 80-sentence, 4-SNR design. Decoding was deterministic and independent across files: English transcription, temperature 0, beam size 5, no previous-text conditioning, no VAD, and no no-speech threshold. The final run used CUDA FP16.

Keyword scoring uses a fixed five-keyword answer sheet for each of the 80 sentences. The keyword lists and Whisper outputs are lowercased and normalized for punctuation, hyphens, apostrophes, and whitespace before matching. Exact lexical matches and regular `-s`, `-ed`, and `-ing` variants are accepted, whereas lexical substitutions, synonyms, homophones, and partial compound-word matches are scored as incorrect.

Manual review of a stratified sample of 800 transcriptions, corresponding to 4,000 keyword slots, identified one previously uncovered pattern occurring five times: two adjacent target keywords were merged into a single token, such as `light weight` transcribed as `lightweight`. An additional scoring rule therefore counts both keywords as correct when they are fully preserved in the merged form. The primary sentence-level response is `n_keywords_correct` out of 5, with `keyword_correct_rate = n_keywords_correct / 5`.

The final scoring audit reads the raw transcriptions, sentence-level scored file, and keyword-level match file. It checks all 32,000 utterances and 160,000 keyword slots and writes CSV-only quality-control outputs in `04_scoring_audit/outputs/`. Among correctly scored keywords, 98.3% are exact lexical matches and 1.7% rely on tolerance rules, indicating that scoring is driven overwhelmingly by direct keyword recognition rather than permissive allowances.

Whisper keyword recognition accuracy is treated as an ASR-based intelligibility proxy for scalable comparison across the full stimulus set. Its absolute values should not be interpreted as direct behavioural listener scores.

## Workflow

1. Build the Whisper input manifest from the downloaded noisy-stimulus dataset:

   ```bash
   python 01_manifest_preparation/build_whisper_manifest.py \
     --stimuli-root /path/to/downloaded/voice-cloning-tts-intelligibility-stimuli
   ```

2. Transcribe the noisy stimuli:

   ```bash
   python 02_asr_transcription/run_whisper_transcribe.py \
     --audio-root /path/to/downloaded/voice-cloning-tts-intelligibility-stimuli
   ```

3. Score keyword intelligibility:

   ```bash
   python 03_keyword_scoring/score_whisper_keyword_intelligibility.py
   ```

4. Audit transcription, normalization, and keyword-level scoring outputs:

   ```bash
   python 04_scoring_audit/audit_whisper_keyword_scoring.py
   ```

5. Rebuild descriptive figures, GLMM tables, and talker-level correspondence outputs:

   ```bash
   python 05_data_analysis/descriptive_intelligibility/scripts/plot_whisper_keyword_intelligibility.py
   Rscript 05_data_analysis/descriptive_intelligibility/scripts/plot_whisper_model_descriptive_intelligibility_4panel.R
   Rscript 05_data_analysis/glmm/scripts/run_whisper_glmm_intelligibility.R
   Rscript 05_data_analysis/glmm/scripts/run_whisper_equal_snr_glmm_contrasts.R
   Rscript 05_data_analysis/glmm/scripts/make_whisper_glmm_final_tables.R
   Rscript 05_data_analysis/talker_level_correspondence/scripts/run_whisper_talker_level_correspondence.R
   ```

## Retained Outputs

- `01_manifest_preparation/whisper_input_manifest_32000.csv`: the 32,000-row noisy-stimulus manifest used for transcription.
- `05_data_analysis/analysis_inputs/whisper_large_v3_transcriptions_32000.csv`: raw Whisper transcription output for all noisy stimuli.
- `05_data_analysis/analysis_inputs/whisper_large_v3_keyword_intelligibility_scored.csv`: sentence-level keyword scores used by the GLMM and talker-level analyses, including `asr_normalized`.
- `03_keyword_scoring/outputs/whisper_large_v3_keyword_level_matches.csv`: keyword-slot-level match decisions for all 160,000 keyword slots.
- `04_scoring_audit/outputs/`: scoring audit checks, match-type summaries, and the stratified 800-utterance review sample.
- `05_data_analysis/descriptive_intelligibility/summaries/`: condition/SNR and condition/speaker/SNR summary CSVs.
- `05_data_analysis/descriptive_intelligibility/figures/`: descriptive keyword recognition accuracy-by-SNR plots and heatmaps.
- `05_data_analysis/glmm/results/glmm_outputs/`: core GLMM outputs.
- `05_data_analysis/glmm/results/tables/`: final CSV tables for RQ1 and RQ2a.
- `05_data_analysis/talker_level_correspondence/`: pooled talker-level summaries and figure.

Repository-facing names use neutral analysis labels such as `keyword_intelligibility`, `keyword_correct_rate`, and `talker_level_correspondence`.
