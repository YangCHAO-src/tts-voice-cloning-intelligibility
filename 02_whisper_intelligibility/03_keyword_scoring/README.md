# Keyword Scoring

`score_whisper_keyword_intelligibility.py` normalizes Whisper text and scores each transcription against the fixed five-keyword answer sheet.

The sentence-level scored output is written to `../05_data_analysis/analysis_inputs/whisper_large_v3_keyword_intelligibility_scored.csv`, because that file is the direct input to the GLMM and talker-level analyses. The keyword-slot-level match file is written to `outputs/whisper_large_v3_keyword_level_matches.csv` for scoring inspection and audit.
