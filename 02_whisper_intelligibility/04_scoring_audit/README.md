# Scoring Audit

`audit_whisper_keyword_scoring.py` checks the transcription, sentence-level scoring, and keyword-level match tables produced by the preceding steps.

The audit validates row counts, condition/SNR balance, keyword-slot counts, normalized-text consistency, and scoring summaries. It also retains the 800-transcription stratified manual-review sample used to inspect 4,000 keyword slots across talkers, speech conditions, and SNRs. Retained outputs are written to `outputs/`.
