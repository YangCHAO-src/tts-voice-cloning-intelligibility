# Data Split And Reference Reuse

## Shared Split

- Per speaker: 80 held-out test sentences, 40 reference-pool sentences, 540 base training sentences, and 60 validation sentences.
- The same validation sentence IDs are shared across speakers.

The validation seed belongs to dataset construction. It is separate from the model training and generation seeds reported in `models/<model>/configs/zero_shot.json` and `models/<model>/configs/fine_tuning.json`.

## Final Reference Conditions

Only the final selected reference conditions are retained in the reader-facing manifests:

- XTTS-v2: final condition `ref10_gcl15_20260601`; 10 reference utterances per speaker, selected as the first 10 rows from the 40-sentence reference pool sorted by sentence ID.
- F5-TTS: final condition `ref2_concat`; one concatenated prompt per speaker using `L50S03` and `L50S04`.
- CosyVoice3: final condition `ref7_lt30s`; one concatenated prompt per speaker using `L50S03`, `L50S04`, `L50S07`, `L51S01`, `L52S05`, `L52S08`, and `L53S01`.
- Fish Audio S2-Pro: final condition `refA`; one concatenated prompt per speaker using `L50S03`, `L50S04`, `L50S07`, and `L51S01`.

Earlier reference candidates from the tuning stage are not included in this export package.

## Final Model-Specific Training Sets

After each model's final reference condition was selected, unused reference-pool utterances were returned to that model's fine-tuning training set:

- XTTS-v2: 540 base train + 30 unused reference utterances = 570 rows per speaker.
- F5-TTS: 540 base train + 38 unused reference utterances = 578 rows per speaker.
- CosyVoice3: 540 base train + 33 unused reference utterances = 573 rows per speaker.
- Fish Audio S2-Pro: 540 base train + 36 unused reference utterances = 576 rows per speaker.

Use `models/<model>/manifests/<speaker>/train/` and `models/<model>/manifests/<speaker>/val/` as the authoritative final fine-tuning inputs.

## Audio Policy

This package keeps sentence IDs, transcripts, split assignment, and per-model manifests. It does not redistribute the full ARU source corpus. To reproduce training data, obtain the ARU Speech Corpus through the approved source and reconstruct the file paths from the manifests.
