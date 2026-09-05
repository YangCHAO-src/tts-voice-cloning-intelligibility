# Data Registry

This folder records where large or restricted project assets live and which pipeline stages consume them. It contains access notes and repository links, not private tokens, passwords, raw restricted datasets, or raw participant-level listener data.

## Files

- `aru_dataset_manifest_notes.md`: ARU source-audio access policy and the repository manifest used to reconstruct the working ARU library.
- `huggingface_datasets.md`: private Hugging Face dataset for the final clean/noisy stimuli and SSN waveform.
- `huggingface_checkpoints.md`: private Hugging Face model repository for selected fine-tuned checkpoints and adapters.
- `human_listener_data_notes.md`: retained derived listener-data inputs and restrictions on raw/private listener data.

Use dataset-relative paths and manifest names rather than machine-specific absolute paths wherever possible.
