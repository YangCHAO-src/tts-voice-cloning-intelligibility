# Fine-Tuned Versus Zero-Shot Paired Tests

This folder contains the WavLM target-speaker similarity analysis used for the dissertation figure and table.

The input file is `analysis_inputs/wavlm_utterance_similarity_to_human_centroid.csv`. The script averages the 80 sentence-level cosine similarities within each speaker and condition, then compares fine-tuned and zero-shot versions of each open-source model with paired-samples t-tests across the ten speakers. Holm correction is applied across the four within-model comparisons.

The human within-speaker reference and ElevenLabs clone condition are retained as descriptive references and are not included in the fine-tuned versus zero-shot paired tests.
