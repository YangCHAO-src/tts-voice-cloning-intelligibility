# WavLM Similarity Computation

This folder contains the script used to compute sentence-level human–clone speaker similarity for clean stimuli.

The script uses `microsoft/wavlm-base-plus-sv` to extract one x-vector embedding per utterance. For each talker, the 80 human-original test sentences define the same-speaker centroid. Each cloned utterance is then compared with that centroid using cosine similarity.

The horizontal human reference in the similarity figure comes from the 120 additional human utterances listed in `human_reference_120_manifest.csv`. These audio files are not redistributed here; use the ARU library prepared by `01_voice_cloning_stimuli_preparation/`.

Default outputs are written to `outputs/`, while the analysis-ready sentence-level score table is written directly to `../02_ft_zs_within_model_paired_t_tests/analysis_inputs/`.
