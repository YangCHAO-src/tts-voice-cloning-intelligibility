# WavLM Speaker Similarity

This stage contains the WavLM target-speaker similarity workflow for the final clean stimuli. The score is the cosine similarity between each evaluated utterance embedding and the same-speaker human-original centroid.

The retained stage is intentionally narrow: it contains the clean-speech WavLM computation script, the sentence-level similarity scores, the speaker-level fine-tuned versus zero-shot paired tests, and the dissertation-facing figure/table outputs.

## Structure

- `01_wavlm_similarity_computation/`: builds the clean-audio manifest, extracts WavLM x-vector embeddings, builds same-speaker human centroids, and writes sentence-level cosine similarities.
- `02_ft_zs_within_model_paired_t_tests/`: stores the sentence-level scores, speaker-level summaries, paired tests, final CSV table, and retained PNG figure.
- `configs/`: fixed WavLM similarity configuration.
- `environments/`: software environment notes for running WavLM and the analysis script.

Clean TTS and human-original test80 audio files are stored in the private Hugging Face dataset documented in `../data_registry/huggingface_datasets.md`. The 120-utterance human within-speaker reference uses the licensed ARU audio library reconstructed by the stimulus-preparation stage; the exact reference list is stored in `01_wavlm_similarity_computation/human_reference_120_manifest.csv`.

The numbered folders are the runnable workflow steps. The unnumbered folders provide configuration and environment information.

## Method Notes

Target-speaker similarity was assessed on the clean, post-processed test80 stimuli. Each utterance was represented by a 512-dimensional WavLM x-vector from `microsoft/wavlm-base-plus-sv`, then L2-normalized before cosine similarity was computed.

For each target talker, the 80 human-original test utterances defined the human centroid. The primary score for each cloned utterance is its cosine similarity to the centroid for the same talker. Higher values indicate stronger target-speaker similarity. The human within-speaker reference was computed from 120 additional human utterances per talker to provide a natural-speech reference for within-speaker variation.

The statistical analysis uses speaker-level means as the inferential unit: the 80 utterance-level scores are averaged within each talker and speech condition. Fine-tuned and zero-shot versions of each open-source system are compared with paired-samples t-tests across the ten talkers, followed by Holm correction across the four systems.

## Workflow

1. Compute sentence-level WavLM similarity from clean stimuli:

   ```bash
   python 01_wavlm_similarity_computation/compute_wavlm_similarity_to_human_centroid.py \
     --clean-root /path/to/downloaded/tts-intelligibility-stimuli/clean \
     --aru-library-root /path/to/ARU_22kHz_by_speaker
   ```

2. Regenerate the speaker-level paired tests, final table, and figure:

   ```bash
   python 02_ft_zs_within_model_paired_t_tests/scripts/analyze_wavlm_speaker_similarity.py
   ```

## Retained Outputs

- `02_ft_zs_within_model_paired_t_tests/analysis_inputs/wavlm_utterance_similarity_to_human_centroid.csv`: sentence-level WavLM cosine similarity scores for the final clean TTS conditions and the human within-speaker reference.
- `02_ft_zs_within_model_paired_t_tests/results/speaker_condition_means.csv`: one speaker-level mean per condition and talker.
- `02_ft_zs_within_model_paired_t_tests/results/similarity_results_table.csv`: dissertation-facing WavLM target-speaker similarity table.
- `02_ft_zs_within_model_paired_t_tests/results/finetuned_vs_zeroshot_paired_ttests_holm.csv`: paired-samples t-tests with Holm correction across the four open-source systems.
- `02_ft_zs_within_model_paired_t_tests/figures/wavlm_target_speaker_similarity_by_condition.png`: retained WavLM similarity figure.
