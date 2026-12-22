# Fine-Tuned Versus Zero-Shot Paired Tests

This folder contains the WavLM human–clone speaker similarity analysis used for Figure 6 and the corresponding results table.

The input file is `analysis_inputs/wavlm_utterance_similarity_to_human_centroid.csv`. The script averages the 80 sentence-level cosine similarities within each speaker and condition, then compares fine-tuned and zero-shot versions of each open-source system with paired-samples t-tests across the ten speakers. Holm correction is applied across the four within-system comparisons.

The human within-speaker reference and ElevenLabs clone condition are retained as descriptive references and are not included in the fine-tuned versus zero-shot paired tests.

The retained Figure 6 PNG is produced by scripts/plot_final_human_clone_similarity.py from the analysis input CSV. The script accepts the existing condition_id and cosine_similarity_to_human_centroid columns, displays human–clone speaker similarity on the y-axis, and uses the human within-speaker condition as a reference band.

From this directory, regenerate the figure with:

```sh
python scripts/plot_final_human_clone_similarity.py \
  --scores analysis_inputs/wavlm_utterance_similarity_to_human_centroid.csv \
  --out-dir figures --prefix wavlm_human_clone_similarity_by_condition \
  --ylabel "Human–clone speaker similarity (cosine)" --title "" \
  --ylim 0.75 1.005 --condition-mean-ci --human-band-ci-method t \
  --human-band-label "Human within-speaker reference (mean ± 95% CI)"
```
