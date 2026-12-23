# NISQA-TTS Computation

`run_nisqa_tts_on_clean_stimuli.py` runs NISQA-TTS over the final clean-stimulus manifest. It creates a temporary NISQA input CSV, calls the local NISQA `run_predict.py` entry point in `predict_csv` mode, and joins the resulting predicted MOS values back to the clean-stimulus metadata.

Example:

```bash
python run_nisqa_tts_on_clean_stimuli.py \
  --dataset-root /path/to/downloaded/voice-cloning-tts-intelligibility-stimuli \
  --nisqa-root /path/to/NISQA \
  --pretrained-model weights/nisqa_tts.tar \
  --batch-size 32 \
  --num-workers 0
```

The default output is `../03_ft_zs_within_model_paired_t_tests/analysis_inputs/nisqa_tts_file_scores.csv`.
