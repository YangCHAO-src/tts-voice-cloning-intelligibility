# Manifest Organization

This package separates shared corpus provenance from model-specific runtime inputs.

## Shared ARU Layer

`global_aru_data_manifests/` is the global ARU corpus and split index. Its main file is `aru_audio_library_manifest.csv`, a 7,200-row manifest with one row per speaker-specific ARU recording. It records the final `train`/`val`/`reference`/`test` split, transcript, a portable `relative_audio_path`, the corresponding official ARU `original_file_name`, duration, sample rate, and channel count.

## Model Packages

Each model package is organized as:

```text
models/<model>/
  README.md
  configs/
  manifests/<speaker>/
    reference/
    train/
    val/
    test/
  scripts/
    generate_<model>_test80_audio.py
    fine_tuning/
```

The files inside `manifests/<speaker>/` are the final inputs used by the corresponding model toolkit. The formats differ because the models read different manifest styles:

- XTTS-v2 uses LJSpeech-style `metadata_train.csv` and `metadata_val.csv`.
- F5-TTS uses headered pipe-delimited `relative_audio_file|text` train/validation CSVs.
- CosyVoice3 uses Kaldi-style `wav.scp`, `text`, `utt2spk`, and `spk2utt` files.
- Fish Audio S2-Pro uses wav/lab training manifests and Fish reference-chunk files.

There is no extra reader-summary layer. Counts and methods are explained in the top-level README and each `models/<model>/README.md`; the manifest files themselves are kept close to the runtime formats.

Zero-shot and fine-tuned test80 generation are not separated into two script
folders. Each model uses one generation entry point, and the selected condition
is controlled by the script mode and the model-specific config/README.

## Reference Reuse

The shared ARU split gives the corpus design. The model folders give the final fine-tuning inputs after model-specific reference reuse. Unused reference-pool utterances were returned to training after each final reference condition was selected:

- XTTS-v2: 10 references used, 30 returned to training, 570 training rows per speaker.
- F5-TTS: 2 references used, 38 returned to training, 578 training rows per speaker.
- CosyVoice3: 7 references used, 33 returned to training, 573 training rows per speaker.
- Fish Audio S2-Pro: 4 references used, 36 returned to training, 576 training rows per speaker.
