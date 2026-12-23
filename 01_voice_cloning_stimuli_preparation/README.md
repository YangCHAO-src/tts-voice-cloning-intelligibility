# Voice Cloning TTS Stimuli Reproducibility Package

This stage folder contains the scripts, manifests, and configuration used to generate the clean and noise-mixed TTS stimuli for the ARU voice-cloning study.

The current scope is the stimulus-generation pipeline:

1. ARU corpus manifesting, sentence split, and reference-pool preparation.
2. Zero-shot and fine-tuned generation for four open-source models: XTTS-v2, F5-TTS, CosyVoice3, and Fish Audio S2-Pro.
3. Audio post-processing before noise mixing.
4. Speech-shaped-noise (SSN) mixing for the final noisy stimuli.

Downstream intelligibility, validity, naturalness, similarity, and statistical analyses are intentionally kept out of this first stage and are organized inside their corresponding measurement modules.

## Repository Layout

- `global_aru_data_manifests/`: global ARU data manifests, including the corpus-level audio-library index, split config, reference pool, and held-out test80 list.
- `models/<model>/README.md`: model-specific method notes and manifest-format notes.
- `models/<model>/configs/`: final zero-shot and fine-tuning parameter summaries.
- `models/<model>/manifests/<speaker>/reference/`: final reference or prompt material used by that model for that speaker.
- `models/<model>/manifests/<speaker>/train/`: final model-specific fine-tuning training manifest files.
- `models/<model>/manifests/<speaker>/val/`: final model-specific validation manifest files.
- `models/<model>/manifests/<speaker>/test/`: held-out test80 generation manifests.
- `models/<model>/scripts/`: model-specific data-preparation, training, and generation scripts. Each model uses one model-level `generate_*_test80_audio.py` entry point for both zero-shot and fine-tuned test80 generation, with fine-tuning-side preparation and training scripts under `fine_tuning/`.
- `shared_workflows/prepare_aru_data/`: shared ARU audio preprocessing, split-validation, and audio-library materialization scripts.
- `shared_workflows/postprocess_and_mix_ssn/`: shared cloned-audio post-processing and SSN mixing scripts.
- `environments/`: model-specific and audio-processing Conda environment templates.
- `docs/`: focused notes for data/noise provenance, data split and reference reuse, manifest organization, and model/checkpoint sources.

## Environment Setup

Use the files in `environments/` to create separate environments for each voice-cloning system and for the shared audio preprocessing/noise-mixing scripts. These files are templates rather than exact lockfiles, because CUDA, PyTorch, and upstream TTS package compatibility can differ across local machines and clusters.

## Final Experimental Design

- Speakers: `ID01 ID03 ID04 ID06 ID07 ID08 ID09 ID10 ID11 ID12`.
- Held-out test set: 80 ARU Harvard sentences per speaker.
- Clean stimulus conditions: 8 open-source model conditions (4 models x zero-shot/fine-tuned), ElevenLabs, and human original.
- Noisy stimulus set: each clean condition mixed with SSN at 4 SNR levels (`-6`, `-3`, `0`, `+3` dB).
- Final noisy stimulus count: `10 speakers x 10 conditions x 4 SNRs x 80 sentences = 32,000`.

Machine-readable model settings are stored as `models/<model>/configs/zero_shot.json`
and `models/<model>/configs/fine_tuning.json`. Fish Audio S2-Pro also keeps the native
Fish-Speech/Hydra LoRA YAML required by its training script in `models/fish_audio_s2_pro/configs/`.

## Audio Level Conventions

The scripts measure RMS over each complete digital waveform, including silence.
At their default settings, pre-cloning ARU files target
`10**((70-94)/20) = 0.0630957` RMS (-24 dBFS RMS). Local TTS clean test80
files target `2e-5*10**(65/20) = 0.0355656` RMS (-28.9794 dBFS RMS).
Human-original test80 clean files and complete speech-plus-noise mixtures
target `10**((65-94)/20) = 0.0354813` RMS (-29 dBFS RMS). Peak protection
and PCM16 quantisation can change saved-file levels. For ElevenLabs clean
WAVs, the mixer resamples as needed, removes DC by default, and measures
the resulting speech RMS when setting the noise level. These settings act on
dimensionless WAV samples; acoustic playback calibration is outside this
pipeline. See `shared_workflows/postprocess_and_mix_ssn/README.md` and
`docs/audio_preprocessing_validation.md`.

## Manifest Organization

`global_aru_data_manifests/` is the global ARU corpus and sentence-split index. Its main file, `aru_audio_library_manifest.csv`, records the final split and a portable relative audio path for each of the 7,200 ARU source recordings. This folder provides corpus provenance and the shared split source for the model-specific runtime manifests.

Each model package is self-contained, and the model manifests are speaker-first. For example:

```text
models/f5_tts/manifests/ID01/
  reference/
  train/
  val/
  test/
```

The `models/<model>/manifests/` folders contain the model-runtime inputs for each model and speaker. The README files explain the counts; the CSV/text files supply the inputs needed for reruns.

These manifests are not bundled audio datasets. The repository records the split decisions, sentence IDs, text, model-specific runtime metadata, and relative/path templates, but the ARU source wav files must be obtained or staged separately according to the dataset license. In the reproduction pipeline, the global ARU manifest plus a user-provided ARU audio root are used by the model preparation scripts to materialize the actual runtime data layout expected by each model. After that materialization step, the model-specific manifest files become the train/validation/reference/test inputs consumed by the training and generation scripts.

Unused reference-pool utterances were returned to training for all four
open-source models after each model's final reference condition was selected:
XTTS-v2 has 570 training rows per speaker, F5-TTS 578, CosyVoice3 573, and
Fish Audio S2-Pro 576.

## Data And Audio Policy

The full ARU Speech Corpus source audio is not redistributed wholesale in this repository. Reproduction of data preparation and fine-tuning should use the official ARU dataset source together with the manifests in this stage folder.

The released clean and noisy test80 stimuli are stored as a separate
Hugging Face dataset: [`yang-chao/voice-cloning-tts-intelligibility-stimuli`](https://huggingface.co/datasets/yang-chao/voice-cloning-tts-intelligibility-stimuli).
The noise waveform itself is not stored in this source repository. The mixer
accepts a locally supplied waveform through `--noise-wav`. Reproducing the
exact mixed waveforms requires the original masker from an authorized source.

The selected speaker-specific fine-tuned checkpoints and adapters are stored in
the Hugging Face model repository
[`yang-chao/voice-cloning-tts-fine-tuned-checkpoints`](https://huggingface.co/yang-chao/voice-cloning-tts-fine-tuned-checkpoints).
Those files are used when reproducing the fine-tuned test80 generation without
rerunning all speaker-specific fine-tuning jobs.

ARU corpus, IEEE sentence-material, and SSN source references are listed in `docs/data_and_noise_sources.md`.

Some exported manifests and scripts use the generic placeholder `<PROJECT_ROOT>`. Set this to the root of your own reproduction workspace before running the scripts. The workspace can be local, shared institutional storage, or a cloud/HPC filesystem; the repository does not assume a specific platform.

For the human-original test80 condition and its noise-mixed versions, include only the files that are permitted under the dataset license and collaboration agreement. Keep provenance clear through the sentence IDs in `global_aru_data_manifests/selected_test_sentences.csv` and the per-speaker `test/test80_manifest.csv` files.

## Reproduction Order

1. Create or activate the environment documented for the model or shared audio stage you are running.
2. Preprocess the licensed official ARU wavs with `shared_workflows/prepare_aru_data/preprocess_aru_audio_for_cloning.py`.
3. Build or verify the shared ARU by-speaker library using `shared_workflows/prepare_aru_data/`.
4. Use the shared split files in `global_aru_data_manifests/`.
5. Use the model-specific files under `models/<model>/`.
6. Generate zero-shot test80 audio with the model-level generation script using `--mode zeroshot`.
7. Run fine-tuning data preparation/training scripts, then generate the fine-tuned test80 audio with the same model-level generation script using `--mode finetuned`.
8. Prepare the eight local TTS clean conditions with `shared_workflows/postprocess_and_mix_ssn/preprocess_clean_speech_for_noise.py --profile local-tts` and the selected human test80 files with `--profile historical-human`. `preprocess_cloned_for_noise.py` invokes the same processor, whose default profile is `local-tts`. Use the supplied ElevenLabs clean files as inputs to the mixing step.
9. Validate the ten clean-condition roots with `shared_workflows/postprocess_and_mix_ssn/ssn_mixing/mix_all_conditions_with_ssn.py --validate-only` before any deliberate mixing run.

Model-specific parameters and run instructions are documented in `models/<model>/configs/` and `models/<model>/README.md`.
