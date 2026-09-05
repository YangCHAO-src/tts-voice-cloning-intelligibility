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

Use the files in `environments/` to create separate environments for each TTS model and for the shared audio preprocessing/noise-mixing scripts. These files are templates rather than exact lockfiles, because CUDA, PyTorch, and upstream TTS package compatibility can differ across local machines and clusters.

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

Two SPL-equivalent targets appear in the pipeline because they belong to
different stages. The licensed ARU source wavs are preprocessed to 70 dB
SPL-equivalent before reference construction and fine-tuning. The generated
clean test80 stimuli are later standardized to approximately 65 dB
SPL-equivalent before SSN mixing, and the final noisy stimuli are also scaled
to the same 65 dB convention.

## Manifest Organization

`global_aru_data_manifests/` is the global ARU corpus and sentence-split index. Its main file, `aru_audio_library_manifest.csv`, records the final split and a portable relative audio path for each of the 7,200 ARU source recordings. This folder is retained as corpus provenance and the shared split source, not as a model-specific runtime folder.

Each model package is self-contained, and the model manifests are speaker-first. For example:

```text
models/f5_tts/manifests/ID01/
  reference/
  train/
  val/
  test/
```

The `models/<model>/manifests/` folders contain only the final model-runtime inputs for that model and speaker. We do not keep a separate reader-summary layer: the README files explain the counts, while the CSV/text files are the files needed for reruns.

These manifests are not bundled audio datasets. The repository records the split decisions, sentence IDs, text, model-specific runtime metadata, and relative/path templates, but the ARU source wav files must be obtained or staged separately according to the dataset license. In the reproduction pipeline, the global ARU manifest plus a user-provided ARU audio root are used by the model preparation scripts to materialize the actual runtime data layout expected by each model. After that materialization step, the model-specific manifest files become the train/validation/reference/test inputs consumed by the training and generation scripts.

Unused reference-pool utterances were returned to training for all four
open-source models after each model's final reference condition was selected:
XTTS-v2 has 570 training rows per speaker, F5-TTS 578, CosyVoice3 573, and
Fish Audio S2-Pro 576.

## Data And Audio Policy

The full ARU Speech Corpus source audio is not redistributed wholesale in this repository. Reproduction of data preparation and fine-tuning should use the official ARU dataset source together with the manifests in this stage folder.

The released clean and noisy test80 stimuli are stored as a separate private
Hugging Face dataset: [`yang-chao/tts-intelligibility-stimuli`](https://huggingface.co/datasets/yang-chao/tts-intelligibility-stimuli).
That dataset also includes the exact SSN waveform at `noise/ssn/ssn.wav` for
authorized private reproduction of the final noise-mixing step.

The selected speaker-specific fine-tuned checkpoints and adapters are stored in
the private Hugging Face model repository
[`yang-chao/tts-speaker-specific-fine-tuning`](https://huggingface.co/yang-chao/tts-speaker-specific-fine-tuning).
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
8. Post-process generated clean audio with `shared_workflows/postprocess_and_mix_ssn/preprocess_cloned_for_noise.py`.
9. Mix clean stimuli with SSN using `shared_workflows/postprocess_and_mix_ssn/ssn_mixing/mix_all_conditions_with_ssn.py`.

Job-submission scripts from the original run environment are not required for reproduction and are not treated as primary source files here. Their final parameters have been moved into the model-specific files under `models/<model>/configs/` and `models/<model>/README.md`.
