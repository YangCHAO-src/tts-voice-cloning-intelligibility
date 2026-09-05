# Environments

This folder records the software environments needed to rerun the voice-cloning
stimulus-generation pipeline.

Use one environment per model rather than one combined environment. The four
TTS systems rely on different upstream projects and can have incompatible
PyTorch, CUDA, training, and inference dependencies.

The YAML files are direct-dependency reproduction templates, not exact
lockfiles. They list the packages that are imported directly by the exported
scripts, plus the main upstream package or repository expected by each model.
Those upstream packages install many additional transitive dependencies that
are intentionally not repeated here.

For strict reruns on a specific compute platform, create the closest matching
environment first, install the relevant upstream project following its own
instructions, smoke-test the exported scripts, then export an exact lockfile
from that validated runtime.

Pretrained model files, vocabularies, base checkpoints, fine-tuned checkpoints,
and LoRA adapters are model assets rather than software-environment
dependencies. They should be documented in the model README/configs or in a
separate model-assets note, not inside these Conda YAML files.

Files:

- `xtts_v2_environment.yml`: XTTS-v2 data preparation, speaker-specific fine-tuning, and test80 generation.
- `f5_tts_environment.yml`: F5-TTS zero-shot generation, fine-tuning, and test80 generation.
- `cosyvoice3_environment.yml`: CosyVoice3 zero-shot generation and AR/LLM-LoRA fine-tuning.
- `fish_audio_s2_pro_environment.yml`: Fish Audio S2-Pro zero-shot generation and Fast-AR LoRA fine-tuning.
- `audio_preprocessing_noise_mixing_environment.yml`: shared audio preprocessing and SSN mixing.

Example:

```bash
conda env create -f environments/xtts_v2_environment.yml
conda activate xtts-v2-aru
```

For CUDA jobs, adjust `pytorch-cuda` to match the GPU driver and cluster module
stack available on the target system. For CPU-only smoke tests, remove the
`pytorch-cuda` line and install the CPU PyTorch build instead.
