# Model Sources And Citation Notes

This document identifies the upstream checkpoints, training code, and
fine-tuning strategies used by the four voice cloning systems. The study
scripts adapt those implementations to the ARU speaker manifests, reference
selections, and held-out test80 generation workflow.

## Source Table

| Voice cloning system | Base checkpoint source | Runtime or training-code source | Fine-tuning strategy source used here |
|---|---|---|---|
| XTTS-v2 | [`coqui/XTTS-v2`](https://huggingface.co/coqui/XTTS-v2) | Coqui TTS / XTTS-v2 training code, especially [`recipes/ljspeech/xtts_v2/train_gpt_xtts.py`](https://github.com/coqui-ai/TTS/blob/dev/recipes/ljspeech/xtts_v2/train_gpt_xtts.py) | Coqui XTTS GPT fine-tuning recipe adapted to ARU speaker-specific manifests. |
| F5-TTS | [`SWivid/F5-TTS/F5TTS_v1_Base/model_1250000.safetensors`](https://huggingface.co/SWivid/F5-TTS/blob/main/F5TTS_v1_Base/model_1250000.safetensors) | [`SWivid/F5-TTS`](https://github.com/SWivid/F5-TTS), including the fine-tuning/data-preparation flow in [`finetune_cli.py`](https://github.com/SWivid/F5-TTS/blob/main/src/f5_tts/train/finetune_cli.py) | Official F5-TTS fine-tuning workflow adapted to ARU speaker-specific train/validation files and validation-aware checkpoint selection. |
| CosyVoice3 | [`FunAudioLLM/Fun-CosyVoice3-0.5B-2512`](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) | Official CosyVoice3 training/data pipeline, including [`examples/libritts/cosyvoice3/run.sh`](https://github.com/QwenAudio/CosyVoice/blob/main/examples/libritts/cosyvoice3/run.sh) and [`examples/libritts/cosyvoice3/conf/cosyvoice3.yaml`](https://github.com/QwenAudio/CosyVoice/blob/main/examples/libritts/cosyvoice3/conf/cosyvoice3.yaml) | AR/LLM LoRA adaptation implemented for this project, informed by public CosyVoice3 LoRA examples such as [`instavar/cosyvoice3-lora-finetuning`](https://github.com/instavar/cosyvoice3-lora-finetuning). |
| Fish Audio S2 Pro | [`fishaudio/s2-pro`](https://huggingface.co/fishaudio/s2-pro) | Fish-Speech/Fish Audio runtime and model tooling required to load, tokenize, fine-tune, and merge S2-Pro-derived models | Fast-AR-only LoRA based on Enucatl's public Fish-Speech discussion/report: [`fishaudio/fish-speech#1234`](https://github.com/fishaudio/fish-speech/discussions/1234). |

## Upstream licenses

The study uses upstream software and pretrained checkpoints under their respective licenses. The repository `LICENSE` covers study-authored code as described in `LICENSE_SCOPE.md`.

| Voice cloning system | Upstream software | Pretrained checkpoint |
|---|---|---|
| XTTS-v2 | [Coqui TTS: MPL-2.0](https://github.com/coqui-ai/TTS/blob/dev/LICENSE.txt) | [XTTS-v2: Coqui Public Model License](https://huggingface.co/coqui/XTTS-v2/blob/main/LICENSE.txt) |
| F5-TTS | [SWivid/F5-TTS: MIT](https://github.com/SWivid/F5-TTS/blob/main/LICENSE) | [F5-TTS: CC BY-NC 4.0](https://huggingface.co/SWivid/F5-TTS) |
| CosyVoice3 | [QwenAudio/CosyVoice: Apache-2.0](https://github.com/QwenAudio/CosyVoice/blob/main/LICENSE) | [Fun-CosyVoice3-0.5B-2512: Apache-2.0](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) |
| Fish Audio S2 Pro | [Fish-Speech: Fish Audio Community License](https://github.com/fishaudio/fish-speech/blob/main/LICENSE) | [S2-Pro: Fish Audio Research License](https://huggingface.co/fishaudio/s2-pro/blob/main/LICENSE.md) |

The Fish-Speech LoRA adaptation is described in the repository `NOTICE`. The Fish Audio license texts are included in `third_party_licenses/`.
