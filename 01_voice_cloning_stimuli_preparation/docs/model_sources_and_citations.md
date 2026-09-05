# Model Sources And Citation Notes

This document records the provenance of the public TTS systems used in the ARU
voice-cloning study. The scripts in this stage folder are project-specific
reproducibility entry points: they adapt public model implementations and
recipes to the ARU speaker manifests, final reference selections, final
fine-tuning settings, and held-out test80 generation workflow. They should not
be read as unmodified copies of upstream training scripts.

## Recommended Citation Pattern

In the dissertation or manuscript, cite the model papers for the TTS systems
and cite the software/model repositories for the checkpoints and implementation
recipes actually used in reproduction.

Use wording along these lines:

> The released scripts are project-specific wrappers and adaptations of public
> TTS implementations rather than unmodified copies of upstream training
> scripts. XTTS-v2 fine-tuning follows Coqui's public XTTS GPT fine-tuning
> recipe; F5-TTS follows the SWivid/F5-TTS fine-tuning and data-preparation
> workflow; CosyVoice3 uses the official CosyVoice3 training/data pipeline with
> LoRA adaptation informed by public CosyVoice3 LoRA code; and Fish Audio S2 Pro
> uses the Fish Audio S2 Pro checkpoint/runtime with a Fast-AR-only LoRA strategy
> based on Enucatl's public Fish-Speech report.

## Source Table

| Model | Base checkpoint source | Runtime or training-code source | Fine-tuning strategy source used here |
|---|---|---|---|
| XTTS-v2 | [`coqui/XTTS-v2`](https://huggingface.co/coqui/XTTS-v2) | Coqui TTS / XTTS-v2 training code, especially [`recipes/ljspeech/xtts_v2/train_gpt_xtts.py`](https://github.com/coqui-ai/TTS/blob/dev/recipes/ljspeech/xtts_v2/train_gpt_xtts.py) | Coqui XTTS GPT fine-tuning recipe adapted to ARU speaker-specific manifests. |
| F5-TTS | [`SWivid/F5-TTS/F5TTS_v1_Base/model_1250000.safetensors`](https://huggingface.co/SWivid/F5-TTS/blob/main/F5TTS_v1_Base/model_1250000.safetensors) | [`SWivid/F5-TTS`](https://github.com/SWivid/F5-TTS), including the fine-tuning/data-preparation flow in [`finetune_cli.py`](https://github.com/SWivid/F5-TTS/blob/main/src/f5_tts/train/finetune_cli.py) | Official F5-TTS fine-tuning workflow adapted to ARU speaker-specific train/validation files and validation-aware checkpoint selection. |
| CosyVoice3 | [`FunAudioLLM/Fun-CosyVoice3-0.5B-2512`](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) | Official CosyVoice3 training/data pipeline, including [`examples/libritts/cosyvoice3/run.sh`](https://github.com/QwenAudio/CosyVoice/blob/main/examples/libritts/cosyvoice3/run.sh) and [`examples/libritts/cosyvoice3/conf/cosyvoice3.yaml`](https://github.com/QwenAudio/CosyVoice/blob/main/examples/libritts/cosyvoice3/conf/cosyvoice3.yaml) | AR/LLM LoRA adaptation implemented for this project, informed by public CosyVoice3 LoRA examples such as [`instavar/cosyvoice3-lora-finetuning`](https://github.com/instavar/cosyvoice3-lora-finetuning). |
| Fish Audio S2 Pro | [`fishaudio/s2-pro`](https://huggingface.co/fishaudio/s2-pro) | Fish-Speech/Fish Audio runtime and model tooling required to load, tokenize, fine-tune, and merge S2-Pro-derived models | The final strategy is not the default official Fish-Speech LoRA recipe. It uses Fast-AR-only LoRA based on Enucatl's public Fish-Speech discussion/report: [`fishaudio/fish-speech#1234`](https://github.com/fishaudio/fish-speech/discussions/1234). |

## License Status Checked 2026-08-27

This section is a practical source-provenance note for academic
reproducibility. It is not legal advice. License terms can change, so re-check
the linked upstream sources before public redistribution, commercial use, or a
new release of derived checkpoints/adapters.

| Model/source | Current license status checked | Relevance to this stage folder | Academic non-commercial use note |
|---|---|---|---|
| XTTS-v2 / Coqui | Coqui TTS toolkit code: MPL-2.0. XTTS-v2 pretrained model: Coqui Public Model License 1.0.0, which permits only non-commercial use of the model and its outputs. Sources: [`coqui-ai/TTS` license](https://github.com/coqui-ai/TTS/blob/dev/LICENSE.txt), [`coqui/XTTS-v2` license](https://huggingface.co/coqui/XTTS-v2/blob/main/LICENSE.txt). | We adapt Coqui's XTTS GPT fine-tuning recipe and use the XTTS-v2 pretrained checkpoint as the base model. | Suitable only for non-commercial research-style use. Keep CPML terms/URL with any redistributed model, modification, or output package; verify institutional/grant-funded redistribution questions with the project owner or institution. |
| F5-TTS / SWivid | Official code: MIT License. Pretrained F5-TTS model weights on Hugging Face: CC-BY-NC-4.0. Sources: [`SWivid/F5-TTS` license](https://github.com/SWivid/F5-TTS/blob/main/LICENSE), [`SWivid/F5-TTS` model card](https://huggingface.co/SWivid/F5-TTS/tree/main). | We adapt the official F5-TTS fine-tuning/data-preparation flow and use the `F5TTS_v1_Base` checkpoint. | Academic non-commercial use is compatible with the non-commercial model license, with attribution. Commercial use of the pretrained weights or derived checkpoints would need separate clearance. |
| CosyVoice3 / FunAudioLLM | Official CosyVoice code: Apache-2.0. Fun-CosyVoice3-0.5B-2512 model card: Apache-2.0. Public Instavar CosyVoice3 LoRA tools: described as Apache-2.0 in that repository README. Sources: [`FunAudioLLM/CosyVoice` license](https://github.com/FunAudioLLM/CosyVoice/blob/main/LICENSE), [`Fun-CosyVoice3-0.5B-2512` model card](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512), [`instavar/cosyvoice3-lora-finetuning`](https://github.com/instavar/cosyvoice3-lora-finetuning). | We use the official CosyVoice3 training/data flow and implement a project-specific AR/LLM LoRA adaptation informed by the public LoRA example. | Apache-2.0 is compatible with academic non-commercial use and is generally permissive. Retain upstream copyright/license notices when redistributing substantial copied or modified upstream code. |
| Fish Audio S2 Pro / Fish-Speech | Fish-Speech code and `fishaudio/s2-pro` model are under the Fish Audio Research License. It permits research and non-commercial use, but commercial use requires a separate Fish Audio license. The license also defines fine-tunes and LoRA adapters as derivative works. Sources: [`fishaudio/s2-pro` model card](https://huggingface.co/fishaudio/s2-pro), [`fishaudio/s2-pro` license](https://huggingface.co/fishaudio/s2-pro/blob/main/LICENSE.md), [`fishaudio/fish-speech` license](https://github.com/fishaudio/fish-speech/blob/main/LICENSE). | We use the Fish Audio S2 Pro checkpoint/runtime and implement the final Fast-AR-only LoRA strategy based on Enucatl's public Fish-Speech discussion/report, not the default official Fish-Speech LoRA strategy. Source for the strategy: [`fishaudio/fish-speech#1234`](https://github.com/fishaudio/fish-speech/discussions/1234). | Academic and non-commercial research use is explicitly permitted. If distributing Fish-derived adapters/checkpoints, include the Fish Audio Research License or link, retain required attribution, state that the Fish-derived model was modified, and comply with Fish Audio's acceptable-use restrictions. |

## Notes For The Repository

- The root `README.md` intentionally stays focused on repository structure and
  reproduction order; source/provenance details live here.
- Model-specific README files include only a short pointer to this document.
- Code comments should mention an upstream recipe only where the script directly
  adapts that recipe or patching strategy.
- Check the upstream model and code licenses before redistributing derived
  checkpoints, LoRA adapters, generated audio, or public demos. In particular,
  XTTS-v2, F5-TTS, and Fish Audio S2 Pro carry non-commercial or research-use
  model-weight restrictions, and Fish-derived LoRA adapters are derivative works
  under the Fish Audio Research License.
