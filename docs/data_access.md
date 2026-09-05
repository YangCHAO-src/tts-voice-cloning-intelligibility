# Data Access

This project separates lightweight reproducibility records from large or restricted data assets.

The GitHub repository stores scripts, configuration files, manifests, documentation, retained CSV outputs, and PNG figures. The final audio stimuli and selected fine-tuned checkpoints/adapters are stored in the private Hugging Face repositories listed below.

## External Assets

| Asset | Where It Is Documented | Access Pattern |
| --- | --- | --- |
| ARU Speech Corpus source audio | `data_registry/aru_dataset_manifest_notes.md` and `01_voice_cloning_stimuli_preparation/global_aru_data_manifests/` | Obtain from the official source under its license/access terms. |
| Final clean/noisy stimuli and SSN waveform | `data_registry/huggingface_datasets.md` | Private Hugging Face dataset: [`yang-chao/tts-intelligibility-stimuli`](https://huggingface.co/datasets/yang-chao/tts-intelligibility-stimuli). |
| Speaker-specific fine-tuned checkpoints/adapters | `data_registry/huggingface_checkpoints.md` | Private Hugging Face model repository: [`yang-chao/tts-speaker-specific-fine-tuning`](https://huggingface.co/yang-chao/tts-speaker-specific-fine-tuning). |
| Human-listener data inputs | `data_registry/human_listener_data_notes.md` and `04_whisper_stoi_human_validity/` | Derived analysis-ready inputs retained for the validity analysis. |

## Path Conventions

Repository CSV files use dataset-relative or project-relative paths wherever possible. Users should provide their own local, institutional, cloud, or HPC root paths when running scripts.

Private access tokens, raw restricted datasets, and raw participant-level listener-data exports are not part of the repository materials.
