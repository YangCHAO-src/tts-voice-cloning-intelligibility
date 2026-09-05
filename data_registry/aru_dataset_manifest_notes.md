# ARU Dataset Manifest Notes

The ARU Speech Corpus source audio is not redistributed wholesale in this repository. Authorized users should obtain the corpus from its official source and reconstruct the working data layout with the manifests in the stimulus-preparation stage.

Primary repository records:

- `01_voice_cloning_stimuli_preparation/global_aru_data_manifests/aru_audio_library_manifest.csv`: corpus-level index for the selected 10 speakers and 7,200 source recordings.
- `01_voice_cloning_stimuli_preparation/global_aru_data_manifests/split_config.json`: shared split definition.
- `01_voice_cloning_stimuli_preparation/global_aru_data_manifests/reference_audio_40.csv`: 40-item reference pool per speaker.
- `01_voice_cloning_stimuli_preparation/global_aru_data_manifests/selected_test_sentences.csv`: held-out 80-sentence test set.

Model-specific runtime files are stored under `01_voice_cloning_stimuli_preparation/models/<model>/manifests/<speaker>/`. Those files record final train/validation/reference/test inputs after the selected reference utterances were removed from or returned to the fine-tuning training set as appropriate for each model.
