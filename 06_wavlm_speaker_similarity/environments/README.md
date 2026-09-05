# Environments

`wavlm_speaker_similarity_environment.yml` records the Python packages needed for WavLM embedding extraction and the downstream speaker-level analysis.

The computation step benefits from a GPU because it embeds 9,200 audio files. The paired-test and plotting step can run on CPU.
