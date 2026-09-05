# STOI Environment

`stoi_python_environment.yml` records the lightweight Python environment
needed for STOI computation and plotting. The environment is intentionally
separate from the heavier TTS and Whisper environments.

Core packages:

- `pystoi` for classical STOI computation
- `numpy` and `scipy` for waveform handling and resampling
- `matplotlib` for the retained descriptive plot
- `huggingface_hub` for downloading the private stimuli dataset when
  needed
