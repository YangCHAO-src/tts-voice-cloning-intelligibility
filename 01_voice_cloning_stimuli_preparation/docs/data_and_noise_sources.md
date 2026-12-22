# Data And Noise Sources

This stage folder documents the stimulus-generation pipeline and does not
redistribute the full ARU Speech Corpus source audio. Users should obtain source
audio according to the official dataset terms and then use the committed
manifests to reproduce the sentence split and runtime layouts.

## ARU Speech Corpus And Sentence Materials

- Hopkins, C., Graetzer, S., & Seiffert, G. (2019). ARU speech corpus
  (University of Liverpool). DataCat: The Research Data Catalogue.
  https://doi.org/10.17638/datacat.liverpool.ac.uk/681
- IEEE. (1969). IEEE recommended practice for speech quality measurements.
  IEEE Transactions on Audio and Electroacoustics, 17(3), 225-246.
  https://doi.org/10.1109/TAU.1969.1162058

## Speech-Shaped Noise

The mixer accepts a local noise file through `--noise-wav` (default path:
`<project-root>/noise/ssn/ssn.wav`). The waveform is not distributed in this
source repository. An independently sourced or generated speech-shaped masker
can be used to rerun the procedure, but it will not reproduce the released
noisy waveforms sample for sample. The speech-shaped-noise method is documented
in the following studies:

- Adank, P., & Wang, H. (2026). Voice clones are easier to understand in noise
  than their human originals: The voice cloning intelligibility benefit.
  The Journal of the Acoustical Society of America, 159(4), 3476-3488.
  https://doi.org/10.1121/10.0043094
- Adank, P., Evans, B., Stuart-Smith, J., & Scotti, S. (2009). Comprehension of
  familiar and unfamiliar native accents under adverse listening conditions.
  Journal of Experimental Psychology: Human Perception and Performance, 35(2),
  520-529. https://doi.org/10.1037/a0013552
