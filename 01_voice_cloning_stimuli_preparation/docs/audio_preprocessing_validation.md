# Audio preprocessing and validation

## Digital level calculations

All RMS calculations use the complete waveform, including silent samples.
The scripts scale dimensionless digital samples and do not apply acoustic
playback calibration. Their default target RMS values are:

| Stage | Target RMS | RMS dBFS |
|---|---:|---:|
| ARU pre-cloning | `10**((70-94)/20) = 0.0630957` | -24 |
| Local TTS clean test80 | `2e-5*10**(65/20) = 0.0355656` | -28.9794 |
| Human-original clean test80 | `10**((65-94)/20) = 0.0354813` | -29 |
| Complete speech-plus-noise mixture | `10**((65-94)/20) = 0.0354813` | -29 |

The ARU and local TTS preprocessors reduce peaks above digital full scale
before PCM16 writing; this can leave saved-file RMS below target. The human
clean processor rejects a file if the scaled peak reaches full scale. QC
fields include levels measured from saved PCM16 files after quantisation.
For ElevenLabs clean WAVs, the mixer resamples as needed, removes DC by
default, and measures the resulting speech RMS when setting the noise level.

The ARU and mixer fields named `*_spl_db` or `*_dB_spl_equiv` calculate
`20*log10(digital RMS) + spl_ref_db`, with a default offset of 94. The local
TTS fields named `*_dB_spl_equiv` calculate
`20*log10(digital RMS/ref_pressure)`, with a default reference of `2e-5`.
Fields named `*_rms_dbfs` calculate `20*log10(digital RMS)`. These are
numerical descriptions of WAV samples; no listener-position sound pressure
is measured.

## Input selection and pairing

The `historical-human` profile accepts exactly 800 held-out human WAVs:
80 selected ARU sentences for each of ten speakers. It requires 22,050-Hz
mono PCM16 inputs, removes DC, scales to -29 dBFS RMS, and rounds to PCM16.
The resulting clean WAVs can be used as human inputs to the SSN mixer.

The mixer validates ten conditions, 800 clean paths per condition, and their
shared speaker-sentence identities. The explicit
`elevenlabs_sentence_order_map.csv` assigns ElevenLabs sequence numbers
001-080 to the selected ARU sentence IDs and checks the associated transcripts
against the selected test-sentence manifest.

For each utterance, the mixer selects one duration-matched SSN segment and
uses it for the -6, -3, 0, and +3 dB SNR versions. Noise RMS is set from
speech RMS and the requested SNR. The complete mixture is then scaled to
the configured output RMS target and saved as mono PCM16.

## Reproduction checks

Run `python -m unittest discover -s tests -p test_audio_preprocessing.py -v`
to check target-RMS calculations, PCM16 output, peak protection, the human
clean profile, SNR scaling, and ElevenLabs sentence mapping on synthetic data.
The mixer's `--validate-only` option checks the expected 8,000 clean paths
and their speaker-sentence pairing before any audio is generated. Both
preprocessors retain manifest rows for reused files and leave a
`RUN_INCOMPLETE` marker when a batch fails.
