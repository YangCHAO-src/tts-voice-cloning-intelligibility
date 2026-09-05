# Environment

The validity analysis uses a small Python scientific stack. It does not require Whisper inference, STOI computation, or GPU access because the retained inputs already contain the relevant objective and human-listener scores.

Create the environment from `whisper_stoi_human_validity_environment.yml`, then run:

```bash
python metric_human_alignment/scripts/analyze_whisper_stoi_human_validity.py
```
