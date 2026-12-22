#!/usr/bin/env python3
"""Delegate clean-speech preprocessing to the shared command-line module.

This entry point calls preprocess_clean_speech_for_noise.py, whose default
profile is ``local-tts``. Both profiles write mono PCM16 output.
"""

if __package__:
    from .preprocess_clean_speech_for_noise import *  # noqa: F401,F403
    from .preprocess_clean_speech_for_noise import main
else:
    from preprocess_clean_speech_for_noise import *  # noqa: F401,F403
    from preprocess_clean_speech_for_noise import main


if __name__ == "__main__":
    main()
