"""Small synthetic regression checks; never reads or writes study stimuli."""

from __future__ import annotations

import csv
import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
ARU = ROOT / "01_voice_cloning_stimuli_preparation/shared_workflows/prepare_aru_data/preprocess_aru_audio_for_cloning.py"
CLEAN = ROOT / "01_voice_cloning_stimuli_preparation/shared_workflows/postprocess_and_mix_ssn/preprocess_clean_speech_for_noise.py"
MIX = ROOT / "01_voice_cloning_stimuli_preparation/shared_workflows/postprocess_and_mix_ssn/ssn_mixing/mix_all_conditions_with_ssn.py"
SELECTED = ROOT / "01_voice_cloning_stimuli_preparation/global_aru_data_manifests/selected_test_sentences.csv"
MAP = MIX.with_name("elevenlabs_sentence_order_map.csv")


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class AudioPreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.aru = load("aru_audio_test", ARU)
        cls.clean = load("clean_audio_test", CLEAN)
        cls.mix = load("mix_audio_test", MIX)

    def test_historical_targets(self):
        self.assertAlmostEqual(self.aru.target_rms_for_spl(70, 94), 0.06309573444801933)
        self.assertAlmostEqual(self.clean.target_rms_for_dB_spl(65), 0.03556558820077846)
        self.assertAlmostEqual(self.mix.linear_rms_for_spl(65, 94), 0.03548133892335755)
        self.assertAlmostEqual(20 * math.log10(1 / 2e-5), 93.97940008672037)

    def test_aru_and_tts_saved_pcm_targets_and_peak_protection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            t = np.arange(8192) / 44100
            ordinary = 0.1 * np.sin(2 * np.pi * 300 * t)
            impulse = 0.0001 * np.sin(2 * np.pi * 300 * t)
            impulse[200] = 0.9
            for label, signal in (("ordinary", ordinary), ("peak", impulse)):
                source = root / f"{label}.wav"
                sf.write(source, signal, 44100, subtype="PCM_16")
                for kind, process, args in (
                    ("aru", self.aru.process_file, (22050, 70, 94)),
                    ("tts", self.clean.process_file, (22050, 65, 2e-5)),
                ):
                    output = root / f"{label}_{kind}.wav"
                    row = process(source, output, *args)
                    saved, sr = sf.read(output, dtype="float64")
                    self.assertEqual(sr, 22050)
                    self.assertTrue(np.all(np.isfinite(saved)))
                    self.assertLessEqual(np.max(np.abs(saved)), 1)
                    self.assertEqual(row["peak_protection_applied"], label == "peak")
                    measured = 20 * math.log10(float(np.sqrt(np.mean(saved * saved))))
                    self.assertAlmostEqual(measured, row["saved_file_rms_dbfs"], places=9)
                    if label == "ordinary":
                        self.assertLess(abs(row["target_error_db"]), 0.01)
                    else:
                        self.assertLess(measured, row["requested_target_rms_dbfs"])

    def test_human_profile_targets_only_selected_digital_level(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            signal = 0.1 * np.sin(np.arange(4096) * 0.2) + 0.01
            source = root / "human_input.wav"
            output = root / "human_output.wav"
            sf.write(source, signal, 22050, subtype="PCM_16")
            row = self.clean.process_human_file(source, output, 22050, 65, 94)
            saved, _ = sf.read(output, dtype="float64")
            self.assertEqual(row["processing_profile"], "historical-human")
            self.assertLess(abs(20 * math.log10(float(np.sqrt(np.mean(saved * saved)))) + 29), 0.01)

    def test_mixture_target_and_snr(self):
        t = np.arange(12000)
        speech = 0.035 * np.sin(t * 0.13)
        masker = 0.021 * np.sin(t * 0.21)
        target = self.mix.linear_rms_for_spl(65, 94)
        for snr in (-6, -3, 0, 3):
            mixed, metrics = self.mix.mix_at_snr(speech, masker, snr, target)
            self.assertAlmostEqual(metrics["achieved_snr_db_before_final_scale"], snr, places=10)
            self.assertAlmostEqual(self.mix.rms(mixed), target, places=12)

    def test_explicit_elevenlabs_mapping(self):
        transcripts = self.mix.load_transcripts(SELECTED)
        mapping = self.mix.load_elevenlabs_map(MAP, transcripts)
        self.assertEqual(len(mapping), 80)
        self.assertEqual(mapping[1][0], "L01S05")
        self.assertEqual(mapping[60][0], "L33S04")


if __name__ == "__main__":
    unittest.main()
