"""Engine contracts that need neither cached weights nor recorded speech."""
import io
import threading
import unittest
from unittest.mock import Mock

import numpy as np
import soundfile as sf
from server import Session, SR
from argparse import Namespace

from server import disagreements, validated


class ConfigurationTests(unittest.TestCase):
    def test_patch_preserves_unrelated_settings_and_original(self):
        original = Namespace(context_s=20, check=True)
        changed = validated(original, {'context_s': 2.5})
        self.assertEqual(changed, Namespace(context_s=2.5, check=True))
        self.assertEqual(original.context_s, 20)

    def test_reject_invalid_types_ranges_and_unknown_keys(self):
        for patch in [{'check': 1}, {'context_s': True}, {'nano_bits': 2},
                      {'context_s': 35}, {'port': 8767}, {'cache_limit_mb': -1}]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                validated(Namespace(), patch)


class ReplayTests(unittest.TestCase):
    def test_word_alignment_and_fallback(self):
        session = Session.__new__(Session)
        session.lock = threading.RLock()
        session.audio = Mock()
        session.audio.view.return_value = np.zeros(2 * SR)
        session.segments = [dict(id=1, start=0, end=2, text="two cats")]
        session._nano = Mock(return_value=("two caps", None, [(0.2, 0.6), (0.8, 1.4)]))
        def frames(index):
            return sf.info(io.BytesIO(session.segment_wav(1, index))).frames
        self.assertAlmostEqual(frames(0) / SR, .64, places=3)
        self.assertEqual(frames(1), 2 * SR)
        self.assertEqual(frames(None), 2 * SR)


class DisagreementTests(unittest.TestCase):
    def test_word_splitting_and_punctuation(self):
        self.assertEqual(disagreements('Fine-tuning, now.', 'finetuning now'), [])

    def test_indices_refer_to_displayed_words(self):
        self.assertEqual(disagreements('fine-tuning is easy', 'fine tuning is hard'), [2])
        self.assertEqual(disagreements('we agree', 'we mostly agree'), [0, 1])


if __name__ == '__main__':
    unittest.main()
