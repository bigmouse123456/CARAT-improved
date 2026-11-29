"""Epoch-boundary continuation matches uninterrupted training; early-stop bounds."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
import test_es_gated_lsr as fixture
import train_es_gated_lsr as original
import train_es_gated_lsr_extended as extended
from utils.es_training_control import ValidationPlateau


class PlateauTests(unittest.TestCase):
    def test_minimum_and_patience_respected(self):
        tracker = ValidationPlateau(.5, minimum_epochs=5, patience=2)
        for epoch in range(1, 5):
            self.assertFalse(tracker.observe(epoch, .49))
        self.assertTrue(tracker.observe(5, .49))

    def test_meaningful_improvement_resets_patience(self):
        tracker = ValidationPlateau(.5, minimum_epochs=1, patience=3, min_delta=.001)
        self.assertFalse(tracker.observe(1, .5001))
        self.assertFalse(tracker.observe(2, .502))
        self.assertEqual(tracker.bad_epochs, 0)
        self.assertFalse(tracker.observe(3, .5021))
        self.assertFalse(tracker.observe(4, .501))
        self.assertTrue(tracker.observe(5, .502))

    def test_history_replay_is_identical_and_invalid_order_rejected(self):
        first = ValidationPlateau(.5)
        scores = [.51, .52, .51, .515]
        for epoch, score in enumerate(scores, 1):
            first.observe(epoch, score)
        second = ValidationPlateau(.5)
        for epoch, score in enumerate(scores, 1):
            second.observe(epoch, score)
        self.assertEqual(first.state(), second.state())
        with self.assertRaises(ValueError):
            second.observe(6, .5)


class MigrationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture.ESLSRTests()
        self.fixture.setUp()

    def run_training(self, trainer, reference, folder, architecture, epochs, resume=None):
        f = self.fixture
        receiver = f.make(architecture)
        args = ['--phase', 'train', '--run-dir', str(folder), '--c0-reference-run', str(reference),
                '--epochs', str(epochs), '--batch-size', '3', '--architecture', architecture,
                '--es-latent-size', '8']
        if trainer is extended:
            args += ['--minimum-epochs', str(epochs), '--early-stop-patience', '5']
            if resume:
                args += ['--resume-from', str(resume)]
        options = trainer.parse_args(args)
        datasets = {'train': TensorDataset(*f.batch), 'valid': TensorDataset(*f.batch)}
        with patch.object(trainer, 'construct', return_value=(object(), receiver)), \
             patch.object(trainer, 'datasets_and_labels', return_value=(datasets, f.li, f.lm)):
            trainer.train(options, torch.device('cpu'))
        return torch.load(folder / 'training-state-latest.pt', map_location='cpu', weights_only=False)

    def test_original_checkpoint_resume_matches_uninterrupted_next_epoch(self):
        for architecture in ('prg', 'es2'):
            with self.subTest(architecture=architecture), tempfile.TemporaryDirectory() as t:
                root = Path(t)
                reference = root / 'reference'
                reference.mkdir()
                (reference / 'plan.json').write_text(json.dumps(dict(c0_checkpoint='unused',
                    c0_checkpoint_sha256='unused', rm_probability=.5, conditional_single_drop_TAV=[.6, .2, .2],
                    shared_test_masks_sha256='unused', baseline_directory='unused')))
                self.run_training(original, reference, root / 'old', architecture, 1)
                resumed = self.run_training(extended, reference, root / 'resumed', architecture, 2, root / 'old')
                direct = self.run_training(extended, reference, root / 'direct', architecture, 2)
                self.assertEqual(resumed['epoch'], 2)
                self.assertEqual(resumed['best'], direct['best'])
                for key, value in direct['residual'].items():
                    self.assertTrue(torch.equal(value, resumed['residual'][key]), key)
                self.assertTrue(torch.equal(resumed['loader_rng'], direct['loader_rng']))
                self.assertTrue(torch.equal(resumed['torch_rng'], direct['torch_rng']))
                self.assertEqual(resumed['python_rng'], direct['python_rng'])
                self.assertEqual(resumed['early_stopping'], direct['early_stopping'])
                first = json.loads((root / 'resumed/training-history.json').read_text())
                second = json.loads((root / 'direct/training-history.json').read_text())
                self.assertEqual([x['sampling_masks_sha256'] for x in first],
                                 [x['sampling_masks_sha256'] for x in second])
                self.assertEqual(first[-1]['losses'], second[-1]['losses'])
                self.assertTrue(json.loads((root / 'resumed/migration.json').read_text())['optimizer_and_rng_restored'])

    def test_model_or_sampling_change_rejected_during_resume(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            reference = root / 'reference'
            reference.mkdir()
            (reference / 'plan.json').write_text(json.dumps(dict(c0_checkpoint='unused',
                c0_checkpoint_sha256='unused', rm_probability=.5, conditional_single_drop_TAV=[.6, .2, .2],
                shared_test_masks_sha256='unused', baseline_directory='unused')))
            self.run_training(original, reference, root / 'old', 'prg', 1)
            path = root / 'old/training-state-latest.pt'
            state = torch.load(path, map_location='cpu', weights_only=False)
            state['plan']['rm_policy'] = 'uniform'
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, 'rm_policy'):
                self.run_training(extended, reference, root / 'bad', 'prg', 2, root / 'old')


if __name__ == '__main__':
    unittest.main()
