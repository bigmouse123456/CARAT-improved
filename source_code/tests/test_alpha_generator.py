"""CPU checks of evidence isolation, legacy equivalence and G1/G2 supervision."""
from pathlib import Path
import sys
import copy
import contextlib
import io
import logging
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
from models.alpha_generator import (LabelEvidenceGenerator, observed_alpha_mse_legacy_scale,
                                    missing_alpha_bce)
from models.models import CARAT
from test_missing_isolation import make_model, batch


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(37)
        np.random.seed(37)
        self.labels = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])

    def model(self, mode, aligned=True):
        base, configs, task = make_model(False, aligned=aligned)
        task = copy.deepcopy(task)
        task.alpha_generator = mode
        task.alpha_generation_weight = .1
        task.alpha_generator_width = 16
        task.alpha_generator_heads = 2
        model = CARAT(*configs, task)
        result = model.load_state_dict(base.state_dict(), strict=False)
        self.assertFalse(result.unexpected_keys)
        self.assertTrue(all(k.startswith('alpha_evidence_generator.') for k in result.missing_keys))
        return base, model, configs, task

    def test_constructor_preserves_legacy_rng_and_parameters(self):
        _, configs, task = make_model(False)
        models, states = [], []
        for mode in ['none', 'control', 'cross_attention']:
            t = copy.deepcopy(task)
            t.alpha_generator = mode
            t.alpha_generator_width = 16
            t.alpha_generator_heads = 2
            torch.manual_seed(12)
            models.append(CARAT(*configs, t))
            states.append(torch.get_rng_state())
        for model, state in zip(models[1:], states[1:]):
            self.assertTrue(torch.equal(states[0], state))
            for k, v in models[0].state_dict().items():
                torch.testing.assert_close(v, model.state_dict()[k], rtol=0, atol=0)

    def test_missing_source_nan_invariance_and_zero_gradient(self):
        g = LabelEvidenceGenerator(8, 2, 16, 2)
        sequences = [torch.randn(3, n, 8, requires_grad=True) for n in [4, 5, 6]]
        masks = [torch.ones(3, n, dtype=torch.bool) for n in [4, 5, 6]]
        available = torch.tensor([[0, 1, 1], [1, 0, 1], [0, 0, 1]], dtype=torch.bool)
        expected = g(sequences, masks, available)
        altered = [x.detach().masked_fill(~available[:, i, None, None], float('nan'))
                   for i, x in enumerate(sequences)]
        actual = g(altered, masks, available)
        for x, y in zip(expected, actual):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        sum(x.square().mean() for x in expected).backward()
        for i, x in enumerate(sequences):
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertEqual(float(x.grad[~available[:, i]].abs().sum()), 0.)
            self.assertGreater(float(x.grad[available[:, i]].abs().sum()), 0.)

    def test_padding_and_sequence_lengths_do_not_create_evidence(self):
        g = LabelEvidenceGenerator(8, 2, 16, 2)
        seq = [torch.randn(3, n, 8) for n in [4, 5, 6]]
        masks = [torch.ones(x.shape[:2], dtype=torch.bool) for x in seq]
        available = torch.tensor([[0, 1, 1]] * 3, dtype=torch.bool)
        expected = g(seq, masks, available)
        extended = [torch.cat([x, torch.full((3, 3, 8), float('nan'))], dim=1) for x in seq]
        extended_masks = [torch.cat([x, torch.zeros(3, 3, dtype=torch.bool)], dim=1) for x in masks]
        for x, y in zip(expected, g(extended, extended_masks, available)):
            torch.testing.assert_close(x, y, rtol=2e-5, atol=2e-6)
        with self.assertRaises(ValueError):
            g(seq, [torch.zeros_like(x) for x in masks], available)

    def test_output_responds_to_observed_content_and_trains_queries(self):
        g = LabelEvidenceGenerator(8, 2, 16, 2)
        seq = [torch.randn(3, 4, 8, requires_grad=True) for _ in range(3)]
        masks = [torch.ones(3, 4, dtype=torch.bool)] * 3
        available = torch.tensor([[0, 1, 1]] * 3, dtype=torch.bool)
        out = g(seq, masks, available)[0]
        changed = [x.detach().clone() for x in seq]
        changed[1] = -changed[1]
        self.assertGreater(float((out - g(changed, masks, available)[0]).abs().max()), 1e-4)
        (out * torch.randn_like(out)).sum().backward()
        self.assertGreater(float(g.label_queries.weight.grad.abs().sum()), 0.)
        self.assertGreater(float(g.cross_attention.in_proj_weight.grad.abs().sum()), 0.)

    def test_observed_alpha_keeps_original_batch_denominator(self):
        predictions = [torch.full((3, 2, 4), v, requires_grad=True) for v in [1., 2., 3.]]
        targets = [torch.zeros_like(x) for x in predictions]
        available = torch.tensor([[1, 1, 1], [0, 1, 1], [0, 0, 1]], dtype=torch.bool)
        targets = [x.masked_fill(~available[:, i, None, None], float('nan')) for i, x in enumerate(targets)]
        loss = observed_alpha_mse_legacy_scale(predictions, targets, available)
        self.assertAlmostEqual(float(loss), 12., places=5)  # 1/3 + 4*2/3 + 9
        loss.backward()
        for i, x in enumerate(predictions):
            self.assertEqual(float(x.grad[~available[:, i]].abs().sum()), 0.)
        empty = observed_alpha_mse_legacy_scale(predictions, targets, torch.zeros_like(available))
        self.assertEqual(float(empty), 0.)

    def test_missing_bce_trains_positive_and_negative_only_selected_pairs(self):
        logits = [torch.zeros(3, 2, requires_grad=True) for _ in range(3)]
        available = torch.tensor([[0, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=torch.bool)
        loss = missing_alpha_bce(logits, self.labels, available)
        self.assertAlmostEqual(float(loss), float(np.log(2)), places=6)
        loss.backward()
        self.assertLess(float(logits[0].grad[0, 0]), 0)
        self.assertGreater(float(logits[0].grad[0, 1]), 0)
        self.assertGreater(float(logits[1].grad[1, 0]), 0)
        self.assertLess(float(logits[1].grad[1, 1]), 0)
        for i, x in enumerate(logits):
            self.assertEqual(float(x.grad[available[:, i]].abs().sum()), 0.)

    def test_full_input_recovers_legacy_loss_gradients_and_buffers(self):
        for mode in ['control', 'cross_attention']:
            base, modified, _, _ = self.model(mode)
            inputs = batch()
            outputs = []
            for model in [base, modified]:
                np.random.seed(42)
                loss, *_, scores = model(*inputs, groundTruth_labels=self.labels)
                loss.backward()
                outputs.append((loss, scores))
            for x, y in zip(*outputs):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
            for name, p in base.named_parameters():
                q = dict(modified.named_parameters())[name]
                if p.grad is not None:
                    torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
            for k, v in base.state_dict().items():
                torch.testing.assert_close(v, modified.state_dict()[k], rtol=0, atol=0)
            self.assertEqual(modified.last_missing_metrics['alpha_missing_bce'], 0.)
            if mode == 'cross_attention':
                self.assertTrue(all(p.grad is None for p in modified.alpha_evidence_generator.parameters()))

    def test_only_missing_alpha_is_replaced_in_mixed_batch(self):
        base, modified, _, _ = self.model('cross_attention')
        inputs = batch()
        available = torch.tensor([[0, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=torch.bool)
        with torch.no_grad():
            old = base(*inputs, training=False, return_alpha=True, modality_available=available)
            new = modified(*inputs, training=False, return_alpha=True, modality_available=available)
        for i, (x, y) in enumerate(zip(old, new)):
            torch.testing.assert_close(x[available[:, i]], y[available[:, i]], rtol=0, atol=0)
            if (~available[:, i]).any():
                self.assertGreater(float((x[~available[:, i]] - y[~available[:, i]]).abs().sum()), 0.)

    def test_g1_objective_is_exact_masking_plus_missing_bce(self):
        base, control, _, _ = self.model('control')
        inputs = batch()
        available = torch.tensor([[0, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=torch.bool)
        results = []
        for m in [base, control]:
            np.random.seed(42)
            results.append(m(*inputs, groundTruth_labels=self.labels, modality_available=available)[0])
        old = base.last_missing_metrics
        new = control.last_missing_metrics
        expected = results[0] + (new['alpha_mse'] - old['alpha_mse']) * control.task_config.aug_mse_weight
        expected = expected + .1 * new['alpha_missing_bce']
        torch.testing.assert_close(results[1], expected, rtol=1e-6, atol=1e-6)
        for key in ['recon_mse', 'beta_mse', 'contrastive_current_entries']:
            self.assertEqual(old[key], new[key])
        for k, v in base.state_dict().items():
            torch.testing.assert_close(v, control.state_dict()[k], rtol=0, atol=0)

    def test_all_patterns_finite_and_generator_gets_gradient(self):
        for mode in ['control', 'cross_attention']:
            for pattern in ['TAV', 'TA', 'TV', 'AV', 'T', 'A', 'V']:
                _, m, _, _ = self.model(mode)
                loss, *_, scores = m(*batch(), groundTruth_labels=self.labels,
                    modality_available=[[x in pattern for x in 'TAV']] * 3)
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(torch.isfinite(scores).all())
                loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
                if mode == 'cross_attention' and pattern != 'TAV':
                    self.assertGreater(float(m.alpha_evidence_generator.cross_attention.in_proj_weight.grad.abs().sum()), 0.)

    def test_actual_training_entry_uses_no_teacher(self):
        import main
        _, m, _, _ = self.model('cross_attention')
        inputs = batch()
        args = SimpleNamespace(n_display=1000, rm_seed=1000001, rm_prob=1.,
            rm_modality_probs=[1., 0., 0.], epochs=20, use_label_fusion=False,
            gradient_accumulation_steps=1, alpha_supervision='none', lr=.001, warmup_proportion=.1)
        main.logger = logging.getLogger('generator-training-test')
        optimizer, scheduler, m = main.prep_optimizer(args, m, 5100)
        before = m.alpha_evidence_generator.cross_attention.in_proj_weight.detach().clone()
        with patch.object(main, 'complete_alpha_reference', side_effect=AssertionError('No teacher')):
            main.train_epoch(0, args, m, [tuple(inputs[:6]) + (self.labels,)] * 2, torch.device('cpu'),
                1, optimizer, scheduler, 0, label_input=inputs[6], label_mask=inputs[7])
        self.assertEqual(optimizer.state[m.alpha_evidence_generator.cross_attention.in_proj_weight]['step'], 2)
        self.assertGreater(float((m.alpha_evidence_generator.cross_attention.in_proj_weight - before).abs().sum()), 0.)

    def test_unaligned_ctc_and_checkpoint_reload(self):
        _, m, configs, task = self.model('cross_attention', aligned=False)
        loss, *_ = m(*batch(unaligned=True), groundTruth_labels=self.labels, modality_available=[[0, 1, 1]] * 3)
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.a2t_ctc.parameters()))
        restored = CARAT(*configs, task)
        CARAT.init_preweight(restored, copy.deepcopy(m.state_dict()), task_config=task)
        for k, v in m.state_dict().items():
            torch.testing.assert_close(v, restored.state_dict()[k], rtol=0, atol=0)

    def test_cli_modes_and_conflicts(self):
        import main
        for mode in ['control', 'cross_attention']:
            argv = ['main.py', '--do_train', '--aligned', '--rm_prob', '.5', '--alpha_generator', mode]
            with patch.object(sys, 'argv', argv):
                args = main.get_args()
            self.assertEqual(args.alpha_generator, mode)
            for extra in [['--beta_gate'], ['--conditional_proto'], ['--missing_isolation'],
                          ['--use_label_fusion'], ['--alpha_supervision', 'mask'],
                          ['--rm_schedule', 'linear'], ['--alpha_generation_weight', '0'],
                          ['--alpha_generation_weight', 'nan']]:
                with patch.object(sys, 'argv', argv + extra), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        main.get_args()


if __name__ == '__main__':
    unittest.main(verbosity=2)
