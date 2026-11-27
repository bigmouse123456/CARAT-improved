"""Check true C0 fallback, closed-gate learning, leakage and matched sampling."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
import test_missing_isolation as fixture
from models.c0_gated_lsr import (C0GatedReconstructor, gated_lsr_objective,
                                  sample_gated_availability)
from utils.prototype_residual_receiver import PrototypeResidualReceiver


class C0GatedTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(137)
        self.model, _, _ = fixture.make_model(False)
        with torch.no_grad():
            for name in ('text', 'audio', 'visual'):
                for sign in ('pos', 'neg'):
                    value = getattr(self.model, name + '_' + sign + '_protos')
                    value.copy_(torch.randn_like(value))
        self.net = C0GatedReconstructor(8, 2, 12)
        self.receiver = PrototypeResidualReceiver(self.model, self.net)
        raw = fixture.batch()
        self.batch = tuple(raw[:6]) + (torch.tensor([[1., 0.], [0., 1.], [1., 1.]]),)
        self.li, self.lm = raw[6:8]
        self.available = torch.tensor([[1, 1, 1], [0, 1, 1], [1, 0, 0]], dtype=torch.bool)
        self.complete = self.receiver.complete_reference(self.batch)

    def forward(self, mode='prototype_residual', available=None, batch=None, capture=False):
        return self.receiver.forward(self.batch if batch is None else batch,
            self.li, self.lm, self.available if available is None else available, mode, capture)

    def test_zero_gate_exact_C0_both_arms_all_seven_modes(self):
        for mode in ('TAV', 'TA', 'TV', 'AV', 'T', 'A', 'V'):
            a = torch.tensor([[m in mode for m in 'TAV']] * 3)
            c0 = self.forward('c0', a)
            for arm in ('prototype_residual', 'residual'):
                initial = self.forward(arm, a, capture=True)
                self.assertTrue(torch.equal(initial['scores'], c0['scores']))
                self.assertTrue(torch.equal(initial['reconstruction'], c0['reconstruction']))

    def test_closed_gate_MSE_trains_head_BCE_trains_gate(self):
        stages = self.forward()
        _, mse, bce = gated_lsr_objective(stages, self.complete, self.batch[6])
        mse.backward(retain_graph=True)
        self.assertGreater(sum(float(p.grad.square().sum()) for n in self.net.residual_nets
                               for p in n[-1].parameters() if p.grad is not None), 0.)
        self.assertIsNone(self.net.gate_values.grad)
        self.net.zero_grad(set_to_none=True)
        bce.backward()
        self.assertGreater(float(self.net.gate_values.grad.square().sum()), 0.)
        self.assertEqual(sum(float(p.grad.square().sum()) for n in self.net.residual_nets
                             for p in n.parameters() if p.grad is not None), 0.)
        self.receiver.assert_unchanged()

    def test_after_update_body_learns_and_frozen_C0_stays_unchanged(self):
        optimizer = torch.optim.AdamW(self.receiver.parameters, lr=.001, weight_decay=0.)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = gated_lsr_objective(self.forward(), self.complete, self.batch[6])
            loss.backward()
            body = sum(float(p.grad.square().sum()) for n in self.net.residual_nets
                       for p in n[0].parameters() if p.grad is not None)
            self.assertEqual(body, 0.) if step == 0 else self.assertGreater(body, 0.)
            optimizer.step()
            self.net.project_gates()
        self.assertTrue(bool(((self.net.gate_values >= 0) & (self.net.gate_values <= 1)).all()))
        self.receiver.assert_unchanged()

    def test_gate_one_is_candidate_and_observed_slots_full_input_preserved(self):
        with torch.no_grad():
            self.net.gate_values.fill_(1.)
        stages = self.forward(capture=True)
        torch.testing.assert_close(stages['reconstruction'][~self.available],
                                   stages['candidate_reconstruction'][~self.available])
        self.assertTrue(torch.equal(stages['original_lsr'][self.available],
                                    stages['revised_lsr'][self.available]))
        full = torch.ones_like(self.available)
        self.assertTrue(torch.equal(self.forward(available=full)['scores'],
                                    self.forward('c0', full)['scores']))

    def test_severity_gates_are_independent_and_projection_bounded(self):
        with torch.no_grad():
            self.net.gate_values[0].fill_(.2)
            self.net.gate_values[1].fill_(.8)
        stages = self.forward()
        torch.testing.assert_close(stages['gates'][1, 0], torch.full((2,), .2))
        torch.testing.assert_close(stages['gates'][2, 1], torch.full((2,), .8))
        self.assertEqual(int(stages['gates'][self.available].count_nonzero()), 0)
        with torch.no_grad():
            self.net.gate_values[0].fill_(-3.)
            self.net.gate_values[1].fill_(4.)
        self.net.project_gates()
        self.assertEqual(float(self.net.gate_values.min()), 0.)
        self.assertEqual(float(self.net.gate_values.max()), 1.)

    def test_hidden_raw_NaN_and_truth_cannot_change_open_gate_prediction(self):
        with torch.no_grad():
            self.net.gate_values.fill_(.3)
            for n in self.net.residual_nets:
                n[-1].bias.fill_(.1)
        poisoned = list(self.batch)
        for i, index in ((0, 0), (1, 4), (2, 2)):
            poisoned[index] = poisoned[index].masked_fill(~self.available[:, i, None, None], float('nan'))
        poisoned[6] = 1 - poisoned[6]
        ref, changed = self.forward(), self.forward(batch=poisoned)
        for key in ('scores', 'reconstruction', 'candidate_reconstruction', 'gates'):
            self.assertTrue(torch.equal(ref[key], changed[key]), key)

    def test_auxiliary_MSE_excludes_observed_targets_and_detaches_reference(self):
        stages = self.forward()
        target = self.complete.clone().requires_grad_()
        loss = gated_lsr_objective(stages, target, self.batch[6])[0]
        poisoned = target.detach().masked_fill(self.available[:, :, None, None], float('nan'))
        torch.testing.assert_close(loss, gated_lsr_objective(stages, poisoned, self.batch[6])[0])
        loss.backward()
        self.assertIsNone(target.grad)

    def test_no_prototype_arm_candidate_independent_of_bank(self):
        c0 = self.forward('c0')
        x, prior = c0['reconstruction'], c0['prototype_lsr']
        with torch.no_grad():
            self.net.gate_values.fill_(.5)
        a = self.net(x, self.available, prior, 'residual')
        b = self.net(x, self.available, prior + 100, 'residual')
        self.assertTrue(torch.equal(a['candidate_reconstruction'], b['candidate_reconstruction']))
        self.assertTrue(torch.equal(a['reconstruction'], b['reconstruction']))

    def test_checkpoint_roundtrip_and_initial_RNG_preservation(self):
        state = torch.get_rng_state().clone()
        other = C0GatedReconstructor(8, 2, 12)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        other.load_state_dict(copy.deepcopy(self.net.state_dict()), strict=True)
        self.assertTrue(torch.equal(other.gate_values, self.net.gate_values))

    def test_matched_sampling_covers_seven_conditions_at_planned_rates(self):
        plan = dict(rm_probability=.5, double_missing_conditional_probability=.3,
                    conditional_single_drop_TAV=[.6, .2, .2])
        a = sample_gated_availability(30000, plan, np.random.default_rng(1), 'cpu')
        b = sample_gated_availability(30000, plan, np.random.default_rng(1), 'cpu')
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(bool(a.any(1).all()))
        for count, probability in ((3, .5), (2, .35), (1, .15)):
            self.assertAlmostEqual(float((a.sum(1) == count).float().mean()), probability, delta=.012)
        self.assertEqual(len(torch.unique(a, dim=0)), 7)

    def test_tiny_training_selects_validation_checkpoint_and_records_masks(self):
        import train_c0_gated_lsr as trainer
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference = root / 'reference'
            reference.mkdir()
            (reference / 'plan.json').write_text(json.dumps(dict(c0_checkpoint='unused',
                c0_checkpoint_sha256='unused', rm_probability=.5,
                conditional_single_drop_TAV=[.6, .2, .2],
                shared_test_masks_sha256='unused', baseline_directory='unused')))
            options = trainer.parse_args(['--phase', 'train', '--run-dir', str(root / 'run'),
                '--c0-reference-run', str(reference), '--epochs', '1', '--batch-size', '3'])
            datasets = {'train': TensorDataset(*self.batch), 'valid': TensorDataset(*self.batch)}
            with patch.object(trainer, 'construct', return_value=(object(), self.receiver)), \
                 patch.object(trainer, 'datasets_and_labels', return_value=(datasets, self.li, self.lm)):
                trainer.train(options, torch.device('cpu'))
            history = json.loads((root / 'run/training-history.json').read_text())
            completion = json.loads((root / 'run/training-completed.json').read_text())
            self.assertEqual(len(history), 1)
            self.assertEqual(sum(history[0]['pattern_counts'].values()), 3)
            self.assertEqual(len(history[0]['sampling_masks_sha256']), 64)
            self.assertFalse(completion['test_evaluated'])
            self.assertIn(completion['best']['epoch'], (0, 1))


if __name__ == '__main__':
    unittest.main()
