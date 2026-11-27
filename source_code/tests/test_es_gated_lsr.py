"""E_S masking, prototype query gradients, exact fallback and RM pairing."""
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
from models.es_gated_lsr import ESPrototypeReconstructor, LabelSharedSemantic
from models.c0_gated_lsr import C0GatedReconstructor, gated_lsr_objective, sample_gated_availability
from utils.prototype_residual_receiver import PrototypeResidualReceiver


class ESLSRTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(137)
        self.model, _, _ = fixture.make_model(False)
        with torch.no_grad():
            for name in ('text', 'audio', 'visual'):
                for sign in ('pos', 'neg'):
                    value = getattr(self.model, name + '_' + sign + '_protos')
                    value.copy_(torch.randn_like(value))
        raw = fixture.batch()
        self.batch = tuple(raw[:6]) + (torch.tensor([[1., 0.], [0., 1.], [1., 1.]]),)
        self.li, self.lm = raw[6:8]
        self.a = torch.tensor([[1, 1, 1], [0, 1, 1], [1, 0, 0]], dtype=torch.bool)

    def make(self, architecture='es1'):
        torch.manual_seed(1)
        if architecture == 'prg':
            net = C0GatedReconstructor(8, 2, 12)
        else:
            net = ESPrototypeReconstructor(8, 2, 12, architecture, 8)
        receiver = PrototypeResidualReceiver(self.model, net)
        if architecture != 'prg':
            net.bind_prototype_memory(receiver.prototype_bank)
        return receiver

    def forward(self, receiver, available=None, batch=None, mode='prototype_residual', capture=False):
        return receiver.forward(self.batch if batch is None else batch, self.li, self.lm,
                                self.a if available is None else available, mode, capture)

    def test_all_architectures_exact_C0_at_zero_gates_seven_conditions(self):
        for architecture in ('prg', 'es1', 'es2'):
            receiver = self.make(architecture)
            for mode in ('TAV', 'TA', 'TV', 'AV', 'T', 'A', 'V'):
                a = torch.tensor([[m in mode for m in 'TAV']] * 3)
                c0 = self.forward(receiver, a, mode='c0')
                stages = self.forward(receiver, a)
                self.assertTrue(torch.equal(stages['scores'], c0['scores']), (architecture, mode))
                self.assertTrue(torch.equal(stages['reconstruction'], c0['reconstruction']))
            receiver.assert_unchanged()

    def test_hidden_LSR_NaN_is_excluded_from_shared_attention(self):
        encoder = LabelSharedSemantic(8, 2, 8)
        x = torch.randn(3, 3, 2, 8)
        poisoned = x.masked_fill(~self.a[:, :, None, None], float('nan'))
        torch.testing.assert_close(encoder(x, self.a), encoder(poisoned, self.a), rtol=0, atol=0)
        for m in range(3):
            a = torch.zeros_like(self.a)
            a[:, m] = True
            result = encoder(x, a)
            self.assertEqual(tuple(result.shape), (3, 2, 8))
            self.assertTrue(bool(torch.isfinite(result).all()))

    def test_shared_attention_has_no_cross_sample_interaction(self):
        encoder = LabelSharedSemantic(8, 2, 8).eval()
        x = torch.randn(3, 3, 2, 8)
        changed = x.clone()
        changed[0] = 100 * torch.randn_like(changed[0])
        a = torch.ones_like(self.a)
        reference, altered = encoder(x, a), encoder(changed, a)
        torch.testing.assert_close(reference[1:], altered[1:], rtol=0, atol=0)
        self.assertGreater(float((reference[0] - altered[0]).abs().max()), 1e-5)

    def test_missing_raw_NaN_and_true_labels_do_not_affect_open_gate_outputs(self):
        poisoned = list(self.batch)
        for m, index in ((0, 0), (1, 4), (2, 2)):
            poisoned[index] = poisoned[index].masked_fill(~self.a[:, m, None, None], float('nan'))
        poisoned[6] = 1 - poisoned[6]
        for architecture in ('es1', 'es2'):
            receiver = self.make(architecture)
            with torch.no_grad():
                receiver.reconstructor.gate_values.fill_(.3)
                for net in receiver.reconstructor.residual_nets:
                    net[-1].weight.normal_(std=.01)
            ref, alt = self.forward(receiver), self.forward(receiver, batch=poisoned)
            for key in ('scores', 'reconstruction', 'es_representation', 'prototype_lsr'):
                self.assertTrue(torch.equal(ref[key], alt[key]), (architecture, key))

    def test_closed_gate_auxiliary_trains_semantics_by_second_step(self):
        for architecture in ('es1', 'es2'):
            receiver = self.make(architecture)
            net = receiver.reconstructor
            optimizer = torch.optim.AdamW(receiver.parameters, lr=.001, weight_decay=0.)
            full = receiver.complete_reference(self.batch)
            for step in range(2):
                optimizer.zero_grad(set_to_none=True)
                stages = self.forward(receiver)
                _, mse, bce = gated_lsr_objective(stages, full, self.batch[6])
                gate_gradient = torch.autograd.grad(bce, net.gate_values, retain_graph=True)[0]
                self.assertGreater(float(gate_gradient.square().sum()), 0.)
                mse.backward()
                semantic_grad = sum(float(p.grad.square().sum()) for p in net.shared_semantic.parameters()
                                    if p.grad is not None)
                head_grad = sum(float(p.grad.square().sum()) for n in net.residual_nets
                                for p in n[-1].parameters() if p.grad is not None)
                self.assertGreater(head_grad, 0.)
                if step > 0 or architecture == 'es2':
                    self.assertGreater(semantic_grad, 0.)
                else:
                    self.assertEqual(semantic_grad, 0.)
                if architecture == 'es2':
                    self.assertGreater(sum(float(p.grad.square().sum()) for p in net.query_maps.parameters()
                                           if p.grad is not None), 0.)
                optimizer.step()
                self.assertEqual(float(net.gate_values.abs().max()), 0.)  # MSE bypasses gate.
                receiver.assert_unchanged()

    def test_ES2_sign_weights_normalized_and_sample_conditioned(self):
        receiver = self.make('es2')
        net = receiver.reconstructor
        shared = torch.randn(3, 2, 8, requires_grad=True)
        first, weights = net.conditional_prior(shared)
        second, other_weights = net.conditional_prior(shared + torch.randn_like(shared))
        self.assertEqual(tuple(weights.shape), (3, 3, 2, 2))
        torch.testing.assert_close(weights.sum(-1), torch.ones(3, 3, 2))
        self.assertGreater(float((weights - other_weights).abs().max()), 1e-5)
        self.assertGreater(float((first - second).abs().max()), 1e-5)
        first.square().mean().backward()
        self.assertGreater(float(shared.grad.square().sum()), 0.)
        receiver.assert_unchanged()

    def test_ES1_retains_original_prior_ES2_uses_its_conditional_prior(self):
        for architecture in ('es1', 'es2'):
            receiver = self.make(architecture)
            stages = self.forward(receiver)
            original = self.forward(receiver, mode='c0')
            if architecture == 'es1':
                self.assertTrue(torch.equal(stages['prototype_lsr'], original['prototype_lsr']))
            else:
                self.assertFalse(torch.equal(stages['prototype_lsr'], original['prototype_lsr']))
                self.assertIn('conditional_prototype_probabilities', stages)

    def test_observed_slots_and_full_input_preserved_after_opening_gate(self):
        for architecture in ('es1', 'es2'):
            receiver = self.make(architecture)
            with torch.no_grad():
                receiver.reconstructor.gate_values.fill_(.5)
            result = self.forward(receiver, capture=True)
            self.assertTrue(torch.equal(result['original_lsr'][self.a], result['revised_lsr'][self.a]))
            full = torch.ones_like(self.a)
            self.assertTrue(torch.equal(self.forward(receiver, full)['scores'],
                                       self.forward(receiver, full, mode='c0')['scores']))

    def test_checkpoint_includes_readonly_memory_and_roundtrip_exact(self):
        first = self.make('es2')
        state = copy.deepcopy(first.reconstructor.state_dict())
        second = self.make('es2')
        second.reconstructor.load_state_dict(state, strict=True)
        self.assertTrue(torch.equal(self.forward(first)['candidate_reconstruction'],
                                    self.forward(second)['candidate_reconstruction']))
        self.assertTrue(all(not p.requires_grad for p in second.prototype_bank.parameters()))
        second.assert_unchanged()

    def test_uniform_and_biased_RM_rates_and_matched_severity(self):
        common = dict(rm_probability=.5, double_missing_conditional_probability=.3)
        masks = {}
        for policy, weights in [('text_biased', [.6, .2, .2]), ('uniform', [1/3]*3)]:
            plan = dict(common, conditional_single_drop_TAV=weights)
            masks[policy] = sample_gated_availability(60000, plan, np.random.default_rng(1), 'cpu')
            a = masks[policy]
            self.assertTrue(bool(a.any(1).all()))
            singles = a[a.sum(1) == 2]
            rates = (~singles).float().mean(0)
            torch.testing.assert_close(rates, torch.tensor(weights), atol=.013, rtol=0)
        self.assertTrue(torch.equal(masks['uniform'].sum(1), masks['text_biased'].sum(1)))

    def test_small_training_all_six_arms_and_paired_masks(self):
        import train_es_gated_lsr as trainer
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference = root / 'reference'
            reference.mkdir()
            (reference / 'plan.json').write_text(json.dumps(dict(c0_checkpoint='unused',
                c0_checkpoint_sha256='unused', rm_probability=.5, conditional_single_drop_TAV=[.6, .2, .2],
                shared_test_masks_sha256='unused', baseline_directory='unused')))
            datasets = {'train': TensorDataset(*self.batch), 'valid': TensorDataset(*self.batch)}
            for policy in ('text_biased', 'uniform'):
                hashes = []
                for architecture in ('prg', 'es1', 'es2'):
                    receiver = self.make(architecture)
                    folder = root / (policy + '_' + architecture)
                    options = trainer.parse_args(['--phase', 'train', '--run-dir', str(folder),
                        '--c0-reference-run', str(reference), '--epochs', '1', '--batch-size', '3',
                        '--architecture', architecture, '--rm-policy', policy])
                    with patch.object(trainer, 'construct', return_value=(object(), receiver)), \
                         patch.object(trainer, 'datasets_and_labels', return_value=(datasets, self.li, self.lm)):
                        trainer.train(options, torch.device('cpu'))
                    history = json.loads((folder / 'training-history.json').read_text())
                    completion = json.loads((folder / 'training-completed.json').read_text())
                    hashes.append(history[0]['sampling_masks_sha256'])
                    self.assertFalse(completion['test_evaluated'])
                    self.assertGreaterEqual(completion['best']['score'], .0)
                    self.assertEqual(json.loads((folder / 'plan.json').read_text())['rm_policy'], policy)
                self.assertEqual(len(set(hashes)), 1)


if __name__ == '__main__':
    unittest.main()
