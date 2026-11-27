"""PR1 semantic/gradient checks. Authored for code-only delivery; not run yet."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
import test_missing_isolation as fixture
from models.prototype_residual import (
    FrozenC0PrototypeBank, PrototypePlusResidual, prototype_residual_objective)
from utils.prototype_residual_receiver import PrototypeResidualReceiver


class PrototypeResidualTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(137)
        np.random.seed(137)
        self.model, _, _ = fixture.make_model(False)
        with torch.no_grad():
            for name in ('text', 'audio', 'visual'):
                for sign in ('pos', 'neg'):
                    value = getattr(self.model, name + '_' + sign + '_protos')
                    value.copy_(torch.randn_like(value))
        self.residual = PrototypePlusResidual(8, 2, 12)
        self.receiver = PrototypeResidualReceiver(self.model, self.residual)
        raw = fixture.batch()
        self.batch = tuple(raw[:6]) + (torch.tensor([[1., 0.], [0., 1.], [1., 1.]]),)
        self.li, self.lm = raw[6:8]
        self.available = torch.tensor([[1, 1, 1], [0, 1, 1], [1, 0, 0]], dtype=torch.bool)
        self.complete = self.receiver.complete_reference(self.batch)

    def forward(self, mode='prototype_residual', available=None, batch=None, capture=False):
        return self.receiver.forward(self.batch if batch is None else batch,
            self.li, self.lm, self.available if available is None else available, mode, capture)

    def update(self, mse_weight=1., bce_weight=1.):
        optimizer = torch.optim.AdamW(self.receiver.parameters, lr=1e-3, weight_decay=0.)
        optimizer.zero_grad(set_to_none=True)
        stages = self.forward()
        objective = prototype_residual_objective(stages, self.complete, self.batch[6], mse_weight, bce_weight)
        objective[0].backward()
        optimizer.step()
        return stages, objective

    def test_zero_residual_is_exact_prototype_control_all_seven_patterns(self):
        for mode in ('TAV', 'TA', 'TV', 'AV', 'T', 'A', 'V'):
            a = torch.tensor([[m in mode for m in 'TAV']] * 3)
            baseline = self.forward('prototype', a)
            initialized = self.forward('prototype_residual', a)
            self.assertTrue(torch.equal(initialized['reconstruction'], baseline['reconstruction']))
            self.assertTrue(torch.equal(initialized['scores'], baseline['scores']))
            self.assertEqual(int(initialized['residual'].count_nonzero()), 0)
        changed = ~self.available
        self.assertFalse(torch.equal(self.forward()['reconstruction'][changed],
                                     self.forward('c0')['reconstruction'][changed]))

    def test_C0_control_is_exact_original_inference(self):
        for mode in ('TAV', 'TA', 'TV', 'AV', 'T', 'A', 'V'):
            a = torch.tensor([[m in mode for m in 'TAV']] * 3)
            with torch.no_grad():
                original = self.model(*self.batch[:6], self.li, self.lm,
                                      training=False, modality_available=a)
            self.assertTrue(torch.equal(self.forward('c0', a)['scores'], original[2]))

    def test_bank_exactly_matches_C0_original_prototype_padding(self):
        captured, handles = {}, []
        for name, segment, target in (('va2t', 0, 0), ('tv2a', 2, 1), ('ta2v', 1, 2)):
            def hook(module, inputs, output, key=target, part=segment):
                if key not in captured:
                    captured[key] = inputs[0].chunk(3, dim=-1)[part].detach()
            handles.append(getattr(self.model, name).register_forward_hook(hook))
        try:
            baseline = self.forward('c0')
        finally:
            for handle in handles:
                handle.remove()
        prior = torch.stack([captured[i] for i in range(3)], dim=1)
        torch.testing.assert_close(prior, baseline['prototype_lsr'], rtol=0, atol=0)

    def test_retrieval_tie_selects_negative_without_true_labels(self):
        with torch.no_grad():
            for projection in self.receiver.prototype_bank.projections:
                for parameter in projection.parameters():
                    parameter.zero_()
        context = self.forward('c0')['reconstruction']
        bank = self.receiver.prototype_bank(context)
        self.assertFalse(bool(bank['positive_selected'].any()))
        for i, decoder in enumerate(self.receiver.prototype_bank.decoders):
            selected = self.receiver.prototype_bank.prototypes[i, :, 1].unsqueeze(0).expand(3, -1, -1)
            # Retrieval's positive*pos + (1-positive)*neg produces contiguous
            # input. Match that layout to avoid a different GEMM kernel here.
            expected = decoder(selected.contiguous())
            torch.testing.assert_close(bank['prototype_lsr'][:, i], expected, rtol=0, atol=0)

    def test_available_LSR_and_complete_input_are_preserved_after_learning(self):
        self.update()
        for mode in ('prototype', 'residual', 'prototype_residual'):
            stages = self.forward(mode, capture=True)
            self.assertTrue(torch.equal(stages['original_lsr'][self.available],
                                        stages['revised_lsr'][self.available]))
            complete = torch.ones_like(self.available)
            self.assertTrue(torch.equal(self.forward(mode, complete)['scores'],
                                        self.forward('c0', complete)['scores']))

    def test_hidden_raw_contents_and_true_labels_cannot_change_prediction(self):
        self.update()
        poisoned = list(self.batch)
        for i, index in ((0, 0), (1, 4), (2, 2)):
            poisoned[index] = poisoned[index].masked_fill(~self.available[:, i, None, None], float('nan'))
        poisoned[6] = 1 - poisoned[6]
        reference, changed = self.forward(), self.forward(batch=poisoned)
        for key in ('scores', 'reconstruction', 'prototype_lsr', 'positive_selected'):
            self.assertTrue(torch.equal(reference[key], changed[key]), key)

    def test_MSE_only_uses_removed_positions_and_detaches_complete_target(self):
        stages = self.forward()
        target = self.complete.clone().requires_grad_()
        total, mse, _ = prototype_residual_objective(stages, target, self.batch[6], 1., 0.)
        torch.testing.assert_close(mse, F.mse_loss(stages['reconstruction'][~self.available],
                                                target.detach()[~self.available]))
        poisoned = target.detach().masked_fill(self.available[:, :, None, None], float('nan'))
        torch.testing.assert_close(total, prototype_residual_objective(
            stages, poisoned, self.batch[6], 1., 0.)[0])
        total.backward()
        self.assertIsNone(target.grad)

    def test_BCE_alone_reaches_residual_through_frozen_original_backend(self):
        stages = self.forward()
        total, _, bce = prototype_residual_objective(stages, self.complete, self.batch[6], 0., 1.)
        self.assertTrue(bce.requires_grad)
        total.backward()
        self.assertGreater(sum(float(p.grad.square().sum()) for p in self.receiver.parameters
                               if p.grad is not None), 0.)
        self.receiver.assert_unchanged()

    def test_two_steps_reach_body_without_zero_gate_or_output_LayerNorm(self):
        optimizer = torch.optim.AdamW(self.receiver.parameters, lr=1e-3, weight_decay=0.)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            stages = self.forward()
            prototype_residual_objective(stages, self.complete, self.batch[6], 1., 0.)[0].backward()
            head = sum(float(p.grad.square().sum()) for net in self.residual.residual_nets
                       for p in net[-1].parameters() if p.grad is not None)
            body = sum(float(p.grad.square().sum()) for net in self.residual.residual_nets
                       for p in net[0].parameters() if p.grad is not None)
            self.assertGreater(head, 0.)
            if step == 0:
                self.assertEqual(body, 0.)
            else:
                self.assertGreater(body, 0.)
            optimizer.step()
        self.assertFalse(any(isinstance(module, torch.nn.LayerNorm) for module in self.residual.modules()))

    def test_frozen_receiver_and_prototype_snapshot_never_update(self):
        self.update()
        self.receiver.assert_unchanged()
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in self.model.parameters()))
        self.assertTrue(all(not p.requires_grad and p.grad is None
                            for p in self.receiver.prototype_bank.parameters()))

    def test_direct_residual_ignores_unavailable_source_LSR(self):
        self.update()
        base = self.forward('c0')
        context = base['reconstruction'].detach()
        poisoned = context.masked_fill(~self.available[:, :, None, None], float('nan'))
        ref = self.residual(context, self.available, base['prototype_lsr'])
        alt = self.residual(poisoned, self.available, base['prototype_lsr'])
        self.assertTrue(torch.equal(ref['residual'], alt['residual']))
        self.assertTrue(torch.equal(ref['reconstruction'], alt['reconstruction']))

    def test_single_modality_and_mixed_batches_have_finite_backward(self):
        for mode in ('TA', 'TV', 'AV', 'T', 'A', 'V'):
            self.residual.zero_grad(set_to_none=True)
            a = torch.tensor([[m in mode for m in 'TAV']] * 3)
            stages = self.forward(available=a)
            loss = prototype_residual_objective(stages, self.complete, self.batch[6])[0]
            self.assertTrue(bool(torch.isfinite(loss)))
            loss.backward()
            self.assertTrue(all(p.grad is None or bool(torch.isfinite(p.grad).all())
                                for p in self.receiver.parameters))

    def test_exception_removes_all_injection_hooks(self):
        with patch.object(self.model.agg, 'forward', side_effect=RuntimeError('probe')):
            with self.assertRaisesRegex(RuntimeError, 'probe'):
                self.forward()
        for name in ('text', 'audio', 'visual'):
            self.assertFalse(getattr(self.model, name + '_attention')._forward_hooks)

    def test_ablation_without_prototype_is_an_explicit_mode(self):
        self.update()
        result = self.forward('residual')
        torch.testing.assert_close(result['reconstruction'][~self.available],
                                   result['residual'][~self.available], rtol=0, atol=0)
        pure = self.forward('prototype')
        torch.testing.assert_close(pure['reconstruction'][~self.available],
                                   pure['prototype_lsr'][~self.available], rtol=0, atol=0)

    def test_complete_batch_has_no_residual_gradient(self):
        stages = self.forward(available=torch.ones_like(self.available))
        total, mse, _ = prototype_residual_objective(stages, self.complete, self.batch[6])
        self.assertEqual(float(mse), 0.)
        self.assertFalse(total.requires_grad)

    def test_initialization_preserves_global_RNG_and_checkpoint_roundtrip(self):
        state = torch.get_rng_state().clone()
        other = PrototypePlusResidual(8, 2, 12)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.update()
        other.load_state_dict(copy.deepcopy(self.residual.state_dict()), strict=True)
        baseline = self.forward('c0')
        expected = self.residual(baseline['reconstruction'], self.available, baseline['prototype_lsr'])
        actual = other(baseline['reconstruction'], self.available, baseline['prototype_lsr'])
        self.assertTrue(torch.equal(expected['reconstruction'], actual['reconstruction']))

    def test_C0_prototype_snapshot_is_copied_not_aliased(self):
        bank = FrozenC0PrototypeBank(self.model)
        expected = bank.prototypes.clone()
        with torch.no_grad():
            self.model.text_pos_protos.add_(100.)
        self.assertTrue(torch.equal(bank.prototypes, expected))

    def test_invalid_dimensions_masks_modes_and_weights_rejected(self):
        for width in (0, -1, True):
            with self.assertRaises(ValueError):
                PrototypePlusResidual(8, 2, width)
        with self.assertRaises(ValueError):
            self.forward('oracle')
        with self.assertRaises(ValueError):
            self.forward(available=torch.zeros_like(self.available))
        stages = self.forward()
        for weights in ((0., 0.), (-1., 1.), (float('nan'), 1.)):
            with self.assertRaises(ValueError):
                prototype_residual_objective(stages, self.complete, self.batch[6], *weights)

    def test_cli_defaults_and_pure_MSE_control(self):
        from train_prototype_residual import parse_args
        base = ['--phase', 'train', '--run-dir', '/tmp/pr1-test',
                '--c0-reference-run', '/tmp/c0-reference']
        args = parse_args(base)
        self.assertEqual((args.mse_weight, args.bce_weight), (1., 1.))
        self.assertEqual(args.selection, 'missing_f1')
        self.assertEqual(args.device, 'cpu')
        args = parse_args(base + ['--bce-weight', '0'])
        self.assertEqual(args.selection, 'missing_mse')


if __name__ == '__main__':
    unittest.main()
