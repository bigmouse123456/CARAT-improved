"""CPU checks of experimental semantics, state changes, and legacy equivalence."""
import copy
import importlib.util
import logging
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import contextlib
import io

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.models import CARAT
from models.module_encoder import TextConfig, VisualConfig, AudioConfig
from models.missing_policy import (validate_availability, contrastive_observation_mask,
                                   observed_reconstruction_loss)
from utils.random_missing import zero_random_modality


def make_model(isolation=False, aligned=True, queue=128):
    task = SimpleNamespace(num_classes=2, aligned=aligned, proto_m=.9, local_rank=0,
        text_num_hidden_layers=1, visual_num_hidden_layers=1, audio_num_hidden_layers=1,
        text_dim=4, video_dim=2, audio_dim=3, hidden_size=8, proj_size=4,
        moco_queue=queue, binary_threshold=.25, unaligned_mask_same_length=True,
        lsr_clf_weight=.01, aug_clf_weight=.1, cl_weight=1.,
        recon_mse_weight=1., aug_mse_weight=1., beta_mse_weight=0.,
        total_aug_clf_weight=1., shuffle_aug_clf_weight=.1, missing_isolation=isolation)
    configs = [cls(vocab_size_or_config_json_file=dim, hidden_size=8, num_hidden_layers=1,
                   num_attention_heads=2, intermediate_size=8, hidden_dropout_prob=0.,
                   attention_probs_dropout_prob=0., max_position_embeddings=64)
               for cls, dim in [(TextConfig, 4), (VisualConfig, 2), (AudioConfig, 3)]]
    return CARAT(*configs, task), configs, task


def batch(unaligned=False):
    b = 3
    t = torch.randn(b, 4, 4)
    v = torch.randn(b, 6 if unaligned else 4, 2)
    a = torch.randn(b, 7 if unaligned else 4, 3)
    tm = torch.ones(b, 4, dtype=torch.long)
    vm = torch.ones(b, 50 if unaligned else 4, dtype=torch.long)
    am = vm.clone()
    return [t, tm, v, vm, a, am, torch.arange(2), torch.ones(2)]


class IsolationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        np.random.seed(7)
        self.labels = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])

    def test_full_observed_matches_prechange_loss_gradients_and_buffers(self):
        spec = importlib.util.spec_from_file_location('models._before_c0s',
            ROOT.parent/'change_backups/c0s_20261103/models.py')
        legacy = importlib.util.module_from_spec(spec)
        # CPU advanced indexing can return noncontiguous output. Apply the same
        # view->reshape compatibility fix in the in-memory oracle, not the backup.
        source = Path(spec.origin).read_text().replace(
            'shuffle_total_aug.view(', 'shuffle_total_aug.reshape(')
        exec(compile(source, spec.origin, 'exec'), legacy.__dict__)
        # Original forward omitted this import; supply it only in the test oracle.
        legacy.np = np
        new, configs, task = make_model(True)
        before = legacy.CARAT(*configs, task)
        before.load_state_dict(copy.deepcopy(new.state_dict()), strict=True)
        inputs = batch()
        results = []
        for model in (before, new):
            np.random.seed(100)
            loss, _, _, scores = model(*inputs, groundTruth_labels=self.labels, training=True)
            loss.backward()
            results.append((loss.detach(), scores.detach()))
        torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
        torch.testing.assert_close(results[0][1], results[1][1], rtol=0, atol=0)
        for (n, p), (n2, q) in zip(before.named_parameters(), new.named_parameters()):
            self.assertEqual(n, n2)
            if p.grad is not None:
                torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
        for n, value in before.state_dict().items():
            torch.testing.assert_close(value, new.state_dict()[n], rtol=0, atol=0)

    def test_missing_prototypes_unchanged_and_raw_keys_filtered(self):
        m, _, _ = make_model(True)
        available = torch.tensor([[0, 1, 1]] * 3, dtype=torch.bool)
        old_pos, old_neg = m.text_pos_protos.clone(), m.text_neg_protos.clone()
        expected_queue_labels = m.get_cl_labels(self.labels, times=3).reshape(-1, 1)
        valid = contrastive_observation_mask(available, 2)
        loss, *_ = m(*batch(), groundTruth_labels=self.labels, modality_available=available)
        loss.backward()
        torch.testing.assert_close(m.text_pos_protos, old_pos, rtol=0, atol=0)
        torch.testing.assert_close(m.text_neg_protos, old_neg, rtol=0, atol=0)
        self.assertGreater(float(m.audio_pos_protos.abs().sum()), 0)
        expected = expected_queue_labels[valid]
        self.assertEqual(int(m.queue_ptr), len(expected))
        torch.testing.assert_close(m.queue_label[:len(expected)], expected.float())
        self.assertFalse(m.queue.requires_grad)
        self.assertEqual(m.last_missing_metrics['contrastive_current_entries'], 48)
        self.assertTrue(torch.isfinite(loss))

    def test_queue_filter_tav_to_tva_and_synthetics_retained(self):
        available = torch.tensor([[1, 0, 1], [1, 1, 0], [0, 1, 1]], dtype=torch.bool)
        valid = contrastive_observation_mask(available, 2).reshape(3, 9, 2)
        self.assertFalse(valid[0, 2].any())  # unavailable A, not V
        self.assertFalse(valid[1, 1].any())  # unavailable V, not A
        self.assertFalse(valid[2, 0].any())
        self.assertTrue(valid[:, 3:].all())

    def test_legacy_mode_still_updates_missing_raw_prototypes(self):
        m, _, _ = make_model(False)
        m(*batch(), groundTruth_labels=self.labels, modality_available=[[0, 1, 1]] * 3)
        self.assertGreater(float(m.text_pos_protos.abs().sum()), 0)
        self.assertEqual(int(m.queue_ptr), 54)

    def test_partial_observation_ema_preserves_sample_order(self):
        m, _, _ = make_model(True)
        actual_pos, actual_neg = torch.zeros(2, 4), torch.zeros(2, 4)
        expected_pos, expected_neg = actual_pos.clone(), actual_neg.clone()
        feats = torch.randn(3, 2, 4)
        m.update_protos(actual_pos, actual_neg, feats, self.labels, torch.tensor([1, 0, 1]).bool())
        for i in [0, 2]:
            for j in range(2):
                target = expected_pos if self.labels[i, j] == 1 else expected_neg
                target[j] = target[j] * .9 + .1 * feats[i, j]
        torch.testing.assert_close(actual_pos, expected_pos, rtol=0, atol=0)
        torch.testing.assert_close(actual_neg, expected_neg, rtol=0, atol=0)

    def test_masked_input_sentinel_cannot_change_predictions(self):
        m, _, _ = make_model(True)
        m.eval()
        x = batch()
        changed = [v.clone() for v in x]
        changed[0].fill_(float('nan'))
        before = copy.deepcopy(m.state_dict())
        with torch.no_grad():
            a = m(*x, training=False, modality_available=[[0, 1, 1]] * 3)[-1]
            b = m(*changed, training=False, modality_available=[[0, 1, 1]] * 3)[-1]
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        for n, value in m.state_dict().items():
            torch.testing.assert_close(value, before[n], rtol=0, atol=0)

    def test_all_seven_patterns_train_and_backpropagate(self):
        for pattern in [[1,1,1],[1,1,0],[1,0,1],[0,1,1],[1,0,0],[0,1,0],[0,0,1]]:
            with self.subTest(pattern=pattern):
                m, _, _ = make_model(True)
                loss, _, _, scores = m(*batch(), groundTruth_labels=self.labels,
                                       modality_available=[pattern] * 3)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(torch.isfinite(scores).all())
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))

    def test_unaligned_ctc_gradient(self):
        m, _, _ = make_model(True, aligned=False)
        loss, *_ = m(*batch(unaligned=True), groundTruth_labels=self.labels,
                      modality_available=[[0,1,1]] * 3)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in m.a2t_ctc.parameters()))

    def test_mse_ignores_missing_targets_and_keeps_observed_scale(self):
        preds = [torch.ones(3, 2, 4, requires_grad=True) for _ in range(3)]
        targets = [torch.zeros_like(p) for p in preds]
        targets[0][:] = float('nan')
        observed = torch.tensor([[0,1,1]] * 3).bool()  # T/V/A here
        loss = observed_reconstruction_loss(preds, targets, observed)
        self.assertEqual(float(loss), 2.)
        loss.backward()
        self.assertEqual(float(preds[0].grad.abs().sum()), 0.)
        self.assertGreater(float(preds[1].grad.abs().sum()), 0.)
        self.assertEqual(float(observed_reconstruction_loss(preds, targets, torch.zeros_like(observed))), 0.)

    def test_queue_wraparound_and_oversized_insert(self):
        m, _, _ = make_model(True, queue=5)
        feats = torch.arange(32.).reshape(8, 4)
        labels = torch.arange(8.).reshape(8, 1)
        m.dequeue_and_enqueue(feats[:3], labels[:3])
        m.dequeue_and_enqueue(feats, labels)
        self.assertEqual(int(m.queue_ptr), 1)
        oldest_to_newest = (torch.arange(5) + int(m.queue_ptr)) % 5
        torch.testing.assert_close(m.queue[oldest_to_newest], feats[-5:])
        torch.testing.assert_close(m.queue_label[oldest_to_newest], labels[-5:])

    def test_availability_validation(self):
        for invalid in [[[0,0,0]] * 3, [[1,1]] * 3, [[.5,1,1]] * 3]:
            with self.assertRaises(ValueError):
                validate_availability(invalid, 3, 'cpu')

    def test_rm_reproducible_zero_fill_without_consuming_global_rng(self):
        inputs = [torch.ones(64, 2, dim) for dim in [4,3,2]]
        np.random.seed(123)
        state = copy.deepcopy(np.random.get_state())
        a = zero_random_modality(*inputs, .5, np.random.default_rng(99), [.6,.2,.2])
        b = zero_random_modality(*inputs, .5, np.random.default_rng(99), [.6,.2,.2])
        self.assertTrue(np.array_equal(np.random.get_state()[1], state[1]))
        self.assertTrue(np.array_equal(a[-1], b[-1]))
        self.assertTrue(a[-1].any(axis=1).all())
        self.assertTrue(((~a[-1]).sum(1) <= 1).all())
        for i, value in enumerate(a[:3]):
            self.assertEqual(int(torch.count_nonzero(value[~a[-1][:, i]])), 0)


    def test_training_entry_passes_rm_mask_and_detaches_reporting(self):
        import main
        m, _, args = make_model(True)
        args.rm_prob = 1.
        args.rm_modality_probs = [1., 0., 0.]
        args.rm_seed = 1000001
        args.use_label_fusion = False
        args.n_display = 1000
        args.gradient_accumulation_steps = 1
        args.epochs = 1
        main.logger = logging.getLogger('missing-test')
        inputs = batch()
        batches = [tuple(inputs[:6] + [self.labels])] * 2
        optimizer = torch.optim.SGD(m.parameters(), lr=1e-4)
        result = main.train_epoch(0, args, m, batches, torch.device('cpu'), 1,
                                 optimizer, None, 0, label_input=inputs[6], label_mask=inputs[7])
        self.assertTrue(np.isfinite(result[0]))
        self.assertFalse(result[-1].requires_grad)
        self.assertEqual(int(m.queue_ptr), 96)
        self.assertEqual(float(m.text_pos_protos.abs().sum()), 0.)
        self.assertEqual(m.last_missing_metrics['observed_TAV'], [0, 3, 3])

    def test_cli_defaults_and_exclusive_legacy_fusion(self):
        import main
        with patch.object(sys, 'argv', ['main.py', '--do_train']):
            args = main.get_args()
        self.assertFalse(args.use_label_fusion)
        self.assertFalse(args.missing_isolation)
        self.assertEqual(args.rm_seed, args.seed + 1000000)
        for extra in [['--use_label_fusion', '--missing_isolation'],
                      ['--rm_prob', 'nan'], ['--rm_modality_probs', '.6', '.6', '.2']]:
            with self.subTest(extra=extra):
                with patch.object(sys, 'argv', ['main.py', '--do_train'] + extra):
                    with contextlib.redirect_stderr(io.StringIO()):
                        with self.assertRaises(SystemExit):
                            main.get_args()


if __name__ == '__main__':
    logging.disable(logging.CRITICAL)
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
