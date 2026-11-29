"""CPU regression checks for shared selection, complete manifests and opt-in resources."""
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

import numpy as np
import torch

SOURCE = Path(__file__).resolve().parents[1]
ROOT = SOURCE.parent
sys.path[:0] = [str(SOURCE), str(ROOT)]
from models.c0_gated_lsr import sample_gated_availability
from p1_selection_protocol import FIXED6, evaluation_schedule, selection_metadata
from p1_runtime import runtime_options, worker_environment, configure_worker, worker_arguments
from source_manifest import inventory, write_manifest, verify_manifest
from run_p1_uniform_missing import Trial

PLAN = json.loads((ROOT / 'plan.json').read_text())
TRAINERS = [Trial]
if (SOURCE / 'run_p1_paper_ablation.py').exists():
    from run_p1_paper_ablation import Trial as PaperTrial
    TRAINERS.append(PaperTrial)


class MaskPredictor:
    def eval(self):
        return self

    def __call__(self, backend, lsr, mask, bank, exclude_ids=None, return_details=False):
        weights = torch.tensor([0.15, 0.25, 0.4])
        p = (mask.float() * weights).sum(1, keepdim=True).expand(-1, 6)
        if return_details:
            return dict(final=p, counts=torch.full((len(mask), 3), 16.))
        return p


def fixture(cls, double):
    trial = object.__new__(cls)
    trial.plan = dict(PLAN, rm_probability=.5, double_missing_conditional_probability=double,
                      conditional_single_drop_TAV=[1/3]*3)
    trial.device = torch.device('cpu')
    trial.width = 64
    trial.backend = None
    trial.pacer = Mock()
    trial.memory_bank = lambda: None
    trial.mode_masks = {mode: torch.tensor([m in mode for m in 'TAV']) for mode in ('TAV', *FIXED6)}
    size = 300
    data = dict(features=torch.ones(size, 3, 6, 1),
                labels=(torch.arange(size * 6).reshape(size, 6) % 3 == 0).float())
    zero = torch.zeros_like(data['features'])
    return trial, data, zero


class ProtocolTests(unittest.TestCase):
    def test_fixed6_executes_all_six_for_single_and_double_training(self):
        for cls in TRAINERS:
            results = []
            for double in (0., .3):
                trial, data, zero = fixture(cls, double)
                result = trial.fixed6_validation_eval(data, zero, MaskPredictor())
                self.assertEqual(tuple(result['per_condition']), FIXED6)
                self.assertEqual(trial.pacer.begin.call_count, 12)
                results.append(result)
            self.assertEqual(*results)

    def test_actual_mixed_eval_selection_is_arm_independent(self):
        for cls in TRAINERS:
            a, data, zero = fixture(cls, 0.)
            b, _, _ = fixture(cls, .3)
            b.plan['seed'] = 3
            b.plan['mixed_validation_seed'] = 999
            left = a.mixed_eval(data, zero, 'U1', 'validation', MaskPredictor())
            right = b.mixed_eval(data, zero, 'U2', 'validation', MaskPredictor())
            self.assertEqual(left, right)
            fa = a.fixed6_validation_eval(data, zero, MaskPredictor())
            fb = b.fixed6_validation_eval(data, zero, MaskPredictor())
            ma = next(r['micro_f1'] for r in left if r['condition']=='mixed_missing')
            mb = next(r['micro_f1'] for r in right if r['condition']=='mixed_missing')
            self.assertEqual(a.compute_selection_score(ma, fa), b.compute_selection_score(mb, fb))
            self.assertEqual(selection_metadata(a.plan, len(zero)), selection_metadata(b.plan, len(zero)))

    def test_in_distribution_is_separate_and_retains_training_distribution(self):
        a = dict(PLAN, rm_probability=.5, double_missing_conditional_probability=0.,
                 conditional_single_drop_TAV=[1/3]*3)
        b = dict(a, double_missing_conditional_probability=.3)
        _, ma = evaluation_schedule(a, 2000, 'validation', selection=False)
        _, mb = evaluation_schedule(b, 2000, 'validation', selection=False)
        self.assertFalse(((~ma).sum(1)==2).any())
        self.assertTrue(((~mb).sum(1)==2).any())
        self.assertTrue(torch.equal(evaluation_schedule(a, 2000, 'validation')[1],
                                    evaluation_schedule(b, 2000, 'validation')[1]))

    def test_shared_selection_exactly_preserves_old_u2_schedule(self):
        plan = dict(PLAN, rm_probability=.5, double_missing_conditional_probability=.3,
                    conditional_single_drop_TAV=[1/3]*3)
        for split, size in (('validation', 1871), ('test', 4659)):
            seed = plan['mixed_' + split + '_seed']
            old_order = torch.randperm(size, generator=torch.Generator().manual_seed(seed))
            old_mask = sample_gated_availability(size, plan, np.random.default_rng(seed), 'cpu')
            new_order, new_mask = evaluation_schedule(plan, size, split)
            self.assertTrue(torch.equal(old_order, new_order))
            self.assertTrue(torch.equal(old_mask, new_mask))

    def test_runtime_defaults_ignore_legacy_fields_and_environment(self):
        options = runtime_options(dict(allocator_fraction=.12, duty=.55))
        self.assertEqual(options, dict(resource_guard=False, active_fraction=1., memory_fraction=None))
        with patch.dict(os.environ, {'CARAT_GPU_ACTIVE_FRACTION': '.1'}):
            self.assertNotIn('CARAT_GPU_ACTIVE_FRACTION', worker_environment(options))
            with patch('torch.cuda.set_per_process_memory_fraction') as cap:
                configure_worker(options, torch.device('cuda'))
                cap.assert_not_called()
                self.assertNotIn('CARAT_GPU_ACTIVE_FRACTION', os.environ)
        self.assertEqual(worker_arguments(options), [])

    def test_explicit_controls_are_forwarded_and_applied(self):
        options = runtime_options(dict(runtime=dict(resource_guard=True, active_fraction=.6, memory_fraction=.2)))
        self.assertEqual(worker_arguments(options), ['--active-fraction','0.6','--memory-fraction','0.2'])
        with patch.dict(os.environ, {}, clear=False), patch('torch.cuda.set_per_process_memory_fraction') as cap:
            configure_worker(options, torch.device('cuda'))
            cap.assert_called_once_with(.2, torch.device('cuda'))
            self.assertEqual(os.environ['CARAT_GPU_ACTIVE_FRACTION'], '0.6')

    def test_invalid_resource_options_fail(self):
        for fields in ({'active_fraction': 0}, {'memory_fraction': 1.5}, {'resource_guard':'false'}):
            with self.assertRaises(ValueError):
                runtime_options({'runtime': fields})

    def test_default_launcher_neither_monitors_nor_throttles_workers(self):
        uniform = (ROOT / 'launch_p1_uniform_missing.py').exists()
        mod = importlib.import_module('launch_p1_uniform_missing' if uniform else 'launch_p1_paper_ablation')
        queue_cls = mod.UniformMissingQueue if uniform else mod.DualGPUPool
        with patch.object(mod, 'RiskGuard') as guard, patch.object(mod, 'StabilityControl') as stability, \
             patch.object(mod, 'resource_snapshot', side_effect=AssertionError('default must not poll resources')):
            queue = queue_cls(PLAN)
            guard.assert_not_called(); stability.assert_not_called()
            admissible = queue.monitor_all_cards()
            self.assertTrue(admissible)
        with tempfile.TemporaryDirectory() as tmp, patch.object(mod, 'ROOT', Path(tmp)), \
             patch.object(mod.subprocess, 'Popen') as popen, \
             patch.dict(os.environ, {'CARAT_GPU_ACTIVE_FRACTION': '.1'}):
            queue.save = Mock()
            if uniform:
                queue.start('test', 'U2_uniform_single_double', 'test', 'evaluation_complete')
            else:
                queue.start('test', 'Full', 1, queue.cards[0], 'test', 'evaluation_complete')
            command = popen.call_args.args[0]
            self.assertEqual(command[0], sys.executable)
            self.assertNotIn('nice', command); self.assertNotIn('ionice', command)
            self.assertNotIn('CARAT_GPU_ACTIVE_FRACTION', popen.call_args.kwargs['env'])

    def test_manifest_covers_core_dependencies(self):
        required = ('models/hyper_direct_p1_unified_asym.py','models/c0_gated_lsr.py',
                    'models/alpha_generator.py','train_alpha_hmg_slot.py',
                    'train_alpha_residual.py','train_paired_heads.py')
        listed = inventory(ROOT)
        for name in required:
            self.assertIn('source_code/' + name, listed)
        self.assertEqual(verify_manifest(ROOT), len(listed))

    def test_manifest_detects_model_tampering_and_omitted_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'source_code/models').mkdir(parents=True)
            model = root / 'source_code/models/core.py'
            model.write_text('version = 1\n')
            (root / 'plan.json').write_text('{}')
            write_manifest(root)
            verify_manifest(root)
            model.write_text('version = 2\n')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                verify_manifest(root)
            write_manifest(root)
            manifest = root / 'source-sha256.txt'
            manifest.write_text(''.join(line for line in manifest.read_text().splitlines(True) if 'core.py' not in line))
            with self.assertRaisesRegex(ValueError, 'inventory'):
                verify_manifest(root)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
