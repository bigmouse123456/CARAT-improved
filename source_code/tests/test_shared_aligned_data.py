"""The PR1 memory optimization must preserve original dataset semantics."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataloaders.cmu_dataloader import AlignedMoseiDataset
from utils.shared_aligned_data import load_aligned_splits


class SharedDataTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(data_path='unused-fixture.pt')
        self.archive = {}
        for split in ('train', 'valid', 'test'):
            self.archive[split] = {
                'src-visual': np.arange(24, dtype=np.float32).reshape(2, 4, 3),
                'src-audio': np.arange(16, dtype=np.float32).reshape(2, 4, 2),
                'src-text': np.arange(40, dtype=np.float32).reshape(2, 4, 5),
                'tgt': [[1, 4, 6, 2], [1, 5, 9, 2]],
            }

    def test_multiple_splits_read_archive_exactly_once_and_share_storage(self):
        load = Mock(return_value=self.archive)
        datasets = load_aligned_splits(self.args, ('train', 'valid'), load)
        load.assert_called_once_with(self.args.data_path, map_location='cpu', weights_only=False)
        for split, dataset in datasets.items():
            self.assertIs(dataset.visual, self.archive[split]['src-visual'])
            self.assertIs(dataset.audio, self.archive[split]['src-audio'])
            self.assertIs(dataset.text, self.archive[split]['src-text'])
            self.assertIs(dataset.labels, self.archive[split]['tgt'])

    def test_every_sample_label_order_dtype_and_mask_matches_original(self):
        datasets = load_aligned_splits(self.args, ('train', 'valid', 'test'), Mock(return_value=self.archive))
        with patch('dataloaders.cmu_dataloader.torch.load', return_value=self.archive):
            for split, shared in datasets.items():
                original = AlignedMoseiDataset(self.args.data_path, split, self.args)
                self.assertEqual(len(shared), len(original))
                for index in range(len(shared)):
                    for new, old in zip(shared[index], original[index]):
                        np.testing.assert_array_equal(new, old)
                        self.assertEqual(new.dtype, old.dtype)
                for new, old in zip(shared._get_label_input(), original._get_label_input()):
                    self.assertTrue(torch.equal(new, old))

    def test_invalid_split_selection_rejected_before_any_read(self):
        for splits in ((), ('train', 'train'), ('unknown',)):
            load = Mock()
            with self.assertRaises(ValueError):
                load_aligned_splits(self.args, splits, load)
            load.assert_not_called()


if __name__ == '__main__':
    unittest.main()
