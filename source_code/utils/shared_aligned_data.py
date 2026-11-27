"""Load the large aligned MOSEI archive once for multiple requested splits.

Reuse the original Dataset's indexing, label mapping and mask construction.
No preprocessing, dtype change, reordering, copying or GPU allocation occurs.
"""
import torch

from dataloaders.cmu_dataloader import AlignedMoseiDataset


class SharedAlignedMoseiDataset(AlignedMoseiDataset):
    def __init__(self, data_path, data_type, args, split_data):
        self._split_data = split_data
        super().__init__(data_path, data_type, args)
        del self._split_data

    def _get_data(self, data_type):
        data = self._split_data
        return data['src-visual'], data['src-audio'], data['src-text'], data['tgt']


def load_aligned_splits(args, splits, load=None):
    if not splits or len(set(splits)) != len(splits):
        raise ValueError('Request at least one distinct split')
    if any(split not in ('train', 'valid', 'test') for split in splits):
        raise ValueError('Unknown aligned MOSEI split')
    load = torch.load if load is None else load
    archive = load(args.data_path, map_location='cpu', weights_only=False)
    return {split: SharedAlignedMoseiDataset(args.data_path, split, args, archive[split])
            for split in splits}
