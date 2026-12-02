"""Dataset that loads precomputed EnCodec tokens from disk."""

import os
import torch
from torch.utils.data import Dataset
import pandas as pd


class TokenDataset(Dataset):
    """Load precomputed EnCodec tokens instead of raw audio."""

    def __init__(self, labels_csv, token_dir, split='train', bandwidth=6.0):
        self.split = split
        self.df = pd.read_csv(labels_csv)
        self.df = self.df[self.df['split'] == split].reset_index(drop=True)
        self.token_dir = os.path.join(token_dir, split)
        self.bandwidth = bandwidth

        labels = sorted(self.df['label'].unique())
        self.label_to_idx = {l: i for i, l in enumerate(labels)}
        self.n_classes = len(labels)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        fname = row['filename'].replace('.wav', f'_bw{self.bandwidth}.pt')

        # 折交叉验证会重分配 split，token 缓存按原 split 分目录，
        # 因此遍历所有 split 子目录查找（token 本身与 split 无关）。
        cache_base = os.path.dirname(self.token_dir)
        token_path = None
        for sub in [self.split, 'train', 'val', 'test']:
            cand = os.path.join(cache_base, sub, fname)
            if os.path.exists(cand):
                token_path = cand
                break

        if token_path is None:
            tokens = torch.full((8, 1500), 1024, dtype=torch.long)  # PAD token = 1024
        else:
            tokens = torch.load(token_path, map_location='cpu')

        label = self.label_to_idx[row['label']]

        return {
            'tokens': tokens,
            'label': torch.tensor(label, dtype=torch.long),
            'filename': row['filename']
        }
