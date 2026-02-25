# utils/dataset.py

import torch
import h5py
import numpy as np
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler


class EEGGraphDataset(Dataset):
    def __init__(self, h5_file_path, split='train', train_ratio=0.6,
                 val_ratio=0.2, seed=42, scaler=None):
        self.h5_file = h5py.File(h5_file_path, 'r')

        self.adjacency = self.h5_file['adjacency']
        self.features  = self.h5_file['features']
        self.labels    = self.h5_file['labels']

        n_samples = len(self.labels)

        np.random.seed(seed)
        indices = np.random.permutation(n_samples)

        train_end = int(train_ratio * n_samples)
        val_end   = train_end + int(val_ratio * n_samples)

        if split == 'train':
            self.indices = indices[:train_end]
        elif split == 'val':
            self.indices = indices[train_end:val_end]
        elif split == 'test':
            self.indices = indices[val_end:]
        else:
            self.indices = indices

        # fit scaler on a subsample of training features; reuse the fitted
        # scaler for val/test splits to ensure consistent feature distribution
        if split == 'train' and scaler is None:
            sample_size = min(1000, len(self.indices))
            sample_idx  = np.random.choice(self.indices, sample_size, replace=False)
            sample_feat = np.array([self.features[i] for i in sample_idx])
            self.scaler = StandardScaler()
            self.scaler.fit(sample_feat.reshape(-1, sample_feat.shape[-1]))
        else:
            self.scaler = scaler

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]

        # raw PDC weights — no threshold or binarization applied
        adj   = torch.FloatTensor(self.adjacency[real_idx])
        feat  = self.features[real_idx].astype(np.float32)
        label = torch.LongTensor([self.labels[real_idx]])[0]

        if self.scaler is not None:
            feat = self.scaler.transform(feat).astype(np.float32)

        return adj, torch.FloatTensor(feat), label

    def get_scaler(self):
        return self.scaler

    def close(self):
        self.h5_file.close()