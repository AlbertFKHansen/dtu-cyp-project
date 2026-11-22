"""Pretrained Atom-JEPA encoder with a readout head from models/readouts.py."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from atom_jepa import AtomJEPA
from models.readouts import build_readout


class Conformers(Dataset):
    def __init__(self, frame, folder, targets, count=1, index=None):
        self.frame = frame.reset_index(drop=True)
        self.folder = folder
        self.y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)
        self.count = count
        self.index = index # None == select randomly when reading


    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        with np.load(self.folder / f'{self.frame.iloc[i].key}.npz') as d:
            positions = d['pos']
            if positions.ndim == 2:
                positions = positions[None, :, :]
            if self.count > len(positions):
                raise ValueError(f'{self.frame.iloc[i].key}: requested {self.count} conformers, but the cache contains {len(positions)}')
            idx = self.index
            # Selects randomly [0, conformer_count)
            if idx is None:
                idx = np.random.randint(self.count)

            return {'atomic_numbers': torch.tensor(d['z'], dtype=torch.long),
                    'node_coordinates': torch.tensor(positions[idx], dtype=torch.float32),
                    'y': torch.tensor(self.y[i])}


class AtomJEPAModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        self.cfg, self.folder = cfg, data_dir / 'conformers'
        self.encoder = AtomJEPA.from_pretrained(cfg.checkpoint, device=device,
                                                precision=cfg.precision, cuequivariance=False)
        self.encoder.set_grad_checkpointing(not cfg.freeze_encoder)
        self.encoder.requires_grad_(not cfg.freeze_encoder)
        self.readout = build_readout(readout, self.encoder.embedding_dim, n_targets).to(self.encoder.device)

    @property
    def device(self):
        return self.encoder.device

    def train(self, mode=True):
        super().train(mode)
        if self.cfg.freeze_encoder:
            self.encoder.eval()
        return self

    def fit_preprocessing(self, train):
        pass

    def loader(self, frame, targets, batch_size, shuffle=False, *, conformer_index=0, conformer_count=1):
        if shuffle:
            conformer_count = self.cfg.train_conformers
            conformer_index = None
        dataset = Conformers(frame, self.folder, targets, count=conformer_count, index=conformer_index)
        return DataLoader(dataset, batch_size=batch_size,
                          shuffle=shuffle, collate_fn=self.encoder.collate, num_workers=0)

    def param_groups(self):
        groups = [{'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]
        if not self.cfg.freeze_encoder:
            groups.append({'params': list(self.encoder.parameters()), 'lr': self.cfg.encoder_lr})
        return groups

    def forward(self, batch):
        return self.readout(self.encoder(batch))  # Differentiable forward; do NOT use encoder.embed().
