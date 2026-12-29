"""All fields of one partition as compact tensors on one device."""

from pathlib import Path

import numpy as np
import torch

from .dataset import N_TX, SIDE, SPLITS, observations
from .features import normalize_gain


class Fields:
    """Training data live in device memory, so input and output never limit a step."""

    def __init__(self, data, task, split, device, *, maps=None, tx=N_TX):
        data = Path(data)
        self.task, self.split, self.ids = task, split, SPLITS[split][:maps]
        self.count, self.device = tx, device
        masks = np.load(data / "masks.npy", mmap_mode="r")
        gain = np.load(data / ("carsDPM.npy" if task == "drm" else "DPM.npy"), mmap_mode="r")
        packed = np.load(data / "tx.npy", mmap_mode="r")
        n = len(self.ids)
        self.cells = torch.from_numpy(np.stack([masks[m - 1] for m in self.ids])).to(device)
        self.gain = torch.empty((n, tx, SIDE, SIDE), dtype=torch.uint8, device=device)
        source = []
        for i, m in enumerate(self.ids):
            self.gain[i] = torch.from_numpy(np.array(gain[m - 1, :tx]))
            t, y, x = np.nonzero(np.unpackbits(packed[m - 1, :tx], axis=2))
            if not np.array_equal(t, np.arange(tx)):
                raise ValueError("Expected one transmitter pixel per field")
            source.append(y * SIDE + x)
        self.source = torch.from_numpy(np.stack(source)).to(device)

    def __len__(self):
        return len(self.ids) * self.count

    def measurements(self, index, seed=42, rate=None):
        """Fixed evaluation masks: every region has its own 1-10% rate unless one is given."""
        masks = [
            observations(self.ids[i // self.count], i % self.count, 0, seed, rate)
            for i in index.tolist()
        ]
        return torch.from_numpy(np.stack(masks))[:, None].to(self.device).float()

    def batch(self, index):
        """Return building and car rasters, transmitter pixel and the label."""
        m, t = index // self.count, index % self.count
        source = torch.zeros((len(index), SIDE * SIDE), device=self.device)
        source.scatter_(1, self.source[m, t][:, None], 1.0)
        return (
            self.cells[m].float(),
            source.view(-1, 1, SIDE, SIDE),
            normalize_gain(self.gain[m, t][:, None].float()),
        )
