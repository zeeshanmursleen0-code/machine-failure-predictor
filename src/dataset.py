"""PyTorch Dataset and DataLoader."""
import torch
from torch.utils.data import DataLoader, Dataset


class MachineDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.x[index], self.y[index]


def make_loader(x, y, batch_size, shuffle=False):
    return DataLoader(MachineDataset(x, y), batch_size=batch_size, shuffle=shuffle)

