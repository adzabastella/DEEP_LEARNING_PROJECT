
import torch
from torch.utils.data import Dataset, DataLoader

from config.config import STOCK_BATCH_SIZE, NUM_WORKERS
from stock_prediction.preprocessing import (
    make_windows,
    chronological_split
)


class StockDataset(Dataset):
    """
    Dataset PyTorch des fenêtres de cours.
    Entrée : 60 jours (normalisés). Cible : 20 jours suivants.
    """

    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]


def build_dataloaders(close):
    """
    Retourne les trois DataLoaders (train, valid, test) et
    le découpage brut (utile pour reconstruire les prix réels).
    """

    X, y = make_windows(close)
    split = chronological_split(X, y)

    loaders = {}

    for name in ("train", "valid", "test"):

        Xp, yp = split[name]

        loaders[name] = DataLoader(
            StockDataset(Xp, yp),
            batch_size=STOCK_BATCH_SIZE,
            shuffle=(name == "train"),
            num_workers=NUM_WORKERS
        )

    return loaders, split
