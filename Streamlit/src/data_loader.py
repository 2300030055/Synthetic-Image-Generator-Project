import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np

class ImageCSVDataset(Dataset):
    def __init__(self, csv_path):
        df = pd.read_csv(csv_path)
        self.images = df.iloc[:, 1:].values.astype("float32")
        self.images = (self.images / 255.0 - 0.5) / 0.5

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return torch.tensor(self.images[idx]), 0

def get_dataloader(csv_path, batch_size):
    return DataLoader(
        ImageCSVDataset(csv_path),
        batch_size=batch_size,
        shuffle=True
    )
