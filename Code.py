# ============================================
# 1. DATA PIPELINE & PREPROCESSING
# ============================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision.utils import save_image, make_grid
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
import sys


# Load CSV automatically
folder_path = r"D:\GAN-IMG\Datasets"
files = os.listdir(folder_path)

csv_file = None
for f in files:
    if f.endswith(".csv"):
        csv_file = os.path.join(folder_path, f)
        break

if csv_file is None:
    print(" ERROR: No CSV file found in:", folder_path)
    sys.exit()

print(" CSV file detected:", csv_file)


# Create dataset class for CSV images
class FashionCSVDataset(Dataset):
    def __init__(self, csv_path):
        df = pd.read_csv(csv_path)

        # Auto-detect labels
        col0 = str(df.columns[0])
        if col0 == "label" or col0.isdigit():
            self.images = df.iloc[:, 1:].values
        else:
            self.images = df.values

        # Reshape → Normalize → Tensor
        self.images = self.images.reshape(-1, 28*28).astype("float32")
        self.images = (self.images / 255.0 - 0.5) / 0.5  # Normalize [-1,1]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = torch.tensor(self.images[idx])
        return img, 0   # dummy label


def get_data_loader(batch_size):
    dataset = FashionCSVDataset(csv_file)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


# ============================================
# 2. MODEL DESIGN – GENERATOR & DISCRIMINATOR
# ============================================

class Generator(nn.Module):
    def __init__(self, z_dim, img_dim):
        super(Generator, self).__init__()
        self.gen = nn.Sequential(
            nn.Linear(z_dim, 256), nn.LeakyReLU(0.2),
            nn.Linear(256, 512), nn.LeakyReLU(0.2),
            nn.Linear(512, 1024), nn.LeakyReLU(0.2),
            nn.Linear(1024, img_dim), nn.Tanh()
        )

    def forward(self, x):
        return self.gen(x)


class Discriminator(nn.Module):
    def __init__(self, img_dim):
        super(Discriminator, self).__init__()
        self.disc = nn.Sequential(
            nn.Linear(img_dim, 1024), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(1024, 512), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.LeakyReLU(0.2),
            nn.Linear(256, 1), nn.Sigmoid()
        )

    def forward(self, x):
        return self.disc(x)


# ============================================
# 3. TRAINING PIPELINE
# ============================================

def train_gan(gen, disc, dataloader, epochs, lr, z_dim, device):
    opt_gen = optim.Adam(gen.parameters(), lr=lr)
    opt_disc = optim.Adam(disc.parameters(), lr=lr)
    criterion = nn.BCELoss()

    for epoch in range(epochs):
        for batch_idx, (real, _) in enumerate(dataloader):

            real = real.to(device)
            batch_size = real.shape[0]

            # ---- Train Discriminator ----
            noise = torch.randn(batch_size, z_dim).to(device)
            fake = gen(noise)

            loss_disc = (
                criterion(disc(real).view(-1), torch.ones(batch_size).to(device)) +
                criterion(disc(fake.detach()).view(-1), torch.zeros(batch_size).to(device))
            ) / 2

            disc.zero_grad()
            loss_disc.backward()
            opt_disc.step()

            # ---- Train Generator ----
            loss_gen = criterion(disc(fake).view(-1), torch.ones(batch_size).to(device))

            gen.zero_grad()
            loss_gen.backward()
            opt_gen.step()

        print(f"Epoch [{epoch+1}/{epochs}] | D Loss: {loss_disc:.4f} | G Loss: {loss_gen:.4f}")


# ============================================
# 4. EVALUATION & VISUALIZATION
# ============================================

def evaluate_and_visualize(gen, z_dim, device):
    gen.eval()
    with torch.no_grad():
        noise = torch.randn(16, z_dim).to(device)
        fake_images = gen(noise).reshape(-1, 28, 28).cpu().numpy()

        plt.figure(figsize=(8, 4))
        for i in range(16):
            plt.subplot(2, 8, i + 1)
            plt.imshow(fake_images[i], cmap='gray')
            plt.axis('off')
        plt.show()


# ============================================
# 5. DEPLOYMENT LAYER
# ============================================

def deploy_model(gen, path="generator_v1.pth"):
    torch.save(gen.state_dict(), path)
    print(f"🚀 Model saved to {path}")


# ============================================
# 6. RUN FULL PIPELINE
# ============================================
c
Z_DIM = 100
LR = 0.0002
BATCH_SIZE = 128
EPOCHS = 50      # You wanted EXACTLY 50
IMAGE_DIM = 28 * 28


def run_pipeline():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataloader = get_data_loader(BATCH_SIZE)

    gen = Generator(Z_DIM, IMAGE_DIM).to(device)
    disc = Discriminator(IMAGE_DIM).to(device)

    train_gan(gen, disc, dataloader, EPOCHS, LR, Z_DIM, device)
    evaluate_and_visualize(gen, Z_DIM, device)
    deploy_model(gen)


if __name__ == "__main__":
    run_pipeline()
