import torch
import matplotlib.pyplot as plt
import os

os.makedirs("samples", exist_ok=True)

def save_samples(G, epoch, n=16):
    z = torch.randn(n, 100)
    imgs = G(z).view(-1, 28, 28).detach().cpu()

    fig, ax = plt.subplots(1, n, figsize=(n, 2))
    for i in range(n):
        ax[i].imshow(imgs[i], cmap="gray")
        ax[i].axis("off")

    plt.savefig(f"samples/epoch_{epoch:03}.png")
    plt.close()
