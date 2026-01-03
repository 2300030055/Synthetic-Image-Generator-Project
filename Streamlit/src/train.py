import torch
import torch.nn as nn
import torch.optim as optim
from data_loader import get_dataloader
from vanilla_gan import build_gan
from utils.visualizer import save_samples

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train(csv_path, config):
    G, D = build_gan(config["latent_dim"], config["image_size"]**2)
    G, D = G.to(device), D.to(device)

    opt_G = optim.Adam(G.parameters(), config["learning_rate"], betas=(config["beta1"], 0.999))
    opt_D = optim.Adam(D.parameters(), config["learning_rate"], betas=(config["beta1"], 0.999))
    loss_fn = nn.BCELoss()

    dataloader = get_dataloader(csv_path, config["batch_size"])

    for epoch in range(config["epochs"]):
        for real, _ in dataloader:
            real = real.to(device)
            bs = real.size(0)

            z = torch.randn(bs, config["latent_dim"]).to(device)
            fake = G(z)

            D_loss = (
                loss_fn(D(real), torch.ones(bs, 1).to(device)) +
                loss_fn(D(fake.detach()), torch.zeros(bs, 1).to(device))
            ) / 2

            D.zero_grad()
            D_loss.backward()
            opt_D.step()

            G_loss = loss_fn(D(fake), torch.ones(bs, 1).to(device))
            G.zero_grad()
            G_loss.backward()
            opt_G.step()

        save_samples(G, epoch)
        print(f"Epoch {epoch} | D: {D_loss.item():.4f} | G: {G_loss.item():.4f}")

    torch.save(G.state_dict(), "G_final.pth")
    torch.save(D.state_dict(), "D_final.pth")
