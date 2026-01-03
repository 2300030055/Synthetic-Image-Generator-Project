import torch
from generator import Generator

def load_model(path="G_final.pth"):
    model = Generator(100, 784)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model

def generate_images(model, n=10):
    z = torch.randn(n, 100)
    return model(z).view(-1, 28, 28)
