import streamlit as st
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

# ============================
# CONFIG
# ============================

Z_DIM = 100
IMAGE_DIM = 28 * 28
MODEL_PATH = "generator_v1.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================
# GENERATOR MODEL (SAME AS TRAINING)
# ============================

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


# ============================
# LOAD MODEL
# ============================

@st.cache_resource
def load_generator():
    gen = Generator(Z_DIM, IMAGE_DIM).to(device)
    gen.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    gen.eval()
    return gen


generator = load_generator()


# ============================
# IMAGE GENERATION FUNCTION
# ============================

def generate_images(n=16):
    noise = torch.randn(n, Z_DIM).to(device)
    with torch.no_grad():
        fake = generator(noise)
    images = fake.view(-1, 28, 28).cpu().numpy()
    return images


# ============================
# STREAMLIT UI
# ============================

st.set_page_config(page_title="Synthetic GAN Generator", layout="centered")

st.title("🧥 Synthetic GAN Image Generator")
st.write("Generate images using a trained GAN")

num_images = st.slider("Number of images", 1, 32, 16)

if st.button("🎨 Generate Images"):
    imgs = generate_images(num_images)

    fig, axes = plt.subplots(1, num_images, figsize=(num_images * 1.5, 2))

    if num_images == 1:
        axes.imshow(imgs[0], cmap="gray")
        axes.axis("off")
    else:
        for i in range(num_images):
            axes[i].imshow(imgs[i], cmap="gray")
            axes[i].axis("off")

    st.pyplot(fig)

st.markdown("---")
st.caption("🚀 GAN trained on Fashion-MNIST CSV | PyTorch + Streamlit")
