from generator import Generator
from discriminator import Discriminator

def build_gan(z_dim, img_dim):
    return Generator(z_dim, img_dim), Discriminator(img_dim)
