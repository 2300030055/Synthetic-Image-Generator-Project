import numpy as np

def diversity_score(images):
    flattened = images.reshape(images.shape[0], -1)
    return np.mean(np.std(flattened, axis=0))

def memorization_check(fake, real):
    distances = np.linalg.norm(fake[:, None] - real[None, :], axis=2)
    return np.min(distances)
