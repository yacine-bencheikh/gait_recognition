import numpy as np
from config import IMAGE_HEIGHT, IMAGE_WIDTH


def calculate_gei(silhouettes: list) -> np.ndarray:
    """
    Compute the Gait Energy Image (GEI) from a sequence of silhouette frames.

    GEI = temporal mean of normalized binary silhouettes.
    Each silhouette is expected to be a float32 array in [0, 1].

    Returns:
        gei: uint8 array of shape (IMAGE_HEIGHT, IMAGE_WIDTH), values in [0, 255]
    """
    if not silhouettes:
        return np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.uint8)

    stacked = np.stack(silhouettes, axis=0)      # (N, H, W)  float32
    gei = np.mean(stacked, axis=0)               # (H, W)     float32 in [0, 1]
    return (gei * 255).astype(np.uint8)
