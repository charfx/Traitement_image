import torch.nn as nn


def creer_cnn():
    """Entree : image 3 x 64 x 32. Sortie : un score (positif = feu)."""
    return nn.Sequential(
        # Bloc 1 : 3 canaux -> 16 feature maps, puis taille divisee par 2
        nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        # Bloc 2 : 16 -> 32
        nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        # Bloc 3 : 32 -> 64
        nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        # Decision : il reste 64 feature maps de 8 x 4
        nn.Flatten(),
        nn.Dropout(0.4),
        nn.Linear(64 * 8 * 4, 64), nn.ReLU(),
        nn.Linear(64, 1),
    )
