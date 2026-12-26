import math
import os

import cv2
import numpy as np
import torch

from app.feux import SEUILS, creer_masque, fusionner
from app.cnn import creer_cnn

MODELE = os.path.join(os.path.dirname(__file__), "modele_feux.pt")

# Charge une seule fois, au demarrage
modele = creer_cnn()
modele.load_state_dict(torch.load(MODELE, map_location="cpu"))
modele.eval()                       # coupe le Dropout


def trouver_candidats(hsv):
    """Regles souples : plus de test du boitier sombre, c'est le CNN qui decide."""
    hauteur, largeur = hsv.shape[:2]
    candidats = []
    for couleur in SEUILS:
        masque = creer_masque(hsv, couleur)
        contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in contours:
            x, y, l, h = cv2.boundingRect(c)
            perimetre = cv2.arcLength(c, True)
            if perimetre == 0 or y + h / 2 > 0.7 * hauteur:
                continue
            aire = cv2.contourArea(c)
            taille = 100 * aire / (hauteur * largeur)
            circularite = 4 * math.pi * aire / perimetre ** 2
            if 0.005 <= taille <= 1.5 and 0.5 <= l / h <= 2 and circularite >= 0.5:
                candidats.append((couleur, x, y, l, h))
    return candidats


def decouper(image, candidat):
    """Vignette 32 x 64 autour du boitier, dans la photo en couleur."""
    couleur, x, y, l, h = candidat
    m = max(l, h)
    # Rouge en haut du boitier -> on descend. Vert en bas -> on monte.
    decalage = {"rouge": 1.1, "orange": 0, "vert": -1.1}[couleur]
    cx, cy = x + l / 2, y + h / 2 + decalage * m
    haut, bas = max(0, int(cy - 2 * m)), int(cy + 2 * m)
    gauche, droite = max(0, int(cx - m)), int(cx + m)
    vignette = cv2.resize(image[haut:bas, gauche:droite], (32, 64), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(vignette, cv2.COLOR_BGR2RGB)


def detecter_feux_cnn(image, hsv):
    """OpenCV propose, le CNN decide. Renvoie [(couleur, x, y, l, h), ...]"""
    candidats = trouver_candidats(hsv)
    if not candidats:
        return []
    vignettes = np.array([decouper(image, c) for c in candidats])
    x = torch.tensor(vignettes).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad():
        scores = modele(x).squeeze(1)
    feux = [c for c, score in zip(candidats, scores) if score > 0]
    return fusionner(feux)
