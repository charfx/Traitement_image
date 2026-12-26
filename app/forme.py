import math
import sys

import cv2

from app.pretraitement import pretraiter

# On peut donner une autre image : python formes.py chemin
chemin = "dataset_projet5/scenes/reglage/passage_et_feu_11.jpg"
if len(sys.argv) > 1:
    chemin = sys.argv[1]

image, hsv2 = pretraiter(chemin)

# --- Masque rouge (etape precedente) ---
rouge1 = cv2.inRange(hsv2, (0, 100, 120), (10, 255, 255))
rouge2 = cv2.inRange(hsv2, (170, 100, 120), (179, 255, 255))
masque = cv2.bitwise_or(rouge1, rouge2)
noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
propre = cv2.morphologyEx(masque, cv2.MORPH_OPEN, noyau)

# --- Contours ---
contours, _ = cv2.findContours(propre, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
aire_image = image.shape[0] * image.shape[1]

for c in contours:
    # 1. Mesurer la tache
    x, y, l, h = cv2.boundingRect(c)
    aire = cv2.contourArea(c)
    perimetre = cv2.arcLength(c, True)
    if perimetre == 0:
        continue
    taille = 100 * aire / aire_image
    proportions = l / h
    circularite = 4 * math.pi * aire / perimetre ** 2

    # 2. Appliquer les regles
    if taille < 0.005 or taille > 1.5:
        verdict = "rejet : taille"
    elif proportions < 0.7 or proportions > 1.4:
        verdict = "rejet : proportions"
    elif circularite < 0.6:
        verdict = "rejet : circularite"
    else:
        verdict = "GARDE"

    print(f"x={x:3d} y={y:3d} taille={taille:.3f}% "
          f"prop={proportions:.2f} circ={circularite:.2f} -> {verdict}")

    # 3. Dessiner : vert = garde, gris = rejete
    couleur = (0, 255, 0) if verdict == "GARDE" else (160, 160, 160)
    cv2.rectangle(image, (x - 4, y - 4), (x + l + 4, y + h + 4), couleur, 2)

cv2.imwrite("resultats/formes.png", image)
