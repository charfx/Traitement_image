import math
import sys

import cv2
import numpy as np

from app.pretraitement import pretraiter

# Intervalles (H, S, V) de chaque couleur
SEUILS = {
    "rouge": [((0, 100, 120), (10, 255, 255)), ((170, 100, 120), (179, 255, 255))],
    "orange": [((15, 150, 150), (35, 255, 255))],
    "vert": [((65, 100, 120), (95, 255, 255))],
}
DESSIN = {"rouge": (0, 0, 255), "orange": (0, 165, 255), "vert": (0, 255, 0)}


def creer_masque(hsv, couleur):
    """Blanc = pixel de la couleur demandee, noir = le reste."""
    masque = np.zeros(hsv.shape[:2], np.uint8)
    for bas, haut in SEUILS[couleur]:
        masque = cv2.bitwise_or(masque, cv2.inRange(hsv, bas, haut))
    noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(masque, cv2.MORPH_OPEN, noyau)


def forme_ok(contour, aire_image):
    """Taille, proportions et circularite."""
    x, y, l, h = cv2.boundingRect(contour)
    aire = cv2.contourArea(contour)
    perimetre = cv2.arcLength(contour, True)
    if perimetre == 0:
        return False
    taille = 100 * aire / aire_image
    circularite = 4 * math.pi * aire / perimetre ** 2
    return 0.005 <= taille <= 1.5 and 0.65 <= l / h <= 1.4 and circularite >= 0.6


def boitier_ok(v, x, y, l, h):
    """Au moins 2 cotes sur 4 deux fois plus sombres que la lampe."""
    lampe = np.median(v[y:y + h, x:x + l])
    cote = max(l, h)
    e = max(1, round(0.1 * cote))   # petit ecart avec la lampe
    b = max(2, round(0.2 * cote))   # epaisseur de la bande regardee

    bandes = [
        v[y:y + h, max(0, x - e - b):max(0, x - e)],    # gauche
        v[y:y + h, x + l + e:x + l + e + b],            # droite
        v[max(0, y - e - b):max(0, y - e), x:x + l],    # haut
        v[y + h + e:y + h + e + b, x:x + l],            # bas
    ]
    sombres = 0
    for bande in bandes:
        if bande.size > 0 and np.median(bande) < 0.5 * lampe:
            sombres += 1
    return sombres >= 2


def fusionner(feux):
    """Une lampe et son compteur, colles et de meme couleur, font un seul feu."""
    resultat = []
    for couleur, x, y, l, h in feux:
        for i, (c2, x2, y2, l2, h2) in enumerate(resultat):
            distance = math.hypot((x + l / 2) - (x2 + l2 / 2), (y + h / 2) - (y2 + h2 / 2))
            if couleur == c2 and distance < 2 * max(l, h, l2, h2):
                gauche, haut = min(x, x2), min(y, y2)
                droite, bas = max(x + l, x2 + l2), max(y + h, y2 + h2)
                resultat[i] = (couleur, gauche, haut, droite - gauche, bas - haut)
                break
        else:                       # aucun feu proche : c'est un nouveau feu
            resultat.append((couleur, x, y, l, h))
    return resultat


def detecter_feux(hsv):
    """Renvoie la liste des feux : (couleur, x, y, l, h)."""
    v = hsv[:, :, 2]
    hauteur, largeur = v.shape
    feux = []
    for couleur in SEUILS:
        masque = creer_masque(hsv, couleur)
        contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in contours:
            x, y, l, h = cv2.boundingRect(c)
            trop_bas = y + h / 2 > 0.7 * hauteur
            if forme_ok(c, hauteur * largeur) and boitier_ok(v, x, y, l, h) and not trop_bas:
                feux.append((couleur, x, y, l, h))
    return fusionner(feux)


def dessiner_feux(image, feux):
    for couleur, x, y, l, h in feux:
        cv2.rectangle(image, (x - 5, y - 5), (x + l + 5, y + h + 5), DESSIN[couleur], 2)
        cv2.putText(image, "feu " + couleur, (x + l + 8, y + h),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, DESSIN[couleur], 2)


# Execute seulement si on lance : python feux.py [chemin]
if __name__ == "__main__":
    chemin = "dataset_projet5/scenes/reglage/passage_et_feu_11.jpg"
    if len(sys.argv) > 1:
        chemin = sys.argv[1]
    image, hsv2 = pretraiter(chemin)
    feux = detecter_feux(hsv2)
    dessiner_feux(image, feux)
    print(len(feux), "feu(x) :", [f[0] for f in feux])
    cv2.imwrite("resultats/feux.png", image)
