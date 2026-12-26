import sys

import cv2
import numpy as np

from app.pretraitement import pretraiter


def creer_masque_blanc(hsv):
    """Blanc = zone claire, peu coloree, plus claire que ce qui l'entoure."""
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    # Top-hat : garde les objets clairs plus petits que le noyau
    noyau = cv2.getStructuringElement(cv2.MORPH_RECT, (45, 45))
    relief = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, noyau)

    # On ignore le haut de l'image (ciel, immeubles)
    debut = int(0.4 * v.shape[0])
    relief[:debut] = 0

    # Otsu choisit le seuil tout seul, d'apres l'histogramme de la route
    seuil, _ = cv2.threshold(relief[debut:], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masque = np.zeros_like(v)
    masque[(relief > seuil) & (s < 90)] = 255

    petit = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    return cv2.morphologyEx(masque, cv2.MORPH_OPEN, petit)


def trouver_bandes(masque):
    """Garde les taches pleines, sans trous ni creux (des quadrilateres)."""
    contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    aire_image = masque.shape[0] * masque.shape[1]
    bandes = []
    for c in contours:
        aire = cv2.contourArea(c)
        if aire < 0.00012 * aire_image or aire > 0.03 * aire_image:
            continue
        remplissage = aire / cv2.contourArea(cv2.convexHull(c))
        if remplissage > 0.8:
            bandes.append(c)
    return bandes


def voisines(a, b):
    """Deux bandes cote a cote, proches et de taille comparable."""
    pa = a[:, 0, :].astype(float)
    pb = b[:, 0, :].astype(float)
    ecart = pb.mean(axis=0) - pa.mean(axis=0)
    distance = np.linalg.norm(ecart)
    if distance == 0:
        return False
    u = ecart / distance               # direction de a vers b
    p = np.array([-u[1], u[0]])        # direction perpendiculaire

    largeur_a, largeur_b = np.ptp(pa @ u), np.ptp(pb @ u)
    longueur_a, longueur_b = np.ptp(pa @ p), np.ptp(pb @ p)

    vide = distance - (largeur_a + largeur_b) / 2
    proches = vide < 1.5 * max(largeur_a, largeur_b)
    semblables = (min(longueur_a, longueur_b) > 0.5 * max(longueur_a, longueur_b)
                  and min(largeur_a, largeur_b) > 0.4 * max(largeur_a, largeur_b))
    return proches and semblables


def grouper(bandes):
    """Met dans le meme groupe les bandes reliees de voisine en voisine."""
    restantes = list(range(len(bandes)))
    groupes = []
    while restantes:
        groupe = [restantes.pop(0)]
        for i in groupe:                      # le groupe grandit pendant la boucle
            for j in restantes[:]:
                if voisines(bandes[i], bandes[j]):
                    groupe.append(j)
                    restantes.remove(j)
        groupes.append([bandes[i] for i in groupe])
    return groupes


def alignees(groupe):
    """Les centres des bandes doivent former une ligne."""
    centres = np.array([c[:, 0, :].mean(axis=0) for c in groupe], dtype=np.float32)
    (_, (l, h), _) = cv2.minAreaRect(centres)
    return min(l, h) < 0.25 * max(l, h)


def detecter_passages(hsv):
    """Renvoie une zone (polygone) par passage pieton."""
    bandes = trouver_bandes(creer_masque_blanc(hsv))
    zones = []
    for groupe in grouper(bandes):
        if len(groupe) >= 5 and alignees(groupe):
            zones.append(cv2.convexHull(np.vstack(groupe)))
    return zones


def dessiner_passages(image, zones):
    for zone in zones:
        cv2.polylines(image, [zone], True, (255, 0, 255), 3)
        x, y, _, _ = cv2.boundingRect(zone)
        cv2.putText(image, "passage pieton", (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)


if __name__ == "__main__":
    chemin = "dataset_projet5/scenes/reglage/passage_seul_03.jpg"
    if len(sys.argv) > 1:
        chemin = sys.argv[1]
    image, hsv2 = pretraiter(chemin)
    zones = detecter_passages(hsv2)
    dessiner_passages(image, zones)
    print(len(zones), "passage(s) pieton(s)")
    cv2.imwrite("resultats/passages.png", image)
