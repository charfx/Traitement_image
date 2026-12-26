import os
import sys

import cv2
import joblib
import numpy as np

from app.pretraitement import pretraiter

DOSSIER = os.path.dirname(os.path.abspath(__file__))
MODELE = os.path.join(DOSSIER, "modele_passages.joblib")
SEUILS = [12, 20, 30, 45, 65, 90]      # du plus tolerant au plus strict
CONFIANCE = 0.4                        # note minimale donnee par la foret
MESURES = ["nombre", "alignement", "regularite", "remplissage", "contraste",
           "couleur_fond", "variation_fond", "parallelisme",
           "position", "largeur", "hauteur", "taille"]


# ---------- 1. Masques : un par seuil ----------
def creer_masques(hsv):
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    noyau = cv2.getStructuringElement(cv2.MORPH_RECT, (45, 45))
    relief = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, noyau)
    relief[:int(0.38 * v.shape[0])] = 0            # on ignore le haut de l'image

    masques = []
    for seuil in SEUILS:
        masque = np.zeros_like(v)
        masque[(relief > seuil) & (s < 100)] = 255
        for taille in [(3, 3), (9, 3)]:            # (9, 3) coupe les lignes fines
            noyau = cv2.getStructuringElement(cv2.MORPH_RECT, taille)
            masques.append(cv2.morphologyEx(masque, cv2.MORPH_OPEN, noyau))
    return masques


# ---------- 2. Bandes et groupes ----------
def angle(points):
    """Direction principale d'un nuage de points, entre 0 et 180 degres."""
    centre = points - points.mean(axis=0)
    _, axes = np.linalg.eigh(centre.T @ centre)
    return np.degrees(np.arctan2(axes[1, 1], axes[0, 1])) % 180


def ecart_angle(a, b):
    d = abs(a - b) % 180
    return min(d, 180 - d)


def trouver_bandes(masque):
    """Garde les taches pleines (peu de creux)."""
    contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    aire_image = masque.shape[0] * masque.shape[1]
    bandes = []
    for c in contours:
        aire = cv2.contourArea(c)
        if 0.00012 * aire_image <= aire <= 0.04 * aire_image:
            if aire / cv2.contourArea(cv2.convexHull(c)) >= 0.75:
                points = c[:, 0, :].astype(np.float32)
                _, (l, h), _ = cv2.minAreaRect(c)
                bandes.append({"contour": c, "points": points, "aire": aire,
                               "centre": points.mean(axis=0), "angle": angle(points),
                               "allongee": max(l, h) > 2 * max(min(l, h), 1)})
    return bandes


def voisines(a, b):
    """Cote a cote, proches, de taille comparable et a peu pres paralleles."""
    ecart = b["centre"] - a["centre"]
    distance = np.hypot(*ecart)
    if distance < 1:
        return False
    if a["allongee"] and b["allongee"] and ecart_angle(a["angle"], b["angle"]) > 35:
        return False
    u = ecart / distance
    p = np.array([-u[1], u[0]])
    larg_a, larg_b = np.ptp(a["points"] @ u), np.ptp(b["points"] @ u)
    long_a, long_b = np.ptp(a["points"] @ p), np.ptp(b["points"] @ p)
    vide = distance - (larg_a + larg_b) / 2
    return (-0.3 * max(larg_a, larg_b) < vide < 1.3 * max(larg_a, larg_b)
            and min(long_a, long_b) > 0.5 * max(long_a, long_b)
            and min(larg_a, larg_b) > 0.4 * max(larg_a, larg_b))


def grouper(bandes):
    """Relie les bandes de voisine en voisine ; garde les groupes de 4 et plus."""
    restantes = list(range(len(bandes)))
    groupes = []
    while restantes:
        groupe = [restantes.pop(0)]
        for i in groupe:                      # le groupe grandit pendant la boucle
            for j in restantes[:]:
                if voisines(bandes[i], bandes[j]):
                    groupe.append(j)
                    restantes.remove(j)
        if len(groupe) >= 4:
            groupes.append([bandes[i] for i in groupe])
    return groupes


# ---------- 3. Mesures d'un groupe ----------
def mesurer(groupe, hsv):
    """Decrit un groupe par 12 nombres (dans l'ordre de MESURES)."""
    hauteur, largeur = hsv.shape[:2]
    centres = np.array([b["centre"] for b in groupe])
    d = centres - centres.mean(axis=0)
    _, axes = np.linalg.eigh(d.T @ d)
    le_long, en_travers = d @ axes[:, 1], d @ axes[:, 0]
    pas = np.diff(np.sort(le_long))           # distances entre bandes successives

    zone = cv2.convexHull(np.vstack([b["contour"] for b in groupe]))
    x, y, l, h = cv2.boundingRect(zone)
    dedans = np.zeros((h, l), np.uint8)
    cv2.fillPoly(dedans, [zone - [x, y]], 1)
    peint = np.zeros((h, l), np.uint8)
    cv2.drawContours(peint, [b["contour"] - [x, y] for b in groupe], -1, 1, -1)
    fond = (dedans == 1) & (peint == 0)       # la route entre les bandes
    if fond.sum() < 10:
        return None, zone
    s, v = hsv[y:y + h, x:x + l, 1], hsv[y:y + h, x:x + l, 2]

    angles = [b["angle"] for b in groupe]
    milieu = np.median(angles)
    return [len(groupe),
            np.ptp(en_travers) / max(np.ptp(le_long), 1),
            pas.std() / max(pas.mean(), 1),
            peint.sum() / dedans.sum(),
            float(np.median(v[peint == 1])) - float(np.median(v[fond])),
            s[fond].mean(),
            v[fond].std(),
            np.median([ecart_angle(a, milieu) for a in angles]),
            (y + h / 2) / hauteur,
            l / largeur,
            h / hauteur,
            10000 * np.median([b["aire"] for b in groupe]) / (hauteur * largeur)], zone


def trouver_candidats(hsv):
    """Tous les groupes trouves, a tous les seuils : [(mesures, zone), ...]"""
    candidats = []
    for masque in creer_masques(hsv):
        for groupe in grouper(trouver_bandes(masque)):
            mesures, zone = mesurer(groupe, hsv)
            if mesures is not None:
                candidats.append((mesures, zone))
    return candidats


# ---------- 4. Decision ----------
def recouvrement(a, b):
    """Part de la plus petite boite couverte par l'autre."""
    ax, ay, al, ah = cv2.boundingRect(a)
    bx, by, bl, bh = cv2.boundingRect(b)
    l = min(ax + al, bx + bl) - max(ax, bx)
    h = min(ay + ah, by + bh) - max(ay, by)
    return max(0, l) * max(0, h) / min(al * ah, bl * bh)


_foret = None


def detecter_passages(hsv):
    """La foret note chaque candidat ; on garde les meilleurs, sans doublon."""
    global _foret
    if _foret is None:
        _foret = joblib.load(MODELE)
    candidats = trouver_candidats(hsv)
    if not candidats:
        return []
    notes = _foret.predict_proba([m for m, _ in candidats])[:, 1]
    zones = []
    for i in np.argsort(-notes):              # de la meilleure note a la moins bonne
        zone = candidats[i][1]
        if notes[i] > CONFIANCE and all(recouvrement(zone, z) < 0.3 for z in zones):
            zones.append(zone)
    return zones


def dessiner_passages(image, zones):
    for zone in zones:
        cv2.polylines(image, [zone], True, (255, 0, 255), 3)
        x, y, _, _ = cv2.boundingRect(zone)
        cv2.putText(image, "passage pieton", (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)


if __name__ == "__main__":
    chemin = "dataset_projet5/scenes/reglage/passage_seul_06.jpg"
    if len(sys.argv) > 1:
        chemin = sys.argv[1]
    image, hsv2 = pretraiter(chemin)
    zones = detecter_passages(hsv2)
    dessiner_passages(image, zones)
    print(len(zones), "passage(s) pieton(s)")
    cv2.imwrite("resultats/passages.png", image)
