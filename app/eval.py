import csv
import glob
import os

import cv2

from app.feux import detecter_feux, dessiner_feux
from app.feux_cnn import detecter_feux_cnn
from app.passage_v2 import detecter_passages, dessiner_passages
from app.pretraitement import pretraiter


def lire_verite(fichier):
    """Renvoie {image: [(type, (x1, y1, x2, y2)), ...]}"""
    verite = {}
    with open(fichier) as f:
        for ligne in csv.DictReader(f):
            boite = tuple(int(ligne[k]) for k in ["x1", "y1", "x2", "y2"])
            verite.setdefault(ligne["image"], []).append((ligne["type"], boite))
    return verite


def centre_dedans(a, b):
    """Le centre de la boite a est-il dans la boite b ?"""
    cx, cy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]


def iou(a, b):
    """Surface commune divisee par surface totale (0 = rien, 1 = parfait)."""
    largeur = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    hauteur = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    commun = largeur * hauteur
    aire_a = (a[2] - a[0]) * (a[3] - a[1])
    aire_b = (b[2] - b[0]) * (b[3] - b[1])
    return commun / (aire_a + aire_b - commun)


def comparer(detections, reels, ignorer, correspond):
    """Compte les vrais positifs, faux positifs et faux negatifs."""
    restants = list(reels)
    vp, fp = 0, 0
    for nom, boite in detections:
        trouve = None
        for reel in restants:
            if reel[0] == nom and correspond(boite, reel[1]):
                trouve = reel
                break
        if trouve:
            vp += 1
            restants.remove(trouve)
        elif not any(centre_dedans(boite, zone) for zone in ignorer):
            fp += 1
    return vp, fp, len(restants)


def afficher(nom, vp, fp, fn):
    precision = vp / (vp + fp) if vp + fp else 0
    rappel = vp / (vp + fn) if vp + fn else 0
    f1 = 2 * precision * rappel / (precision + rappel) if precision + rappel else 0
    print(f"{nom:9s} VP={vp:2d} FP={fp:2d} FN={fn:2d}  "
          f"precision={precision:.0%}  rappel={rappel:.0%}  F1={f1:.2f}")


if __name__ == "__main__":
    verite = lire_verite("dataset_projet5/verite_test.csv")
    os.makedirs("resultats/test", exist_ok=True)
    total_feux, total_passages = [0, 0, 0], [0, 0, 0]

    for chemin in sorted(glob.glob("dataset_projet5/scenes/test/*.jpg")):
        nom = os.path.basename(chemin)
        objets = verite.get(nom, [])
        ignorer = [b for t, b in objets if t == "ignorer"]
        vrais_feux = [o for o in objets if o[0].startswith("feu")]
        vrais_passages = [o for o in objets if o[0] == "passage"]

        image, hsv = pretraiter(chemin)
        feux = detecter_feux_cnn(image, hsv)
        zones = detecter_passages(hsv)

        boites_feux = [("feu " + c, (x, y, x + l, y + h)) for c, x, y, l, h in feux]
        boites_passages = []
        for zone in zones:
            x, y, l, h = cv2.boundingRect(zone)
            boites_passages.append(("passage", (x, y, x + l, y + h)))

        r1 = comparer(boites_feux, vrais_feux, ignorer, centre_dedans)
        r2 = comparer(boites_passages, vrais_passages, ignorer, lambda a, b: iou(a, b) > 0.3)
        total_feux = [a + b for a, b in zip(total_feux, r1)]
        total_passages = [a + b for a, b in zip(total_passages, r2)]
        print(f"{nom:24s} feux VP/FP/FN = {r1}   passages VP/FP/FN = {r2}")

        dessiner_passages(image, zones)
        dessiner_feux(image, feux)
        cv2.imwrite("resultats/test/" + nom, image)

    print()
    afficher("FEUX", *total_feux)
    afficher("PASSAGES", *total_passages)
