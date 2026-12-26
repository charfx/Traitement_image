import sys

import cv2

from app.feux import dessiner_feux
from app.feux_cnn import detecter_feux_cnn
from app.passage_v2 import detecter_passages, dessiner_passages
from app.pretraitement import pretraiter


def compter(nombre, nom):
    """compter(2, "feu vert") -> "2 feux verts" """
    if nombre == 1:
        return "1 " + nom
    pluriels = {"passage pieton": "passages pietons", "feu rouge": "feux rouges",
                "feu orange": "feux orange", "feu vert": "feux verts"}
    return f"{nombre} {pluriels[nom]}"


def decrire(feux, zones):
    """Resume en une phrase ce qui a ete detecte."""
    morceaux = []
    if len(zones) > 0:
        morceaux.append(compter(len(zones), "passage pieton"))
    couleurs = [f[0] for f in feux]
    for couleur in ["rouge", "orange", "vert"]:
        if couleur in couleurs:
            morceaux.append(compter(couleurs.count(couleur), "feu " + couleur))
    if not morceaux:
        return "Aucun feu ni passage pieton detecte"
    return "Detecte : " + ", ".join(morceaux)


def analyser(chemin):
    """Une photo en entree, la photo annotee et sa description en sortie."""
    image, hsv = pretraiter(chemin)      # une seule fois pour les deux detecteurs
    feux = detecter_feux_cnn(image, hsv)
    zones = detecter_passages(hsv)
    dessiner_passages(image, zones)
    dessiner_feux(image, feux)
    return image, decrire(feux, zones)


if __name__ == "__main__":
    chemin = "dataset_projet5/scenes/reglage/feu_seul_01.jpg"
    if len(sys.argv) > 1:
        chemin = sys.argv[1]
    image, description = analyser(chemin)
    print(description)
    cv2.imwrite("resultats/scene.png", image)
