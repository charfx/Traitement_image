import glob
import os

import cv2
import numpy as np
import torch
import torch.nn as nn

from app.cnn import creer_cnn

DOSSIER = "data_cnn"
MODELE = os.path.join(os.path.dirname(__file__), "modele_feux.pt")
EPOQUES = 20
LOT = 32

torch.manual_seed(0)
appareil = "cuda" if torch.cuda.is_available() else "cpu"


# 1. Charger les images
def charger(partie):
    images, etiquettes, origines = [], [], []
    for classe, etiquette in [("non_feu", 0), ("feu", 1)]:
        for chemin in sorted(glob.glob(f"{DOSSIER}/{partie}/{classe}/*.png")):
            image = cv2.cvtColor(cv2.imread(chemin), cv2.COLOR_BGR2RGB)
            images.append(image)
            etiquettes.append(etiquette)
            origines.append(os.path.basename(chemin).split("_")[0])
    x = torch.tensor(np.array(images)).permute(0, 3, 1, 2).float() / 255
    y = torch.tensor(etiquettes).float()
    return x.to(appareil), y.to(appareil), np.array(origines)


x_train, y_train, _ = charger("entrainement")
x_val, y_val, origines = charger("validation")
print("Appareil :", appareil)
print("Entrainement :", len(x_train), "images | Validation :", len(x_val), "images")

# 2. Modele, perte, optimiseur
modele = creer_cnn().to(appareil)
nb_feu = y_train.sum()
poids = (len(y_train) - nb_feu) / nb_feu      # < 1 : les feux sont plus nombreux
perte = nn.BCEWithLogitsLoss(pos_weight=poids)
optimiseur = torch.optim.Adam(modele.parameters(), lr=0.001)

# 3. Entrainement
for epoque in range(1, EPOQUES + 1):
    modele.train()
    total = 0
    ordre = torch.randperm(len(x_train))
    for debut in range(0, len(ordre), LOT):
        indices = ordre[debut:debut + LOT]
        x, y = x_train[indices], y_train[indices]

        # Augmentation : miroir et luminosite
        if torch.rand(1) < 0.5:
            x = x.flip(3)
        x = (x * (0.7 + 0.6 * torch.rand(len(x), 1, 1, 1, device=appareil))).clamp(0, 1)

        score = modele(x).squeeze(1)          # forward
        erreur = perte(score, y)              # perte
        optimiseur.zero_grad()                # efface les anciens gradients
        erreur.backward()                     # retropropagation
        optimiseur.step()                     # mise a jour des poids
        total += erreur.item() * len(x)

    # 4. Validation : on mesure, on n'apprend pas
    modele.eval()
    with torch.no_grad():
        score_val = modele(x_val).squeeze(1)
        erreur_val = perte(score_val, y_val).item()
        juste = ((score_val > 0) == (y_val == 1)).cpu().numpy()
    print(f"Epoque {epoque:2d} | perte train {total / len(x_train):.3f} | "
          f"perte val {erreur_val:.3f} | reussite val {100 * juste.mean():.1f} %")

# 5. Detail par origine, puis sauvegarde
for nom in ["vignette", "photo", "tache", "hasard"]:
    choix = origines == nom
    print(f"{nom:9s}: {juste[choix].sum()} / {choix.sum()}")
torch.save(modele.state_dict(), MODELE)
print("Modele enregistre :", MODELE)
