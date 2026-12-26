import csv

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from app.passage_v2 import CONFIANCE, MESURES, MODELE

# Chaque ligne = un groupe de bandes : 12 mesures + la bonne reponse (1 ou 0)
with open("dataset_projet5/candidats_passages.csv") as f:
    lignes = list(csv.DictReader(f))
X = np.array([[float(ligne[m]) for m in MESURES] for ligne in lignes])
y = np.array([int(ligne["passage"]) for ligne in lignes])
scenes = np.array([ligne["scene"] for ligne in lignes])

foret = RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                               class_weight="balanced_subsample", random_state=0)

# Validation croisee : une scene n'est jamais a la fois apprise et testee
decoupe = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=0)
notes = cross_val_predict(foret, X, y, groups=scenes, cv=decoupe, method="predict_proba")[:, 1]
garde = notes > CONFIANCE
print(len(y), "candidats, dont", y.sum(), "vrais passages")
print(f"precision={y[garde].mean():.0%}  rappel={garde[y == 1].mean():.0%}  (par candidat)")

# Entrainement final sur tous les exemples
foret.fit(X, y)
joblib.dump(foret, MODELE)
for poids, nom in sorted(zip(foret.feature_importances_, MESURES), reverse=True)[:5]:
    print(f"  {nom:15s} {poids:.2f}")
