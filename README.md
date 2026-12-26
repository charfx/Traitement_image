# Détection de feux tricolores et de passages piétons

Projet 5 du module TIM 2026. À partir d'une photo de rue, le programme :

- localise les **feux tricolores** et donne leur couleur (rouge, orange, vert) ;
- localise les **passages piétons** ;
- enregistre la photo annotée et résume la scène en une phrase, par exemple `Detecte : 1 passage pieton, 2 feux verts`.

L'approche repose sur le traitement d'image classique (OpenCV). Une forêt aléatoire (scikit-learn) valide en plus les passages piétons dans la version 2 du détecteur.

## Fonctionnement

```text
photo
  └─ prétraitement (largeur 800 px, flou gaussien, HSV, CLAHE sur V)
       ├─ feux     : masques de couleur → forme → boîtier sombre → fusion
       └─ passages : bandes claires → groupes → 12 mesures → forêt aléatoire
            └─ photo annotée + description
```

### 1. Prétraitement

[`app/pretraitement.py`](app/pretraitement.py) ramène l'image à 800 px de large, la débruite (flou gaussien 5 × 5), la convertit en HSV, puis améliore le contraste (CLAHE) sur la luminosité seulement, pour ne pas modifier les teintes.

### 2. Feux tricolores

[`app/feux.py`](app/feux.py) procède par filtres successifs :

1. **Couleur** : un masque HSV par couleur. Le rouge demande deux intervalles, car il occupe les deux extrémités de la teinte. Une ouverture morphologique enlève les points isolés.
2. **Forme** : aire entre 0,005 % et 1,5 % de l'image, rapport largeur/hauteur entre 0,65 et 1,4, circularité (4πA/P²) d'au moins 0,6.
3. **Boîtier** : au moins 2 côtés sur 4 doivent être deux fois plus sombres que la lampe.
4. **Position** : les taches situées dans les 30 % du bas de l'image sont écartées.
5. **Fusion** : deux taches proches de même couleur (lampe et compteur) forment un seul feu.

### 3. Passages piétons

| | Version 1 : [`passage.py`](app/passage.py) | Version 2 : [`passage_v2.py`](app/passage_v2.py) |
|---|---|---|
| Extraction des bandes | Top-hat et un seuil d'Otsu | Top-hat et 6 seuils, 2 nettoyages par seuil |
| Regroupement | Bandes voisines de taille comparable | Idem, avec contrôle du parallélisme |
| Décision | Au moins 5 bandes alignées | Au moins 4 bandes, puis note de la forêt > 0,4 |
| Doublons | Non traités | Seule la zone la mieux notée est gardée |

La forêt juge chaque groupe de bandes d'après 12 mesures : nombre de bandes, alignement, régularité, remplissage, contraste, couleur et variation du fond, parallélisme, position, largeur, hauteur et taille.

## Résultats

Évaluation sur les 23 photos de test, qui contiennent 29 feux et 12 passages annotés :

| Détecteur | VP | FP | FN | Précision | Rappel | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Feux | 16 | 6 | 13 | 73 % | 55 % | 0,63 |
| Passages, version 1 | 1 | 6 | 11 | 14 % | 8 % | 0,11 |
| **Passages, version 2** | **7** | **1** | **5** | **88 %** | **58 %** | **0,70** |

Un feu est correct si sa couleur est la bonne et si le centre de sa boîte tombe dans la boîte annotée. Un passage est correct si son IoU avec l'annotation dépasse 0,3. Les zones annotées « ignorer » ne comptent pas comme faux positifs.

La forêt est entraînée sur 2 080 groupes candidats, dont 195 vrais passages. En validation croisée à 6 blocs, séparés par scène, elle obtient 69 % de précision et 69 % de rappel **par candidat**. Ces chiffres ne se comparent pas directement au tableau, calculé par passage. Aucune photo de test ne figure parmi les candidats d'entraînement.

## Installation

Prérequis : Python 3.11 ou plus récent. Avec [uv](https://docs.astral.sh/uv/) :

```bash
git clone https://github.com/charfx/Traitement_image.git
cd Traitement_image
uv sync
```

Ou avec pip, dans un environnement virtuel (`scikit-learn` ne figure pas dans `requirements.txt`) :

```bash
pip install -r requirements.txt scikit-learn
```

Le modèle fourni, `app/modele_passages.joblib`, a été vérifié avec scikit-learn 1.9.1. Avec une autre version, il peut être nécessaire de le réentraîner.

## Utilisation

Lancez les commandes **depuis la racine du projet**, avec `python -m`. Avec uv, préfixez-les par `uv run`. Le dossier `resultats/` doit exister.

```bash
# Analyse complète d'une photo
python -m app.scene chemin/vers/photo.jpg
```

| Commande | Rôle | Sortie |
|---|---|---|
| `python -m app.scene [photo]` | Feux, passages et description | `resultats/scene.png` |
| `python -m app.feux [photo]` | Feux seuls | `resultats/feux.png` |
| `python -m app.passage [photo]` | Passages, version 1 | `resultats/passages.png` |
| `python -m app.passage_v2 [photo]` | Passages, version 2 | `resultats/passages.png` |
| `python -m app.segmentation` | Démonstration du masque rouge | `resultats/segmentation.png` |
| `python -m app.forme [photo]` | Démonstration des critères de forme | `resultats/formes.png` |
| `python -m app.eval` | Évaluation sur le lot de test | Scores et `resultats/test/` |
| `python -m app.entrainer_passage` | Réentraînement de la forêt | `app/modele_passages.joblib` (remplacé) |

Sans argument, les scripts utilisent une photo du jeu de données, qui n'est pas fourni dans ce dépôt.

## Structure

```text
app/
├── pretraitement.py         # étape commune à tous les détecteurs
├── segmentation.py          # démonstration : masque rouge
├── forme.py                 # démonstration : critères de forme
├── feux.py                  # détecteur de feux
├── passage.py               # détecteur de passages, version 1
├── passage_v2.py            # détecteur de passages, version 2
├── entrainer_passage.py     # entraînement de la forêt
├── modele_passages.joblib   # forêt entraînée
├── scene.py                 # analyse complète d'une photo
└── eval.py                  # évaluation sur le lot de test
resultats/                   # images produites par les scripts
src/traitement_image/        # paquet généré par uv, sans logique métier
```

## Jeu de données

Le dossier `dataset_projet5/` est exclu du dépôt : la plupart des photos n'ont pas de licence claire et ne doivent pas être republiées. Pour lancer l'évaluation ou l'entraînement, placez-le à la racine :

```text
dataset_projet5/
├── scenes/reglage/            # 45 photos pour régler les seuils
├── scenes/test/               # 23 photos réservées à l'évaluation
├── images.csv                 # lot, catégorie et source de chaque photo
├── verite_test.csv            # annotations du lot de test
├── candidats_passages.csv     # exemples d'entraînement de la forêt
└── vignettes_cnn/             # vignettes de feux, non utilisées par le code actuel
```

Sources des photos :

- [HevLfreis/TrafficLight-Detector](https://github.com/HevLfreis/TrafficLight-Detector)
- [Intasir/ZebraCrossing-Detection](https://github.com/Intasir/ZebraCrossing-Detection)
- [ODU-TRI/Stop-Sign-Detection](https://github.com/ODU-TRI/Stop-Sign-Detection) (MIT)
- [hugobumba/road-lanes-detection-images](https://github.com/hugobumba/road-lanes-detection-images)
- [mbasilyan/Stop-Sign-Detection](https://github.com/mbasilyan/Stop-Sign-Detection)
- [standard-jh/traffic_light_detector](https://github.com/standard-jh/traffic_light_detector) (CC BY 4.0)
- [zhangzhengde0225/CDNet](https://github.com/zhangzhengde0225/CDNet)
- Vignettes : [kobbled/ITSDC-Udacity-Traffic-Light-Classifier](https://github.com/kobbled/ITSDC-Udacity-Traffic-Light-Classifier) (MIT)

## Limites et pistes

- `app/scene.py` utilise encore la version 1 du détecteur de passages. Les scores de la version 2 ne s'appliquent donc pas à cette commande.
- Le rappel reste moyen : 13 feux sur 29 et 5 passages sur 12 ne sont pas détectés.
- Les seuils de couleur, de taille et de position sont fixes. Un feu placé bas dans l'image ou un passage situé dans son tiers supérieur est ignoré.
- Le lot de test est petit (un seul feu orange, par exemple) : les scores sont indicatifs.
- Piste : entraîner un CNN sur `vignettes_cnn/` pour confirmer la couleur des feux.
