# Détection de feux tricolores et de passages piétons
 
Projet 5 du module TIM 2026. À partir d'une photo de rue, le programme :
 
- localise les **feux tricolores** et donne leur couleur (rouge, orange, vert) ;
- localise les **passages piétons** ;
- enregistre la photo annotée et résume la scène en une phrase, par exemple `Detecte : 1 passage pieton, 1 feu rouge`.
 
L'approche est hybride : le traitement d'image classique (OpenCV) **propose** des candidats, puis un modèle appris **décide**. Ce modèle est un petit CNN (PyTorch) pour les feux et une forêt aléatoire (scikit-learn) pour les passages.
 
> **Limite d'usage :** ce prototype pédagogique décrit ce qu'il voit. Il ne doit jamais servir à autoriser une traversée réelle.
 
## Fonctionnement
 
```text
photo
  └─ prétraitement (largeur 800 px, flou gaussien, HSV, CLAHE sur V)
       ├─ feux     : masques de couleur → règles souples → vignette → CNN → fusion
       └─ passages : bandes claires → groupes → 12 mesures → forêt aléatoire
            └─ photo annotée + description
```
 
### 1. Prétraitement
 
[`app/pretraitement.py`](app/pretraitement.py) ramène l'image à 800 px de large, la débruite (flou gaussien 5 × 5), la convertit en HSV, puis améliore le contraste (CLAHE) sur la luminosité seulement, pour ne pas modifier les teintes.
 
### 2. Feux tricolores
 
| | Version 1 : [`feux.py`](app/feux.py) | Version 2 : [`feux_cnn.py`](app/feux_cnn.py) |
|---|---|---|
| Recherche | Un masque HSV par couleur, puis ouverture morphologique | Identique |
| Taille | 0,005 % à 1,5 % de l'image | Identique |
| Largeur / hauteur | 0,65 à 1,4 | 0,5 à 2 |
| Circularité (4πA/P²) | Au moins 0,6 | Au moins 0,5 |
| Position | Hors des 30 % du bas de l'image | Identique |
| Décision | Au moins 2 côtés sur 4 deux fois plus sombres que la lampe | **CNN** : score positif = feu |
| Couleur | Donnée par le masque HSV | Identique |
| Doublons | Deux taches proches de même couleur sont fusionnées | Identique |
 
Les règles sont assouplies dans la version 2, car le CNN ne peut pas récupérer un feu éliminé avant lui.
 
Le CNN ne voit jamais la photo entière. Il reçoit une vignette RGB de 32 × 64 pixels, découpée autour de la tache et décalée pour contenir le boîtier : vers le bas pour un feu rouge, vers le haut pour un feu vert.
 
### 3. Architecture du CNN
 
[`app/cnn.py`](app/cnn.py) définit un réseau d'environ 155 000 paramètres :
 
```text
vignette 3 × 64 × 32
  → [convolution 3 × 3 → ReLU → max pooling 2 × 2] × 3     (16, 32 puis 64 filtres)
  → flatten → dropout 0,4 → dense 64 → 1 score
```
 
[`app/train_cnn.py`](app/train_cnn.py) l'entraîne pendant 20 époques (Adam, lots de 32 images). La perte est pondérée pour compenser le déséquilibre des classes. Le miroir et les variations de luminosité ne s'appliquent qu'aux images d'entraînement.
 
### 4. Passages piétons
 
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
| Feux, version 1 (règles) | 16 | 6 | 13 | 73 % | 55 % | 0,63 |
| **Feux, version 2 (CNN)** | **15** | **1** | **14** | **94 %** | **52 %** | **0,67** |
| Passages, version 1 | 1 | 6 | 11 | 14 % | 8 % | 0,11 |
| **Passages, version 2** | **7** | **1** | **5** | **88 %** | **58 %** | **0,70** |
 
Le CNN réduit les fausses détections de 6 à 1, mais **n'améliore pas le rappel** : environ un feu sur deux reste raté.
 
Un feu est correct si sa couleur est la bonne et si le centre de sa boîte tombe dans la boîte annotée. Un passage est correct si son IoU avec l'annotation dépasse 0,3. Les zones annotées « ignorer » ne comptent pas comme faux positifs.
 
### Validation des modèles
 
**CNN** : 330 images de validation sur 342 sont bien classées (96,5 %).
 
| Origine des images | Bonnes réponses |
|---|---:|
| Vignettes de feux | 233 / 238 |
| Feux de photos de rue | 8 / 13 |
| Zones colorées trompeuses | 75 / 77 |
| Découpes au hasard | 14 / 14 |
 
Le résultat varie d'un entraînement à l'autre. Sur six répétitions, le F1 des feux sur le lot de test va de 0,61 à 0,70 (moyenne 0,65).
 
**Forêt aléatoire** : elle est entraînée sur 2 080 groupes candidats, dont 195 vrais passages. En validation croisée à 6 blocs, séparés par scène, elle obtient 69 % de précision et 69 % de rappel **par candidat**. Ces chiffres ne se comparent pas directement au tableau, calculé par passage.
 
Aucune photo de test ne figure dans les données d'entraînement des deux modèles.
 
## Installation
 
Prérequis : Python 3.11 ou plus récent.
 
```bash
git clone https://github.com/charfx/Traitement_image.git
cd Traitement_image
```
 
Avec [uv](https://docs.astral.sh/uv/) :
 
```bash
uv sync
uv pip install torch --torch-backend=auto
```
 
`--torch-backend=auto` choisit la version de PyTorch adaptée à la carte graphique. PyTorch n'est pas déclaré dans `pyproject.toml` : il faut donc l'installer séparément.
 
Ou avec pip, dans un environnement virtuel :
 
```bash
pip install -r requirements.txt
```
 
La carte graphique est facultative : l'entraînement fonctionne aussi sur le processeur. Pour savoir si elle est utilisée :
 
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
 
Les deux modèles entraînés sont fournis : `app/modele_feux.pt` et `app/modele_passages.joblib`. Le second a été vérifié avec scikit-learn 1.9.1. Avec une autre version, il peut être nécessaire de le réentraîner.
 
## Utilisation
 
Activez l'environnement virtuel, puis lancez les commandes **depuis la racine du projet**. Le dossier `resultats/` doit exister.
 
```bash
# Analyse complète d'une photo
python -m app.scene chemin/vers/photo.jpg
```
 
| Commande | Rôle | Sortie |
|---|---|---|
| `python -m app.scene [photo]` | Feux (CNN), passages (version 2) et description | `resultats/scene.png` |
| `python -m app.feux [photo]` | Feux seuls, version 1 | `resultats/feux.png` |
| `python -m app.passage [photo]` | Passages, version 1 | `resultats/passages.png` |
| `python -m app.passage_v2 [photo]` | Passages, version 2 | `resultats/passages.png` |
| `python -m app.segmentation` | Démonstration du masque rouge | `resultats/segmentation.png` |
| `python -m app.forme [photo]` | Démonstration des critères de forme | `resultats/formes.png` |
| `python -m app.eval` | Évaluation sur le lot de test | Scores et `resultats/test/` |
| `python -m app.train_cnn` | Réentraînement du CNN | `app/modele_feux.pt` (remplacé) |
| `python -m app.entrainer_passage` | Réentraînement de la forêt | `app/modele_passages.joblib` (remplacé) |
 
Sans argument, les scripts utilisent une photo du jeu de données, qui n'est pas fourni dans ce dépôt.
 
## Structure
 
```text
app/
├── pretraitement.py         # étape commune à tous les détecteurs
├── segmentation.py          # démonstration : masque rouge
├── forme.py                 # démonstration : critères de forme
├── feux.py                  # détecteur de feux, version 1 (règles)
├── cnn.py                   # architecture du CNN
├── train_cnn.py             # entraînement du CNN
├── feux_cnn.py              # détecteur de feux, version 2 (CNN)
├── modele_feux.pt           # CNN entraîné
├── passage.py               # détecteur de passages, version 1
├── passage_v2.py            # détecteur de passages, version 2
├── entrainer_passage.py     # entraînement de la forêt
├── modele_passages.joblib   # forêt entraînée
├── scene.py                 # analyse complète d'une photo
└── eval.py                  # évaluation sur le lot de test
resultats/                   # images produites par les scripts
src/traitement_image/        # paquet généré par uv, sans logique métier
```
 
## Jeux de données
 
Les dossiers `dataset_projet5/` et `data_cnn/` sont exclus du dépôt : la plupart des photos n'ont pas de licence claire. Pour lancer l'évaluation ou un entraînement, placez-les à la racine.
 
### Photos de rue
 
```text
dataset_projet5/
├── scenes/reglage/            # 45 photos pour régler les seuils
├── scenes/test/               # 23 photos réservées à l'évaluation
├── images.csv                 # lot, catégorie et source de chaque photo
├── verite_test.csv            # annotations du lot de test
├── candidats_passages.csv     # exemples d'entraînement de la forêt
└── vignettes_cnn/             # vignettes de feux d'origine, classées par couleur
```
 
### Base du CNN
 
Elle contient 1 869 images de 32 × 64 pixels, en deux classes. Les vignettes rouges, orange et vertes sont réunies en une seule classe `feu`. La classe `non_feu` a été construite à partir de photos de rue.
 
```text
data_cnn/
├── entrainement/{feu,non_feu}/    # 1 007 + 520 images
└── validation/{feu,non_feu}/      # 251 + 91 images
```
 
| Préfixe du fichier | Contenu | Entraînement | Validation |
|---|---|---:|---:|
| `vignette_` | Feux de la base Udacity | 949 | 238 |
| `photo_` | Feux découpés dans des photos de rue | 58 | 13 |
| `tache_` | Zones colorées trompeuses : STOP, voitures, enseignes, feuillage | 353 | 77 |
| `hasard_` | Découpes au hasard : route, ciel, façades | 167 | 14 |
 
Toutes les découpes d'une même photo sont dans le même lot. Les annotations du test et le tri des découpes ont été faits à l'œil, avec l'aide d'un assistant IA.
 
### Sources
 
- [HevLfreis/TrafficLight-Detector](https://github.com/HevLfreis/TrafficLight-Detector)
- [Intasir/ZebraCrossing-Detection](https://github.com/Intasir/ZebraCrossing-Detection)
- [ODU-TRI/Stop-Sign-Detection](https://github.com/ODU-TRI/Stop-Sign-Detection) (MIT)
- [hugobumba/road-lanes-detection-images](https://github.com/hugobumba/road-lanes-detection-images)
- [mbasilyan/Stop-Sign-Detection](https://github.com/mbasilyan/Stop-Sign-Detection)
- [standard-jh/traffic_light_detector](https://github.com/standard-jh/traffic_light_detector) (CC BY 4.0)
- [zhangzhengde0225/CDNet](https://github.com/zhangzhengde0225/CDNet)
- [TomMao23/ZebraCrossing_Detection](https://github.com/TomMao23/ZebraCrossing_Detection) (base du CNN)
- Vignettes : [kobbled/ITSDC-Udacity-Traffic-Light-Classifier](https://github.com/kobbled/ITSDC-Udacity-Traffic-Light-Classifier) (MIT)
 
## Limites et pistes
 
- Le rappel reste moyen : 14 feux sur 29 et 5 passages sur 12 ne sont pas détectés.
- Le CNN n'a vu que 58 vrais feux de rue à l'entraînement. Il rejette parfois un feu que les règles trouvaient, même proche. Première piste : enrichir la base avec d'autres feux de rue.
- Les scènes de nuit et les petits feux lointains restent difficiles.
- Un feu placé dans les 30 % du bas de l'image ou un passage situé dans son tiers supérieur est ignoré.
- Le lot de test est petit (un seul feu orange, par exemple), et des erreurs observées sur ces photos ont motivé les versions 2 : les scores sont indicatifs.
- Autres pistes : tester sur des photos prises au Maroc et comparer avec un détecteur complet comme YOLO.
 