import cv2
import matplotlib.pyplot as plt

from app.pretraitement import pretraiter

# --- Pretraitement : on reutilise notre fonction ---
chemin = "dataset_projet5/scenes/reglage/passage_et_feu_11.jpg"
image, hsv2 = pretraiter(chemin)

# --- Segmentation du rouge ---
# 1. Deux intervalles, car le rouge est aux deux bouts de H
rouge1 = cv2.inRange(hsv2, (0, 100, 120), (10, 255, 255))
rouge2 = cv2.inRange(hsv2, (170, 100, 120), (179, 255, 255))
masque = cv2.bitwise_or(rouge1, rouge2)

# 2. Nettoyage : enlever les petits points isoles
noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
propre = cv2.morphologyEx(masque, cv2.MORPH_OPEN, noyau)

# 3. Compter les taches (le fond compte pour 1, on l'enleve)
print("Taches avant nettoyage :", cv2.connectedComponents(masque)[0] - 1)
print("Taches apres nettoyage :", cv2.connectedComponents(propre)[0] - 1)

# --- Affichage ---
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Image")

plt.subplot(1, 3, 2)
plt.imshow(masque, cmap="gray")
plt.title("Masque rouge")

plt.subplot(1, 3, 3)
plt.imshow(propre, cmap="gray")
plt.title("Masque nettoye")

plt.tight_layout()
plt.savefig("resultats/segmentation.png")
