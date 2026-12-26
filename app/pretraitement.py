import cv2
import imutils


def pretraiter(chemin):
    """Charge une image et renvoie : l'image redimensionnee, l'image HSV amelioree."""
    image = cv2.imread(chemin)
    if image is None:
        raise FileNotFoundError(chemin)

    # Meme largeur pour toutes les images
    image = imutils.resize(image, width=800)

    # Debruitage
    floue = cv2.GaussianBlur(image, (5, 5), 0)

    # HSV, puis contraste sur la luminosite seulement
    hsv = cv2.cvtColor(floue, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    v2 = clahe.apply(v)
    hsv2 = cv2.merge([h, s, v2])

    return image, hsv2
