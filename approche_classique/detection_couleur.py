
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# 1. Charger l'image
projet = Path(__file__).resolve().parent.parent

chemin = projet / "datasets" / "D-fire" / "test" / "images" / "WEB11803.jpg"

img = cv2.imread(str(chemin))

if img is None:
    raise FileNotFoundError(f"Image introuvable : {chemin}")

print("Dimensions :", img.shape)
print("Type :", img.dtype)


# 2. Conversion des couleurs
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

H, S, V = cv2.split(hsv)


# 3. Segmentation des couleurs du feu
M = ((H <= 35) | (H >= 170)) & (S >= 100) & (V >= 100)

masque = M.astype(np.uint8) * 255


# 4. Nettoyage du masque
noyau = np.ones((3, 3), np.uint8)

masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN, noyau)


# 5. Extraction des zones detectees
resultat = np.zeros_like(img_rgb)

resultat[masque > 0] = img_rgb[masque > 0]


# 6. Affichage des resultats
fig, ax = plt.subplots(1, 3, figsize=(15, 5))

ax[0].imshow(img_rgb)
ax[0].set_title("Image originale")

ax[1].imshow(masque, cmap="gray", vmin=0, vmax=255)
ax[1].set_title("Masque des couleurs du feu")

ax[2].imshow(resultat)
ax[2].set_title("Zones detectees")

for a in ax:
    a.axis("off")

plt.tight_layout()

plt.savefig(str(projet / "resultat_detection_couleur.png"), dpi=150)

plt.show()
