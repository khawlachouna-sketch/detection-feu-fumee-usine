import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
# 2. Chargement et inspection de l'image

chemin = Path("datasets/D-Fire/test/images/PublicDataset01099.jpg")

img = cv2.imread(str(chemin))

if img is None:
    raise FileNotFoundError("Image introuvable")

print("Image :", chemin.name)
print("Dimensions :", img.shape)
print("Type :", img.dtype)
# filtrage gussien avant segmentation 
k = 5
s = np.sqrt((k*k - 1) / 12)
flou = cv2.GaussianBlur(img, (0, 0), s)

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

img_hsv = cv2.cvtColor(flou, cv2.COLOR_BGR2HSV)

H, S, V = cv2.split(img_hsv)

# 5. Segmentation des couleurs de la fumee

s_max = 40
v_min = 50

M = (S <= s_max) & (V >= v_min)
# 6. Creation du masque binaire
masque = M.astype(np.uint8) * 255 
# netoyage apres segmentation 
noyau = np.ones((3, 3), np.uint8)

masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN, noyau)
# Fermeture morphologique
noyau_fermeture = np.ones((5, 5), np.uint8)

masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, noyau_fermeture)
# récupérer les pixels sélectionnés avec leurs couleurs originales
resultat = np.zeros_like(img_rgb)
resultat[masque > 0] = img_rgb[masque > 0]

fig, ax = plt.subplots(1, 3, figsize=(15, 5))
ax[0].imshow(img_rgb)
ax[0].set_title("Image originale")
ax[1].imshow(masque, cmap="gray", vmin=0, vmax=255)
ax[1].set_title("Masque des couleurs de la fumee")
ax[2].imshow(resultat)
ax[2].set_title("Zones detectees")
for a in ax:
    a.axis("off")

plt.tight_layout()
plt.savefig(f"resultat_fumee_{chemin.stem}.png", dpi=150)
plt.show()
