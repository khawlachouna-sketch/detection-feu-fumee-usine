import cv2
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Selectionner une image du dataset
dossier = Path("datasets/D-Fire/train/images")
images = sorted(dossier.glob("*.jpg"))

if not images:
    raise FileNotFoundError("Aucune image trouvee")

chemin = images[0]

# 2. Charger l'image
img = cv2.imread(str(chemin))

if img is None:
    raise FileNotFoundError("Image introuvable")

# 3. Inspecter l'image
print("Image :", chemin.name)
print("Dimensions :", img.shape)
print("Type :", img.dtype)

# 4. Conversion des espaces de couleurs
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 5. Filtrage gaussien
flou = cv2.GaussianBlur(gris, (5, 5), 0)

# 6. Affichage des resultats
fig, ax = plt.subplots(1, 3, figsize=(15, 4))

ax[0].imshow(img_rgb)
ax[0].set_title("Image originale RGB")

ax[1].imshow(gris, cmap="gray", vmin=0, vmax=255)
ax[1].set_title("Niveaux de gris")

ax[2].imshow(flou, cmap="gray", vmin=0, vmax=255)
ax[2].set_title("Filtre gaussien")

for a in ax:
    a.axis("off")

plt.tight_layout()
plt.show()