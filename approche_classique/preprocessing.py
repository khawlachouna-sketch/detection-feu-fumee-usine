
import cv2
import matplotlib.pyplot as plt
from pathlib import Path


# 1. Charger une image
def charger_image(chemin):

    img = cv2.imread(str(chemin))

    if img is None:
        raise FileNotFoundError("Image introuvable")

    print("Dimensions :", img.shape)
    print("Type :", img.dtype)

    return img


# 2. Prétraiter l'image
def pretraiter_image(img):

    # Conversion BGR vers RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Redimensionnement de l'image
    hauteur, largeur = img.shape[:2]

    nouvelle_largeur = 640
    nouvelle_hauteur = int(hauteur * nouvelle_largeur / largeur)

    img_resize = cv2.resize(
        img_rgb, (nouvelle_largeur, nouvelle_hauteur)
    )

    # Conversion en niveaux de gris
    img_gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Filtre gaussien
    img_filtre = cv2.GaussianBlur(img_gris, (5, 5), 0)

    return img_rgb, img_resize, img_gris, img_filtre


# 3. Afficher les résultats
def afficher_resultats(img_rgb, img_resize, img_gris, img_filtre):

    # Une ligne avec quatre cases
    fig, ax = plt.subplots(1, 4, figsize=(16, 4))

    ax[0].imshow(img_rgb)
    ax[0].set_title("Image originale RGB")

    ax[1].imshow(img_resize)
    ax[1].set_title("Image redimensionnee")

    ax[2].imshow(img_gris, cmap="gray", vmin=0, vmax=255)
    ax[2].set_title("Niveaux de gris")

    ax[3].imshow(img_filtre, cmap="gray", vmin=0, vmax=255)
    ax[3].set_title("Filtre gaussien")

    for a in ax:
        a.axis("off")

    plt.tight_layout()
    plt.show()


# 4. Programme principal
def main():

    # Dossier principal du projet
    projet = Path(__file__).resolve().parent.parent

    # Dossier des images D-Fire
    dossier = projet / "datasets" / "D-Fire" / "train" / "images"

    if not dossier.is_dir():
        raise FileNotFoundError(f"Dossier introuvable : {dossier}")

    # Chercher les images
    images = sorted(
        p for p in dossier.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    )

    if not images:
        raise FileNotFoundError("Aucune image trouvée")

    # Choisir la première image
    chemin = images[0]
    print("Image choisie :", chemin.name)

    # Charger l'image
    img = charger_image(chemin)

    # Prétraiter l'image
    img_rgb, img_resize, img_gris, img_filtre = pretraiter_image(img)

    # Afficher les résultats
    afficher_resultats(img_rgb, img_resize, img_gris, img_filtre)


if __name__ == "__main__":
    main()