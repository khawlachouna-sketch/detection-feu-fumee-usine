
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# 1. Charger une image
def charger_image(chemin):

    img = cv2.imread(str(chemin))

    if img is None:
        raise FileNotFoundError(
            f"Image introuvable : {chemin}"
        )

    print("Image choisie :", chemin.name)
    print("Dimensions :", img.shape)
    print("Type :", img.dtype)

    return img


# 2. Detecter les couleurs du feu
def detecter_couleur_feu(img):

    # Conversion BGR vers HSV
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Seuils pour le rouge, orange et jaune
    rouge_min = np.array([0, 100, 100])
    rouge_max = np.array([10, 255, 255])

    orange_jaune_min = np.array([11, 100, 100])
    orange_jaune_max = np.array([35, 255, 255])

    rouge_fonce_min = np.array([170, 100, 100])
    rouge_fonce_max = np.array([179, 255, 255])

    # Creation des masques
    masque1 = cv2.inRange(
        img_hsv, rouge_min, rouge_max
    )

    masque2 = cv2.inRange(
        img_hsv, orange_jaune_min, orange_jaune_max
    )

    masque3 = cv2.inRange(
        img_hsv, rouge_fonce_min, rouge_fonce_max
    )

    # Combiner les masques
    masque = cv2.bitwise_or(masque1, masque2)
    masque = cv2.bitwise_or(masque, masque3)

    # Supprimer les petits points parasites
    noyau = np.ones((3, 3), np.uint8)

    masque = cv2.morphologyEx(
        masque, cv2.MORPH_OPEN, noyau
    )

    # Extraire les zones detectees
    resultat = cv2.bitwise_and(
        img, img, mask=masque
    )

    return masque, resultat


# 3. Afficher les resultats
def afficher_resultats(img, masque, resultat, projet):

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))

    # Image originale
    ax[0].imshow(
        cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    )
    ax[0].set_title("Image originale")

    # Masque des couleurs
    ax[1].imshow(
        masque, cmap="gray", vmin=0, vmax=255
    )
    ax[1].set_title("Masque des couleurs du feu")

    # Zones detectees
    ax[2].imshow(
        cv2.cvtColor(resultat, cv2.COLOR_BGR2RGB)
    )
    ax[2].set_title("Zones detectees")

    for a in ax:
        a.axis("off")

    plt.tight_layout()

    # Enregistrer le resultat
    sortie = projet / "resultat_detection_couleur.png"

    plt.savefig(str(sortie), dpi=150)

    print("Resultat enregistre :", sortie)

    # Afficher les images
    plt.show()

    plt.close(fig)


# 4. Programme principal
def main():

    # Dossier principal du projet
    projet = Path(__file__).resolve().parent.parent

    # Nom exact de ton image
    nom_image = "WEB11803.jpg"

    # Chercher dans train, test et val
    dossiers = [
        projet / "datasets" / "D-fire" / "train" / "images",
        projet / "datasets" / "D-fire" / "test" / "images",
        projet / "datasets" / "D-fire" / "val" / "images"
    ]

    chemin = None

    for dossier in dossiers:

        fichier = dossier / nom_image

        if fichier.is_file():
            chemin = fichier
            break

    # Verifier si l'image existe
    if chemin is None:
        raise FileNotFoundError(
            f"Image {nom_image} introuvable dans le dataset"
        )

    print("Chemin de l'image :", chemin)

    # Charger l'image
    img = charger_image(chemin)

    # Detecter les couleurs
    masque, resultat = detecter_couleur_feu(img)

    # Afficher les resultats
    afficher_resultats(img, masque, resultat, projet)

    print("DETECTION TERMINEE AVEC SUCCES")


if __name__ == "__main__":
    main()
