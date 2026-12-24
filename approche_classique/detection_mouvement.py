
import cv2
import numpy as np
from pathlib import Path
# 1. Chargement de la video (CORRECTION)
projet = Path(__file__).resolve().parent.parent
chemin = projet / "datasets/videos_test/Fumee_reel/Fumee_reel/fumee1.mp4"
cap = cv2.VideoCapture(str(chemin))
if not cap.isOpened():
    raise FileNotFoundError(f"Video introuvable : {chemin}")
# 2. Inspection de la video
largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
nb_images = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print("Video :", chemin.name)
print("Largeur :", largeur)
print("Hauteur :", hauteur)
print("FPS :", fps)
print("Nombre d'images :", nb_images)
if fps > 0:
    duree = nb_images / fps
    print("Duree :", round(duree, 2), "secondes")
# 3. Parametres du filtre gaussien
k = 5
s = np.sqrt((k*k - 1) / 12)
# 4. Initialisation du modele MOG2
fond = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=12, detectShadows=False)
# 5. Definition des noyaux morphologiques
noyau_ouverture = np.ones((5, 5), np.uint8)
noyau_fermeture = np.ones((7, 7), np.uint8)
# 6. Parametres du scintillement
precedente = None
variation_precedente = None
seuil_variation = 3
N = 10
seuil_scintillement = 3
n = 0
# 7. Lecture de la video
while True:
    ret, img = cap.read()
    if not ret:
        break
    # 8. Conversion en niveaux de gris
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 9. Filtrage gaussien
    flou = cv2.GaussianBlur(gris, (0, 0), s)
    # 10. Soustraction de fond MOG2
    masque = fond.apply(flou)
    # 11. Ouverture morphologique
    masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN, noyau_ouverture)
    # 12. Fermeture morphologique
    masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, noyau_fermeture)
    # 13. Extraction des zones mobiles
    resultat = np.zeros_like(img)
    resultat[masque > 0] = img[masque > 0]
    # 14. Initialisation du scintillement
    if precedente is None:
        compteur = np.zeros_like(flou)
        masque_scintillement = np.zeros_like(flou)
    # 15. Calcul des variations temporelles
    if precedente is not None:
        variation = flou.astype(np.int16) - precedente.astype(np.int16)
        if variation_precedente is not None:
            # Detection des changements de signe
            M = ((variation >= seuil_variation) & (variation_precedente <= -seuil_variation)) | ((variation <= -seuil_variation) & (variation_precedente >= seuil_variation))
            compteur += M.astype(np.uint8)
            n += 1
            # Creation du masque du scintillement
            if n == N:
                masque_scintillement = (compteur >= seuil_scintillement).astype(np.uint8) * 255
                compteur.fill(0)
                n = 0
        variation_precedente = variation.copy()
    precedente = flou.copy()
    # 16. Affichage des resultats
    cv2.imshow("Video originale", cv2.resize(img, (640, 360)))
    cv2.imshow("Masque du mouvement", cv2.resize(masque, (640, 360)))
    cv2.imshow("Zones mobiles", cv2.resize(resultat, (640, 360)))
    cv2.imshow("Masque du scintillement", cv2.resize(masque_scintillement, (640, 360)))
    if cv2.waitKey(30) & 0xFF == ord("q"):
        break
# 17. Liberation des ressources
cap.release()
cv2.destroyAllWindows()
