import cv2
import sys
from pathlib import Path
# 1. Chemin du projet
projet = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(projet))
from approche_classique.detection_classique import initialiser_detecteur,detecter_classique
from modules_communs.filtrage_temporel import calculer_seuil,filtrer
from modules_communs.alarme import gerer_alarme
# 2. Chemin de la video
dossier = projet/"datasets/videos_test/vapeur"
video = next(dossier.rglob("vapeur3.mp4.mp4"),None)
if video is None:
    raise FileNotFoundError("Video vapeur3.mp4.mp4 introuvable")
print("Video trouvee :",video)
# 3. Ouverture de la video
cap = cv2.VideoCapture(str(video))
if not cap.isOpened():
    raise IOError(f"Video illisible : {video}")
largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
if fps<=0 or largeur<=0 or hauteur<=0:
    cap.release()
    raise ValueError("Parametres de la video invalides")
print("Resolution originale :",largeur,"x",hauteur)
print("FPS :",fps)
# 4. Reduction de la resolution
largeur_classique = min(1280,largeur)
hauteur_classique = max(1,int(round(hauteur*largeur_classique/largeur)))
taille_classique = (largeur_classique,hauteur_classique)
print("Resolution classique :",largeur_classique,"x",hauteur_classique)
# 5. Initialisation du detecteur, filtrage temporel et alarme
initialiser_detecteur(largeur_classique,hauteur_classique)
seuil_temporel = calculer_seuil(fps,0.5)
compteur_feu = 0
compteur_fumee = 0
numero_image = 0
alarme_precedente = False
dossier_captures = projet/"captures_evenements"
dossier_captures.mkdir(parents=True,exist_ok=True)
print("Seuil temporel :",seuil_temporel,"images")
taille_affichage = (900,max(1,int(hauteur*900/largeur)))
while True:
    # 6. Lecture de la video
    ret,img = cap.read()
    if not ret:
        break
    numero_image += 1
    # 7. Detection classique optimisee
    if largeur_classique<largeur:
        img_classique = cv2.resize(img,taille_classique,interpolation=cv2.INTER_AREA)
    else:
        img_classique = img
    feu,fumee,image_resultat = detecter_classique(img_classique)
    # 8. Filtrage temporel commun
    compteur_feu,feu_confirme = filtrer(feu,compteur_feu,seuil_temporel)
    compteur_fumee,fumee_confirmee = filtrer(fumee,compteur_fumee,seuil_temporel)
    # 9. Alarme et capture
    chemin_capture = dossier_captures/f"classique_{video.stem}_{numero_image}.jpg"
    if (feu_confirme or fumee_confirmee) and not alarme_precedente:
        indice = 1
        while chemin_capture.exists():
            chemin_capture = dossier_captures/f"classique_{video.stem}_{numero_image}_{indice}.jpg"
            indice += 1
    alarme_precedente = gerer_alarme(image_resultat,feu_confirme,fumee_confirmee,alarme_precedente,chemin_capture)
    # 10. Affichage
    image_resultat = cv2.resize(image_resultat,taille_affichage)
    cv2.putText(image_resultat,f"Image : {numero_image}",(10,25),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)
    cv2.putText(image_resultat,f"Compteur feu : {compteur_feu}/{seuil_temporel}",(10,50),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2)
    cv2.putText(image_resultat,f"Compteur fumee : {compteur_fumee}/{seuil_temporel}",(10,75),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,0,0),2)
    if feu_confirme:
        cv2.putText(image_resultat,"FEU CONFIRME",(10,105),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2)
    if fumee_confirmee:
        cv2.putText(image_resultat,"FUMEE CONFIRMEE",(10,135),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,0,0),2)
    if not feu_confirme and not fumee_confirmee:
        cv2.putText(image_resultat,"AUCUNE DETECTION CONFIRMEE",(10,165),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
    cv2.imshow("Detection classique",image_resultat)
    if cv2.waitKey(1)&0xFF==ord("q"):
        break
# 11. Liberation des ressources
cap.release()
cv2.destroyAllWindows()