import cv2
import sys
from pathlib import Path
# 1. Chemin du projet
projet = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(projet))
from approche_classique.detection_classique import initialiser_detecteur,detecter_classique
from approche_yolo.detection_yolo import detecter_yolo
from modules_communs.filtrage_temporel import calculer_seuil,filtrer
from modules_communs.alarme import gerer_alarme
# 2. Chargement de la video
# 2. Chargement de la video
dossier = projet/"datasets/videos_test/vapeur"
video = next(dossier.rglob("vapeur3.mp4.mp4"),None)
if video is None:
    raise FileNotFoundError("Video vapeur3.mp4 introuvable")
cap = cv2.VideoCapture(str(video))
if not cap.isOpened():
    raise IOError(f"Video illisible : {video}")
largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
if fps<=0:
    raise ValueError("FPS de la video invalide")
print("Video :",video.name)
print("Resolution :",largeur,"x",hauteur)
print("FPS :",fps)
# 3. Initialisation du detecteur classique
initialiser_detecteur(largeur,hauteur)
# 4. Initialisation du filtrage temporel
seuil_temporel = calculer_seuil(fps,0.5)
compteur_feu = 0
compteur_fumee = 0
numero_image = 0
print("Seuil temporel :",seuil_temporel,"images")
# 5. Initialisation de l'alarme
alarme_precedente = False
dossier_captures = projet/"captures_evenements"
dossier_captures.mkdir(parents=True,exist_ok=True)
taille_affichage = (640,int(hauteur*640/largeur))
while True:
    # 6. Lecture de la video
    ret,img = cap.read()
    if not ret:
        break
    numero_image += 1
    # 7. Detection classique
    feu_classique,fumee_classique,resultat_classique = detecter_classique(img)
    # 8. Detection YOLO
    feu_yolo,fumee_yolo,resultat_yolo = detecter_yolo(img)
    image_yolo = resultat_yolo.plot()
    # 9. Fusion decisionnelle
    feu_fusion = feu_classique and feu_yolo
    fumee_fusion = fumee_classique and fumee_yolo
    # 10. Filtrage temporel apres fusion
    compteur_feu,feu_confirme = filtrer(feu_fusion,compteur_feu,seuil_temporel)
    compteur_fumee,fumee_confirmee = filtrer(fumee_fusion,compteur_fumee,seuil_temporel)
    # 11. Affichage des deux approches
    resultat_classique = cv2.resize(resultat_classique,taille_affichage)
    image_yolo = cv2.resize(image_yolo,taille_affichage)
    cv2.putText(resultat_classique,"APPROCHE CLASSIQUE",(10,25),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
    cv2.putText(image_yolo,"APPROCHE YOLO",(10,25),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
    resultat = cv2.hconcat([resultat_classique,image_yolo])
    # 12. Affichage des decisions fusionnees
    cv2.putText(resultat,f"Image : {numero_image}",(10,50),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)
    cv2.putText(resultat,f"Fusion feu : {compteur_feu}/{seuil_temporel}",(10,75),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2)
    cv2.putText(resultat,f"Fusion fumee : {compteur_fumee}/{seuil_temporel}",(10,100),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,0,0),2)
    if feu_confirme:
        cv2.putText(resultat,"FUSION : FEU CONFIRME",(10,130),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2)
    if fumee_confirmee:
        cv2.putText(resultat,"FUSION : FUMEE CONFIRMEE",(10,160),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,0,0),2)
    if not feu_confirme and not fumee_confirmee:
        cv2.putText(resultat,"FUSION : AUCUNE DETECTION CONFIRMEE",(10,190),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
    # 13. Alarme et capture
    nom_capture = f"fusion_{video.stem}_{numero_image}"
    chemin_capture = dossier_captures/f"{nom_capture}.jpg"
    if (feu_confirme or fumee_confirmee) and not alarme_precedente:
        indice = 1
        while chemin_capture.exists():
            chemin_capture = dossier_captures/f"{nom_capture}_{indice}.jpg"
            indice += 1
    alarme_precedente = gerer_alarme(resultat,feu_confirme,fumee_confirmee,alarme_precedente,chemin_capture)
    # 14. Affichage
    cv2.imshow("Fusion Classique et YOLO",resultat)
    if cv2.waitKey(1)&0xFF==ord("q"):
        break
# 15. Liberation des ressources
cap.release()
cv2.destroyAllWindows()