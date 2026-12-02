import cv2
import numpy as np
from pathlib import Path
from modules_communs.filtrage_temporel import calculer_seuil,filtrer
from modules_communs.alarme import gerer_alarme
# 1. Chargement et initialisation
projet = Path(__file__).resolve().parent.parent
chemin = projet / "datasets/videos_test/Fumee_reel/Fumee_reel/fumee1.mp4"
cap = cv2.VideoCapture(str(chemin))
if not cap.isOpened():
    raise FileNotFoundError(f"Video introuvable : {chemin}")
largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
if not np.isfinite(fps) or fps <= 0:
    cap.release()
    raise ValueError("FPS invalide")
print("Video :",chemin.name)
print("Resolution :",largeur,"x",hauteur)
print("FPS :",fps)
k = 5
s = np.sqrt((k*k-1)/12)
fond = cv2.createBackgroundSubtractorMOG2(history=500,varThreshold=12,detectShadows=False)
rapport_surface = (largeur*hauteur)/(1920*1080)
surface_min_feu = max(1,500*rapport_surface)
surface_min_fumee = max(1,5000*rapport_surface)
noyau_3 = np.ones((3,3),np.uint8)
noyau_5 = np.ones((5,5),np.uint8)
noyau_7 = np.ones((7,7),np.uint8)
taille = max(3,int(round(21*np.sqrt((largeur*hauteur)/(3840*2160)))))
if taille % 2 == 0:
    taille += 1
noyau_fumee = np.ones((taille,taille),np.uint8)
precedente = None
variation_precedente = None
seuil_variation = 3
N = 10
seuil_scintillement = 3
n = 0
seuil_gradient = 15
proportion_max = 0.20
proportion_min = 0.50
numero_image = 0
seuil_temporel = calculer_seuil(fps,0.5)
compteur_feu = 0
compteur_fumee = 0
alarme_precedente = False
dossier_capture = projet / "captures_evenements"
dossier_capture.mkdir(exist_ok=True)
# 2. Lecture et pretraitement
while True:
    ret,img = cap.read()
    if not ret:
        break
    numero_image += 1
    img_filtre = cv2.GaussianBlur(img,(0,0),s)
    hsv = cv2.cvtColor(img_filtre,cv2.COLOR_BGR2HSV)
    H,S,V = cv2.split(hsv)
    gris = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    flou = cv2.GaussianBlur(gris,(0,0),s)
    # 3. Couleur, mouvement et scintillement
    M_feu = ((H <= 35) | (H >= 170)) & (S >= 100) & (V >= 100)
    M_fumee = (S <= 60) & (V >= 50)
    masque_mouvement = fond.apply(flou)
    masque_mouvement = cv2.morphologyEx(masque_mouvement,cv2.MORPH_OPEN,noyau_5)
    masque_mouvement = cv2.morphologyEx(masque_mouvement,cv2.MORPH_CLOSE,noyau_7)
    if precedente is None:
        compteur = np.zeros_like(flou)
        masque_scintillement = np.zeros_like(flou)
    else:
        variation = flou.astype(np.int16)-precedente.astype(np.int16)
        if variation_precedente is not None:
            M = ((variation >= seuil_variation) & (variation_precedente <= -seuil_variation)) | ((variation <= -seuil_variation) & (variation_precedente >= seuil_variation))
            compteur += M.astype(np.uint8)
            n += 1
            if n == N:
                masque_scintillement = (compteur >= seuil_scintillement).astype(np.uint8)*255
                compteur.fill(0)
                n = 0
        variation_precedente = variation.copy()
    precedente = flou.copy()
    # 4. Combinaison et nettoyage des masques
    M_feu_final = M_feu & ((masque_mouvement > 0) | (masque_scintillement > 0))
    M_fumee_final = M_fumee & (masque_mouvement > 0)
    masque_feu_final = M_feu_final.astype(np.uint8)*255
    masque_fumee_final = M_fumee_final.astype(np.uint8)*255
    masque_feu_final = cv2.morphologyEx(masque_feu_final,cv2.MORPH_OPEN,noyau_3)
    masque_feu_final = cv2.morphologyEx(masque_feu_final,cv2.MORPH_CLOSE,noyau_7)
    masque_fumee_final = cv2.morphologyEx(masque_fumee_final,cv2.MORPH_OPEN,noyau_3)
    masque_fumee_final = cv2.morphologyEx(masque_fumee_final,cv2.MORPH_CLOSE,noyau_fumee)
    # 5. Validation et localisation des regions
    resultat = img.copy()
    feu_detecte = False
    fumee_detectee = False
    masque_fumee_validee = np.zeros_like(masque_fumee_final)
    contours_fumee,_ = cv2.findContours(masque_fumee_final,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours_fumee:
        if cv2.contourArea(contour) >= surface_min_fumee:
            x,y,w,h = cv2.boundingRect(contour)
            zone = flou[y:y+h,x:x+w]
            masque_contour = np.zeros((h,w),np.uint8)
            contour_local = contour-np.array([x,y],dtype=np.int32)
            cv2.drawContours(masque_contour,[contour_local],-1,255,cv2.FILLED)
            pixels = masque_contour > 0
            zone_fumee = M_fumee_final[y:y+h,x:x+w]
            proportion_fumee = np.mean(zone_fumee[pixels])
            Gx = cv2.Sobel(zone,cv2.CV_32F,1,0,ksize=3,scale=1/8)
            Gy = cv2.Sobel(zone,cv2.CV_32F,0,1,ksize=3,scale=1/8)
            gradient = cv2.magnitude(Gx,Gy)
            proportion = np.mean(gradient > seuil_gradient)
            if proportion <= proportion_max and proportion_fumee >= proportion_min:
                fumee_detectee = True
                cv2.drawContours(masque_fumee_validee,[contour],-1,255,cv2.FILLED)
                cv2.rectangle(resultat,(x,y),(x+w,y+h),(255,0,0),3)
                cv2.putText(resultat,"FUMEE",(x,max(y-10,0)),cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,0),2)
    masque_fumee_validee = cv2.bitwise_and(masque_fumee_validee,masque_fumee_final)
    contours_feu,_ = cv2.findContours(masque_feu_final,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours_feu:
        if cv2.contourArea(contour) >= surface_min_feu:
            feu_detecte = True
            x,y,w,h = cv2.boundingRect(contour)
            cv2.rectangle(resultat,(x,y),(x+w,y+h),(0,0,255),3)
            cv2.putText(resultat,"FEU",(x,max(y-10,0)),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
    # 6. Filtrage temporel, alarme et affichage
    compteur_feu,feu_confirme = filtrer(feu_detecte,compteur_feu,seuil_temporel)
    compteur_fumee,fumee_confirmee = filtrer(fumee_detectee,compteur_fumee,seuil_temporel)
    if feu_confirme:
        cv2.putText(resultat,"FEU CONFIRME",(30,100),cv2.FONT_HERSHEY_SIMPLEX,3,(0,0,255),6)
    if fumee_confirmee:
        cv2.putText(resultat,"FUMEE CONFIRMEE",(30,220),cv2.FONT_HERSHEY_SIMPLEX,3,(255,0,0),6)
    cv2.putText(resultat,f"Image : {numero_image}",(30,340),cv2.FONT_HERSHEY_SIMPLEX,2.5,(255,255,255),5)
    chemin_capture = dossier_capture / f"{chemin.stem}_image_{numero_image}.jpg"
    alarme_precedente = gerer_alarme(resultat,feu_confirme,fumee_confirmee,alarme_precedente,chemin_capture)
    cv2.imshow("Video originale",cv2.resize(img,(640,360)))
    cv2.imshow("Masque final du feu",cv2.resize(masque_feu_final,(640,360)))
    cv2.imshow("Masque final de la fumee",cv2.resize(masque_fumee_validee,(640,360)))
    cv2.imshow("Detection classique",cv2.resize(resultat,(640,360)))
    if cv2.waitKey(30) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()