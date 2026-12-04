import cv2
import numpy as np
from pathlib import Path
# 1. Chargement de la video
projet = Path(__file__).resolve().parent.parent
chemin = projet/"datasets/videos_test/Fumee_reel/Fumee_reel/fumee3.mp4"
cap = cv2.VideoCapture(str(chemin))
if not cap.isOpened():
    raise FileNotFoundError(f"Video introuvable : {chemin}")
largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
print("Video :",chemin.name)
print("Resolution :",largeur,"x",hauteur)
print("FPS :",fps)
# 2. Initialisation des parametres
k = 5
s = np.sqrt((k*k-1)/12)
fond = cv2.createBackgroundSubtractorMOG2(history=500,varThreshold=12,detectShadows=False)
noyau_ouverture = np.ones((5,5),np.uint8)
noyau_fermeture = np.ones((7,7),np.uint8)
noyau_final = np.ones((3,3),np.uint8)
rapport_surface = (largeur*hauteur)/(3840*2160)
surface_min_feu = max(1,500*rapport_surface)
surface_min_fumee = max(1,5000*rapport_surface)
taille = max(3,int(round(21*np.sqrt(rapport_surface))))
if taille%2==0:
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
densite_min = 0.30
numero_image = 0
while True:
    # 3. Lecture et pretraitement
    ret,img = cap.read()
    if not ret:
        break
    numero_image += 1
    img_filtre = cv2.GaussianBlur(img,(0,0),s)
    hsv = cv2.cvtColor(img_filtre,cv2.COLOR_BGR2HSV)
    H,S,V = cv2.split(hsv)
    gris = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    flou = cv2.GaussianBlur(gris,(0,0),s)
    # 4. Detection des couleurs
    M_feu = ((H<=25)|(H>=170))&(S>=130)&(V>=160)
    M_fumee = (S<=60)&(V>=50)
    # 5. Detection du mouvement et du scintillement
    masque_mouvement = fond.apply(flou)
    masque_mouvement = cv2.morphologyEx(masque_mouvement,cv2.MORPH_OPEN,noyau_ouverture)
    masque_mouvement = cv2.morphologyEx(masque_mouvement,cv2.MORPH_CLOSE,noyau_fermeture)
    if precedente is None:
        compteur = np.zeros_like(flou)
        masque_scintillement = np.zeros_like(flou)
        masque_mouvement.fill(0)
    else:
        variation = flou.astype(np.int16)-precedente.astype(np.int16)
        if variation_precedente is not None:
            M = ((variation>=seuil_variation)&(variation_precedente<=-seuil_variation))|((variation<=-seuil_variation)&(variation_precedente>=seuil_variation))
            compteur += M.astype(np.uint8)
            n += 1
            if n==N:
                masque_scintillement = (compteur>=seuil_scintillement).astype(np.uint8)*255
                compteur.fill(0)
                n = 0
        variation_precedente = variation.copy()
    precedente = flou.copy()
    # 6. Combinaison et nettoyage des masques
    M_feu_final = M_feu&((masque_mouvement>0)|(masque_scintillement>0))
    M_fumee_final = M_fumee&(masque_mouvement>0)
    masque_feu = M_feu_final.astype(np.uint8)*255
    masque_fumee = M_fumee_final.astype(np.uint8)*255
    masque_feu = cv2.morphologyEx(masque_feu,cv2.MORPH_OPEN,noyau_final)
    masque_feu = cv2.morphologyEx(masque_feu,cv2.MORPH_CLOSE,noyau_fermeture)
    masque_fumee = cv2.morphologyEx(masque_fumee,cv2.MORPH_OPEN,noyau_final)
    masque_fumee = cv2.morphologyEx(masque_fumee,cv2.MORPH_CLOSE,noyau_fumee)
    # 7. Validation et encadrement des regions
    resultat = img.copy()
    masque_feu_valide = np.zeros_like(masque_feu)
    masque_fumee_validee = np.zeros_like(masque_fumee)
    contours_fumee,_ = cv2.findContours(masque_fumee,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours_fumee:
        if cv2.contourArea(contour)>=surface_min_fumee:
            x,y,w,h = cv2.boundingRect(contour)
            zone = flou[y:y+h,x:x+w]
            gx = cv2.Sobel(zone,cv2.CV_64F,1,0,ksize=3)
            gy = cv2.Sobel(zone,cv2.CV_64F,0,1,ksize=3)
            module = np.hypot(gx,gy)/8
            masque_region = np.zeros((h,w),np.uint8)
            contour_local = contour-np.array([x,y],dtype=np.int32)
            cv2.drawContours(masque_region,[contour_local],-1,255,cv2.FILLED)
            M = (masque_region>0)&(masque_fumee[y:y+h,x:x+w]>0)
            if np.any(M):
                proportion = np.mean(module[M]>seuil_gradient)
                densite = np.mean(M)
                if proportion<=proportion_max and densite>=densite_min:
                    cv2.drawContours(masque_fumee_validee,[contour],-1,255,cv2.FILLED)
                    cv2.rectangle(resultat,(x,y),(x+w,y+h),(255,0,0),5)
                    cv2.putText(resultat,"FUMEE",(x,max(y-10,20)),cv2.FONT_HERSHEY_SIMPLEX,2,(255,0,0),4)
    contours_feu,_ = cv2.findContours(masque_feu,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours_feu:
        if cv2.contourArea(contour)>=surface_min_feu:
            x,y,w,h = cv2.boundingRect(contour)
            cv2.drawContours(masque_feu_valide,[contour],-1,255,cv2.FILLED)
            cv2.rectangle(resultat,(x,y),(x+w,y+h),(0,0,255),5)
            cv2.putText(resultat,"FEU",(x,max(y-10,20)),cv2.FONT_HERSHEY_SIMPLEX,2,(0,0,255),4)
    masque_feu_valide = cv2.bitwise_and(masque_feu_valide,masque_feu)
    masque_fumee_validee = cv2.bitwise_and(masque_fumee_validee,masque_fumee)
    # 8. Affichage des resultats
    cv2.putText(resultat,f"Image : {numero_image}",(30,100),cv2.FONT_HERSHEY_SIMPLEX,3,(255,255,255),5)
    cv2.imshow("Video originale",cv2.resize(img,(640,360)))
    cv2.imshow("Masque final du feu",cv2.resize(masque_feu_valide,(640,360)))
    cv2.imshow("Masque final de la fumee",cv2.resize(masque_fumee_validee,(640,360)))
    cv2.imshow("Detection classique",cv2.resize(resultat,(640,360)))
    if cv2.waitKey(30)&0xFF==ord("q"):
        break
cap.release()
cv2.destroyAllWindows()