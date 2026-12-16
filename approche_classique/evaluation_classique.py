
import cv2
import numpy as np
from pathlib import Path
from modules_communs.filtrage_temporel import calculer_seuil,filtrer
# 1. Chargement des videos de test
projet = Path(__file__).resolve().parent.parent
dossier = projet/"datasets/videos_test"
categories = [("Feu_reel",1),("Fumee_reel",1),("Reflets",0),("vapeur",0),("Lumières orange",0)]
limite = 1
videos = []
for categorie,reel in categories:
    fichiers = sorted((dossier/categorie).rglob("*.mp4"))
    if len(fichiers)==0:
        print("Aucune video :",categorie)
    for chemin in fichiers[:limite]:
        videos.append((chemin,reel))
if len(videos)==0:
    raise FileNotFoundError("Aucune video de test trouvee")
# 2. Initialisation de l'evaluation
VP = 0
VN = 0
FP = 0
FN = 0
total_images = 0
total_temps = 0
k = 5
s = np.sqrt((k*k-1)/12)
noyau_ouverture = np.ones((5,5),np.uint8)
noyau_fermeture = np.ones((7,7),np.uint8)
noyau_final = np.ones((3,3),np.uint8)
seuil_variation = 3
N = 10
seuil_scintillement = 3
seuil_gradient = 15
proportion_max = 0.20
densite_min = 0.30
duree_confirmation = 0.5
for chemin,reel in videos:
    # 3. Initialisation de chaque video
    cap = cv2.VideoCapture(str(chemin))
    if not cap.isOpened():
        raise IOError(f"Video illisible : {chemin}")
    largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps<=0:
        raise ValueError(f"FPS invalide : {chemin}")
    rapport_surface = (largeur*hauteur)/(3840*2160)
    surface_min_feu = max(1,500*rapport_surface)
    surface_min_fumee = max(1,5000*rapport_surface)
    taille = max(3,int(round(21*np.sqrt(rapport_surface))))
    if taille%2==0:
        taille += 1
    noyau_fumee = np.ones((taille,taille),np.uint8)
    fond = cv2.createBackgroundSubtractorMOG2(history=500,varThreshold=12,detectShadows=False)
    precedente = None
    variation_precedente = None
    n = 0
    numero_image = 0
    images_detectees = 0
    images_confirmees = 0
    feu_video = False
    fumee_video = False
    premiere_detection = None
    premiere_confirmation = None
    # 4. Initialisation du filtrage temporel
    seuil_temporel = calculer_seuil(fps,duree_confirmation)
    compteur_feu = 0
    compteur_fumee = 0
    alarme_precedente = False
    nombre_alarmes = 0
    print("\nTraitement :",chemin.name,flush=True)
    print("Seuil temporel :",seuil_temporel,"images")
    debut = cv2.getTickCount()
    while True:
        # 5. Lecture et pretraitement
        ret,img = cap.read()
        if not ret:
            break
        numero_image += 1
        img_filtre = cv2.GaussianBlur(img,(0,0),s)
        hsv = cv2.cvtColor(img_filtre,cv2.COLOR_BGR2HSV)
        H,S,V = cv2.split(hsv)
        gris = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        flou = cv2.GaussianBlur(gris,(0,0),s)
        M_feu = ((H<=25)|(H>=170))&(S>=130)&(V>=160)
        M_fumee = (S<=60)&(V>=50)
        # 6. Mouvement et scintillement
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
        # 7. Combinaison et nettoyage des masques
        M_feu_final = M_feu&((masque_mouvement>0)|(masque_scintillement>0))
        M_fumee_final = M_fumee&(masque_mouvement>0)
        masque_feu = M_feu_final.astype(np.uint8)*255
        masque_fumee = M_fumee_final.astype(np.uint8)*255
        masque_feu = cv2.morphologyEx(masque_feu,cv2.MORPH_OPEN,noyau_final)
        masque_feu = cv2.morphologyEx(masque_feu,cv2.MORPH_CLOSE,noyau_fermeture)
        masque_fumee = cv2.morphologyEx(masque_fumee,cv2.MORPH_OPEN,noyau_final)
        masque_fumee = cv2.morphologyEx(masque_fumee,cv2.MORPH_CLOSE,noyau_fumee)
        # 8. Validation des detections
        feu_detecte = False
        fumee_detectee = False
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
                        fumee_detectee = True
        contours_feu,_ = cv2.findContours(masque_feu,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours_feu:
            if cv2.contourArea(contour)>=surface_min_feu:
                feu_detecte = True
        # 9. Detection avant filtrage
        if feu_detecte or fumee_detectee:
            images_detectees += 1
            if premiere_detection is None:
                premiere_detection = (numero_image-1)/fps
        # 10. Filtrage temporel commun
        compteur_feu,feu_confirme = filtrer(feu_detecte,compteur_feu,seuil_temporel)
        compteur_fumee,fumee_confirmee = filtrer(fumee_detectee,compteur_fumee,seuil_temporel)
        if feu_confirme:
            feu_video = True
        if fumee_confirmee:
            fumee_video = True
        if feu_confirme or fumee_confirmee:
            images_confirmees += 1
            if premiere_confirmation is None:
                premiere_confirmation = (numero_image-1)/fps
        # 11. Comptage des alarmes
        alarme = feu_confirme or fumee_confirmee
        if alarme and not alarme_precedente:
            nombre_alarmes += 1
        alarme_precedente = alarme
        if numero_image%100==0:
            print("Images traitees :",numero_image,flush=True)
    fin = cv2.getTickCount()
    temps = (fin-debut)/cv2.getTickFrequency()
    cap.release()
    if numero_image==0:
        raise IOError(f"Aucune image lisible : {chemin}")
    vitesse = numero_image/temps
    total_images += numero_image
    total_temps += temps
    # 12. Evaluation de chaque video
    detection = feu_video or fumee_video
    if reel==1 and detection:
        VP += 1
        decision = "Vrai positif"
    elif reel==0 and detection:
        FP += 1
        decision = "Faux positif"
    elif reel==1 and not detection:
        FN += 1
        decision = "Faux negatif"
    else:
        VN += 1
        decision = "Vrai negatif"
    print("Feu confirme :",feu_video)
    print("Fumee confirmee :",fumee_video)
    print("Nombre d'images :",numero_image)
    print("Images avec detection :",images_detectees)
    print("Images avec confirmation :",images_confirmees)
    print("Nombre d'alarmes :",nombre_alarmes)
    print("Resultat :",decision)
    print("Vitesse de traitement :",round(vitesse,2),"FPS")
    if premiere_detection is not None:
        print("Premiere detection :",round(premiere_detection,2),"s")
    if premiere_confirmation is not None:
        print("Premiere confirmation :",round(premiere_confirmation,2),"s")
    else:
        print("Aucune confirmation")
# 13. Evaluation finale
precision = VP/(VP+FP) if VP+FP>0 else None
rappel = VP/(VP+FN) if VP+FN>0 else None
exactitude = (VP+VN)/(VP+VN+FP+FN)
taux_fausses_detections = FP/(FP+VN) if FP+VN>0 else None
fps_moyen = total_images/total_temps
print("\n===== EVALUATION APRES FILTRAGE TEMPOREL =====")
print("Vrais positifs :",VP)
print("Vrais negatifs :",VN)
print("Faux positifs :",FP)
print("Faux negatifs :",FN)
print("Precision (%) :",round(precision*100,2) if precision is not None else "Non definie")
print("Rappel (%) :",round(rappel*100,2) if rappel is not None else "Non defini")
print("Exactitude (%) :",round(exactitude*100,2))
print("Taux de fausses detections (%) :",round(taux_fausses_detections*100,2) if taux_fausses_detections is not None else "Non defini")
print("FPS moyen :",round(fps_moyen,2))
