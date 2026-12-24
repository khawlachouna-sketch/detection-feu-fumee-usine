import cv2
import numpy as np
# 1. Parametres (memes valeurs que avant)
s = np.sqrt((5*5-1)/12)
noyau_ouverture = np.ones((5,5),np.uint8)
noyau_fermeture = np.ones((7,7),np.uint8)
noyau_final = np.ones((3,3),np.uint8)
alpha = 0.02
seuil_mouvement = 12
seuil_variation = 3
N = 10
seuil_scintillement = 3
seuil_gradient = 15
proportion_max = 0.20
densite_min = 0.30
def initialiser_detecteur(largeur,hauteur):
    # 2. A appeler une seule fois avant la boucle : prepare la memoire entre les images
    global surface_min_feu,surface_min_fumee,noyau_fumee
    global fond,precedente,variation_precedente,compteur,masque_scintillement,n
    rapport_surface = (largeur*hauteur)/(3840*2160)
    surface_min_feu = max(1,500*rapport_surface)
    surface_min_fumee = max(1,5000*rapport_surface)
    taille = max(3,int(round(21*np.sqrt(rapport_surface))))
    if taille%2==0:
        taille += 1
    noyau_fumee = np.ones((taille,taille),np.uint8)
    fond = None
    precedente = None
    variation_precedente = None
    compteur = np.zeros((hauteur,largeur),np.uint8)
    masque_scintillement = np.zeros((hauteur,largeur),bool)
    n = 0
def detecter_classique(img):
    # 3. A appeler pour chaque image : renvoie feu, fumee, image annotee
    global fond,precedente,variation_precedente,compteur,masque_scintillement,n
    hsv = cv2.cvtColor(cv2.GaussianBlur(img,(0,0),s),cv2.COLOR_BGR2HSV)
    H,S,V = cv2.split(hsv)
    flou = cv2.GaussianBlur(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(0,0),s)
    # Couleur
    M_feu = (H>=5)&(H<=35)&(S>=150)&(V>=200)
    M_fumee = (S<=40)&(V>=80)&(V<=200)
    # Mouvement : fond moyenne dans le temps
    if fond is None:
        fond = flou.astype(np.float64)
    masque_mouvement = (np.abs(flou-fond)>seuil_mouvement).astype(np.uint8)*255
    fond = (1-alpha)*fond+alpha*flou
    masque_mouvement = cv2.morphologyEx(masque_mouvement,cv2.MORPH_OPEN,noyau_ouverture)
    masque_mouvement = cv2.morphologyEx(masque_mouvement,cv2.MORPH_CLOSE,noyau_fermeture)
    # Scintillement
    if precedente is not None:
        variation = flou.astype(np.int16)-precedente.astype(np.int16)
        if variation_precedente is not None:
            M = ((variation>=seuil_variation)&(variation_precedente<=-seuil_variation))|((variation<=-seuil_variation)&(variation_precedente>=seuil_variation))
            compteur += M.astype(np.uint8)
            n += 1
            if n==N:
                masque_scintillement = compteur>=seuil_scintillement
                compteur.fill(0)
                n = 0
        variation_precedente = variation
    precedente = flou
    # Combinaison et nettoyage
    masque_feu = (M_feu&((masque_mouvement>0)|masque_scintillement)).astype(np.uint8)*255
    masque_fumee = (M_fumee&(masque_mouvement>0)).astype(np.uint8)*255
    masque_feu = cv2.morphologyEx(masque_feu,cv2.MORPH_OPEN,noyau_final)
    masque_feu = cv2.morphologyEx(masque_feu,cv2.MORPH_CLOSE,noyau_fermeture)
    masque_fumee = cv2.morphologyEx(masque_fumee,cv2.MORPH_OPEN,noyau_final)
    masque_fumee = cv2.morphologyEx(masque_fumee,cv2.MORPH_CLOSE,noyau_fumee)
    # Validation des regions
    resultat = img.copy()
    feu_detecte = False
    fumee_detectee = False
    nb,etiquettes,stats,_ = cv2.connectedComponentsWithStats(masque_fumee)
    for i in range(1,nb):
        x,y,w,h,aire = stats[i]
        if aire<surface_min_fumee:
            continue
        region = etiquettes[y:y+h,x:x+w]==i
        zone = flou[y:y+h,x:x+w]
        gx = cv2.Sobel(zone,cv2.CV_64F,1,0,ksize=3)
        gy = cv2.Sobel(zone,cv2.CV_64F,0,1,ksize=3)
        module = np.hypot(gx,gy)/8
        proportion = np.mean(module[region]>seuil_gradient)
        densite = aire/(w*h)
        if proportion<=proportion_max and densite>=densite_min:
            fumee_detectee = True
            cv2.rectangle(resultat,(x,y),(x+w,y+h),(255,0,0),5)
    nb,_,stats,_ = cv2.connectedComponentsWithStats(masque_feu)
    for i in range(1,nb):
        x,y,w,h,aire = stats[i]
        if aire>=surface_min_feu:
            feu_detecte = True
            cv2.rectangle(resultat,(x,y),(x+w,y+h),(0,0,255),5)
    return feu_detecte,fumee_detectee,resultat