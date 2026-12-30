import cv2
import sys
from pathlib import Path
from threading import Thread
projet = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(projet))
from modules_communs.notification import envoyer_notification
# 1. Gestion de l'alarme
def gerer_alarme(resultat,feu_confirme,fumee_confirmee,alarme_precedente,chemin_capture):
    alarme = feu_confirme or fumee_confirmee
    if alarme:
        # 2. Identification du danger
        if feu_confirme and fumee_confirmee:
            type_danger = "FEU ET FUMEE"
        elif feu_confirme:
            type_danger = "FEU"
        else:
            type_danger = "FUMEE"
        message = "ALERTE : "+type_danger
        # 3. Affichage de l'alarme
        cv2.putText(resultat,message,(30,resultat.shape[0]-30),cv2.FONT_HERSHEY_SIMPLEX,3,(0,0,255),6)
        # 4. Capture de l'evenement
        if not alarme_precedente:
            if cv2.imwrite(str(chemin_capture),resultat):
                print("Evenement enregistre :",chemin_capture.name)
                # 5. Notification a distance
                Thread(target=envoyer_notification,args=(type_danger,chemin_capture)).start()
            else:
                print("Erreur de capture")
    # 6. Retour de l'etat de l'alarme
    return alarme