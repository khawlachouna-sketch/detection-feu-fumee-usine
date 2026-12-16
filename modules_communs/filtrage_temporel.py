import numpy as np
# 1. Calcul du seuil temporel
def calculer_seuil(fps,duree_confirmation):
    seuil_temporel = max(1,int(np.ceil(fps*duree_confirmation)))
    return seuil_temporel
# 2. Filtrage temporel
def filtrer(detecte,compteur,seuil_temporel):
    if detecte:
        compteur += 1
    else:
        compteur = 0
    confirme = compteur>=seuil_temporel
    return compteur,confirme