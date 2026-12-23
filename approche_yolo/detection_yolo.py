from ultralytics import YOLO
from pathlib import Path

# 1. Chargement du modele
projet = Path(__file__).resolve().parent.parent
modele = YOLO(str(projet/"approche_yolo/best.pt"))

# 2. Detection du feu et de la fumee
def detecter_yolo(img):
    resultat = modele.predict(source=img,imgsz=640,conf=0.25,device="cpu",verbose=False)
    classes = resultat[0].boxes.cls.cpu().numpy()
    feu_detecte = 1 in classes
    fumee_detectee = 0 in classes
    return feu_detecte,fumee_detectee,resultat[0]