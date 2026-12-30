import cv2
import sys
from pathlib import Path
from time import perf_counter

projet = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(projet))
from approche_classique.detection_classique import initialiser_detecteur, detecter_classique
from approche_yolo.detection_yolo import detecter_yolo
from modules_communs.filtrage_temporel import calculer_seuil, filtrer

APPROCHES = ["Classique", "YOLO", "Fusion"]
CATEGORIES = {"Feu_reel": 1, "Fumee_reel": 1, "Reflets": 0, "vapeur": 0, "Lumières orange": 0}

LIMITE = None
LIMITE = 1

DUREE_CONFIRMATION = 0.5
APPARITIONS = {"feu1.mp4": 0.0, "fumee1.mp4": 0.0}


def arrondi(valeur, defaut="Non defini"):
    return defaut if valeur is None else round(valeur, 2)


def ratio(n, d):
    return 100 * n / d if d else None


def chronometrer(fonction, img):
    debut = perf_counter()
    feu, fumee, _ = fonction(img)
    return feu, fumee, perf_counter() - debut


def charger_videos():
    videos = []
    for categorie, reel in CATEGORIES.items():
        fichiers = sorted((projet / "datasets/videos_test" / categorie).rglob("*.mp4"))
        if not fichiers:
            raise FileNotFoundError(f"Aucune video : {categorie}")
        videos += [(chemin, reel) for chemin in fichiers[:LIMITE]]
    return videos


def evaluer(chemin, reel):
    cap = cv2.VideoCapture(str(chemin))
    if not cap.isOpened():
        raise IOError(f"Video illisible : {chemin}")
    largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if min(fps, largeur, hauteur) <= 0:
        cap.release()
        raise ValueError(f"Parametres video invalides : {chemin}")

    seuil = calculer_seuil(fps, DUREE_CONFIRMATION)
    initialiser_detecteur(largeur, hauteur)
    etats = {a: {"feu": 0, "fumee": 0, "active": False, "nombre": 0,
                 "premiere": None, "delai": None, "temps": 0.0} for a in APPROCHES}
    apparition = APPARITIONS.get(chemin.name) if reel else None
    images = 0
    print("\nTraitement :", chemin.name, flush=True)
    print("Seuil temporel :", seuil, "images")

    while True:
        ret, img = cap.read()
        if not ret:
            break
        instant = images / fps
        images += 1
        feu_c, fumee_c, temps_c = chronometrer(detecter_classique, img)
        feu_y, fumee_y, temps_y = chronometrer(detecter_yolo, img)
        detections = [(feu_c, fumee_c, temps_c), (feu_y, fumee_y, temps_y),
                      (feu_c and feu_y, fumee_c and fumee_y, temps_c + temps_y)]

        for a, (feu, fumee, temps) in zip(APPROCHES, detections):
            e = etats[a]
            debut = perf_counter()
            e["feu"], feu_ok = filtrer(feu, e["feu"], seuil)
            e["fumee"], fumee_ok = filtrer(fumee, e["fumee"], seuil)
            alarme = feu_ok or fumee_ok
            e["temps"] += temps + perf_counter() - debut
            if alarme and not e["active"]:
                e["nombre"] += 1
                if e["premiere"] is None:
                    e["premiere"] = instant
                if apparition is not None and instant >= apparition and e["delai"] is None:
                    e["delai"] = instant - apparition
            e["active"] = alarme

        if images % 100 == 0:
            print("Images traitees :", images, flush=True)

    cap.release()
    if images == 0:
        raise IOError(f"Aucune image lisible : {chemin}")
    return etats, images


videos = charger_videos()
bilan = {a: {"VP": 0, "VN": 0, "FP": 0, "FN": 0, "temps": 0.0, "delais": []} for a in APPROCHES}
total_images = 0

for chemin, reel in videos:
    etats, images = evaluer(chemin, reel)
    total_images += images
    for a, e in etats.items():
        detection = e["nombre"] > 0
        decision = ("V" if detection == bool(reel) else "F") + ("P" if detection else "N")
        bilan[a][decision] += 1
        bilan[a]["temps"] += e["temps"]
        if e["delai"] is not None:
            bilan[a]["delais"].append(e["delai"])
        print(a, ":", decision, "| Alarmes :", e["nombre"])
        print("Premiere alarme (s) :", arrondi(e["premiere"], "Aucune"))
        print("Delai apres apparition (s) :", arrondi(e["delai"], "Non mesure"))

taux = {}
print("\n===== EVALUATION COMPARATIVE =====")
for a, b in bilan.items():
    VP, VN, FP, FN, d = b["VP"], b["VN"], b["FP"], b["FN"], b["delais"]
    taux[a] = ratio(FP, FP + VN)
    print("\nApproche :", a)
    print("VP :", VP, "VN :", VN, "FP :", FP, "FN :", FN)
    print("Precision (%) :", arrondi(ratio(VP, VP + FP)))
    print("Rappel (%) :", arrondi(ratio(VP, VP + FN)))
    print("Exactitude (%) :", arrondi(ratio(VP + VN, VP + VN + FP + FN)))
    print("Taux de fausses alarmes (%) :", arrondi(taux[a]))
    print("FPS moyen :", arrondi(total_images / b["temps"]))
    print("Delai moyen (s) :", arrondi(sum(d) / len(d) if d else None, "Non mesure"))
    print("Nombre de delais mesures :", len(d))

print("\n===== GAIN DE LA FUSION =====")
for a in ["Classique", "YOLO"]:
    if taux[a] is not None and taux["Fusion"] is not None:
        print("Gain par rapport a", a, ":", round(taux[a] - taux["Fusion"], 2), "points de pourcentage")
    else:
        print("Gain par rapport a", a, ": Non defini")
