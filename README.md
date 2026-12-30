# Détection en temps réel des fumées et départs de feu dans les usines

## 1. Présentation du projet

Mini-projet du module Vision par Ordinateur — Sujet 17.

- Réalisé par : Hanane FQUIHI et Khaoula SFYALI
- Encadré par : Pr. Ilham EL MOURABIT
- Formation : Master ISERT
- Établissement : FST Mohammedia – Université Hassan II
- Année universitaire : 2026-2027

## 2. Objectif

Détecter automatiquement le feu et la fumée dans les vidéos
de surveillance industrielle, tout en limitant les fausses
alarmes provoquées par la vapeur, les reflets et les
lumières orange.

## 3. Méthodes utilisées

- Approche classique : couleur HSV, mouvement, scintillement,
  opérations morphologiques et validation des régions.
- Approche Deep Learning : fine-tuning de YOLO11n sur D-Fire.
- Fusion des deux approches.
- Filtrage temporel des détections.
- Alarme visuelle et capture automatique.
- Notification à distance par Gmail.
- Évaluation comparative des trois approches.

## 4. Organisation du projet

- `approche_classique/` : traitements classiques des images.
- `approche_yolo/` : modèle entraîné, notebook et détection YOLO.
- `fusion/` : fusion des approches et évaluation comparative.
- `modules_communs/` : filtrage temporel, alarme et notification.
- `datasets/` : données et vidéos de test.
- `captures_evenements/` : captures générées lors des alertes.

## 5. Données utilisées

Les liens de téléchargement du dataset D-Fire et des
vidéos de test sont disponibles dans :

[Accéder aux données du projet](datasets/README.md)

Les vidéos de test sont réparties en cinq catégories :

- Feu réel.
- Fumée réelle.
- Reflets.
- Vapeur.
- Lumières orange.

## 6. Installation des bibliothèques

Le projet utilise Python 3.12.

Depuis la racine du projet, installer les bibliothèques
nécessaires avec la commande suivante :

```bash
pip install -r requirements.txt
```

## 7. Instructions d'exécution

Après le téléchargement et la préparation des vidéos,
les commandes suivantes doivent être exécutées depuis
la racine du projet.

### Approche classique

```bash
python -m approche_classique.test_classique
```

### Approche YOLO

```bash
python -m approche_yolo.test_yolo
```

### Fusion des deux approches

```bash
python -m fusion.detection_fusion
```

### Évaluation comparative

```bash
python -m fusion.evaluation_comparative
```

Pour tester une autre vidéo, modifier son nom et son
dossier dans le script correspondant.

Pour arrêter l'affichage d'une vidéo de détection,
appuyer sur la touche q.

## 8. Entraînement de YOLO

Le notebook `approche_yolo/Entrainement_YOLO_DFire.ipynb`
contient les étapes de préparation des données,
d'entraînement, de validation et de test du modèle YOLO11n.

L'entraînement a été réalisé sur Google Colab
avec un GPU Tesla T4.

Le modèle entraîné `approche_yolo/best.pt` permet
d'effectuer les détections sans refaire l'entraînement.

## 9. Alarme et notification

Après confirmation temporelle du danger, le système
affiche une alerte et enregistre automatiquement une
capture de l'événement dans le dossier `captures_evenements/`.

La durée de confirmation est fixée à 0,5 seconde
de vidéo.

La notification Gmail nécessite une connexion Internet
et la configuration locale des paramètres de messagerie.

Les identifiants et mots de passe ne doivent pas être
enregistrés dans le dépôt GitHub.

## 10. Évaluation et limites

Les performances sont évaluées à partir des indicateurs
suivants :

- Précision.
- Rappel.
- Exactitude.
- Taux de fausses alarmes.
- Délai de détection lorsque celui-ci est mesurable.
- Vitesse de traitement en FPS.
- Gain de la fusion sur les fausses alarmes.

Les principales limites concernent la confusion entre
la vapeur et la fumée, les conditions d'éclairage,
les petites régions de feu et le coût de calcul de la fusion.

La vitesse de traitement dépend également des performances
de l'ordinateur utilisé.

