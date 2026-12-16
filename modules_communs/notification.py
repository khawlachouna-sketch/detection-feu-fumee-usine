import smtplib
import ssl
import os
from email.message import EmailMessage
from datetime import datetime
from pathlib import Path
# 1. Fonction de notification
def envoyer_notification(type_danger,chemin_capture):
    # 2. Recuperation des parametres Gmail
    expediteur = os.getenv("GMAIL_EXPEDITEUR")
    destinataire = os.getenv("GMAIL_DESTINATAIRE")
    mot_de_passe = os.getenv("GMAIL_MOT_DE_PASSE")
    if not expediteur or not destinataire or not mot_de_passe:
        print("Erreur : parametres Gmail manquants")
        return False
    try:
        # 3. Construction du message
        date = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        message = EmailMessage()
        message["From"] = expediteur
        message["To"] = destinataire
        message["Subject"] = f"SIMULATION : ALERTE {type_danger}"
        message.set_content(
            f"Simulation de surveillance industrielle\n"
            f"Type de danger : {type_danger}\n"
            f"Date et heure : {date}\n"
            f"Detection confirmee par filtrage temporel.\n"
            f"Ceci est une alerte de simulation."
        )
        # 4. Ajout de la capture
        chemin_capture = Path(chemin_capture)
        with open(chemin_capture,"rb") as fichier:
            message.add_attachment(fichier.read(),maintype="image",subtype="jpeg",filename=chemin_capture.name)
        # 5. Connexion SMTP
        with smtplib.SMTP("smtp.gmail.com",587,timeout=15) as serveur:
            serveur.starttls(context=ssl.create_default_context())
            serveur.login(expediteur,mot_de_passe)
            serveur.send_message(message)
        print("Notification envoyee avec succes")
        return True
    except Exception as erreur:
        print("Erreur de notification :",erreur)
        return False