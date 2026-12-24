import smtplib
import ssl
import winreg
from email.message import EmailMessage
from datetime import datetime
from pathlib import Path
# 1. Recuperation des parametres Windows (variables utilisateur du registre)
def recuperer_parametre(nom):
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,"Environment") as cle:
            return winreg.QueryValueEx(cle,nom)[0]
    except OSError:
        return None
# 2. Fonction de notification
def envoyer_notification(type_danger,chemin_capture):
    expediteur = recuperer_parametre("GMAIL_EXPEDITEUR")
    destinataire = recuperer_parametre("GMAIL_DESTINATAIRE")
    mot_de_passe = recuperer_parametre("GMAIL_MOT_DE_PASSE")
    if not expediteur or not destinataire or not mot_de_passe:
        print("Erreur : parametres Gmail manquants")
        return False
    mot_de_passe = mot_de_passe.replace(" ","")      # le mot de passe d'application est souvent copie avec des espaces
    chemin_capture = Path(chemin_capture)
    if not chemin_capture.exists():
        print("Erreur : capture introuvable :",chemin_capture)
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
        with open(chemin_capture,"rb") as fichier:
            message.add_attachment(fichier.read(),maintype="image",subtype="jpeg",filename=chemin_capture.name)
        # 5. Connexion SMTP securisee
        print("Connexion au serveur Gmail...")
        contexte = ssl.create_default_context()
        with smtplib.SMTP_SSL("smtp.gmail.com",465,timeout=60,context=contexte) as serveur:
            print("Connexion Gmail reussie")
            serveur.login(expediteur,mot_de_passe)
            print("Authentification reussie")
            serveur.send_message(message)
        print("Notification envoyee avec succes")
        return True
    except Exception as erreur:
        print("Erreur de notification :",erreur)
        return False
# 6. Verification des parametres : python notification.py
if __name__ == "__main__":
    print("GMAIL_EXPEDITEUR :",bool(recuperer_parametre("GMAIL_EXPEDITEUR")))
    print("GMAIL_DESTINATAIRE :",bool(recuperer_parametre("GMAIL_DESTINATAIRE")))
    print("GMAIL_MOT_DE_PASSE :",bool(recuperer_parametre("GMAIL_MOT_DE_PASSE")))