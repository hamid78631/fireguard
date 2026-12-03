"""Point d'entree du pipeline : python -m src.pipeline.run"""

import argparse
import time
from pathlib import Path

import cv2

from src.common.config import RACINE, charger_config
from src.common.schemas import creer_evenement
from src.pipeline.detector import Detecteur
from src.pipeline.event_store import JournalEvenements
from src.pipeline.evidence import GestionnairePreuves, dessiner_detections
from src.pipeline.publisher import Publieur
from src.pipeline.temporal_filter import FiltreTemporel


def lire_arguments():
    parseur = argparse.ArgumentParser(description="FireGuard : detection feu/fumee")
    parseur.add_argument("--source", help="0 pour la webcam, ou un chemin de video (defaut : VIDEO_SOURCE du .env)")
    parseur.add_argument("--sans-filtre", action="store_true", help="alerte des la 1re image positive (pour comparer)")
    parseur.add_argument("--sans-mqtt", action="store_true", help="ne pas publier sur MQTT")
    parseur.add_argument("--afficher", action="store_true", help="afficher la video (q pour quitter)")
    return parseur.parse_args()


def ouvrir_source(texte: str):
    """Renvoie (capture, est_webcam)."""
    if texte.isdigit():
        return cv2.VideoCapture(int(texte)), True
    chemin = Path(texte)
    if not chemin.is_absolute():
        chemin = RACINE / chemin
    return cv2.VideoCapture(str(chemin)), False


def main():
    args = lire_arguments()
    config = charger_config()

    texte_source = args.source or config.source_video
    capture, est_webcam = ouvrir_source(texte_source)
    if not capture.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la source : {texte_source}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0

    if args.sans_filtre:
        filtre = FiltreTemporel(1, 1, config.cooldown_secondes)
    else:
        filtre = FiltreTemporel(
            config.taille_fenetre, config.min_positives, config.cooldown_secondes
        )

    detecteur = Detecteur(config.chemin_modele, config.seuil_confiance)
    preuves = GestionnairePreuves(fps, config.secondes_avant, config.secondes_apres)
    journal = JournalEvenements(config.dossier_preuves / "events.db")

    publieur = None
    if not args.sans_mqtt:
        publieur = Publieur(config.mqtt_hote, config.mqtt_port, config.mqtt_topic)
        publieur.connecter()

    numero = 0
    nb_alertes = 0
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break  # fin de la video

            # Fichier video : temps de la video. Webcam : horloge.
            instant = time.monotonic() if est_webcam else numero / fps

            detections = detecteur.detecter(image)
            image_annotee = dessiner_detections(image, detections)
            preuves.ajouter_image(image_annotee)

            confirmation = filtre.mettre_a_jour(detections, instant)
            if confirmation is not None:
                evenement = creer_evenement(
                    config.camera_id,
                    confirmation.classes,
                    confirmation.max_confidence,
                    confirmation.frames_confirmed,
                    confirmation.window_size,
                )
                preuves.declencher(evenement, image_annotee)
                journal.ajouter(evenement)
                if publieur is not None:
                    publieur.publier(evenement)
                nb_alertes += 1
                print(
                    f"ALERTE {evenement.event_id} | {evenement.classes} | "
                    f"conf max {evenement.max_confidence} | "
                    f"{evenement.frames_confirmed}/{evenement.window_size} images | "
                    f"image n°{numero} (t = {instant:.1f} s)"
                )

            if args.afficher:
                cv2.imshow("FireGuard", image_annotee)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            numero += 1
    finally:
        preuves.terminer()
        capture.release()
        cv2.destroyAllWindows()
        if publieur is not None:
            publieur.deconnecter()

    print(f"Termine : {numero} images lues, {nb_alertes} alerte(s).")


if __name__ == "__main__":
    main()