"""Lecture de la configuration depuis le fichier .env."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Racine du projet : src/common/config.py -> on remonte de 2 dossiers
RACINE = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Config:
    """Tous les reglages du pipeline, lus une seule fois."""

    chemin_modele: Path
    seuil_confiance: float
    camera_id: str
    source_video: str
    taille_fenetre: int        # M : nombre d'images dans la fenetre
    min_positives: int         # N : images positives necessaires
    cooldown_secondes: float   # delai minimum entre deux alertes
    dossier_preuves: Path
    secondes_avant: float      # clip : secondes avant l'alerte
    secondes_apres: float      # clip : secondes apres l'alerte
    mqtt_hote: str
    mqtt_port: int
    mqtt_topic: str


def charger_config() -> Config:
    """Lit le .env et renvoie la configuration validee."""
    load_dotenv(RACINE / ".env")

    config = Config(
        chemin_modele=RACINE / os.getenv("MODEL_PATH", "models/fireguard_best.pt"),
        seuil_confiance=float(os.getenv("CONF_THRESHOLD", "0.30")),
        camera_id=os.getenv("CAMERA_ID", "cam01"),
        source_video=os.getenv("VIDEO_SOURCE", "0"),
        taille_fenetre=int(os.getenv("WINDOW_SIZE", "10")),
        min_positives=int(os.getenv("MIN_POSITIVE", "8")),
        cooldown_secondes=float(os.getenv("COOLDOWN_SECONDS", "60")),
        dossier_preuves=RACINE / os.getenv("EVIDENCE_DIR", "evidence"),
        secondes_avant=float(os.getenv("CLIP_SECONDS_BEFORE", "3")),
        secondes_apres=float(os.getenv("CLIP_SECONDS_AFTER", "3")),
        mqtt_hote=os.getenv("MQTT_HOST", "localhost"),
        mqtt_port=int(os.getenv("MQTT_PORT", "1883")),
        mqtt_topic=os.getenv("MQTT_TOPIC", "fireguard/alerts"),
    )

    # Verifications simples pour echouer tot avec un message clair
    if not 0 < config.seuil_confiance < 1:
        raise ValueError("CONF_THRESHOLD doit etre entre 0 et 1")
    if not 1 <= config.min_positives <= config.taille_fenetre:
        raise ValueError("MIN_POSITIVE doit etre entre 1 et WINDOW_SIZE")

    return config


if __name__ == "__main__":
    # Test rapide : affiche la configuration lue
    print(charger_config())