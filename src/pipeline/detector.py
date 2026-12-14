"""Appel du modele YOLO sur une image."""

from dataclasses import dataclass
from pathlib import Path

from ultralytics import YOLO

from src.common.schemas import CLASSES_VALIDES


@dataclass(frozen=True)
class Detection:
    """Un objet detecte sur une image."""

    classe: str                      # "fire" ou "smoke"
    confiance: float                 # entre 0 et 1
    boite: tuple[int, int, int, int]  # x1, y1, x2, y2 en pixels


class Detecteur:
    """Charge le modele une fois, puis detecte image par image."""

    def __init__(self, chemin_modele: Path, seuil_confiance: float):
        self.modele = YOLO(str(chemin_modele))
        self.seuil_confiance = seuil_confiance

    def detecter(self, image) -> list[Detection]:
        """Renvoie les detections feu/fumee d'une image (tableau OpenCV)."""
        resultat = self.modele.predict(
            image, conf=self.seuil_confiance, verbose=False
        )[0]

        detections = []
        for boite in resultat.boxes:
            nom = resultat.names[int(boite.cls[0])]
            if nom not in CLASSES_VALIDES:
                continue  # on ignore tout ce qui n'est pas feu ou fumee
            x1, y1, x2, y2 = (int(v) for v in boite.xyxy[0].tolist())
            detections.append(Detection(nom, float(boite.conf[0]), (x1, y1, x2, y2)))
        return detections


if __name__ == "__main__":
    # Test : python -m src.pipeline.detector <chemin_video>
    import sys

    import cv2

    from src.common.config import charger_config

    if len(sys.argv) < 2:
        raise SystemExit("Usage : python -m src.pipeline.detector <chemin_video>")

    config = charger_config()
    detecteur = Detecteur(config.chemin_modele, config.seuil_confiance)
    capture = cv2.VideoCapture(sys.argv[1])

    total = 0
    avec_detection = 0
    while total < 100:
        ok, image = capture.read()
        if not ok:
            break
        total += 1
        detections = detecteur.detecter(image)
        if detections:
            avec_detection += 1
            meilleure = max(detections, key=lambda d: d.confiance)
            print(
                f"image {total} : {len(detections)} detection(s), "
                f"meilleure = {meilleure.classe} {meilleure.confiance:.2f}"
            )
    capture.release()
    print(f"{avec_detection} image(s) avec detection sur {total} testees")