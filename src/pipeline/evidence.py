"""Sauvegarde des preuves : image annotee et clip video."""

from collections import deque

import cv2

from src.common.config import RACINE
from src.common.schemas import Evenement
from src.pipeline.detector import Detection

COULEURS = {"fire": (0, 0, 255), "smoke": (160, 160, 160)}  # BGR
LARGEUR_CLIP = 640


def dessiner_detections(image, detections: list[Detection]):
    """Renvoie une copie de l'image avec les boites et les etiquettes."""
    sortie = image.copy()
    for d in detections:
        x1, y1, x2, y2 = d.boite
        couleur = COULEURS.get(d.classe, (0, 255, 0))
        cv2.rectangle(sortie, (x1, y1), (x2, y2), couleur, 2)
        cv2.putText(
            sortie,
            f"{d.classe} {d.confiance:.2f}",
            (x1, max(y1 - 6, 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            couleur,
            2,
        )
    return sortie


def _reduire(image):
    """Reduit l'image a 640 px de large maximum (economie de memoire)."""
    hauteur, largeur = image.shape[:2]
    if largeur <= LARGEUR_CLIP:
        return image
    echelle = LARGEUR_CLIP / largeur
    return cv2.resize(image, (LARGEUR_CLIP, int(hauteur * echelle)))


class GestionnairePreuves:
    """Garde les dernieres images et ecrit image + clip quand une alerte tombe."""

    def __init__(self, fps: float, secondes_avant: float, secondes_apres: float):
        self.fps = fps if fps and fps > 0 else 25.0
        self.tampon = deque(maxlen=max(1, int(self.fps * secondes_avant)))
        self.images_apres = int(self.fps * secondes_apres)
        self.ecrivain = None
        self.restantes = 0

    def ajouter_image(self, image_annotee):
        """A appeler pour CHAQUE image, avant `declencher`."""
        petite = _reduire(image_annotee)
        if self.ecrivain is not None:
            self.ecrivain.write(petite)
            self.restantes -= 1
            if self.restantes <= 0:
                self.terminer()
        self.tampon.append(petite)

    def declencher(self, evenement: Evenement, image_annotee):
        """Sauvegarde l'image et demarre le clip (avant + apres l'alerte)."""
        chemin_image = RACINE / evenement.evidence_image
        chemin_clip = RACINE / evenement.evidence_clip
        chemin_image.parent.mkdir(parents=True, exist_ok=True)

        if not cv2.imwrite(str(chemin_image), image_annotee):
            raise OSError(f"Impossible d'ecrire l'image : {chemin_image}")

        self.terminer()  # ferme un clip precedent encore ouvert
        if not self.tampon:
            return

        hauteur, largeur = self.tampon[-1].shape[:2]
        self.ecrivain = cv2.VideoWriter(
            str(chemin_clip),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            (largeur, hauteur),
        )
        for image in self.tampon:  # les secondes AVANT l'alerte
            self.ecrivain.write(image)
        self.restantes = self.images_apres
        if self.restantes <= 0:
            self.terminer()

    def terminer(self):
        """Ferme le clip en cours (a appeler aussi a la fin du programme)."""
        if self.ecrivain is not None:
            self.ecrivain.release()
            self.ecrivain = None
            self.restantes = 0


if __name__ == "__main__":
    # Test avec des images synthetiques : 100 images, alerte a la 51e
    import numpy as np

    from src.common.schemas import creer_evenement

    preuves = GestionnairePreuves(fps=20.0, secondes_avant=2, secondes_apres=2)
    evenement = creer_evenement("test", ["fire"], 0.9, 8, 10)

    for numero in range(100):
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(image, f"image {numero}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        image = dessiner_detections(image, [Detection("fire", 0.9, (200, 150, 400, 350))])
        preuves.ajouter_image(image)
        if numero == 50:
            preuves.declencher(evenement, image)
    preuves.terminer()

    lecture = cv2.VideoCapture(str(RACINE / evenement.evidence_clip))
    print("Image :", RACINE / evenement.evidence_image)
    print("Clip  :", RACINE / evenement.evidence_clip)
    print("Images dans le clip :", int(lecture.get(cv2.CAP_PROP_FRAME_COUNT)), "(attendu : environ 80)")