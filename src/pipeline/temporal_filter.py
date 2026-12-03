"""Filtre temporel : fenetre glissante N sur M + cooldown."""

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Confirmation:
    """Resultat d'une alerte confirmee (sert a fabriquer l'evenement)."""

    classes: list[str]
    max_confidence: float
    frames_confirmed: int
    window_size: int


class FiltreTemporel:
    """Confirme une alerte si au moins `min_positives` images sur les
    `taille_fenetre` dernieres contiennent une detection, sauf pendant le cooldown."""

    def __init__(self, taille_fenetre: int, min_positives: int, cooldown_secondes: float):
        if not 1 <= min_positives <= taille_fenetre:
            raise ValueError("min_positives doit etre entre 1 et taille_fenetre")
        self.taille_fenetre = taille_fenetre
        self.min_positives = min_positives
        self.cooldown_secondes = cooldown_secondes
        # Chaque element = la liste des detections d'une image (vide = image negative)
        self.fenetre = deque(maxlen=taille_fenetre)
        self.derniere_alerte = None

    def mettre_a_jour(self, detections: list, instant: float) -> Confirmation | None:
        """Ajoute une image. Renvoie une Confirmation si une alerte se declenche,
        sinon None. `instant` est en secondes (temps video ou horloge)."""
        self.fenetre.append(detections)
        positives = [d for d in self.fenetre if d]

        if len(positives) < self.min_positives:
            return None

        if (
            self.derniere_alerte is not None
            and instant - self.derniere_alerte < self.cooldown_secondes
        ):
            return None  # alerte deja envoyee recemment

        self.derniere_alerte = instant
        toutes = [d for liste in positives for d in liste]
        return Confirmation(
            classes=sorted({d.classe for d in toutes}),
            max_confidence=max(d.confiance for d in toutes),
            frames_confirmed=len(positives),
            window_size=self.taille_fenetre,
        )


if __name__ == "__main__":
    # Demonstration : 12 images positives d'affilee avec N=8 sur M=10
    from src.pipeline.detector import Detection

    filtre = FiltreTemporel(10, 8, 60)
    feu = [Detection("fire", 0.6, (0, 0, 10, 10))]
    for i in range(12):
        resultat = filtre.mettre_a_jour(feu, i)
        print(f"image {i} -> {resultat if resultat else 'rien'}")