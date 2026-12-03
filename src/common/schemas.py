"""Format de l'evenement d'alerte (contrat 8.2 du README)."""

import json
from dataclasses import asdict, dataclass
from datetime import datetime

CLASSES_VALIDES = {"fire", "smoke"}


@dataclass(frozen=True)
class Evenement:
    """Un evenement d'alerte confirme. Les noms des champs sont figes par le README."""

    event_id: str
    timestamp: str
    camera_id: str
    classes: list[str]
    max_confidence: float
    frames_confirmed: int
    window_size: int
    evidence_image: str
    evidence_clip: str

    def __post_init__(self):
        # Verifications pour echouer tot si un champ est incorrect
        if not self.classes or not set(self.classes) <= CLASSES_VALIDES:
            raise ValueError(f"classes invalides : {self.classes}")
        if not 0 <= self.max_confidence <= 1:
            raise ValueError("max_confidence doit etre entre 0 et 1")
        if self.frames_confirmed > self.window_size:
            raise ValueError("frames_confirmed ne peut pas depasser window_size")

    def vers_dict(self) -> dict:
        """L'evenement sous forme de dictionnaire."""
        return asdict(self)

    def vers_json(self) -> str:
        """L'evenement sous forme de texte JSON (pour MQTT)."""
        return json.dumps(asdict(self), ensure_ascii=False)


def creer_evenement(
    camera_id: str,
    classes: list[str],
    max_confidence: float,
    frames_confirmed: int,
    window_size: int,
    instant: datetime | None = None,
) -> Evenement:
    """Construit un evenement : genere l'identifiant, l'horodatage et les chemins."""
    if instant is None:
        # .astimezone() ajoute le fuseau horaire, exige par le README
        instant = datetime.now().astimezone()

    event_id = f"{camera_id}_{instant.strftime('%Y%m%dT%H%M%S')}"

    return Evenement(
        event_id=event_id,
        timestamp=instant.isoformat(timespec="seconds"),
        camera_id=camera_id,
        classes=sorted(classes),
        max_confidence=round(max_confidence, 2),
        frames_confirmed=frames_confirmed,
        window_size=window_size,
        # Chemins relatifs a la racine, avec des "/"
        evidence_image=f"evidence/{event_id}.jpg",
        evidence_clip=f"evidence/{event_id}.mp4",
    )


if __name__ == "__main__":
    # Test rapide : affiche un evenement d'exemple
    exemple = creer_evenement("cam01", ["smoke", "fire"], 0.87, 8, 10)
    print(exemple.vers_json())