"""Journal des evenements dans SQLite (contrat 8.4 du README)."""

import json
import sqlite3
from pathlib import Path

from src.common.schemas import Evenement

CREATION_TABLE = """
CREATE TABLE IF NOT EXISTS events (
    event_id          TEXT PRIMARY KEY,
    timestamp         TEXT NOT NULL,
    camera_id         TEXT NOT NULL,
    classes           TEXT NOT NULL,
    max_confidence    REAL NOT NULL,
    frames_confirmed  INTEGER NOT NULL,
    window_size       INTEGER NOT NULL,
    evidence_image    TEXT,
    evidence_clip     TEXT,
    notified          INTEGER NOT NULL DEFAULT 0
);
"""


class JournalEvenements:
    """Lit et ecrit les evenements dans un fichier SQLite."""

    def __init__(self, chemin_base: Path):
        self.chemin = Path(chemin_base)
        self.chemin.parent.mkdir(parents=True, exist_ok=True)
        self._executer(CREATION_TABLE)

    def _executer(self, requete: str, parametres: tuple = ()) -> list[dict]:
        connexion = sqlite3.connect(self.chemin)
        connexion.row_factory = sqlite3.Row
        try:
            with connexion:  # valide la transaction automatiquement
                lignes = connexion.execute(requete, parametres).fetchall()
            return [dict(ligne) for ligne in lignes]
        finally:
            connexion.close()

    def ajouter(self, evenement: Evenement) -> bool:
        """Enregistre l'evenement. Renvoie False si l'identifiant existe deja."""
        try:
            self._executer(
                "INSERT INTO events (event_id, timestamp, camera_id, classes, "
                "max_confidence, frames_confirmed, window_size, evidence_image, "
                "evidence_clip, notified) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)",
                (
                    evenement.event_id,
                    evenement.timestamp,
                    evenement.camera_id,
                    json.dumps(evenement.classes),  # liste JSON, comme le README
                    evenement.max_confidence,
                    evenement.frames_confirmed,
                    evenement.window_size,
                    evenement.evidence_image,
                    evenement.evidence_clip,
                ),
            )
            return True
        except sqlite3.IntegrityError:
            print(f"[journal] evenement deja present : {evenement.event_id}")
            return False

    def lister(self, limite: int = 50) -> list[dict]:
        """Les evenements du plus recent au plus ancien."""
        return self._executer(
            "SELECT * FROM events ORDER BY timestamp DESC LIMIT ?", (limite,)
        )


if __name__ == "__main__":
    # Test dans un dossier temporaire (ne touche pas a la vraie base)
    import tempfile

    from src.common.schemas import creer_evenement

    with tempfile.TemporaryDirectory() as dossier:
        journal = JournalEvenements(Path(dossier) / "events.db")
        evenement = creer_evenement("cam01", ["smoke", "fire"], 0.87, 8, 10)
        print("Ajout :", journal.ajouter(evenement))
        print("Doublon :", journal.ajouter(evenement), "(attendu : False)")
        for ligne in journal.lister():
            print(ligne)