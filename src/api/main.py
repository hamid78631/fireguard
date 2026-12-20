import json
import sqlite3
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

RACINE = Path(__file__).resolve().parents[2]    # Remonter vers la racine du projet
BASE_EVENEMENTS = RACINE / "evidence" / "events.db" # chemin vers la bdd "fireguard/evidence/events.db"

app = FastAPI(title="Fireguard API")


def lire_evenement(event_id : str) -> dict | None:
    """Cherche un événement par son id dans SQLite"""
    with sqlite3.connect(BASE_EVENEMENTS) as connexion:
        connexion.row_factory = sqlite3.Row
        ligne = connexion.execute(
            "SELECT * FROM events WHERE event_id = ?",
            (event_id,),
        ).fetchone()

    if ligne is None:
        return None

    evenement = dict(ligne)
    # "classes" est la liste des types détectés dans l’événement : "fire" pour le feu et "smoke" pour la fumée.
    evenement["classes"] = json.loads(evenement["classes"])
    return evenement


@app.get("/health")
def health():
    return {"status" : "ok"}


@app.get("/events")
def lister_evenements(limit: int=50):
    with sqlite3.connect(BASE_EVENEMENTS) as connexion:
        connexion.row_factory = sqlite3.Row
        lignes = connexion.execute(
            "SELECT * FROM events ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        ).fetchall()

    evenements = []
    for ligne in lignes:
        evenement = dict(ligne)
        evenement["classes"] = json.loads(evenement["classes"])
        evenements.append(evenement)

    return evenements


@app.get("/events/{event_id}")
def obtenir_evenement(event_id : str):
    evenement = lire_evenement(event_id)

    if evenement is None:
        raise HTTPException(status_code=404, detail="Événement introuvable")
    return evenement


def obtenir_chemin_preuve(event_id: str, colonne: str) -> Path:
    evenement = lire_evenement(event_id)

    if evenement is None:
        raise HTTPException(status_code=404, detail="Événement introuvable")

    chemin = evenement.get(colonne)
    if not chemin:
        raise HTTPException(status_code=404, detail="Preuve introuvable")

    fichier = (RACINE / chemin).resolve()

    if not fichier.is_relative_to(RACINE.resolve()) or not fichier.is_file():
        raise HTTPException(status_code=404, detail="Fichier de preuve introuvable")

    return fichier


@app.get("/evidence/{event_id}/image")
def obtenir_image(event_id:str):
    fichier = obtenir_chemin_preuve(event_id, "evidence_image")
    return FileResponse(fichier, media_type="image/jpeg")


@app.get("/evidence/{event_id}/clip")
def obtenir_Clip(event_id:str):
    fichier = obtenir_chemin_preuve(event_id, "evidence_clip")
    return FileResponse(fichier, media_type="video/mp4")


@app.post("/events/{event_id}/notified")
def marquer_notifie(event_id:str):
    with sqlite3.connect(BASE_EVENEMENTS) as connexion:
        curseur = connexion.execute(
            "UPDATE events SET notified = 1 WHERE event_id = ?",
            (event_id,),
        )

    if curseur.rowcount == 0:
        raise HTTPException(status_code=404, detail="Événement introuvable")

    return {"event_id" : event_id, "notified" : 1}