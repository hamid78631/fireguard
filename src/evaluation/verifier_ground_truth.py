"""Verifie data/videos/ground_truth.csv : fichiers, colonnes et valeurs (contrat 8.6)."""

import csv
from pathlib import Path

import cv2

RACINE = Path(__file__).resolve().parents[2]
DOSSIER_VIDEOS = RACINE / "data" / "videos"
COLONNES = ["video", "categorie", "danger_present", "debut_s", "source", "remarques"]
CATEGORIES = {"fire", "smoke", "negative"}


def duree_video(chemin: Path) -> float:
    capture = cv2.VideoCapture(str(chemin))
    fps = capture.get(cv2.CAP_PROP_FPS)
    images = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    capture.release()
    return images / fps if fps else 0.0


def main() -> int:
    erreurs = []
    lignes_vues = set()

    with open(DOSSIER_VIDEOS / "ground_truth.csv", newline="", encoding="utf-8") as fichier:
        lecteur = csv.DictReader(fichier)
        if lecteur.fieldnames != COLONNES:
            print(f"En-tete incorrect : {lecteur.fieldnames}")
            return 1

        for numero, ligne in enumerate(lecteur, start=2):
            video = (ligne["video"] or "").strip()
            if not video:
                erreurs.append(f"ligne {numero} : ligne vide")
                continue
            if video in lignes_vues:
                erreurs.append(f"ligne {numero} : doublon {video}")
            lignes_vues.add(video)

            chemin = DOSSIER_VIDEOS / video
            if not chemin.exists():
                erreurs.append(f"ligne {numero} : fichier introuvable {video}")
                continue

            categorie = ligne["categorie"]
            if categorie not in CATEGORIES:
                erreurs.append(f"ligne {numero} : categorie invalide '{categorie}'")
            elif video.split("/")[0] != categorie:
                erreurs.append(f"ligne {numero} : categorie differente du dossier ({video})")

            attendu = "0" if categorie == "negative" else "1"
            if ligne["danger_present"] != attendu:
                erreurs.append(f"ligne {numero} : danger_present devrait valoir {attendu}")

            debut = ligne["debut_s"].strip()
            if categorie == "negative":
                if debut:
                    erreurs.append(f"ligne {numero} : debut_s doit etre vide pour negative")
            else:
                try:
                    valeur = float(debut)
                    duree = duree_video(chemin)
                    if not 0 <= valeur < duree:
                        erreurs.append(f"ligne {numero} : debut_s {valeur} hors de la video ({duree:.1f} s)")
                except ValueError:
                    erreurs.append(f"ligne {numero} : debut_s invalide '{debut}'")

            if not ligne["source"].strip():
                erreurs.append(f"ligne {numero} : source manquante")

    sur_disque = {
        str(p.relative_to(DOSSIER_VIDEOS)).replace("\\", "/")
        for p in DOSSIER_VIDEOS.glob("*/*.mp4")
    }
    for video in sorted(sur_disque - lignes_vues):
        erreurs.append(f"video absente du CSV : {video}")

    if erreurs:
        print("\n".join(erreurs))
        print(f"\n{len(erreurs)} probleme(s).")
        return 1

    print(f"OK : {len(lignes_vues)} videos, CSV coherent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())