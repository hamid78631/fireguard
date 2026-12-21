"""Evaluation par evenement (contrat 8.7) : avec et sans filtre temporel.

Usage : python -m src.evaluation.evaluate_events [--cooldown S] [--nom TEXTE] [--sans-cache]
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

import cv2

from src.common.config import RACINE, charger_config
from src.pipeline.detector import Detecteur, Detection
from src.pipeline.temporal_filter import FiltreTemporel

DOSSIER_VIDEOS = RACINE / "data" / "videos"
DOSSIER_SORTIE = RACINE / "docs" / "figures"
DOSSIER_CACHE = RACINE / "evidence" / "eval_cache"  # ignore par Git


def lire_arguments():
    parseur = argparse.ArgumentParser(description="Evaluation par evenement de FireGuard")
    parseur.add_argument("--cooldown", type=float, help="cooldown en secondes (defaut : COOLDOWN_SECONDS du .env)")
    parseur.add_argument("--nom", help="ne traiter que les videos dont le chemin contient ce texte")
    parseur.add_argument("--sans-cache", action="store_true", help="refaire la detection meme si un cache existe")
    return parseur.parse_args()


def lire_verite_terrain() -> list[dict]:
    with open(DOSSIER_VIDEOS / "ground_truth.csv", newline="", encoding="utf-8") as fichier:
        return list(csv.DictReader(fichier))


def detecter_video(detecteur: Detecteur, chemin: Path):
    """Passe le modele sur toutes les images. Renvoie (fps, liste de detections par image)."""
    capture = cv2.VideoCapture(str(chemin))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    par_image = []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        par_image.append(detecteur.detecter(image))
    capture.release()
    return fps, par_image


def detections_de(video: str, detecteur: Detecteur, config, sans_cache: bool):
    """La detection est la partie lente : on la garde en cache pour pouvoir
    rejouer les filtres avec d'autres reglages sans tout recalculer."""
    modele = config.chemin_modele
    cle = f"{modele.stem}_{modele.stat().st_size}_{config.seuil_confiance}"
    fichier = DOSSIER_CACHE / cle / (video.replace("/", "__") + ".json")

    if fichier.exists() and not sans_cache:
        donnees = json.loads(fichier.read_text(encoding="utf-8"))
        images = [[Detection(c, conf, (0, 0, 0, 0)) for c, conf in dets] for dets in donnees["images"]]
        return donnees["fps"], images

    fps, par_image = detecter_video(detecteur, DOSSIER_VIDEOS / video)
    fichier.parent.mkdir(parents=True, exist_ok=True)
    serialisable = [[(d.classe, d.confiance) for d in dets] for dets in par_image]
    fichier.write_text(json.dumps({"fps": fps, "images": serialisable}), encoding="utf-8")
    return fps, par_image


def rejouer(par_image, fps: float, filtre: FiltreTemporel) -> list[float]:
    """Rejoue la video dans le filtre. Meme temps que run.py : numero_image / fps."""
    instants = []
    for numero, detections in enumerate(par_image):
        instant = numero / fps
        if filtre.mettre_a_jour(detections, instant) is not None:
            instants.append(round(instant, 2))
    return instants


def evaluer(ligne: dict, instants: list[float], duree_s: float, mode: str) -> dict:
    danger = ligne["danger_present"] == "1"
    if danger:
        debut = float(ligne["debut_s"])
        vraies = [t for t in instants if t >= debut]
        fausses = [t for t in instants if t < debut]
        delai = round(vraies[0] - debut, 2) if vraies else None
    else:
        vraies, fausses, delai = [], list(instants), None
    return {
        "video": ligne["video"],
        "categorie": ligne["categorie"],
        "mode": mode,
        "danger": danger,
        "duree_s": round(duree_s, 1),
        "alertes_s": " ".join(str(t) for t in instants),
        "nb_vraies": len(vraies),
        "nb_fausses": len(fausses),
        "delai_s": delai,
    }


def resumer(resultats: list[dict]) -> dict:
    danger = [r for r in resultats if r["danger"]]
    detectees = [r for r in danger if r["delai_s"] is not None]
    delais = [r["delai_s"] for r in detectees]
    heures = sum(r["duree_s"] for r in resultats) / 3600
    fausses = sum(r["nb_fausses"] for r in resultats)
    return {
        "videos": len(resultats),
        "duree_h": round(heures, 3),
        "videos_danger": len(danger),
        "detectees": len(detectees),
        "manquees": len(danger) - len(detectees),
        "rappel": round(len(detectees) / len(danger), 3) if danger else "",
        "fausses_alertes": fausses,
        "fausses_par_heure": round(fausses / heures, 2) if heures else "",
        "delai_moyen_s": round(statistics.mean(delais), 2) if delais else "",
        "delai_median_s": round(statistics.median(delais), 2) if delais else "",
    }


def main():
    args = lire_arguments()
    config = charger_config()
    cooldown = config.cooldown_secondes if args.cooldown is None else args.cooldown

    if not config.chemin_modele.exists():
        raise SystemExit(f"Modele introuvable : {config.chemin_modele}")
    if config.chemin_modele.name != "fireguard_best.pt":
        print(f"ATTENTION : modele '{config.chemin_modele.name}' (pas fireguard_best.pt) : "
              "resultats NON valides pour le rapport.\n")

    lignes = lire_verite_terrain()
    if args.nom:
        lignes = [l for l in lignes if args.nom in l["video"]]
    if not lignes:
        raise SystemExit("Aucune video a evaluer.")

    print(f"Modele : {config.chemin_modele.name} | seuil {config.seuil_confiance} | "
          f"filtre {config.min_positives}/{config.taille_fenetre} | cooldown {cooldown} s\n")

    modes = {
        "avec_filtre": lambda: FiltreTemporel(config.taille_fenetre, config.min_positives, cooldown),
        "sans_filtre": lambda: FiltreTemporel(1, 1, cooldown),
    }

    detecteur = Detecteur(config.chemin_modele, config.seuil_confiance)
    detail = []
    for i, ligne in enumerate(lignes, start=1):
        print(f"[{i}/{len(lignes)}] {ligne['video']}", flush=True)
        fps, par_image = detections_de(ligne["video"], detecteur, config, args.sans_cache)
        duree_s = len(par_image) / fps
        for mode, creer_filtre in modes.items():
            instants = rejouer(par_image, fps, creer_filtre())
            detail.append(evaluer(ligne, instants, duree_s, mode))

    resume = []
    for mode in modes:
        du_mode = [r for r in detail if r["mode"] == mode]
        groupes = {"toutes": du_mode}
        for categorie in ("fire", "smoke", "negative"):
            groupes[categorie] = [r for r in du_mode if r["categorie"] == categorie]
        for groupe, resultats in groupes.items():
            if resultats:
                resume.append({"mode": mode, "groupe": groupe, **resumer(resultats)})

    DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
    colonnes_detail = ["video", "categorie", "mode", "duree_s", "alertes_s", "nb_vraies", "nb_fausses", "delai_s"]
    with open(DOSSIER_SORTIE / "eval_detail.csv", "w", newline="", encoding="utf-8") as f:
        ecrivain = csv.DictWriter(f, fieldnames=colonnes_detail, extrasaction="ignore")
        ecrivain.writeheader()
        ecrivain.writerows(detail)
    with open(DOSSIER_SORTIE / "eval_resume.csv", "w", newline="", encoding="utf-8") as f:
        ecrivain = csv.DictWriter(f, fieldnames=list(resume[0].keys()))
        ecrivain.writeheader()
        ecrivain.writerows(resume)

    print("\n=== RESUME ===")
    for ligne_resume in resume:
        print(ligne_resume)
    print(f"\nFichiers ecrits dans {DOSSIER_SORTIE}")


if __name__ == "__main__":
    main()