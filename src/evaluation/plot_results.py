"""Genere les graphiques d'evaluation a partir du cache YOLO.

Usage : python -m src.evaluation.plot_results [--afficher]
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.common.config import RACINE, charger_config
from src.pipeline.detector import Detection
from src.pipeline.temporal_filter import FiltreTemporel

DOSSIER_VIDEOS = RACINE / "data" / "videos"
DOSSIER_SORTIE = RACINE / "docs" / "figures"
DOSSIER_CACHE = RACINE / "evidence" / "eval_cache"
SEUILS_CONFIANCE = [0.30, 0.40, 0.50, 0.60, 0.70]


def lire_arguments():
    parseur = argparse.ArgumentParser(description="Graphiques d'evaluation FireGuard")
    parseur.add_argument(
        "--afficher",
        action="store_true",
        help="ouvrir les fenetres matplotlib apres sauvegarde",
    )
    return parseur.parse_args()


def lire_verite_terrain() -> list[dict]:
    with open(DOSSIER_VIDEOS / "ground_truth.csv", newline="", encoding="utf-8") as fichier:
        return list(csv.DictReader(fichier))


def charger_cache(lignes: list[dict], config) -> dict:
    """Charge les detections en cache (creees par evaluate_events.py)."""
    modele = config.chemin_modele
    cle = f"{modele.stem}_{modele.stat().st_size}_{config.seuil_confiance}"
    dossier = DOSSIER_CACHE / cle
    if not dossier.exists():
        raise SystemExit(
            f"Cache introuvable : {dossier}\n"
            "Lance d'abord : python -m src.evaluation.evaluate_events"
        )

    donnees = {}
    for ligne in lignes:
        video = ligne["video"]
        fichier = dossier / (video.replace("/", "__") + ".json")
        if not fichier.exists():
            raise SystemExit(f"Fichier de cache manquant : {fichier}")
        brut = json.loads(fichier.read_text(encoding="utf-8"))
        images = [
            [Detection(classe, conf, (0, 0, 0, 0)) for classe, conf in dets]
            for dets in brut["images"]
        ]
        fps = brut["fps"]
        donnees[video] = (fps, images, len(images) / fps)
    return donnees


def evaluer_configuration(
    lignes: list[dict],
    donnees: dict,
    taille_fenetre: int,
    min_positives: int,
    cooldown: float,
    seuil_confiance: float = 0.0,
) -> tuple[int, int, int, float]:
    """Renvoie (detectees, total_danger, fausses_alertes, duree_heures)."""
    detectees = 0
    total_danger = 0
    fausses = 0
    duree_totale_s = 0.0

    for ligne in lignes:
        fps, images, duree_s = donnees[ligne["video"]]
        duree_totale_s += duree_s
        filtre = FiltreTemporel(taille_fenetre, min_positives, cooldown)
        instants = []
        for numero, detections in enumerate(images):
            if seuil_confiance > 0:
                detections = [d for d in detections if d.confiance >= seuil_confiance]
            if filtre.mettre_a_jour(detections, numero / fps) is not None:
                instants.append(round(numero / fps, 2))

        if ligne["danger_present"] == "1":
            total_danger += 1
            debut = float(ligne["debut_s"])
            if any(t >= debut for t in instants):
                detectees += 1
            fausses += sum(1 for t in instants if t < debut)
        else:
            fausses += len(instants)

    return detectees, total_danger, fausses, duree_totale_s / 3600.0


def tracer_comparaison_filtre(lignes: list[dict], donnees: dict, config, sortie: Path):
    """Compare sans filtre (1/1) vs avec filtre (N/M), avec et sans cooldown."""
    sans_cd = evaluer_configuration(lignes, donnees, 1, 1, config.cooldown_secondes)
    avec_cd = evaluer_configuration(
        lignes, donnees, config.taille_fenetre, config.min_positives, config.cooldown_secondes
    )
    sans_brut = evaluer_configuration(lignes, donnees, 1, 1, 0.0)
    avec_brut = evaluer_configuration(
        lignes, donnees, config.taille_fenetre, config.min_positives, 0.0
    )

    modes = ["Sans filtre\n(1/1)", f"Avec filtre\n({config.min_positives}/{config.taille_fenetre})"]
    couleurs = ["#d9534f", "#2e8b57"]
    duree_min = sans_cd[3] * 60.0
    reduction = (
        100.0 * (sans_brut[2] - avec_brut[2]) / sans_brut[2] if sans_brut[2] else 0.0
    )

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    fig.suptitle(
        f"FireGuard — Impact du filtre temporel ({len(lignes)} vidéos, {duree_min:.2f} min)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    # Panneau 1 : rappel
    rappels = [100.0 * sans_cd[0] / sans_cd[1], 100.0 * avec_cd[0] / avec_cd[1]]
    barres = axes[0].bar(modes, rappels, color=couleurs, width=0.55)
    axes[0].set_ylim(0, 118)
    axes[0].set_ylabel("Rappel (%)")
    axes[0].set_title(f"Vidéos danger détectées\n(cooldown = {config.cooldown_secondes:.0f} s)")
    for barre, res, r in zip(barres, (sans_cd, avec_cd), rappels):
        axes[0].text(
            barre.get_x() + barre.get_width() / 2,
            barre.get_height() + 2,
            f"{res[0]}/{res[1]}\n({r:.1f} %)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    # Panneau 2 : fausses alertes avec cooldown
    fa_cd = [sans_cd[2], avec_cd[2]]
    barres = axes[1].bar(modes, fa_cd, color=couleurs, width=0.55)
    axes[1].set_ylim(0, max(fa_cd) * 1.35 + 1)
    axes[1].set_ylabel("Nombre de fausses alertes")
    axes[1].set_title(f"Fausses alertes totales\n(cooldown = {config.cooldown_secondes:.0f} s)")
    for barre, res in zip(barres, (sans_cd, avec_cd)):
        taux = res[2] / res[3] if res[3] else 0.0
        axes[1].text(
            barre.get_x() + barre.get_width() / 2,
            barre.get_height() + max(fa_cd) * 0.03,
            f"{res[2]}\n({taux:.1f}/h)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    # Panneau 3 : fausses alertes brutes sans cooldown
    fa_brut = [sans_brut[2], avec_brut[2]]
    barres = axes[2].bar(modes, fa_brut, color=couleurs, width=0.55)
    axes[2].set_ylim(0, max(fa_brut) * 1.24 + 1)
    axes[2].set_ylabel("Alertes déclenchées (brutes)")
    axes[2].set_title(f"Fausses alertes brutes\n(sans cooldown, −{reduction:.1f} %)")
    for barre, res in zip(barres, (sans_brut, avec_brut)):
        taux = res[2] / res[3] if res[3] else 0.0
        axes[2].text(
            barre.get_x() + barre.get_width() / 2,
            barre.get_height() + max(fa_brut) * 0.025,
            f"{res[2]}\n({taux:.0f}/h)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(sortie, dpi=150, bbox_inches="tight")
    return fig


def tracer_sensibilite_et_pieges(lignes: list[dict], donnees: dict, config, sortie: Path):
    """Trace le balayage de CONF_THRESHOLD et le taux de detection sur negative/."""
    seuils = [s for s in SEUILS_CONFIANCE if s >= config.seuil_confiance]
    detectees_liste, fausses_liste, total_danger = [], [], 0

    for seuil in seuils:
        det, total_danger, fa, _ = evaluer_configuration(
            lignes,
            donnees,
            config.taille_fenetre,
            config.min_positives,
            config.cooldown_secondes,
            seuil_confiance=seuil,
        )
        detectees_liste.append(det)
        fausses_liste.append(fa)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.0, 1.35]}
    )
    fig.suptitle(
        "FireGuard — Analyse des seuils et des vidéos pièges (negative/)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    x = np.arange(len(seuils))
    ax1_d = ax1.twinx()
    ax1_d.spines["top"].set_visible(False)
    l1 = ax1.plot(
        x,
        detectees_liste,
        "o-",
        color="#2e8b57",
        linewidth=2.2,
        label=f"Vidéos danger détectées (/{total_danger})",
    )
    l2 = ax1_d.plot(
        x,
        fausses_liste,
        "s--",
        color="#d9534f",
        linewidth=2.2,
        label=f"Fausses alertes (sur {len(lignes)} vidéos)",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{s:.2f}" for s in seuils])
    ax1.set_xlabel(f"Seuil CONF_THRESHOLD (filtre {config.min_positives}/{config.taille_fenetre})")
    ax1.set_ylabel(f"Vidéos détectées (/{total_danger})", color="#2e8b57")
    ax1_d.set_ylabel("Fausses alertes", color="#d9534f")
    ax1.set_ylim(max(0, min(detectees_liste) - 2), total_danger + 1)
    ax1_d.set_ylim(0, max(fausses_liste) + 1.5)
    ax1.set_title("Compromis rappel / fausses alertes\nselon CONF_THRESHOLD")

    for xi, dv, fv in zip(x, detectees_liste, fausses_liste):
        decalage_d = (0, -14) if dv <= min(detectees_liste) else (0, 7)
        ax1.annotate(
            f"{dv}/{total_danger}",
            (xi, dv),
            textcoords="offset points",
            xytext=decalage_d,
            ha="center",
            color="#2e8b57",
            fontsize=8.5,
            fontweight="bold",
        )
        ax1_d.annotate(
            f"{fv} FA",
            (xi, fv),
            textcoords="offset points",
            xytext=(0, -14),
            ha="center",
            color="#d9534f",
            fontsize=8.5,
            fontweight="bold",
        )

    courbes = l1 + l2
    ax1.legend(courbes, [c.get_label() for c in courbes], loc="lower left", fontsize=8.5)

    # Panneau droit : % d'images positives par video negative
    negatives = [l for l in lignes if l["danger_present"] == "0"]
    noms, pourcentages, couleurs = [], [], []
    for ligne in negatives:
        _, images, _ = donnees[ligne["video"]]
        pct = 100.0 * sum(1 for dets in images if dets) / len(images) if images else 0.0
        nom = (
            Path(ligne["video"]).stem.replace("negative_", "").replace("_", " ")
        )
        noms.append(nom)
        pourcentages.append(pct)
        couleurs.append("#d9534f" if pct > 0 else "#2e8b57")

    ordre = np.argsort(pourcentages)
    noms = [noms[i] for i in ordre]
    pourcentages = [pourcentages[i] for i in ordre]
    couleurs = [couleurs[i] for i in ordre]

    y = np.arange(len(noms))
    barres = ax2.barh(y, pourcentages, color=couleurs, height=0.65)
    ax2.set_yticks(y)
    ax2.set_yticklabels(noms, fontsize=9)
    ax2.set_xlim(0, 118)
    ax2.set_xlabel(f"Images avec détection ≥ {config.seuil_confiance:.2f} (%)")
    ax2.set_title(f"Détections sur les {len(negatives)} vidéos pièges (negative/)")
    for barre, pct in zip(barres, pourcentages):
        texte = f"{pct:.1f} %" if pct > 0 else "0 % (rejetée)"
        ax2.text(
            barre.get_width() + 1.5,
            barre.get_y() + barre.get_height() / 2,
            texte,
            va="center",
            fontsize=8.5,
            fontweight="bold" if pct == 0 else "normal",
        )

    fig.tight_layout()
    fig.savefig(sortie, dpi=150, bbox_inches="tight")
    return fig


def main():
    args = lire_arguments()
    config = charger_config()
    lignes = lire_verite_terrain()
    donnees = charger_cache(lignes, config)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
    chemin_1 = DOSSIER_SORTIE / "p4_eval_comparaison_filtre.png"
    chemin_2 = DOSSIER_SORTIE / "p4_eval_sensibilite_faux_positifs.png"

    fig1 = tracer_comparaison_filtre(lignes, donnees, config, chemin_1)
    fig2 = tracer_sensibilite_et_pieges(lignes, donnees, config, chemin_2)

    print(f"Graphiques generes :\n- {chemin_1}\n- {chemin_2}")
    if args.afficher:
        plt.show()
    else:
        plt.close(fig1)
        plt.close(fig2)


if __name__ == "__main__":
    main()
