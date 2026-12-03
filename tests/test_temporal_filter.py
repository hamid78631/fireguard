"""Tests du filtre temporel."""

import pytest

from src.pipeline.detector import Detection
from src.pipeline.temporal_filter import FiltreTemporel


def feu():
    return [Detection("fire", 0.6, (0, 0, 10, 10))]


def fumee():
    return [Detection("smoke", 0.9, (0, 0, 10, 10))]


def test_aucune_alerte_sans_detection():
    filtre = FiltreTemporel(10, 8, 60)
    for i in range(30):
        assert filtre.mettre_a_jour([], i) is None


def test_detection_isolee_ne_declenche_pas():
    filtre = FiltreTemporel(10, 8, 60)
    assert filtre.mettre_a_jour(feu(), 0) is None
    for i in range(1, 10):
        assert filtre.mettre_a_jour([], i) is None


def test_alerte_quand_le_seuil_est_atteint():
    filtre = FiltreTemporel(10, 8, 60)
    resultats = [filtre.mettre_a_jour(feu(), i) for i in range(8)]
    assert all(r is None for r in resultats[:7])
    assert resultats[7] is not None
    assert resultats[7].frames_confirmed == 8
    assert resultats[7].window_size == 10
    assert resultats[7].classes == ["fire"]


def test_classes_et_confiance_maximale():
    filtre = FiltreTemporel(4, 2, 60)
    filtre.mettre_a_jour(feu(), 0)
    resultat = filtre.mettre_a_jour(fumee(), 1)
    assert resultat.classes == ["fire", "smoke"]
    assert resultat.max_confidence == 0.9


def test_cooldown_bloque_une_deuxieme_alerte():
    filtre = FiltreTemporel(10, 8, 60)
    for i in range(8):
        filtre.mettre_a_jour(feu(), i)  # alerte a l'instant 7
    for i in range(8, 40):
        assert filtre.mettre_a_jour(feu(), i) is None


def test_nouvelle_alerte_apres_le_cooldown():
    filtre = FiltreTemporel(10, 8, 60)
    for i in range(8):
        filtre.mettre_a_jour(feu(), i)  # alerte a l'instant 7
    for i in range(8, 67):
        assert filtre.mettre_a_jour(feu(), i) is None
    assert filtre.mettre_a_jour(feu(), 67) is not None  # 67 - 7 = 60


def test_la_fenetre_oublie_les_anciennes_positives():
    filtre = FiltreTemporel(10, 8, 0)
    for i in range(5):
        filtre.mettre_a_jour(feu(), i)
    for i in range(5, 15):
        assert filtre.mettre_a_jour([], i) is None
    for i in range(15, 22):  # 7 positives seulement
        assert filtre.mettre_a_jour(feu(), i) is None
    assert filtre.mettre_a_jour(feu(), 22) is not None  # la 8e


def test_mode_sans_filtre_alerte_des_la_premiere_image():
    filtre = FiltreTemporel(1, 1, 60)
    assert filtre.mettre_a_jour(feu(), 0) is not None


def test_parametres_invalides():
    with pytest.raises(ValueError):
        FiltreTemporel(5, 8, 60)