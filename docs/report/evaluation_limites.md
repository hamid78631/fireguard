# Évaluation et limites (P4)

> ⚠️ **Avertissement obligatoire.** FireGuard est un **prototype pédagogique**. Il **ne remplace en aucun cas** un système de détection incendie certifié (détecteurs de fumée, alarmes conformes aux normes).

---

## 1. Évaluation

### 1.1 Protocole et corpus de test

L'évaluation a été réalisée avec le modèle de référence `models/fireguard_best.pt` (`fireguard_v1_yolo11n_e30.pt`, YOLO11n entraîné sur D-Fire pli 1) via le script `src/evaluation/evaluate_events.py`, selon les définitions du contrat §8.7 du `README.md`.

- **Corpus (`data/videos/ground_truth.csv`)** : **25 vidéos** (durée totale : **784,9 s**, soit **13,08 min / 0,218 h**), toutes d'une durée ≥ 10 s et redimensionnées à **1280×720 maximum** pour homogénéiser l'inférence CPU :
  - **`fire/` (10 vidéos, 0,092 h)** : cuisine, forêt, voiture, feu de camp, végétation, bois, explosion, jet de flamme de brûleur (`fire_08_electrical.mp4`), incendie avec fumée montante (`fire_09_fumee_montante.mp4`), flammes.
  - **`smoke/` (5 vidéos, 0,051 h)** : bâtiment, intérieur, forêt, braises, fumée lointaine.
  - **`negative/` (10 vidéos pièges, 0,075 h)** : bougie, coucher de soleil, phares de nuit, brouillard, vapeur de cuisson, lumières orange en ville, vapeur de casserole, ciel rouge, feux de circulation de nuit, lampes chaudes.
- **Vérification de la vérité terrain** : `src/evaluation/verifier_ground_truth.py` valide la cohérence de l'en-tête, des chemins, des catégories, de `danger_present`, de `debut_s` et de l'absence de doublons (`OK : 25 videos, CSV coherent.`).
- **Remarque sur `debut_s`** : la vérification visuelle image par image montre que le danger est visible dès `0,0 s` sur 14 vidéos positives et à **`0,6 s`** sur `fire/fire_01_cuisine.mp4` (scène sombre avant `0,4 s`, première flamme à `0,6 s`).
- **Paramètres de référence testés** : `CONF_THRESHOLD = 0.30`, `WINDOW_SIZE = 10` (`M`), `MIN_POSITIVE = 8` (`N`), `COOLDOWN_SECONDS = 300.0`.
- **Comparaison** :
  - **Avec filtre temporel** (`8/10`) : alerte confirmée si au moins 8 images positives sur les 10 dernières.
  - **Sans filtre temporel** (`1/1`) : alerte dès la première image positive.
- **Fichiers bruts** : `docs/figures/eval_detail.csv` (résultat par vidéo) et `docs/figures/eval_resume.csv` (agrégation par groupe).

---

### 1.2 Résultats comparatifs : avec vs sans filtre temporel

#### Avec `cooldown = 300 s` (configuration du pipeline)

| Mode | Groupe | Vidéos | Danger | Détectées | Manquées | Rappel | Fausses alertes | FA / heure | Délai moyen (s) | Délai médian (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Avec filtre (`8/10`)** | **toutes** | 25 | 15 | **15** | **0** | **1,000** | **5** | **22,93** | 2,81 | **0,23** |
| Avec filtre (`8/10`) | `fire` | 10 | 10 | 10 | 0 | 1,000 | 0 | 0,00 | 0,71 | 0,23 |
| Avec filtre (`8/10`) | `smoke` | 5 | 5 | 5 | 0 | 1,000 | 0 | 0,00 | 7,01 | 0,23 |
| Avec filtre (`8/10`) | `negative` | 10 | 0 | 0 | 0 | — | 5 | 66,67 | — | — |
| **Sans filtre (`1/1`)** | **toutes** | 25 | 15 | **14** | **1** | **0,933** | **6** | **27,52** | 2,59 | **0,00** |
| Sans filtre (`1/1`) | `fire` | 10 | 10 | 9 | 1 | 0,900 | 1 | 10,89 | 0,26 | 0,00 |
| Sans filtre (`1/1`) | `smoke` | 5 | 5 | 5 | 0 | 1,000 | 0 | 0,00 | 6,77 | 0,00 |
| Sans filtre (`1/1`) | `negative` | 10 | 0 | 0 | 0 | — | 5 | 66,67 | — | — |

**Observation clé sur `fire/fire_01_cuisine.mp4`** : en mode **sans filtre (`1/1`)**, deux faux positifs isolés surviennent à `0,48 s` et `0,52 s` (avant `debut_s = 0,6 s`), déclenchant une **fausse alerte** et activant le `cooldown = 300 s`, ce qui masque ensuite la vraie détection du feu. Le **filtre temporel `8/10`** ignore ces deux images isolées, déclenche la vraie alerte à `0,84 s` (**délai : 0,24 s**) et atteint **100 % de rappel**.

#### Avec `cooldown = 10 s` (mesure intermédiaire)

| Mode | Détectées | Rappel | Fausses alertes | FA / heure | Délai moyen (s) | Délai médian (s) |
|---|---:|---:|---:|---:|---:|---:|
| **Avec filtre (`8/10`)** | **15/15** | 1,000 | **14** *(0 `fire`, 14 `negative`)* | **64,20** | **2,81** | 0,23 |
| **Sans filtre (`1/1`)** | 15/15 | 1,000 | **18** *(1 `fire`, 17 `negative`)* | **82,55** | 3,08 | 0,00 |

Avec un cooldown court de `10 s`, le filtre temporel `8/10` réduit déjà les fausses alertes de **22,2 %** (`18 → 14`) et évite le faux positif de `fire_01_cuisine.mp4` qui retarde la vraie alerte.

#### Sans cooldown (`cooldown = 0 s`) — impact brut du filtre temporel

Le `cooldown = 300 s` limite mécaniquement à **1 alerte par vidéo** (car les clips durent entre 12,5 s et 86,4 s). En rejouant les détections en cache **sans cooldown**, on observe l'effet brut du filtre temporel :

| Filtre (`N/M`) | Fausses alertes brutes | FA / heure (brut) | Réduction vs `1/1` |
|---|---:|---:|---:|
| Sans filtre (`1/1`) | 2 638 | 12 099,0 /h | référence |
| **Avec filtre (`8/10`)** | **2 156** | **9 888,3 /h** | **−18,3 %** |
| Avec filtre (`15/20`) | 2 058 | 9 438,9 /h | −22,0 % |
| Avec filtre (`25/30`) | 1 688 | 7 741,9 /h | −36,0 % |

Les baisses les plus nettes avec `8/10` concernent les faux positifs intermittents : `negative_05_vapeur.mp4` (`66 → 23`, **−65,2 %**), `negative_03_phares_nuit.mp4` (`90 → 55`, **−38,9 %**) et `negative_07_cuisine_vapeur.mp4` (`1 057 → 669`, **−36,7 %**).

![Comparaison avec et sans filtre temporel](../figures/p4_eval_comparaison_filtre.png)

---

### 1.3 Sensibilité aux paramètres (`N/M` et `CONF_THRESHOLD`)

Rejeu effectué depuis le cache YOLO (`evidence/eval_cache/`) avec `cooldown = 300 s` :

| Réglage `N/M` (`conf ≥ 0,30`) | Détectées | Fausses alertes | FA / heure | Délai médian | Délai moyen |
|---|---:|---:|---:|---:|---:|
| `1/1` | 14/15 | 6 | 27,52 | 0,00 s | 2,59 s |
| `3/5` | 15/15 | 5 | 22,93 | 0,07 s | 2,53 s |
| `5/10` | 15/15 | 5 | 22,93 | 0,13 s | 2,61 s |
| **`8/10` (retenu)** | **15/15** | **5** | **22,93** | **0,23 s** | **2,81 s** |
| `10/10` | 15/15 | 5 | 22,93 | 0,30 s | 2,90 s |
| `12/15` | 15/15 | 5 | 22,93 | 0,37 s | 2,93 s |
| `15/20` | 15/15 | 5 | 22,93 | 0,47 s | 3,03 s |
| `20/25` | 14/15 | 5 | 22,93 | 0,63 s | 0,96 s |
| `25/30` | 14/15 | 5 | 22,93 | 0,80 s | 1,12 s |

Au-delà de `15/20`, la fenêtre devient trop exigeante pour `smoke/smoke_01_batiment.mp4` (dont les 37 détections sont regroupées à la fin de la vidéo). Le réglage **`N = 8, M = 10`** reste un bon compromis (100 % de rappel, délai médian de 0,23 s, robuste aux détections isolées).

| `CONF_THRESHOLD` (`8/10`, `cooldown = 300 s`) | Détectées | Fausses alertes | FA / heure | Délai médian |
|---|---:|---:|---:|---:|
| **`0,30` (recommandé par P1)** | **15/15** | 5 | 22,93 | 0,23 s |
| `0,40` | **15/15** | **4** | **18,35** | 0,28 s |
| `0,50` | 14/15 | 3 | 13,76 | 0,29 s |
| `0,60` | 14/15 | 3 | 13,76 | 1,10 s |
| `0,70` | 11/15 | 3 | 13,76 | 1,80 s |

![Sensibilité du seuil et faux positifs sur vidéos négatives](../figures/p4_eval_sensibilite_faux_positifs.png)

---

### 1.4 Validation de la chaîne d'alertes (n8n, Telegram, Email, API)

La chaîne complète a été testée avec Docker Compose (`mosquitto`, `api`, `n8n`) et le workflow `n8n/workflows/fireguard_alerts.json` (chemin d'image dynamique `={{ $json.chemin_image }}` et volume `./evidence:/data/evidence:ro`) sur un événement réel issu de `evidence/events.db` (`cam01_20261221T000535`) :

- **Exécution nominale (ID #2, `Succeeded` en 3,42 s)** : réception MQTT → formatage du message français (`Africa/Casablanca`) → lecture de l'image annotée `/data/evidence/cam01_20261221T000535.jpg` → envoi **Telegram (photo + texte)** et **Email (pièce jointe)** → callback `POST http://api:8000/events/cam01_20261221T000535/notified` (`200 OK`, champ `notified` passé à **`1`**).
- **Anti-spam (ID #3, `Succeeded` en 32 ms)** : un second événement identique pour `cam01` dans les 5 minutes est bloqué au nœud `Anti-spam` (aucun second envoi Telegram, Email ou appel HTTP).

| Exécution n8n nominale | Anti-spam actif |
|---|---|
| ![Exécution n8n réussie](../figures/p4_n8n_execution.png) | ![Anti-spam n8n](../figures/p4_n8n_antispam.png) |

| Alerte Telegram reçue | Email d'alerte reçu |
|---|---|
| ![Alerte Telegram](../figures/p4_telegram_alerte.png) | ![Email d'alerte](../figures/p4_email_alerte.png) |

---

## 2. Limites

### 2.1 Faux positifs persistants sur les vidéos pièges

Sur les **10 vidéos `negative/`**, **5 sont parfaitement rejetées** (**0 %** d'images détectées) : `negative_02_coucher_soleil.mp4`, `negative_04_brouillard.mp4`, `negative_06_lumieres_orange.mp4`, `negative_08_ciel_rouge.mp4` et `negative_10_lampe_chaude.mp4`.

Les **5 autres vidéos** provoquent des détections persistantes que le filtre temporel ne peut pas supprimer seul :

| Vidéo piège | Images positives | Classes (nb boîtes) | Confiance max | Cause probable |
|---|---:|---|---:|---|
| `negative_01_bougie.mp4` | 1 006 / 1 006 (100,0 %) | `fire` (1 866), `smoke` (5) | 0,80 | Vraie flamme de bougie (absence de contexte taille/danger) |
| `negative_09_feux_circulation.mp4` | 417 / 417 (100,0 %) | `fire` (878) | 0,81 | Point lumineux rouge intense la nuit |
| `negative_07_cuisine_vapeur.mp4` | 1 057 / 2 160 (48,9 %) | `smoke` (1 106), `fire` (8) | 0,79 | Panache de vapeur très proche visuellement de la fumée |
| `negative_03_phares_nuit.mp4` | 90 / 357 (25,2 %) | `fire` (102), `smoke` (14) | 0,63 | Halos lumineux de phares sur route nocturne |
| `negative_05_vapeur.mp4` | 66 / 355 (18,6 %) | `smoke` (66) | 0,60 | Vapeur de cuisson en gros plan |

### 2.2 Limites du modèle v1 et cas particuliers observés

- **Confusion fumée / feu sur flamme bleue** : `fire/fire_08_electrical.mp4` (qui montre visuellement un jet de flamme de brûleur de montgolfière) est détectée majoritairement en **`smoke`** (203 boîtes) plutôt qu'en **`fire`** (84 boîtes), comme visible sur la capture Telegram (`smoke 0.40`).
- **Détection tardive sur fumée lointaine/contrastée** : `smoke/smoke_01_batiment.mp4` n'est détectée que sur **37 / 866 images** (4,3 %), toutes regroupées en fin de clip (première détection à `33,87 s`, alerte confirmée à `34,16 s`).
- **Performances par classe et changement de domaine** : comme documenté par P1 (§6.5 du `README.md`), la fumée (`mAP50 = 0,803`) est mieux détectée que le feu (`mAP50 = 0,680`). Le modèle ayant surtout été entraîné sur des incendies extérieurs de grande ampleur, il généralise moins bien aux petits foyers contrôlés ou aux images filmées sur un écran.
- **Durée limitée du corpus** : les 25 vidéos totalisent **13,08 minutes** (`0,218 h`), ce qui rend l'extrapolation « par heure » sensible à une seule fausse alerte (+4,6 FA/h). Un test sur plusieurs heures de vidéos continues de vidéosurveillance serait nécessaire pour une estimation industrielle.
- **Usage exclusivement pédagogique** : FireGuard ne dispose d'aucune certification incendie, ne mesure ni température ni gaz (CO, fumée réelle) et dépend d'une caméra, d'une alimentation et d'un réseau fonctionnels.

---

## 3. Crédits et sources

- **Dataset d'entraînement D-Fire** : https://github.com/gaiasd/DFireDataset (citer l'article de référence indiqué dans le README officiel du dépôt).
- **Sources des images `PublicDataset` intégrées dans D-Fire** : **HPWREN** (UC San Diego), **Center for Wildfire Research** (FESB, Université de Split) et **FireNet** (Jadon et al., 2019).
- **Vidéos de test (`data/videos/ground_truth.csv`)** : **Pexels** (24 vidéos) et **Pixabay** (`fire/fire_03_voiture.mp4`).
- **Framework de détection** : **Ultralytics YOLO** (https://docs.ultralytics.com).
