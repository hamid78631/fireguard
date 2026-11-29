from pathlib import Path 

DATASET = Path("data/dfire/D-Fire")
FOLDS = Path("data/dfire/5-fold cross validation")
TOTAL_ATTENDU = 17221


def ecrire_liste(fichier_noms , sortie):
    #Récupérer les noms des fichiers du fichier texte
    noms = [n.strip() for n in fichier_noms.read_text().splitlines() if n.strip()]

    #Vérifier s'il y a des manquants
    manquants = [n for n in noms if not (DATASET / "train" / "images"/ n ).exists()]
    if manquants : 
        raise FileNotFoundError(f"{len(manquants)} images introuvables , ex : {manquants[:3]}")


    #CONSTRUIRE LES CHEMINS POUR YOLO 
    lignes = [f"./train/images/{n}" for n in noms]
    sortie.write_text("\n".join(lignes) + "\n")
    print(f"{sortie.name} : {len(lignes)} images")
    return set(noms)


def main():
    train = ecrire_liste(FOLDS / "dfire_train1.txt" , DATASET/ "train_fold1.txt")
    val = ecrire_liste(FOLDS / "dfire_valid1.txt", DATASET / "val_fold1.txt")

    communs = train & val 
    print(f"Images en commun entre train et val : {len(communs)} (attendu : 0)")
    print(f"Total : {len(train) + len(val)} (attendu : {TOTAL_ATTENDU})")


if __name__ == "__main__":
    main()