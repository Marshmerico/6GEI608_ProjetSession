"""
Renomme les extraits téléchargés « <track_id>.mp3 » en « Artiste - Titre.mp3 », pour les
reconnaître (par exemple dans la démo). Le log de collecte est mis à jour avec les nouveaux noms.

    python renommer_extraits.py                                   # log des tests manuels
    python renommer_extraits.py --log Data/autre_log.csv

À NE PAS utiliser sur Data/collecte_log.csv : le jeu d'entraînement et la démo
s'attendent à des fichiers nommés par track_id.
"""

import argparse
import csv
import os
import re

INTERDITS = r'[\\/:*?"<>|]'           # caractères interdits dans un nom de fichier Windows


def nom_fichier(artistes, titre):
    artiste = artistes.split(";")[0].strip()
    nom = f"{artiste} - {titre}"
    nom = re.sub(INTERDITS, "", nom)
    nom = re.sub(r"\s+", " ", nom).strip(" .")
    return nom[:120] + ".mp3"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", default="Data/collecte_tests_log.csv")
    args = p.parse_args()
    if os.path.normpath(args.log) == os.path.normpath("Data/collecte_log.csv"):
        raise SystemExit("Refusé : le log principal doit garder des fichiers nommés par track_id.")

    with open(args.log, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        champs, lignes = reader.fieldnames, list(reader)

    renommes = 0
    for row in lignes:
        if row["statut"] != "ok" or not row["fichier"]:
            continue
        ancien = os.path.normpath(row["fichier"].replace("\\", "/"))
        nouveau = os.path.join(os.path.dirname(ancien), nom_fichier(row["artist"], row["title"]))
        if ancien == nouveau or not os.path.exists(ancien):
            continue                                   # déjà renommé
        base, n = nouveau[:-4], 2
        while os.path.exists(nouveau):                 # deux chansons au même nom
            nouveau, n = f"{base} ({n}).mp3", n + 1
        os.replace(ancien, nouveau)
        row["fichier"] = nouveau
        renommes += 1
        print(f"{os.path.basename(ancien)}  ->  {os.path.basename(nouveau)}")

    with open(args.log, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=champs)
        w.writeheader()
        w.writerows(lignes)
    print(f"\n{renommes} fichier(s) renommé(s) ; log mis à jour : {args.log}")


if __name__ == "__main__":
    main()
