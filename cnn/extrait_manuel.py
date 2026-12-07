"""
Téléchargement manuel d'un extrait Deezer quand la recherche automatique (collecte_deezer.py)
l'a rejeté : on choisit soi-même la requête et, au besoin, un mot que le titre doit contenir.
Le log de collecte est mis à jour pour que evaluer_tests.py et la démo trouvent le fichier.

    python extrait_manuel.py 2tH28YyKYOldxhuBHoI79M "Grover Washington Just the Two of Us"
    python extrait_manuel.py 7zo05whm8LBnnt1dG979ov "Mozart German Dances K. 571" --contient 571
"""

import argparse
import json
import os
import urllib.parse

import pandas as pd

from collecte_deezer import download, http_get

INTERDITS = '\\/:*?"<>|'


def main():
    p = argparse.ArgumentParser()
    p.add_argument("track_id")
    p.add_argument("requete")
    p.add_argument("--contient", default="", help="texte que le titre Deezer doit contenir")
    p.add_argument("--log", default="Data/collecte_tests10_log.csv")
    p.add_argument("--liste", default="Data/tests_10.csv")
    p.add_argument("--out-dir", default="Data/audio_tests")
    args = p.parse_args()

    chanson = pd.read_csv(args.liste).set_index("track_id").loc[args.track_id]
    url = "https://api.deezer.com/search?q=" + urllib.parse.quote(args.requete)
    resultats = json.loads(http_get(url, timeout=10))["data"]
    for i, r in enumerate(resultats[:8]):
        print(f"  {i + 1}. {r['artist']['name']} - {r['title']} ({r['duration']} s)")
    choix = [r for r in resultats if args.contient.lower() in r["title"].lower() and r.get("preview")]
    if not choix:
        raise SystemExit("Aucun résultat retenu : changer la requête ou --contient.")
    r = choix[0]

    artiste = chanson["artists"].split(";")[0].strip()
    nom = "".join(c for c in f"{artiste} - {chanson['track_name']}" if c not in INTERDITS)[:120]
    chemin = os.path.join(args.out_dir, chanson["track_genre"], nom + ".mp3")
    download(r["preview"], chemin)
    print(f"-> retenu : {r['artist']['name']} - {r['title']}\n-> {chemin}")

    log = pd.read_csv(args.log, dtype=str, keep_default_na=False)
    ligne = {"track_id": args.track_id, "artist": artiste, "title": chanson["track_name"],
             "genre": chanson["track_genre"], "statut": "ok", "deezer_id": str(r["id"]),
             "deezer_artist": r["artist"]["name"], "deezer_title": r["title"], "score": "manuel",
             "fichier": chemin, "raison": ""}
    log = log[log["track_id"] != args.track_id]
    pd.concat([log, pd.DataFrame([ligne])]).to_csv(args.log, index=False)
    print(f"-> log mis à jour : {args.log}")


if __name__ == "__main__":
    main()
