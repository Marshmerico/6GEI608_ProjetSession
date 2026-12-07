"""
Jeu de données v4 : la liste nettoyée de Thomas (data/playlist_2_curated_v4.csv, 4 000 chansons,
400 par genre) remplace nos listes précédentes, qui contenaient des chansons mal étiquetées.

    python donnees_v4.py preparer   # Data/chansons_v4.csv + log de collecte prérempli
    python collecte_deezer.py --input Data/chansons_v4.csv --log Data/collecte_v4_log.csv
    python donnees_v4.py split      # Data/split_deezer_v4.csv

preparer : retire les doublons et les chansons/artistes des tests manuels (ils restent jamais vus),
           puis reprend dans le log v4 les extraits déjà téléchargés (pas de nouveau téléchargement).
split    : 80 / 10 / 10 par artiste. Les artistes déjà vus gardent leur ensemble : ceux de
           l'ancien entraînement restent en entraînement, ceux de l'ancienne validation et de l'ancien test
           y restent. Ainsi aucun ancien modèle n'a vu d'artiste du nouveau test, et on peut comparer
           anciens et nouveaux modèles sur le même test. Les nouveaux artistes complètent la validation
           et le test jusqu'à 10 % de chaque genre. Un même extrait Deezer n'est gardé qu'une fois.
"""

import argparse
import csv
import os

import numpy as np
import pandas as pd

SOURCE = "../data/playlist_2_curated_v4.csv"
MANUELS = ["../data/manual_testing_samples.csv", "../data/manual_testing_samples_v2.csv"]
ANCIENS_LOGS = ["Data/collecte_log.csv", "Data/collecte_supplementaires_log.csv"]
ANCIENS_SPLITS = ["Data/split_deezer.csv", "Data/split_deezer_plus.csv"]
CHANSONS = "Data/chansons_v4.csv"
LOG = "Data/collecte_v4_log.csv"
SPLIT = "Data/split_deezer_v4.csv"
PART_TEST = PART_VAL = 0.10


def premier_artiste(s):
    return s.fillna("").astype(str).str.split(";").str[0].str.strip()


def lire_liste(path):
    df = pd.read_csv(path)
    return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])


def preparer():
    d = lire_liste(SOURCE)
    n0 = len(d)
    d["a1"] = premier_artiste(d["artists"])
    d = d.drop_duplicates("track_id")
    d = d[~d.assign(t=d["track_name"].str.lower().str.strip()).duplicated(["a1", "t"])]
    manuels = pd.concat([lire_liste(m) for m in MANUELS if os.path.exists(m)], ignore_index=True)
    exclus = d["track_id"].isin(manuels["track_id"]) | d["a1"].isin(premier_artiste(manuels["artists"]))
    print(f"{n0} chansons ; {n0 - len(d)} doublons retirés ; {exclus.sum()} retirées (tests manuels)")
    d = d[~exclus].drop(columns="a1")
    d.to_csv(CHANSONS)
    print(f"-> {len(d)} chansons -> {CHANSONS}")
    print(d.groupby("track_genre").size().to_string())

    # reprise des extraits déjà téléchargés (ok) et des rejets manuels (exclu)
    anciens = pd.concat([pd.read_csv(l, dtype=str, keep_default_na=False) for l in ANCIENS_LOGS
                         if os.path.exists(l)], ignore_index=True)
    anciens = anciens[anciens["statut"].isin(["ok", "exclu"]) & anciens["track_id"].isin(d["track_id"])]
    anciens = anciens.drop_duplicates("track_id")
    if os.path.exists(LOG):                                # reprise : on garde ce qui est déjà dans le log v4
        actuel = pd.read_csv(LOG, dtype=str, keep_default_na=False)
        anciens = pd.concat([actuel, anciens[~anciens["track_id"].isin(actuel["track_id"])]])
    anciens = anciens[[c for c in anciens.columns if c in LOG_FIELDS]].reindex(columns=LOG_FIELDS, fill_value="")
    anciens.to_csv(LOG, index=False, quoting=csv.QUOTE_MINIMAL)
    reste = (~d["track_id"].isin(anciens.loc[anciens["statut"].isin(["ok", "exclu"]), "track_id"])).sum()
    print(f"Log {LOG} : {(anciens['statut'] == 'ok').sum()} extraits déjà téléchargés, {reste} à chercher")


LOG_FIELDS = ["track_id", "artist", "title", "genre", "statut", "deezer_id", "deezer_artist",
              "deezer_title", "score", "fichier", "raison"]


def split(seed=42):
    chansons = pd.read_csv(CHANSONS, index_col=0)
    log = pd.read_csv(LOG, dtype=str, keep_default_na=False)
    ok = log[(log["statut"] == "ok") & log["track_id"].isin(chansons["track_id"])]
    ok = ok[ok["fichier"].map(os.path.exists)]
    n_avant = len(ok)
    ok = ok.drop_duplicates("deezer_id")                 # même audio téléchargé pour deux track_id
    print(f"{n_avant} extraits ; {n_avant - len(ok)} doublons d'audio retirés")

    anciens = pd.concat([pd.read_csv(s) for s in ANCIENS_SPLITS if os.path.exists(s)], ignore_index=True)
    labels = dict(anciens[["genre", "label"]].drop_duplicates().itertuples(index=False))
    fixe = anciens.drop_duplicates("artist").set_index("artist")["split"].to_dict()

    songs = pd.DataFrame({"track_id": ok["track_id"], "artist": ok["artist"], "title": ok["title"],
                          "genre": ok["genre"], "fichier": ok["fichier"]})
    songs = songs[songs["genre"].isin(labels)].reset_index(drop=True)
    songs["label"] = songs["genre"].map(labels).astype(int)
    songs["split"] = songs["artist"].map(fixe)

    # nouveaux artistes : genre majoritaire, ordre aléatoire, on remplit test puis validation par genre
    rng = np.random.default_rng(seed)
    nouveaux = songs[songs["split"].isna()].groupby("artist").agg(genre=("genre", lambda g: g.mode()[0]),
                                                                  n=("genre", "size"))
    nouveaux = nouveaux.iloc[rng.permutation(len(nouveaux))]
    total = songs.groupby("genre").size()
    compte = {s: songs[songs["split"] == s].groupby("genre").size() for s in ("test", "val")}
    choix = {}
    for artiste, row in nouveaux.iterrows():
        g = row["genre"]
        for s, part in (("test", PART_TEST), ("val", PART_VAL)):
            if compte[s].get(g, 0) + row["n"] <= round(part * total[g]):
                compte[s][g] = compte[s].get(g, 0) + row["n"]
                choix[artiste] = s
                break
        else:
            choix[artiste] = "train"
    songs["split"] = songs["split"].fillna(songs["artist"].map(choix))

    cols = ["track_id", "artist", "title", "genre", "label", "fichier", "split"]
    songs[cols].to_csv(SPLIT, index=False)
    commun = set(songs[songs.split == "train"].artist) & set(songs[songs.split != "train"].artist)
    print(f"-> {SPLIT} : {songs['split'].value_counts().to_dict()} ; artistes partagés : {len(commun)}")
    print(songs.groupby(["genre", "split"]).size().unstack().to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("etape", choices=["preparer", "split"])
    args = p.parse_args()
    preparer() if args.etape == "preparer" else split()
