"""
Agrandit l'ENTRAÎNEMENT avec des chansons de la liste v2, sans toucher à la validation ni au test.

    python donnees_supplementaires.py selection     # -> Data/chansons_supplementaires.csv
    python donnees_supplementaires.py selection --source ../data/nouvelle_liste.csv   # autre liste (toute prise)
    (collecte)  python collecte_deezer.py --input Data/chansons_supplementaires.csv --log Data/collecte_supplementaires_log.csv
    python donnees_supplementaires.py split         # -> Data/split_deezer_plus.csv

Règles de sélection :
  - jusqu'à PAR_GENRE nouvelles chansons par genre, les plus populaires d'abord (popularité >= POP_MIN) ;
  - jamais une chanson déjà collectée, ni une des 100 chansons de test manuelles ;
  - jamais un artiste présent en validation, en test ou dans les tests manuels
    (la séparation par artiste reste valide, et ces résultats restent comparables) ;
  - au plus 5 chansons par artiste, en comptant celles déjà dans l'entraînement.
"""

import argparse
import os
import sys

import pandas as pd

LISTE_V2 = "../data/playlist_1_full_regrouped_v2.csv"
# listes de Thomas (décembre) : ses 4 000 chansons d'abord, puis sa liste complète nettoyée
SOURCES_V4 = ["../data/playlist_2_curated_v4.csv", "../data/playlist_1_full_regrouped_v4.csv"]
MANUELS = ["../data/manual_testing_samples.csv", "../data/manual_testing_samples_v2.csv"]
LOG = "Data/collecte_log.csv"
SPLIT = "Data/split_deezer.csv"
SELECTION = "Data/chansons_supplementaires.csv"
LOG_SUPP = "Data/collecte_supplementaires_log.csv"
SPLIT_PLUS = "Data/split_deezer_plus.csv"
PAR_GENRE = 200
POP_MIN = 40
MAX_PAR_ARTISTE = 5


def premier_artiste(s):
    return s.fillna("").str.split(";").str[0].str.strip()


def lire_liste(path):
    df = pd.read_csv(path)
    return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])


def selection(sources=None, par_genre=PAR_GENRE, pop_min=POP_MIN):
    """Plusieurs sources possibles, par ordre de priorité : les chansons de la première sont
    prises en premier (toutes celles admissibles), les suivantes complètent jusqu'à par_genre
    nouvelles chansons par genre."""
    if sources is None:
        sources = [s for s in SOURCES_V4 if os.path.exists(s)] or [LISTE_V2]
    tables = []
    for rang, src in enumerate(sources):
        d = lire_liste(src)
        d["priorite"] = rang
        if rang > 0 and "popularity" in d.columns:
            d = d[d["popularity"] >= pop_min]          # seuil de popularité pour les listes de complément
        tables.append(d)
        print(f"Source {rang + 1} : {src} ({len(d)} chansons)")
    v2 = pd.concat(tables, ignore_index=True).drop_duplicates("track_id")   # garde la source prioritaire
    v2 = v2.drop_duplicates(["track_name", "artists"])
    split = pd.read_csv(SPLIT)
    manuels = pd.concat([lire_liste(m) for m in MANUELS if os.path.exists(m)], ignore_index=True)
    log = pd.read_csv(LOG)

    v2["a1"] = premier_artiste(v2["artists"])
    deja = set(log["track_id"]) | set(manuels["track_id"])
    interdits = set(split.loc[split["split"] != "train", "artist"]) | set(premier_artiste(manuels["artists"]))
    genres = set(split["genre"])
    cand = v2[~v2["track_id"].isin(deja) & ~v2["a1"].isin(interdits)
              & v2["track_genre"].isin(genres)]
    cand = cand.sort_values(["priorite", "popularity"], ascending=[True, False])

    dans_train = split[split["split"] == "train"].groupby("artist").size()
    cand = cand[cand.groupby("a1").cumcount() + cand["a1"].map(dans_train).fillna(0) < MAX_PAR_ARTISTE]
    sel = cand.groupby("track_genre", group_keys=False).head(par_genre)
    print("Chansons retenues par source :", sel["priorite"].map(lambda r: sources[r]).value_counts().to_dict())
    sel = sel.drop(columns=["a1", "priorite"])
    sel.to_csv(SELECTION)
    print(f"-> {len(sel)} chansons sélectionnées -> {SELECTION}")
    print("(exclues : déjà collectées, tests manuels, artistes de validation/test, plus de 5 par artiste)")
    print(sel.groupby("track_genre").size().to_string())


def split_plus():
    split = pd.read_csv(SPLIT)
    supp = pd.read_csv(LOG_SUPP)
    supp = supp[supp["statut"] == "ok"]
    labels = dict(split[["genre", "label"]].drop_duplicates().itertuples(index=False))
    supp = supp[supp["genre"].isin(labels)]
    ajout = pd.DataFrame({"track_id": supp["track_id"], "artist": supp["artist"], "title": supp["title"],
                          "genre": supp["genre"], "label": supp["genre"].map(labels),
                          "fichier": supp["fichier"], "split": "train"})
    # garde-fous : aucun artiste de validation/test, aucune chanson en double
    interdits = set(split.loc[split["split"] != "train", "artist"])
    ajout = ajout[~ajout["artist"].isin(interdits) & ~ajout["track_id"].isin(split["track_id"])]
    plus = pd.concat([split, ajout], ignore_index=True)
    plus.to_csv(SPLIT_PLUS, index=False)
    print(f"Entraînement : {(split.split == 'train').sum()} -> {(plus.split == 'train').sum()} chansons "
          f"(+{len(ajout)}) ; validation et test inchangés -> {SPLIT_PLUS}")
    print(plus[plus.split == "train"].groupby("genre").size().to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("etape", choices=["selection", "split"])
    p.add_argument("--source", action="append", default=None,
                   help="liste(s) de chansons par priorité (défaut : listes v3 de Thomas, sinon v2)")
    p.add_argument("--par-genre", type=int, default=PAR_GENRE)
    args = p.parse_args()
    if args.etape == "split":
        split_plus()
    else:
        selection(args.source, par_genre=args.par_genre)
