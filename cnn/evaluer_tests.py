"""
Évaluation sur des chansons JAMAIS VUES : les 100 chansons de data/manual_testing_samples.csv
(téléchargées avec collecte_deezer.py, renommées avec renommer_extraits.py).

Pour chaque extrait : genre prédit par le CNN (vote des segments) et features prédites,
comparés aux vraies étiquettes et aux vraies features Spotify.

    python evaluer_tests.py
    python evaluer_tests.py --model mel_do0.3
    python evaluer_tests.py --log Data/collecte_tests10_log.csv --samples Data/tests_10.csv --nom tests_10

Sorties (Data/resultats/) :
    tests_manuels_<modèle>.csv     une ligne par chanson : vrai genre, genre prédit, top 3, features
    tests_manuels_<modèle>.png     matrice de confusion
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from cnn_train_deezer import confusion_matrix, save_confusion
from predire_chanson import DEFAULT_MODEL, AnalyseurChanson

LOG = "Data/collecte_tests_log.csv"
SAMPLES = "../data/manual_testing_samples.csv"
RESULTS_DIR = "Data/resultats"
# Chansons de fêtes retirées des données par Thomas : on ne les évalue pas non plus (hors de la distribution)
FETES = r"christmas|santa|reindeer|snowman|snow|tannenbaum|joy to the world|holiday|drummer boy|tell it on the mountain|xmas|noel|navidad|halloween|skeleton in the closet|cold outside"


# familles fusionnées en v5 : pour comparer un modèle v4 aux étiquettes v5, on fusionne ses prédictions
FUSION_V5 = {"Hip-Hop & Rap": "Hip-Hop & R&B", "R&B, Soul & Funk": "Hip-Hop & R&B"}


def nettoyer(log):
    """Retire les chansons de fêtes et les doublons (même titre sans « - … » ni parenthèses, même artiste)."""
    titre = log["title"].str.lower()
    fetes = titre.str.contains(FETES, regex=True)
    cle = titre.str.replace(r" - .*|\(.*?\)", "", regex=True).str.strip() + "|" + log["artist"].str.lower()
    doublons = cle.duplicated()
    print(f"Test nettoyé : {fetes.sum()} chansons de fêtes et {(doublons & ~fetes).sum()} doublons retirés")
    return log[~fetes & ~doublons].reset_index(drop=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--log", default=LOG, help="log de collecte des extraits à évaluer")
    p.add_argument("--samples", default=SAMPLES, help="liste d'origine (vraies features Spotify)")
    p.add_argument("--nom", default="tests_manuels", help="préfixe des fichiers de sortie")
    p.add_argument("--brut", action="store_true", help="garder les chansons de fêtes et les doublons")
    args = p.parse_args()

    log = pd.read_csv(args.log)
    log = log[log["statut"] == "ok"].reset_index(drop=True)
    if not args.brut:
        log = nettoyer(log)
    vraies = pd.read_csv(args.samples).drop_duplicates("track_id").set_index("track_id")
    analyseur = AnalyseurChanson(args.model)
    genres = analyseur.genres
    # étiquettes v5 et modèle v4 : prédictions ramenées aux familles v5
    fusion = FUSION_V5 if (set(log["genre"]) - set(genres)) else {}
    if fusion:
        print("(familles du modèle fusionnées pour correspondre aux étiquettes : Hip-Hop & Rap + R&B -> Hip-Hop & R&B)")
        genres = list(dict.fromkeys(fusion.get(g, g) for g in genres))

    lignes = []
    for i, row in log.iterrows():
        chemin = os.path.normpath(str(row["fichier"]).replace("\\", "/"))
        res = analyseur.analyser(chemin)
        if fusion:
            probs = {}
            for g, pr in res["probs"].items():
                probs[fusion.get(g, g)] = probs.get(fusion.get(g, g), 0.0) + pr
            ordre = sorted(probs, key=probs.get, reverse=True)
            res["genre"], res["top3"] = ordre[0], [(g, probs[g]) for g in ordre[:3]]
        top = [g for g, _ in res["top3"]]
        ligne = {"track_id": row["track_id"], "artiste": row["artist"], "titre": row["title"],
                 "vrai_genre": row["genre"], "genre_predit": res["genre"],
                 "correct": res["genre"] == row["genre"], "dans_top3": row["genre"] in top,
                 "top3": " | ".join(f"{g} {pr:.0%}" for g, pr in res["top3"])}
        if res["features"]:
            ligne.update({f"pred_{f}": v for f, v in res["features"].items()})
        lignes.append(ligne)
        print(f"[{i + 1}/{len(log)}] {'OK ' if ligne['correct'] else '   '} {row['artist'][:22]:22s} "
              f"{row['title'][:30]:30s} vrai : {row['genre'][:18]:18s} prédit : {res['genre']}")

    df = pd.DataFrame(lignes)
    n = len(df)
    print(f"\n{n} chansons jamais vues (extraits trouvés sur Deezer)")
    print(f"  genre exact      : {df['correct'].mean():.1%}  ({df['correct'].sum()}/{n})")
    print(f"  dans le top 3    : {df['dans_top3'].mean():.1%}")
    print(f"  hasard           : {1 / len(genres):.1%}")
    print("\nPar genre :")
    for g, d in df.groupby("vrai_genre"):
        print(f"  {g:26s} {d['correct'].sum():2d}/{len(d):2d}")

    # features prédites vs vraies features Spotify (tempo : comparé après repliement 70-140 BPM)
    feats = [c[5:] for c in df.columns if c.startswith("pred_")]
    if not feats:
        print("\n(features non évaluées : indisponibles pour ce modèle)")
    else:
        vrai = vraies.loc[df["track_id"], feats].to_numpy(dtype=float)
        pred = df[[f"pred_{f}" for f in feats]].to_numpy(dtype=float)
        print("\nFeatures prédites (R² sur ces chansons) :")
        for j, f in enumerate(feats):
            y, yh = vrai[:, j], pred[:, j]
            if f == "tempo":
                fold = lambda b: np.where(b > 0, b * 2.0 ** (-np.floor(np.log2(np.where(b > 0, b, 70) / 70))), b)
                y, yh = fold(y), fold(yh)
            print(f"  {f:18s} {r2_score(y, yh):6.2f}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_csv = os.path.join(RESULTS_DIR, f"{args.nom}_{args.model}.csv")
    df.to_csv(out_csv, index=False, float_format="%.4f")
    idx = {g: i for i, g in enumerate(genres)}
    import torch
    cm = confusion_matrix(torch.tensor([idx[g] for g in df["genre_predit"]]),
                          torch.tensor([idx[g] for g in df["vrai_genre"]]), len(genres))
    out_png = os.path.join(RESULTS_DIR, f"{args.nom}_{args.model}.png")
    save_confusion(cm, genres, f"Chansons jamais vues ({n}) : {df['correct'].mean():.1%}", out_png)
    print(f"\n-> {out_csv}\n-> {out_png}")


if __name__ == "__main__":
    main()
