"""
Choix du poids du genre (GENRE_WEIGHT) du k-NN : balayage sur les 340 chansons du test v4.

Pour chaque poids, chaque chanson de test interroge le catalogue complet v4 de deux façons :
  A. k-NN seul     : vraies features Spotify + vrai genre
  B. chaîne complète : features prédites + genre prédit par le CNN (modèle final)
Deux mesures sur les 10 recommandations :
  genre    : part du VRAI genre de la chanson (précision@10)
  distance : distance moyenne entre les VRAIES features de la chanson et celles des recommandations
             (features standardisées ; plus petit = musicalement plus proche)
Le poids 0 ignore le genre ; plus le poids est grand, plus le genre agit comme un filtre.

    python balayage_poids_genre.py
Sorties : Data/resultats/balayage_poids_genre.csv et .png
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader

from cnn import CNNNetwork
from deezer_dataset import DeezerDataset
from predire_chanson import DEFAULT_MODEL

RESULTS_DIR = "Data/resultats"
SPLIT = "Data/split_deezer_v4.csv"
CATALOGUE = "../data/playlist_1_full_regrouped_v4.csv"
import sys
sys.path.insert(0, "../scripts")
from train_knn import FEATURES                      # mêmes features que le k-NN (sans liveness)
POIDS = [0, 0.25, 0.5, 0.75, 1, 1.5, 2]
K = 10


def genres_predits(model_name):
    """Genre prédit par le CNN pour chaque chanson de test (moyenne des probabilités des segments)."""
    with open(os.path.join(RESULTS_DIR, f"cnn_deezer_{model_name}.json"), encoding="utf-8") as f:
        meta = json.load(f)
    r = meta["reglages"]
    ds = DeezerDataset("test", r["feature"], split_file=SPLIT)
    ds.normalize(meta["normalisation"]["mean"], meta["normalisation"]["std"])
    model = CNNNetwork(input_shape=tuple(meta["input_shape"]), num_classes=len(meta["genres"]),
                       batch_norm=not r["no_batchnorm"], dropout=r["dropout"])
    model.load_state_dict(torch.load(os.path.join(RESULTS_DIR, f"cnn_deezer_{model_name}.pth"), map_location="cpu"))
    model.eval()
    with torch.no_grad():
        probs = torch.cat([torch.softmax(model(x), dim=1) for x, _ in DataLoader(ds, batch_size=128)])
    par_chanson = torch.zeros(len(ds.song_labels), probs.shape[1]).index_add_(0, ds.song_ids, probs)
    test = pd.read_csv(SPLIT)
    test = test[test["split"] == "test"].reset_index(drop=True)
    return dict(zip(test["track_id"], [meta["genres"][i] for i in par_chanson.argmax(1).tolist()]))


def main():
    model = DEFAULT_MODEL
    pred_genre = genres_predits(model)
    pred = pd.read_csv(os.path.join(RESULTS_DIR, f"features_predites_{model}.csv"))
    pred = pred[pred["split"] == "test"].set_index("track_id")
    vrai = pd.read_csv("Data/chansons_v4.csv", index_col=0).drop_duplicates("track_id").set_index("track_id")
    ids = [t for t in pred.index if t in vrai.index and t in pred_genre]
    print(f"{len(ids)} chansons de test ; CNN : {np.mean([pred_genre[t] == vrai.loc[t, 'track_genre'] for t in ids]):.1%} de genre exact")

    cat = pd.read_csv(CATALOGUE).drop_duplicates(["track_name", "artists"]).reset_index(drop=True)
    scaler = StandardScaler().fit(cat[FEATURES])
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(cat[["track_genre"]])
    Xf = scaler.transform(cat[FEATURES])
    Xg = encoder.transform(cat[["track_genre"]])
    cle_cat = (cat["track_name"].str.lower().str.strip() + "|" +
               cat["artists"].str.split(";").str[0].str.lower().str.strip()).to_numpy()

    q_vrai_f = scaler.transform(vrai.loc[ids, FEATURES])
    q_pred_f = scaler.transform(pred.loc[ids, FEATURES])
    g_vrai = vrai.loc[ids, "track_genre"].to_numpy()
    g_pred = np.array([pred_genre[t] for t in ids])
    cle_q = (vrai.loc[ids, "track_name"].str.lower().str.strip() + "|" +
             vrai.loc[ids, "artists"].str.split(";").str[0].str.lower().str.strip()).to_numpy()

    lignes = []
    for w in POIDS:
        nn = NearestNeighbors(n_neighbors=K + 5, metric="cosine").fit(np.hstack([Xf, w * Xg]))
        for nom, qf, qg in (("A k-NN seul", q_vrai_f, g_vrai), ("B chaîne CNN", q_pred_f, g_pred)):
            q = np.hstack([qf, w * encoder.transform(pd.DataFrame({"track_genre": qg}))])
            _, idx = nn.kneighbors(q)
            genre, dist = [], []
            for i, voisins in enumerate(idx):
                voisins = [v for v in voisins if cle_cat[v] != cle_q[i]][:K]     # sans la chanson elle-même
                genre.append(np.mean(cat.loc[voisins, "track_genre"].to_numpy() == g_vrai[i]))
                dist.append(np.linalg.norm(Xf[voisins] - q_vrai_f[i], axis=1).mean())
            lignes.append({"poids": w, "requete": nom, "genre_p@10": np.mean(genre), "distance": np.mean(dist)})
            print(f"poids {w:4.2f}  {nom:13s}  genre {np.mean(genre):6.1%}  distance {np.mean(dist):.2f}")

    df = pd.DataFrame(lignes)
    out = os.path.join(RESULTS_DIR, "balayage_poids_genre.csv")
    df.to_csv(out, index=False, float_format="%.4f")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    for nom, d in df.groupby("requete"):
        a1.plot(d["poids"], d["genre_p@10"] * 100, marker="o", label=nom)
        a2.plot(d["poids"], d["distance"], marker="o", label=nom)
    a1.set(xlabel="poids du genre", ylabel="recommandations du vrai genre (%)", title="Cohérence de genre")
    a2.set(xlabel="poids du genre", ylabel="distance moyenne des features", title="Proximité musicale (plus bas = mieux)")
    for a in (a1, a2):
        a.grid(alpha=.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(out.replace(".csv", ".png"), dpi=120)
    print(f"-> {out}\n-> {out.replace('.csv', '.png')}")


if __name__ == "__main__":
    main()
