"""
Moyenne et écart-type de plusieurs entraînements, et ENSEMBLE (moyenne des probabilités des modèles).

    python ensemble.py mel_do0.5_wd0.0001_aug mel_do0.5_wd0.0001_aug_s1 mel_do0.5_wd0.0001_aug_s2
    python ensemble.py --nom final_3graines  <modèles...>

Tous les modèles sont évalués sur le MÊME test (182 chansons, ou celui de --split-file). Sortie : Data/resultats/ensemble_<nom>.json
"""

import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from cnn import CNNNetwork
from deezer_dataset import DeezerDataset

RESULTS_DIR = "Data/resultats"


def probas_test(model_name, split_file="Data/split_deezer.csv"):
    """Probabilités par segment sur le test, avec la normalisation propre à ce modèle."""
    with open(os.path.join(RESULTS_DIR, f"cnn_deezer_{model_name}.json"), encoding="utf-8") as f:
        meta = json.load(f)
    r = meta["reglages"]
    ds = DeezerDataset("test", r["feature"], split_file=split_file)   # même test pour tous les modèles
    ds.normalize(meta["normalisation"]["mean"], meta["normalisation"]["std"])
    model = CNNNetwork(input_shape=tuple(meta["input_shape"]), num_classes=len(meta["genres"]),
                       batch_norm=not r["no_batchnorm"], dropout=r["dropout"])
    model.load_state_dict(torch.load(os.path.join(RESULTS_DIR, f"cnn_deezer_{model_name}.pth"), map_location="cpu"))
    model.eval()
    probs = []
    with torch.no_grad():
        for x, _ in DataLoader(ds, batch_size=128):
            probs.append(torch.softmax(model(x), dim=1))
    return torch.cat(probs), ds, meta["test"]


def precision(probs, ds):
    seg = (probs.argmax(1) == ds.labels).float().mean().item()
    chansons = torch.zeros(len(ds.song_labels), probs.shape[1]).index_add_(0, ds.song_ids, probs)
    return seg, (chansons.argmax(1) == ds.song_labels).float().mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modeles", nargs="+")
    p.add_argument("--nom", default=None)
    p.add_argument("--split-file", default="Data/split_deezer.csv", help="séparation dont on prend le test")
    args = p.parse_args()
    nom = args.nom or "_".join(args.modeles[:1]) + f"_x{len(args.modeles)}"

    individuels, total, ds = {}, None, None
    for m in args.modeles:
        if not os.path.exists(os.path.join(RESULTS_DIR, f"cnn_deezer_{m}.pth")):
            print(f"(ignoré : {m} introuvable)")
            continue
        probs, ds, _ = probas_test(m, args.split_file)
        individuels[m] = precision(probs, ds)
        total = probs if total is None else total + probs
        print(f"{m:40s} segments {individuels[m][0]:.1%}  chansons {individuels[m][1]:.1%}")
    if len(individuels) < 2:
        raise SystemExit("Il faut au moins deux modèles disponibles.")

    chansons = np.array([v[1] for v in individuels.values()])
    segments = np.array([v[0] for v in individuels.values()])
    ens = precision(total / len(individuels), ds)
    print(f"\n{len(individuels)} modèles - par chanson : moyenne {chansons.mean():.1%} ± {chansons.std(ddof=1):.1%} "
          f"(écart-type) ; par segment : {segments.mean():.1%} ± {segments.std(ddof=1):.1%}")
    print(f"ENSEMBLE (moyenne des probabilités) : segments {ens[0]:.1%}, chansons {ens[1]:.1%}")

    out = os.path.join(RESULTS_DIR, f"ensemble_{nom}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"modeles": individuels,
                   "chansons": {"moyenne": chansons.mean(), "ecart_type": chansons.std(ddof=1)},
                   "segments": {"moyenne": segments.mean(), "ecart_type": segments.std(ddof=1)},
                   "ensemble": {"segments": ens[0], "chansons": ens[1]}}, f, ensure_ascii=False, indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
