"""
Analyse d'une chanson quelconque (MP3, WAV...) avec le CNN, pour la recommandation.

Pour un fichier audio, donne :
  - le GENRE prédit (vote des segments de 3 s) et les 3 genres les plus probables ;
  - les 9 FEATURES de type Spotify : 8 prédites par le PMC à partir de l'embedding du CNN,
    le tempo mesuré sur le signal (librosa) ;
c'est-à-dire exactement les entrées input_genre et input_features de recommendation()
dans scripts/train_knn.py.

    python predire_chanson.py "C:/Musique/ma_chanson.mp3"
    python predire_chanson.py ma_chanson.mp3 --recommander          # + recommandations k-NN
    python predire_chanson.py ma_chanson.mp3 --model mel_do0.3       # autre modèle CNN

Prérequis (une fois) : export_embeddings.py et regression_features.py lancés avec le même --model.
"""

import argparse
import json
import os
import pickle
import sys

import numpy as np
import torch

from cnn import CNNNetwork
from deezer_dataset import load_audio, make_transform, split_segments
from tempo_audio import estimate_tempo

RESULTS_DIR = "Data/resultats"
DEFAULT_MODEL = "mel_do0.5_wd0.0001_aug_v4"     # modèle final : configuration finale, liste v4 nettoyée


class AnalyseurChanson:
    """Charge une fois le CNN et le PMC, puis analyse autant de chansons que voulu."""

    def __init__(self, model_name=DEFAULT_MODEL):
        res = lambda name: os.path.join(RESULTS_DIR, name)
        with open(res(f"cnn_deezer_{model_name}.json"), encoding="utf-8") as f:
            meta = json.load(f)
        r = meta["reglages"]
        self.genres = meta["genres"]
        self.mean, self.std = meta["normalisation"]["mean"], meta["normalisation"]["std"]
        self.transform = make_transform(r["feature"])

        self.model = CNNNetwork(input_shape=tuple(meta["input_shape"]), num_classes=len(self.genres),
                                batch_norm=not r["no_batchnorm"], dropout=r["dropout"])
        self.model.load_state_dict(torch.load(res(f"cnn_deezer_{model_name}.pth"), map_location="cpu"))
        self.model.eval()

        centre = res(f"embeddings_{model_name}_centre.npy")
        reg_path = res(f"regression_features_{model_name}.pkl")
        self.avec_features = os.path.exists(centre) and os.path.exists(reg_path)
        if not self.avec_features:
            # modèle sans export_embeddings / regression_features : on ne prédit que le genre
            print(f"(features indisponibles pour {model_name} : genre seulement ; lancer "
                  f"export_embeddings.py puis regression_features.py avec --model {model_name})")
        else:
            self.train_mean = np.load(centre)
            with open(reg_path, "rb") as f:
                reg = pickle.load(f)
            self.x_scaler, self.y_scaler, self.mlp = reg["x_scaler"], reg["y_scaler"], reg["mlp"]
            self.features = reg["features"]

    def analyser(self, path):
        signal = load_audio(path)                                  # mono, 22 050 Hz
        with torch.no_grad():
            x = torch.stack([self.transform(seg) for seg in split_segments(signal)])
            x = (x - self.mean) / self.std                         # même normalisation qu'à l'entraînement
            probs = torch.softmax(self.model(x), dim=1).mean(dim=0).numpy()   # vote des segments
            emb = self.model.embed(x).mean(dim=0).numpy()          # embedding de la chanson

        features = None
        if self.avec_features:
            # embedding traité comme dans export_embeddings.py : centré puis norme 1
            emb = emb - self.train_mean
            emb = emb / max(np.linalg.norm(emb), 1e-12)
            pred = self.y_scaler.inverse_transform(self.mlp.predict(self.x_scaler.transform(emb[None, :])))[0]
            features = {f: float(v) for f, v in zip(self.features, pred)}
            features["tempo"] = estimate_tempo(path)              # mesuré, plus fiable que prédit

        top = np.argsort(-probs)[:3]
        return {
            "genre": self.genres[top[0]],
            "top3": [(self.genres[i], float(probs[i])) for i in top],
            "probs": {g: float(pr) for g, pr in zip(self.genres, probs)},
            "features": features,
            "embedding": emb,
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("fichier", help="chemin du fichier audio")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--recommander", action="store_true", help="appeler le k-NN de scripts/train_knn.py")
    p.add_argument("-k", type=int, default=10, help="nombre de recommandations")
    args = p.parse_args()

    if not os.path.exists(args.fichier):
        sys.exit(f"fichier introuvable : {args.fichier}")
    res = AnalyseurChanson(args.model).analyser(args.fichier)

    print(f"\n{os.path.basename(args.fichier)}")
    print("Genre prédit :", res["genre"])
    for g, pr in res["top3"]:
        print(f"   {pr:6.1%}  {g}")
    print("Features :" if res["features"] else "Features : indisponibles pour ce modèle")
    for f, v in (res["features"] or {}).items():
        note = "  (mesuré sur le signal)" if f == "tempo" else "  (peu fiable, à exclure du k-NN)" if f == "liveness" else ""
        print(f"   {f:18s} {v:9.3f}{note}")

    if args.recommander:
        # le k-NN de Thomas s'exécute depuis la racine du dépôt (chemins data/ et knn_model.pkl)
        racine = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        sys.path.insert(0, os.path.join(racine, "scripts"))
        os.chdir(racine)
        from train_knn import recommendation
        titre = os.path.splitext(os.path.basename(args.fichier))[0]
        print()
        recommendation("data/playlist_1_full_regrouped_v4.csv", titre, "", res["genre"],
                       res["features"], args.k)


if __name__ == "__main__":
    main()
