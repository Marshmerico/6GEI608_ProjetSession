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
from deezer_dataset import MAX_SEGMENTS, SEGMENT_SAMPLES, load_audio, make_transform, split_segments
from tempo_audio import estimate_tempo

RESULTS_DIR = "Data/resultats"
DEFAULT_MODEL = "mel_do0.5_wd0.0001_aug_v4"     # modèle final : configuration finale, liste v4 nettoyée
# Genre : moyenne des probabilités des 3 entraînements (graines 42, 1, 2). Meilleur ou quasi meilleur
# sur la validation, le test et les 86 chansons jamais vues, et moins sensible au biais d'une graine
# (la graine 42 prédit trop souvent Latin). Embedding et features : modèle principal seulement.
ENSEMBLES = {
    "mel_do0.5_wd0.0001_aug_v4": ["mel_do0.5_wd0.0001_aug_v4", "mel_do0.5_wd0.0001_aug_s1_v4",
                                  "mel_do0.5_wd0.0001_aug_s2_v4"],
    "mel_do0.5_wd0.0001_aug_v5": ["mel_do0.5_wd0.0001_aug_v5", "mel_do0.5_wd0.0001_aug_s1_v5",
                                  "mel_do0.5_wd0.0001_aug_s2_v5"],
}


# features Spotify comprises entre 0 et 1 : le PMC peut en sortir légèrement, on les ramène dans la plage
BORNEES_0_1 = {"danceability", "energy", "speechiness", "acousticness", "instrumentalness", "liveness", "valence"}


def segments_analyse(signal):
    """Extrait de 30 s : les mêmes segments qu'à l'entraînement. Chanson complète : 10 segments de 3 s
    répartis sur toute la durée (sans le tout début ni la toute fin), pour ne pas juger l'intro seule."""
    n = signal.shape[1]
    if n <= SEGMENT_SAMPLES * (MAX_SEGMENTS + 1):
        return split_segments(signal)
    debuts = np.linspace(0, n - SEGMENT_SAMPLES, MAX_SEGMENTS + 2)[1:-1].astype(int)
    return [signal[:, d:d + SEGMENT_SAMPLES] for d in debuts]


class AnalyseurChanson:
    """Charge une fois le CNN et le PMC, puis analyse autant de chansons que voulu."""

    def __init__(self, model_name=DEFAULT_MODEL, ensemble=True):
        res = lambda name: os.path.join(RESULTS_DIR, name)

        def charger(nom):
            with open(res(f"cnn_deezer_{nom}.json"), encoding="utf-8") as f:
                meta = json.load(f)
            r = meta["reglages"]
            model = CNNNetwork(input_shape=tuple(meta["input_shape"]), num_classes=len(meta["genres"]),
                               batch_norm=not r["no_batchnorm"], dropout=r["dropout"])
            model.load_state_dict(torch.load(res(f"cnn_deezer_{nom}.pth"), map_location="cpu"))
            model.eval()
            return model, meta

        self.model, meta = charger(model_name)
        r = meta["reglages"]
        self.genres = meta["genres"]
        self.mean, self.std = meta["normalisation"]["mean"], meta["normalisation"]["std"]
        self.transform = make_transform(r["feature"])
        # modèles dont on moyenne les probabilités de genre (le principal compris)
        noms = ENSEMBLES.get(model_name, [model_name]) if ensemble else [model_name]
        noms = [n for n in noms if os.path.exists(res(f"cnn_deezer_{n}.pth"))]
        self.ensemble = [(self.model, self.mean, self.std)]
        for nom in noms:
            if nom != model_name:
                m, mt = charger(nom)
                self.ensemble.append((m, mt["normalisation"]["mean"], mt["normalisation"]["std"]))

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
            brut = torch.stack([self.transform(seg) for seg in segments_analyse(signal)])
            # vote des segments, puis moyenne des modèles de l'ensemble
            probs = np.mean([torch.softmax(m((brut - mu) / sd), dim=1).mean(dim=0).numpy()
                             for m, mu, sd in self.ensemble], axis=0)
            x = (brut - self.mean) / self.std                      # même normalisation qu'à l'entraînement
            emb = self.model.embed(x).mean(dim=0).numpy()          # embedding de la chanson

        features = None
        if self.avec_features:
            # embedding traité comme dans export_embeddings.py : centré puis norme 1
            emb = emb - self.train_mean
            emb = emb / max(np.linalg.norm(emb), 1e-12)
            pred = self.y_scaler.inverse_transform(self.mlp.predict(self.x_scaler.transform(emb[None, :])))[0]
            features = {f: float(np.clip(v, 0, 1)) if f in BORNEES_0_1 else float(v)
                        for f, v in zip(self.features, pred)}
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
