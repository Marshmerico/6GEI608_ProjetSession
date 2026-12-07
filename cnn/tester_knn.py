"""
Test du k-NN de recommandation (scripts/train_knn.py, Thomas) sur les 10 chansons de Data/tests_10.csv.

Pour chaque chanson, deux requêtes au même k-NN :
  A. vraies features Spotify + vrai genre   -> le k-NN seul, avec une entrée parfaite
  B. features et genre prédits par le CNN   -> la chaîne complète du projet (audio -> CNN -> k-NN)
La chanson elle-même est retirée des recommandations si elle est dans le catalogue.

Mesures par chanson :
  genre A / genre B : part des recommandations du même genre que la chanson (vrai genre)
  recouvrement      : part des recommandations communes à A et B (B reproduit-il A ?)
  similarité        : similarité cosinus moyenne rendue par le k-NN

    python evaluer_tests.py --log Data/collecte_tests10_log.csv --samples Data/tests_10.csv --nom tests_10
    python tester_knn.py                          # A seulement si les prédictions B n'existent pas
    python tester_knn.py --model mel_do0.5_wd0.0001_aug_v4

Sortie : Data/resultats/knn_tests_10_<modèle>.csv (une ligne par chanson et par recommandation)
"""

import argparse
import contextlib
import io
import os
import re
import sys
import unicodedata

import pandas as pd

from predire_chanson import DEFAULT_MODEL

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.abspath(os.path.join(ICI, ".."))
TESTS = os.path.join(ICI, "Data", "tests_10.csv")
RESULTS_DIR = os.path.join(ICI, "Data", "resultats")
CATALOGUE = "data/playlist_1_full_regrouped_v4.csv"     # celui sur lequel knn_model.pkl est ajusté


def norm(s):
    return str(s).lower().strip()


def cle_chanson(titre, artistes):
    """Même règle que la démo : titre sans (feat. …) ni « - Remastered », premier artiste."""
    def n(t):
        t = unicodedata.normalize("NFKD", str(t)).encode("ascii", "ignore").decode().lower()
        t = re.sub(r"\(.*?\)|\[.*?\]| - .*$", "", t)
        return re.sub(r"[^a-z0-9]", "", t)
    return n(titre) + "|" + n(str(artistes).split(";")[0].split(",")[0])


def recommander(fonction, titre, artiste, genre, features, k):
    """Appelle le k-NN de Thomas sans son affichage ; retire la chanson elle-même (toutes ses
    versions) et les doublons."""
    with contextlib.redirect_stdout(io.StringIO()):
        res, _, _ = fonction(CATALOGUE, titre, artiste, genre, features, 50)
    soi = cle_chanson(titre, artiste)
    cles = [cle_chanson(t, a) for t, a in zip(res["track_name"], res["artists"])]
    garder = [c != soi and c not in cles[:i] for i, c in enumerate(cles)]
    return res[garder].head(k).reset_index(drop=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("-k", type=int, default=10)
    args = p.parse_args()

    tests = pd.read_csv(TESTS)
    chemin_pred = os.path.join(RESULTS_DIR, f"tests_10_{args.model}.csv")
    pred = pd.read_csv(chemin_pred).set_index("track_id") if os.path.exists(chemin_pred) else None
    if pred is None:
        print(f"({chemin_pred} absent : seulement la requête A. Lancer d'abord evaluer_tests.py --nom tests_10)\n")

    sys.path.insert(0, os.path.join(RACINE, "scripts"))
    os.chdir(RACINE)                                   # chemins data/ et knn_model.pkl de Thomas
    from train_knn import FEATURES, recommendation

    lignes, bilan = [], []
    for _, s in tests.iterrows():
        vrai = s["track_genre"]
        A = recommander(recommendation, s["track_name"], s["artists"], vrai,
                        {f: s[f] for f in FEATURES}, args.k)
        B = None
        if pred is not None and s["track_id"] in pred.index:
            q = pred.loc[s["track_id"]]
            feats_b = {f: q[f"pred_{f}"] for f in FEATURES}
            B = recommander(recommendation, s["track_name"], s["artists"], q["genre_predit"], feats_b, args.k)

        cle = lambda d: set(zip(d["track_name"].map(norm), d["artists"].map(norm)))
        b = {"chanson": f"{s['artists'].split(';')[0]} - {s['track_name']}", "vrai_genre": vrai,
             "genre_A": (A["track_genre"] == vrai).mean(), "similarite_A": A["similarity"].mean()}
        if B is not None:
            b.update(genre_predit=q["genre_predit"], genre_B=(B["track_genre"] == vrai).mean(),
                     similarite_B=B["similarity"].mean(), recouvrement=len(cle(A) & cle(B)) / args.k)
        bilan.append(b)

        print(f"=== {b['chanson']}  ({vrai})" + (f"  ->  CNN : {q['genre_predit']}" if B is not None else ""))
        for nom, d in (("A vraies features", A), ("B prédit par le CNN", B)):
            if d is None:
                continue
            print(f"  {nom} : {(d['track_genre'] == vrai).mean():.0%} du même genre")
            for i, r in d.iterrows():
                print(f"    {i + 1:2d}. {r['artists'].split(';')[0][:24]:24s} {r['track_name'][:38]:38s} "
                      f"{r['track_genre'][:20]:20s} {r['similarity']:.3f}")
                lignes.append({"chanson": b["chanson"], "requete": nom[0], "rang": i + 1,
                               "artiste": r["artists"], "titre": r["track_name"],
                               "genre": r["track_genre"], "similarite": r["similarity"]})
        print()

    bilan = pd.DataFrame(bilan)
    pd.set_option("display.width", 200)
    print("Bilan (part des recommandations du vrai genre ; recouvrement A/B) :")
    print(bilan.to_string(index=False, float_format="{:.2f}".format))
    print(f"\nMoyenne genre A : {bilan['genre_A'].mean():.0%}"
          + (f" ; genre B : {bilan['genre_B'].mean():.0%} ; recouvrement : {bilan['recouvrement'].mean():.0%}"
             if "genre_B" in bilan else ""))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, f"knn_tests_10_{args.model}.csv")
    pd.DataFrame(lignes).to_csv(out, index=False, float_format="%.4f")
    bilan.to_csv(out.replace(".csv", "_bilan.csv"), index=False, float_format="%.4f")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
