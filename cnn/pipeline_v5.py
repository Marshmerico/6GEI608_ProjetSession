"""
Séquence complète v5, sans intervention : liste de Thomas, genres regroupés selon le son, 9 familles équilibrées (donnees_v5.py),
collecte des extraits manquants, 3 entraînements, évaluations. Le pipeline v4 reste dans pipeline.py.

    cd cnn
    python pipeline_v5.py

Durée estimée : 3 h environ (dont ~20 min de collecte : environ 800 extraits à télécharger) (ordinateur branché, mise en veille désactivée).
Journal : Data/resultats/pipeline_log.txt. Relançable après une interruption (la collecte reprend).
La démo n'est PAS modifiée : on passe au modèle v5 seulement après avoir regardé les résultats.

Étapes :
  1-3   catalogue et liste v5, collecte des extraits manquants, séparation par artiste
  4     modèle final sur la v5                                      -> mel_do0.5_wd0.0001_aug_v5
  5-7   tempo, embeddings et features pour ce modèle
  8-9   mêmes réglages, graines 1 et 2
  10    ensemble des 3 modèles v5 sur le test v5
  11-12 tests manuels (nettoyés, genres v5) : modèle v5 (ensemble), puis modèle v4 (ensemble) pour comparer
  13    les 10 chansons de démonstration, modèle v5
  14    tableau récapitulatif ; 15 commit Git LOCAL (pas de push)
"""

import datetime
import os
import subprocess
import sys
import time

LOG = "Data/resultats/pipeline_log.txt"
FINAL = ["--weight-decay", "1e-4", "--augment", "--dropout", "0.5"]
PY_EXE = sys.executable

BASE = "mel_do0.5_wd0.0001_aug"
V4, V5 = BASE + "_v4", BASE + "_v5"
SPLIT_V5 = "Data/split_deezer_v5.csv"
V5_ARGS = ["--split-file", SPLIT_V5, "--suffixe", "v5"]
TESTS_V5 = ["--log", "Data/collecte_tests_v5_log.csv"]

ETAPES = [
    # (nom, commande, dépendances)
    ("preparer", [PY_EXE, "-u", "donnees_v5.py", "preparer"], []),
    ("collecte", [PY_EXE, "-u", "collecte_deezer.py", "--input", "Data/chansons_v5.csv",
                  "--log", "Data/collecte_v5_log.csv"], ["preparer"]),
    ("split_v5", [PY_EXE, "-u", "donnees_v5.py", "split"], ["collecte"]),
    ("entrainement_v5", [PY_EXE, "-u", "cnn_train_deezer.py", *FINAL, *V5_ARGS], ["split_v5"]),
    ("tempo_v5", [PY_EXE, "-u", "tempo_audio.py", SPLIT_V5], ["split_v5"]),
    ("embeddings_v5", [PY_EXE, "-u", "export_embeddings.py", "--model", V5], ["entrainement_v5"]),
    ("features_v5", [PY_EXE, "-u", "regression_features.py", "--model", V5], ["embeddings_v5", "tempo_v5"]),
    ("v5_graine_1", [PY_EXE, "-u", "cnn_train_deezer.py", *FINAL, "--seed", "1", *V5_ARGS], ["split_v5"]),
    ("v5_graine_2", [PY_EXE, "-u", "cnn_train_deezer.py", *FINAL, "--seed", "2", *V5_ARGS], ["split_v5"]),
    ("ensemble_v5", [PY_EXE, "-u", "ensemble.py", "--split-file", SPLIT_V5, "--nom", "v5_3graines",
                     V5, BASE + "_s1_v5", BASE + "_s2_v5"], ["entrainement_v5"]),
    ("tests_manuels_v5", [PY_EXE, "-u", "evaluer_tests.py", "--model", V5, *TESTS_V5,
                          "--nom", "tests_manuels_v5"], ["features_v5", "v5_graine_1", "v5_graine_2"]),
    ("tests_manuels_v4_sur_v5", [PY_EXE, "-u", "evaluer_tests.py", "--model", V4, *TESTS_V5,
                                 "--nom", "tests_manuels_v5"], ["preparer"]),
    ("tests_10_v5", [PY_EXE, "-u", "evaluer_tests.py", "--model", V5, "--log", "Data/collecte_tests10_v5_log.csv",
                     "--samples", "Data/tests_10_v5.csv", "--nom", "tests_10"], ["features_v5", "v5_graine_1", "v5_graine_2"]),
    ("resume", [PY_EXE, "-u", "resume_resultats.py"], []),
    ("commit", ["git", "add", "-A", "."], []),
    ("commit2", ["git", "commit", "-m", "Jeu v5 (genres regroupés selon le son) : modèles, évaluations, résultats"],
     ["commit"]),
]

BRUIT = ("libmpg123", "ID3v2")          # avertissements sans danger du décodeur MP3


def log(f, texte):
    print(texte, flush=True)
    f.write(texte + "\n")
    f.flush()


def main():
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")   # accents dans la console Windows
    statut, debut_total = {}, time.time()
    with open(LOG, "a", encoding="utf-8") as f:
        log(f, f"\n===== Pipeline démarré le {datetime.datetime.now():%Y-%m-%d %H:%M} =====")
        for nom, cmd, deps in ETAPES:
            if any(statut.get(d) != "ok" for d in deps):
                statut[nom] = "sautée"
                log(f, f"\n----- {nom} : SAUTÉE (dépend de {', '.join(deps)})")
                continue
            log(f, f"\n----- {nom} : {' '.join(cmd[1:] if cmd[0] == PY_EXE else cmd)}  "
                   f"({datetime.datetime.now():%H:%M})")
            debut = time.time()
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                                        text=True, encoding="utf-8", errors="replace", bufsize=1)
                for ligne in proc.stdout:
                    if not any(b in ligne for b in BRUIT):
                        log(f, ligne.rstrip("\n"))
                code = proc.wait()
            except Exception as exc:                          # commande introuvable, etc.
                log(f, f"ERREUR : {exc}")
                code = -1
            duree = (time.time() - debut) / 60
            statut[nom] = "ok" if code == 0 else f"échec (code {code})"
            log(f, f"----- {nom} : {statut[nom]} en {duree:.1f} min")

        log(f, f"\n===== Résumé ({(time.time() - debut_total) / 3600:.1f} h) =====")
        for nom, _, _ in ETAPES:
            log(f, f"  {nom:20s} {statut.get(nom, '?')}")
        log(f, f"Journal complet : {LOG}")


if __name__ == "__main__":
    main()
