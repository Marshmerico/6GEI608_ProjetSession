"""
Séquence complète, sans intervention : entraînement sur la liste v4 nettoyée de Thomas
(data/playlist_2_curated_v4.csv), puis évaluation et comparaison avec les anciens modèles.

    cd cnn
    python pipeline.py

Durée totale estimée : 6 h environ (ordinateur branché, mise en veille désactivée).
Tout est écrit dans Data/resultats/pipeline_log.txt (et à l'écran).
Si une étape échoue, celles qui en dépendent sont sautées ; les autres continuent.
On peut relancer après une interruption : la collecte reprend où elle en était.

Étapes :
  1-3   liste v4, collecte des extraits manquants (les autres sont réutilisés), séparation par artiste
  4     modèle final réentraîné sur la v4                              -> mel_do0.5_wd0.0001_aug_v4
  5-8   tempo, embeddings, features et tests manuels pour ce modèle
  9-10  mêmes réglages, graines 1 et 2
  11    ensemble des 3 modèles v4 sur le test v4
  12    anciens modèles (3 graines, données d'origine + agrandies) sur le MÊME test v4
  13    tableau récapitulatif ; 14 commit Git LOCAL (pas de push)
"""

import datetime
import os
import subprocess
import sys
import time

LOG = "Data/resultats/pipeline_log.txt"
FINAL = ["--weight-decay", "1e-4", "--augment", "--dropout", "0.5"]
PY_EXE = sys.executable

BASE = "mel_do0.5_wd0.0001_aug"           # modèle final actuel (graine 42)
V4 = BASE + "_v4"                          # même configuration, liste v4
SPLIT_V4 = "Data/split_deezer_v4.csv"
V4_ARGS = ["--split-file", SPLIT_V4, "--suffixe", "v4"]

ETAPES = [
    # (nom, commande, dépendances)
    ("preparer", [PY_EXE, "-u", "donnees_v4.py", "preparer"], []),
    ("collecte", [PY_EXE, "-u", "collecte_deezer.py", "--input", "Data/chansons_v4.csv",
                  "--log", "Data/collecte_v4_log.csv"], ["preparer"]),
    ("split_v4", [PY_EXE, "-u", "donnees_v4.py", "split"], ["collecte"]),
    ("entrainement_v4", [PY_EXE, "-u", "cnn_train_deezer.py", *FINAL, *V4_ARGS], ["split_v4"]),
    ("tempo_v4", [PY_EXE, "-u", "tempo_audio.py", SPLIT_V4], ["split_v4"]),
    ("embeddings_v4", [PY_EXE, "-u", "export_embeddings.py", "--model", V4], ["entrainement_v4"]),
    ("features_v4", [PY_EXE, "-u", "regression_features.py", "--model", V4], ["embeddings_v4", "tempo_v4"]),
    ("tests_manuels_v4", [PY_EXE, "-u", "evaluer_tests.py", "--model", V4], ["entrainement_v4"]),
    ("v4_graine_1", [PY_EXE, "-u", "cnn_train_deezer.py", *FINAL, "--seed", "1", *V4_ARGS], ["split_v4"]),
    ("v4_graine_2", [PY_EXE, "-u", "cnn_train_deezer.py", *FINAL, "--seed", "2", *V4_ARGS], ["split_v4"]),
    ("ensemble_v4", [PY_EXE, "-u", "ensemble.py", "--split-file", SPLIT_V4, "--nom", "v4_3graines",
                     V4, BASE + "_s1_v4", BASE + "_s2_v4"], ["entrainement_v4"]),
    ("anciens_sur_test_v4", [PY_EXE, "-u", "ensemble.py", "--split-file", SPLIT_V4, "--nom", "anciens_sur_test_v4",
                             BASE, BASE + "_s1", BASE + "_s2", BASE + "_plus", BASE + "_s1_plus"], ["split_v4"]),
    ("resume", [PY_EXE, "-u", "resume_resultats.py"], []),
    ("commit", ["git", "add", "-A", "."], []),
    ("commit2", ["git", "commit", "-m", "Entraînement sur la liste v4 nettoyée : modèles, évaluations, résultats"],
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
