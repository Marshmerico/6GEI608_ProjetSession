"""
Séquence complète, sans intervention : agrandit l'entraînement, réentraîne, évalue.

    cd cnn
    python pipeline.py

Durée totale estimée : 5 h environ (ordinateur branché, mise en veille désactivée).
Tout est écrit dans Data/resultats/pipeline_log.txt (et à l'écran).
Si une étape échoue, celles qui en dépendent sont sautées ; les autres continuent.

Étapes :
  1-3   sélection, collecte et séparation agrandie (entraînement seulement ; validation et test inchangés)
  4     modèle final réentraîné sur l'entraînement agrandi           -> mel_do0.5_wd0.0001_aug_plus
  5-7   tempo, embeddings et features pour ce modèle (il peut ainsi remplacer le modèle final dans la démo)
  8     évaluation sur les 86 chansons de test manuelles
  9-10  modèle final, données actuelles, graines 1 et 2               -> moyenne ± écart-type
  11    modèle agrandi, graine 1
  12-13 ensembles : moyenne des probabilités des 3 modèles actuels, puis des 2 modèles agrandis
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

BASE = "mel_do0.5_wd0.0001_aug"           # modèle final actuel (graine 42)
PLUS = BASE + "_plus"                      # même configuration, entraînement agrandi

SOURCE = []                                # rempli par --source (voir main)

ETAPES = [
    # (nom, commande, dépendances)
    ("selection", [PY_EXE, "-u", "donnees_supplementaires.py", "selection", *SOURCE], []),
    ("collecte", [PY_EXE, "-u", "collecte_deezer.py", "--input", "Data/chansons_supplementaires.csv",
                  "--log", "Data/collecte_supplementaires_log.csv"], ["selection"]),
    ("split_plus", [PY_EXE, "-u", "donnees_supplementaires.py", "split"], ["collecte"]),
    ("entrainement_plus", [PY_EXE, "-u", "cnn_train_deezer.py", *FINAL,
                           "--split-file", "Data/split_deezer_plus.csv", "--suffixe", "plus"], ["split_plus"]),
    ("tempo_plus", [PY_EXE, "-u", "tempo_audio.py", "Data/split_deezer_plus.csv"], ["split_plus"]),
    ("embeddings_plus", [PY_EXE, "-u", "export_embeddings.py", "--model", PLUS], ["entrainement_plus"]),
    ("features_plus", [PY_EXE, "-u", "regression_features.py", "--model", PLUS], ["embeddings_plus", "tempo_plus"]),
    ("tests_manuels_plus", [PY_EXE, "-u", "evaluer_tests.py", "--model", PLUS], ["entrainement_plus"]),
    ("graine_1", [PY_EXE, "-u", "cnn_train_deezer.py", *FINAL, "--seed", "1"], []),
    ("graine_2", [PY_EXE, "-u", "cnn_train_deezer.py", *FINAL, "--seed", "2"], []),
    ("plus_graine_1", [PY_EXE, "-u", "cnn_train_deezer.py", *FINAL, "--seed", "1",
                       "--split-file", "Data/split_deezer_plus.csv", "--suffixe", "plus"], ["split_plus"]),
    ("ensemble_final", [PY_EXE, "-u", "ensemble.py", "--nom", "final_3graines",
                        BASE, BASE + "_s1", BASE + "_s2"], []),
    ("ensemble_plus", [PY_EXE, "-u", "ensemble.py", "--nom", "plus_2graines",
                       PLUS, BASE + "_s1_plus"], ["entrainement_plus"]),
    ("resume", [PY_EXE, "-u", "resume_resultats.py"], []),
    ("commit", ["git", "add", "-A", "."], []),
    ("commit2", ["git", "commit", "-m", "Pipeline : entraînement agrandi, graines, ensembles, résultats"], ["commit"]),
]

BRUIT = ("libmpg123", "ID3v2")          # avertissements sans danger du décodeur MP3


def log(f, texte):
    print(texte, flush=True)
    f.write(texte + "\n")
    f.flush()


def main():
    if "--source" in sys.argv:                 # liste de chansons à utiliser pour agrandir l'entraînement
        src = sys.argv[sys.argv.index("--source") + 1]
        ETAPES[0] = ("selection", [PY_EXE, "-u", "donnees_supplementaires.py", "selection", "--source", src], [])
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
