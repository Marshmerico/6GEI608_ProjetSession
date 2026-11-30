"""
Attend que Thomas pousse sur GitHub, récupère son travail, puis lance pipeline.py.

    cd cnn
    python attendre_thomas.py                  # attend au plus 2 h, vérifie toutes les 2 min
    python attendre_thomas.py --max-heures 3

  1. enregistre d'abord vos modifications locales (commit local), pour que la récupération soit sûre ;
  2. vérifie GitHub toutes les 2 minutes (branches merging et thomas) ;
  3. dès qu'il y a du nouveau : git pull de merging (et fusion de thomas s'il a poussé là) ;
     en cas de conflit, la fusion est annulée et le projet reste tel quel ;
  4. lance pipeline.py — même si Thomas n'a rien poussé après --max-heures, pour ne pas perdre de temps.

Tout est noté dans Data/resultats/pipeline_log.txt.
"""

import argparse
import csv
import datetime
import os
import subprocess
import sys
import time

LOG = "Data/resultats/pipeline_log.txt"
BRANCHES = ["merging", "thomas"]


def log(texte):
    ligne = f"[{datetime.datetime.now():%H:%M}] {texte}"
    print(ligne, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(ligne + "\n")


def git(*args):
    r = subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, (r.stdout + r.stderr).strip()


def sommets():
    """Dernier commit connu de chaque branche distante (après git fetch)."""
    code, sortie = git("fetch", "--quiet", "origin")
    if code != 0:
        log(f"fetch impossible (réseau ?) : {sortie[:200]}")
        return None
    return {b: git("rev-parse", f"origin/{b}")[1] for b in BRANCHES}


COLONNES = {"track_id", "artists", "track_name", "track_genre"}


def nouvelle_liste(avant):
    """CSV ajouté ou modifié depuis `avant` qui ressemble à un jeu de chansons (1 000 à 5 000 lignes,
    colonnes du jeu Spotify). Renvoie son chemin relatif au dossier cnn/, ou None."""
    racine = git("rev-parse", "--show-toplevel")[1]
    # chemins relatifs à la racine du dépôt (pas de filtre de chemin : il serait relatif à cnn/)
    fichiers = git("diff", "--name-only", "--diff-filter=AM", avant, "HEAD")[1].split("\n")
    candidats = []
    for rel in filter(None, fichiers):
        if not rel.lower().endswith(".csv") or rel.startswith("cnn/"):
            continue                                  # nos propres fichiers
        chemin = os.path.join(racine, rel)
        try:
            with open(chemin, newline="", encoding="utf-8") as f:
                lecteur = csv.DictReader(f)
                colonnes = set(lecteur.fieldnames or [])
                n = sum(1 for _ in lecteur)
        except Exception:
            continue
        log(f"  fichier modifié : {rel} ({n} lignes)")
        if COLONNES <= colonnes and 1000 <= n <= 5000:
            candidats.append((os.path.getmtime(chemin), rel))
    if not candidats:
        return None
    rel = max(candidats)[1]
    return os.path.relpath(os.path.join(racine, rel), os.getcwd())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-heures", type=float, default=2.0)
    p.add_argument("--intervalle", type=int, default=120, help="secondes entre deux vérifications")
    args = p.parse_args()

    log("===== Attente du push de Thomas =====")
    code, branche = git("rev-parse", "--abbrev-ref", "HEAD")
    log(f"branche locale : {branche}")

    # 1. vos modifications locales d'abord (sinon un pull pourrait être refusé)
    git("add", "-A", ".")
    code, sortie = git("commit", "-m", "Préparation du pipeline : données supplémentaires, graines, ensembles")
    log("commit local de vos modifications : " + ("fait" if code == 0 else "rien à enregistrer"))

    depart = sommets()
    while depart is None:
        time.sleep(args.intervalle)
        depart = sommets()
    log(f"état de départ : {', '.join(f'{b}={c[:7]}' for b, c in depart.items())}")

    # 2. attente
    fin = time.time() + args.max_heures * 3600
    nouveau = {}
    while time.time() < fin:
        time.sleep(args.intervalle)
        actuel = sommets()
        if actuel is None:
            continue
        nouveau = {b: c for b, c in actuel.items() if c != depart.get(b)}
        if nouveau:
            log(f"nouveau push détecté sur : {', '.join(nouveau)}")
            time.sleep(60)                       # laisse à Thomas le temps de finir ses pushs
            break
    else:
        log(f"aucun push après {args.max_heures:g} h : lancement du pipeline sans attendre davantage")

    # 3. récupération
    avant = git("rev-parse", "HEAD")[1]
    if nouveau:
        if "merging" in nouveau:
            code, sortie = git("pull", "--no-rebase", "--no-edit", "origin", "merging")
            if code != 0:
                git("merge", "--abort")
                log(f"pull de merging en CONFLIT, annulé (projet inchangé) : {sortie[:300]}")
            else:
                log("pull de merging : ok")
        if "thomas" in nouveau:
            code, sortie = git("merge", "--no-edit", "origin/thomas")
            if code != 0:
                git("merge", "--abort")
                log(f"fusion de thomas en CONFLIT, annulée (projet inchangé) : {sortie[:300]}")
            else:
                log("fusion de la branche thomas : ok")
        log("dernier commit : " + git("log", "--oneline", "-1")[1])

    # 4. pipeline, avec la nouvelle liste de Thomas si elle est arrivée
    source = nouvelle_liste(avant) if nouveau else None
    cmd = [sys.executable, "-u", "pipeline.py"]
    if source:
        log(f"nouvelle liste de chansons détectée : {source} -> utilisée pour agrandir l'entraînement")
        cmd += ["--source", source]
    else:
        log("pas de nouvelle liste de chansons : sélection dans la liste v2 (200 par genre)")
    log("lancement de " + " ".join(cmd[1:]))
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
