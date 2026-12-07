# Classification de genre et recommandation musicale — 6GEI608

Projet de conception du cours 6GEI608 (Intelligence artificielle et reconnaissance des formes, UQAC, automne 2026).

À partir de l'audio d'une chanson, un **CNN** sur mel-spectrogrammes prédit son genre et des
caractéristiques de type Spotify (énergie, danse, valence, tempo...). Un **k-NN** recommande ensuite
les chansons les plus proches d'une ou plusieurs chansons aimées.

## Structure

| Dossier / fichier | Contenu |
|---|---|
| `app_demo.py` | Interface de démonstration (Streamlit) |
| `cnn/` | Volet CNN : collecte des extraits, entraînement, embeddings, prédiction des features (voir `cnn/README.md`) |
| `scripts/train_knn.py` | Volet k-NN : sélection de caractéristiques (corrélation, ACP), classification, recommandation |
| `data/` | Listes de chansons (jeu Kaggle *Spotify Tracks* regroupé en 10 familles de genres) |
| `figure/` | Figures du volet k-NN |
| `knn_model.pkl` | k-NN de recommandation ajusté (index) sur `data/playlist_1_full_regrouped_v4.csv` |

## Installation (Windows)

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Si PowerShell refuse d'activer l'environnement : `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Données audio

Les extraits audio (30 s, Deezer) ne sont **pas** dans le dépôt (droits d'auteur, taille). Deux façons de les obtenir :

- les régénérer : `cd cnn`, `python donnees_v4.py preparer`, puis
  `python collecte_deezer.py --input Data/chansons_v4.csv --log Data/collecte_v4_log.csv` (~1 h, 3 677 extraits valides) ;
- les recevoir de l'équipe (dossiers `cnn/Data/audio_deezer/` et `cnn/Data/cache_deezer/`).

Les poids du modèle final, les embeddings et les features prédites sont dans `cnn/Data/resultats/` :
**aucun réentraînement n'est nécessaire** pour la démo ni pour la prédiction.

## Utilisation

Interface de démonstration (depuis la racine) :
```
python -m streamlit run app_demo.py
```
On ajoute des chansons (MP3 quelconque ou recherche dans le catalogue), le CNN affiche le genre et les
features de chacune, puis « Recommander » produit une playlist avec extraits de 30 s et liens Spotify.

Analyse d'une chanson en ligne de commande (depuis `cnn/`) :
```
python predire_chanson.py "chemin/vers/chanson.mp3" --recommander
```

Chaîne complète du volet CNN (depuis `cnn/`) :
```
python pipeline.py                       # tout, sans intervention (~4 h) ; détail dans cnn/README.md
python evaluer_tests.py                  # chansons jamais vues (data/manual_testing_samples.csv)
python tester_knn.py                     # k-NN sur les 10 chansons de démonstration
```

Volet k-NN (depuis la racine) :
```
python scripts/train_knn.py
```

## Principaux résultats (CNN)

| Évaluation | Genre exact | Top 3 |
|---|---|---|
| Test (340 chansons, artistes jamais vus) : 3 graines / **moyenne des 3 (utilisée par la démo)** | 52,5 % ± 3,6 / **55,0 %** | — |
| Chansons jamais vues de `manual_testing_samples` (73, sans chansons de fêtes ni doublons) : moyenne des 3 | 50,7 % | 79,5 % |
| Hasard (10 genres) | 10 % | 30 % |

## Recommandation (k-NN)

- Catalogue : liste complète v4 de Thomas (42 279 chansons distinctes), index `knn_model.pkl`.
- Chaque chanson : 8 features standardisées (liveness retirée, imprévisible à partir de l'audio) et son genre,
  avec un poids de 1 (`GENRE_WEIGHT`) ; similarité cosinus.
- Requête : les features prédites par le CNN et ses probabilités de genre normalisées, plutôt que le seul genre
  gagnant. Une chanson nette reste dans son genre, une chanson ambiguë reçoit un mélange des genres hésités.
- Plusieurs chansons d'entrée : une liste par chanson, puis alternance ; ni la chanson elle-même (sous un autre
  titre) ni les doublons ne sont recommandés.
- Choix du poids et de la requête mesurés sur le test de 340 chansons (`cnn/balayage_poids_genre.py`).

Détail de toutes les expériences : `cnn/Data/resultats/resume.csv` et `cnn/README.md`.

## Équipe

- Emeric Renaud — volet CNN, collecte audio, interface de démonstration
- Thomas [nom à compléter] — volet k-NN, sélection de caractéristiques, nettoyage des listes de chansons
