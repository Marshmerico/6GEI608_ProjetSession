# Volet CNN — classification de genre sur spectrogrammes

Toutes les commandes se lancent depuis ce dossier (`cnn/`). Installation : voir le `README.md` à la racine.

## Fichiers

| Fichier | Rôle |
|---|---|
| `collecte_deezer.py` | Télécharge les extraits Deezer de 30 s d'une liste de chansons (`Data/chansons.csv` par défaut) |
| `deezer_dataset.py` | Séparation 80/10/10 par artiste (`Data/split_deezer.csv`), segments de 3 s, mel-spectrogrammes (96 bandes), cache |
| `cnn.py` | Réseau CNN 2D : 4 blocs conv (BatchNorm et Dropout en option), méthode `embed` (128 valeurs) |
| `cnn_train_deezer.py` | Entraînement, validation, arrêt anticipé, test, matrice de confusion (options : `--feature mfcc`, `--no-batchnorm`, `--dropout`, `--weight-decay`, `--augment`) |
| `resume_resultats.py` | Tableau de toutes les expériences (`Data/resultats/resume.csv`) |
| `export_embeddings.py` | Embeddings du CNN : 128 valeurs par chanson (centrées, norme 1) |
| `tempo_audio.py` | Tempo mesuré sur le signal (détection des temps, librosa) |
| `regression_features.py` | PMC : embeddings → 9 features de type Spotify, pour le k-NN |
| `predire_chanson.py` | Analyse d'un fichier audio quelconque : genre, top 3, features (`--recommander` : k-NN) |
| `evaluer_tests.py` | Évaluation sur les chansons jamais vues de `../data/manual_testing_samples.csv` |
| `renommer_extraits.py` | Renomme des extraits de test en « Artiste - Titre.mp3 » |
| `donnees_supplementaires.py` | Agrandit l'entraînement (listes v3) sans toucher à la validation ni au test |
| `ensemble.py` | Moyenne ± écart-type de plusieurs entraînements, et ensemble (moyenne des probabilités) |
| `pipeline.py` | Séquence complète sans intervention : données supplémentaires, entraînements, évaluations |

| Données | Contenu |
|---|---|
| `Data/chansons.csv` | Liste des 2 000 chansons (features Spotify, genre) utilisée pour la collecte |
| `Data/collecte_log.csv` | Résultat de la collecte : 1 812 extraits valides (`ok`), 180 introuvables, 8 exclus |
| `Data/split_deezer.csv` | Séparation commune entraînement / validation / test (1 449 / 181 / 182 chansons, aucun artiste partagé) |
| `Data/collecte_tests_log.csv` | Collecte des chansons de test manuelles (86 extraits sur 100) |
| `Data/resultats/` | Poids, résultats (json), matrices de confusion, embeddings et features du modèle final |

L'audio (`Data/audio_deezer/`, `Data/audio_tests/`) et le cache (`Data/cache_deezer/`) ne sont pas dans le dépôt.

## Chaîne complète

```
python collecte_deezer.py                 # ~20 min ; MP3 dans Data/audio_deezer/
python deezer_dataset.py                  # séparation par artiste
python cnn_train_deezer.py --weight-decay 1e-4 --augment --dropout 0.5   # modèle final
python resume_resultats.py
python export_embeddings.py
python tempo_audio.py                     # ~15 min, une fois
python regression_features.py
python evaluer_tests.py
```

Le modèle final est `mel_do0.5_wd0.0001_aug` (mel-spectrogrammes, BatchNorm, dropout 0,5,
weight decay 1e-4, SpecAugment) : c'est le meilleur en validation, et le modèle par défaut des scripts.

## Résultats

Classification (test, 182 chansons d'artistes jamais vus à l'entraînement) :

| Expérience | Par segment (3 s) | Par chanson (vote) |
|---|---|---|
| **Final : wd 1e-4 + SpecAugment + dropout 0,5** | **47,0 %** | **54,4 %** |
| Référence : BatchNorm, dropout 0,3 | 40,3 % | 52,7 % |
| MFCC au lieu du mel | 44,0 % | 51,1 % |
| Weight decay seul | 42,3 % | 49,5 % |
| SpecAugment seul | 43,4 % | 47,8 % |
| Sans BatchNorm ni dropout | 40,1 % | 47,3 % |

Plusieurs graines (même configuration finale, même test) et ensembles :

| Entraînement | Graines | Par chanson | Par segment | Ensemble (chansons / segments) |
|---|---|---|---|---|
| 1 449 chansons (actuel) | 3 | 53,1 % ± 1,4 | 46,6 % ± 0,8 | 53,8 % / 49,8 % |
| 3 068 chansons (agrandi, `_plus`) | 2 | 55,5 % ± 3,9 | 47,2 % ± 0,3 | 55,5 % / 47,9 % |

Doubler l'entraînement ne donne qu'un gain de 1 à 2 points, dans la variation entre graines :
la quantité de données n'est pas le facteur limitant.

Chansons jamais vues (`manual_testing_samples`, 86 extraits) : 48,8 % de genre exact, 79,1 % dans le top 3
(modèle agrandi : 48,8 % et 77,9 %).

Recommandation (precision@10 de genre, test) : embeddings CNN 38,4 %, features Spotify 28,0 %, hasard 10 %.

Prédiction des features (R², test) : loudness 0,85, energy 0,82, acousticness 0,74, danceability 0,63,
instrumentalness 0,63, valence 0,56, speechiness 0,38, liveness ≈ 0 ; tempo mesuré sur le signal
(65 % à ±4 %, 82 % en acceptant le double ou la moitié).

## Sources

- Première version du réseau et du chargement audio inspirée de : EnrcDamn, *MusicGenreClassifier-PyTorch*,
  https://github.com/EnrcDamn/MusicGenreClassifier-PyTorch (prototype sur GTZAN, retiré du dépôt depuis).
- K. Choi, G. Fazekas, M. Sandler, « Explaining deep convolutional neural networks on music classification », arXiv:1607.02444, 2016.
- M. Won et al., « Evaluation of CNN-based Automatic Music Tagging Models », arXiv:2006.00751, 2020.
- D. S. Park et al., « SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition », Interspeech 2019.
