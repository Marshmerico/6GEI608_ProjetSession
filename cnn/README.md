# Volet CNN — classification de genre sur spectrogrammes

Toutes les commandes se lancent depuis ce dossier (`cnn/`). Installation : voir le `README.md` à la racine.

## Fichiers

| Fichier | Rôle |
|---|---|
| `collecte_deezer.py` | Télécharge les extraits Deezer de 30 s d'une liste de chansons (reprise possible, log par chanson) |
| `donnees_v4.py` | Jeu final : liste v4 nettoyée de Thomas, reprise des extraits déjà téléchargés, séparation 80/10/10 par artiste (`Data/split_deezer_v4.csv`) |
| `deezer_dataset.py` | Segments de 3 s, mel-spectrogrammes (96 bandes), cache ; première séparation (`Data/split_deezer.csv`) |
| `cnn.py` | Réseau CNN 2D : 4 blocs conv (BatchNorm et Dropout en option), méthode `embed` (128 valeurs) |
| `cnn_train_deezer.py` | Entraînement, validation, arrêt anticipé, test, matrice de confusion (options : `--feature mfcc`, `--no-batchnorm`, `--dropout`, `--weight-decay`, `--augment`, `--seed`, `--split-file`) |
| `resume_resultats.py` | Tableau de toutes les expériences (`Data/resultats/resume.csv`) |
| `export_embeddings.py` | Embeddings du CNN : 128 valeurs par chanson (centrées, norme 1) |
| `tempo_audio.py` | Tempo mesuré sur le signal (détection des temps, librosa) |
| `regression_features.py` | PMC : embeddings → 9 features de type Spotify, pour le k-NN |
| `predire_chanson.py` | Analyse d'un fichier audio quelconque : genre, top 3, features (`--recommander` : k-NN) |
| `evaluer_tests.py` | Évaluation sur des chansons jamais vues (`../data/manual_testing_samples.csv` par défaut, ou `--log/--samples`) |
| `tester_knn.py` | k-NN de recommandation sur 10 chansons : vraies features (k-NN seul) contre features prédites par le CNN |
| `renommer_extraits.py` | Renomme des extraits de test en « Artiste - Titre.mp3 » |
| `extrait_manuel.py` | Télécharge un extrait Deezer choisi à la main quand la recherche automatique échoue |
| `donnees_supplementaires.py` | Essai précédent : entraînement agrandi (`Data/split_deezer_plus.csv`), validation et test inchangés |
| `ensemble.py` | Moyenne ± écart-type de plusieurs entraînements, et ensemble (moyenne des probabilités) sur un même test |
| `pipeline.py` | Séquence complète sans intervention (liste v4 : collecte, séparation, 3 graines, évaluations) |

| Données | Contenu |
|---|---|
| `Data/chansons_v4.csv` | Liste v4 de Thomas (4 000 chansons, 400 par genre) moins les chansons et artistes des tests manuels : 3 872 |
| `Data/collecte_v4_log.csv` | Collecte v4 : 3 677 extraits valides |
| `Data/split_deezer_v4.csv` | Séparation finale : 3 032 / 305 / 340 chansons, aucun artiste partagé |
| `Data/chansons.csv`, `Data/collecte_log.csv`, `Data/split_deezer.csv` | Premier jeu (2 000 chansons, 1 812 extraits, 1 449 / 181 / 182) |
| `Data/chansons_supplementaires.csv`, `Data/split_deezer_plus.csv` | Essai d'entraînement agrandi (3 068 chansons) |
| `Data/collecte_tests_log.csv` | Chansons de test manuelles (86 extraits sur 100) |
| `Data/tests_10.csv`, `Data/collecte_tests10_log.csv` | Les 10 chansons de la démonstration (une par genre) |
| `Data/resultats/` | Poids, résultats (json), matrices de confusion, embeddings, features prédites, journal du pipeline |

L'audio (`Data/audio_deezer/`, `Data/audio_tests/`) et le cache (`Data/cache_deezer/`) ne sont pas dans le dépôt.

## Chaîne complète

```
python pipeline.py                        # tout, sans intervention (~4 h), ou étape par étape :

python donnees_v4.py preparer
python collecte_deezer.py --input Data/chansons_v4.csv --log Data/collecte_v4_log.csv
python donnees_v4.py split
python cnn_train_deezer.py --weight-decay 1e-4 --augment --dropout 0.5 --split-file Data/split_deezer_v4.csv --suffixe v4
python tempo_audio.py Data/split_deezer_v4.csv
python export_embeddings.py
python regression_features.py
python evaluer_tests.py
python resume_resultats.py
```

Le modèle final est `mel_do0.5_wd0.0001_aug_v4` : mel-spectrogrammes, BatchNorm, dropout 0,5,
weight decay 1e-4, SpecAugment (configuration choisie en validation sur le premier jeu), entraîné sur la
liste v4 nettoyée. C'est le modèle par défaut des scripts et de la démo.

## Résultats

### 1. Choix de la configuration (premier jeu, test de 182 chansons d'artistes jamais vus)

| Expérience | Par segment (3 s) | Par chanson (vote) |
|---|---|---|
| **wd 1e-4 + SpecAugment + dropout 0,5** | **47,0 %** | **54,4 %** |
| Référence : BatchNorm, dropout 0,3 | 40,3 % | 52,7 % |
| MFCC au lieu du mel | 44,0 % | 51,1 % |
| Weight decay seul | 42,3 % | 49,5 % |
| SpecAugment seul | 43,4 % | 47,8 % |
| Sans BatchNorm ni dropout | 40,1 % | 47,3 % |

Plusieurs graines sur ce test : 53,1 % ± 1,4 (1 449 chansons), 55,5 % ± 3,9 (3 068 chansons, `_plus`).
Doubler l'entraînement ne donnait qu'un gain dans la variation entre graines.

### 2. Données nettoyées (v4) : tous les modèles sur le même test de 340 chansons

Aucun des modèles n'a vu d'artiste de ce test (les artistes gardent leur ensemble d'une séparation à l'autre).

| Modèles (configuration finale) | Entraînement | Par chanson | Ensemble |
|---|---|---|---|
| Premier jeu, 3 graines | 1 449 chansons | 42,3 % (43,5 / 41,2 / 42,1) | — |
| Agrandi, 2 graines | 3 068 chansons (listes v3, non nettoyées) | 50,3 % (50,3 / 50,3) | — |
| **Liste v4, 3 graines** | **3 032 chansons nettoyées** | **52,5 % ± 3,6** (53,2 / 48,5 / 55,6) | **55,0 %** |

À taille égale, le nettoyage apporte environ 2 points (de l'ordre de la variation entre graines) ;
face au premier jeu, la quantité et le nettoyage ensemble apportent environ 10 points.

### 3. Chansons jamais vues (`manual_testing_samples`)

Le test est nettoyé par `evaluer_tests.py` : 12 chansons de fêtes (retirées des données d'entraînement
par Thomas, donc hors de la distribution) et 1 doublon en sont retirés, il reste 73 extraits.

| Modèle | Genre exact | Top 3 |
|---|---|---|
| **Moyenne des 3 graines v4 (démo)** | **50,7 %** | **79,5 %** |
| v4, graines 42 / 1 / 2 | 45,2 / 47,9 / 50,7 % | 72,6 / 79,5 / 78,1 % |
| Premier jeu | 45,2 % | 75,3 % |

Sur 73 chansons, l'incertitude est d'environ ±11 points : ce test ne départage pas les modèles. La graine 42
prédit trop souvent Latin (17 fois sur 86 contre 4 pour la graine 2) ; la moyenne des trois corrige ce biais,
d'où son emploi dans la démo (`ENSEMBLES` de `predire_chanson.py`).

### 4. Features et recommandation (modèle final, test de 340 chansons)

Prédiction des features (R², PMC) : loudness 0,83, energy 0,81, acousticness 0,74, instrumentalness 0,71,
danceability 0,64, valence 0,56, speechiness 0,46, liveness ≈ 0 ; tempo mesuré sur le signal :
66 % à ±4 %, 81 % en acceptant le double ou la moitié.

Recommandation (precision@10 de genre) : embeddings CNN 36,1 %, features Spotify 27,3 %, hasard 10 %.
k-NN sans le genre : 27,3 % avec les vraies features, 28,1 % avec les features prédites (8 features, sans liveness).

Poids du genre dans le k-NN (catalogue v4, `balayage_poids_genre.py`) : avec les vraies features, 64 % de
recommandations du vrai genre à 0,5 et 95 % à 1 ; dans la chaîne complète, le poids ne change pas la proximité
musicale (distance stable vers 2,1), il ne fait que gagner en cohérence de genre (42 % à 0,5, 53 % à 1).
Requête de genre (poids 1, chaîne complète) : genre gagnant 54,6 % du vrai genre et 1,06 genre par playlist ;
probabilités brutes 49,4 % et 2,0 ; **probabilités normalisées (démo) 52,9 % et 1,5**.

### 5. Test d'écoute (10 chansons, une par genre, notes sur 10)

Chaîne complète CNN → k-NN : 6,05 en moyenne ; k-NN seul avec les vraies features Spotify : 5,15
(chaîne complète mieux notée sur 7 chansons ; test t apparié p = 0,05). Notes données avec le modèle
du premier jeu et l'ancien k-NN (poids du genre 0,5) ; la difficulté dépend surtout du genre (R&B et Reggae
faibles dans les deux cas).

### 6. Limite principale : le regroupement des genres

Le jeu Kaggle étiquette chaque chanson par la playlist où elle a été trouvée. Plusieurs de ces genres décrivent
une langue ou un pays, pas un son : dans l'entraînement v4, Hip-Hop & Rap contient 181 chansons « french » et
150 « hardcore » pour 54 « hip-hop » ; Latin 155 « spanish » ; R&B, Soul & Funk 158 « disco » pour 25 « r-n-b » ;
Classical & Instrumental 85 % de piano et d'ambiance. Le CNN apprend donc des familles floues : R&B (36 %) et
Pop (15 %) sont mal reconnus, et une danse orchestrale de Mozart est prise pour du tango (Latin).

## Sources

- Première version du réseau et du chargement audio inspirée de : EnrcDamn, *MusicGenreClassifier-PyTorch*,
  https://github.com/EnrcDamn/MusicGenreClassifier-PyTorch (prototype sur GTZAN, retiré du dépôt depuis).
- K. Choi, G. Fazekas, M. Sandler, « Explaining deep convolutional neural networks on music classification », arXiv:1607.02444, 2016.
- M. Won et al., « Evaluation of CNN-based Automatic Music Tagging Models », arXiv:2006.00751, 2020.
- D. S. Park et al., « SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition », Interspeech 2019.
