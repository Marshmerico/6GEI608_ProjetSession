"""
Jeu de données v5 : un corpus cohérent de vraies chansons, en 9 familles équilibrées, regroupées selon
le SON et non selon la langue ou le pays.

Le jeu Kaggle étiquette chaque chanson par la playlist Spotify où elle a été trouvée. Plusieurs de ces
étiquettes décrivent une langue ou un pays (« french », « spanish », « british »…) ou ne contiennent pas
ce que leur nom annonce (« r-n-b » = drill et succès des années 50, « dub » = dubstep, « blues » = surtout
du blues-rock). Ici, chaque famille ne garde que des genres d'origine qui décrivent un style (FAMILLES).

Base : la liste de Thomas (playlist_2_curated_v4.csv), prise en priorité, complétée par sa liste
complète v4 (sans Noël, musique pour enfants ni relaxation) et, pour Latin seulement, par la v2.
Nettoyage :
  - mots-clés (fêtes, enfants, sommeil, guérison, karaoké…), anime, jeux vidéo, bandes originales ;
  - écritures non latines et lettres turques (chansons peu connues ici) ;
  - cohérence par artiste (Deep Purple n'est pas du blues) ; blues calme seulement ; opéra classique
    seulement (pas Il Divo) ; sous-genres instrumentaux sans chanteurs (pas Elton John en « piano ») ;
  - hors de la liste de Thomas : popularité >= POP_MIN, au plus 5 chansons par artiste.
Hip-Hop et R&B forment une seule famille (« Hip-Hop & R&B », comme chez Billboard) : il n'y a pas
assez de vraies chansons de rap connues pour une famille à part.

    python donnees_v5.py preparer   # catalogue, liste d'entraînement, log prérempli, tests réétiquetés
    python collecte_deezer.py --input Data/chansons_v5.csv --log Data/collecte_v5_log.csv
    python donnees_v5.py split      # Data/split_deezer_v5.csv

Sorties de preparer :
    ../data/catalogue_v5.csv          catalogue complet pour le k-NN (genre v5 dans track_genre)
    Data/chansons_v5.csv              liste d'entraînement : jusqu'à 250 chansons par famille
    Data/collecte_v5_log.csv          extraits déjà téléchargés repris (rien à retélécharger)
    Data/collecte_tests_v5_log.csv    tests manuels avec leur genre v5 (pour evaluer_tests.py --log)
    Data/tests_10_v5.csv              les 10 chansons de démonstration avec leur genre v5
    Data/collecte_tests10_v5_log.csv  leurs extraits, avec le genre v5
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

FAMILLES = {
    "Classical & Instrumental": ["classical", "opera", "piano", "ambient", "guitar"],
    "Country & Folk": ["country", "bluegrass", "honky-tonk", "folk", "acoustic", "singer-songwriter"],
    "Electronic & Dance": ["edm", "house", "deep-house", "progressive-house", "chicago-house", "techno",
                           "minimal-techno", "detroit-techno", "trance", "dubstep", "drum-and-bass",
                           "electro", "electronic", "breakbeat", "hardstyle", "club", "idm", "trip-hop", "dub"],
    "Hip-Hop & R&B": ["hip-hop", "soul"],
    "Jazz & Blues": ["jazz", "blues"],
    "Latin": ["latin", "latino", "salsa", "reggaeton", "tango"],
    "Pop": ["pop", "synth-pop", "indie-pop", "power-pop", "k-pop"],
    "Reggae & World": ["reggae", "dancehall"],
    "Rock & Metal": ["rock", "alt-rock", "hard-rock", "punk", "punk-rock", "grunge", "metal", "heavy-metal",
                     "metalcore", "death-metal", "black-metal", "emo", "garage", "goth", "industrial",
                     "psych-rock", "rock-n-roll", "rockabilly", "grindcore"],
}
FAMILLE = {g: f for f, gs in FAMILLES.items() for g in gs}
# Exclus après écoute des artistes les plus populaires de chaque genre Spotify :
#   r-n-b = drill new-yorkaise + succès des années 50 ; ska = surtout du punk ; afrobeat = afro-funk et latin ;
#   « dub » est en fait du dubstep (Excision, ILLENIUM) -> Electronic.
# Sous-genres « instrumentaux » de Classical : on écarte les chansons chantées (Elton John, Billy Joel en « piano »).
INSTRUMENTAUX = {"piano", "guitar", "ambient"}
SEUIL_INSTRUMENTAL = 0.5
SEUIL_ARTISTE = 0.5     # part minimale des chansons de l'artiste dans la famille (cohérence par artiste)
# « blues » Spotify = surtout du blues-rock (Deep Purple, ZZ Top) : on ne garde en Jazz & Blues que le blues
# calme et acoustique (Ella Fitzgerald, Nina Simone, Etta James) ; le reste passe en Rock & Metal.
BLUES_CALME = {"energy": 0.6, "acousticness": 0.3}
# reprises « de série » et chansons gadgets
ARTISTES_EXCLUS = r"glee cast|kidz bop|rockabye baby|twinkle twinkle|the countdown kids|cocomelon"
TITRES_GADGETS = r"halloween|spooky|scary skeleton"
# corpus cohérent : pas de musique d'anime, de jeu vidéo ou de bande originale, pas d'écritures non latines
# (chansons japonaises, chinoises, coréennes, indiennes… souvent inconnues ici), pas de versions « effet »
BO_ANIME = (r"anime|opening|ending|\bop\b|\bost\b|soundtrack|from \"|from “|from the motion|tv size|tv ver|"
            r"\btheme\b|bgm|vocaloid|hatsune|nightcore|slowed|sped up|reverb|8d audio|lofi|lo-fi|phonk|"
            r"type beat|movie|netflix|video game|pokemon")
ECRITURES_NON_LATINES = (r"[\u0370-\u03ff\u0400-\u04ff\u0590-\u06ff\u0900-\u0dff\u0e00-\u0e7f\u1100-\u11ff"
                         r"\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uff00-\uffef\u011e\u011f\u0130\u0131\u015e\u015f]")
CURATED = "../data/playlist_2_curated_v4.csv"     # la liste de Thomas : prise en priorité
POP_MIN = 30                                      # chansons ajoutées hors de sa liste : connues seulement
# poids des sous-genres dans la sélection d'entraînement (1 par défaut) : plus de classique orchestral
POIDS_SOUS_GENRE = {"classical": 3, "opera": 2}
COMPLEMENT_V2 = ["salsa", "reggaeton", "latin", "latino", "tango"]
# musique régionale brésilienne (forró, pagode, sertanejo, samba, mpb) : exclue, peu connue ici
# même esprit que le nettoyage de Thomas : fêtes, enfants, relaxation
INDESIRABLES = (r"christmas|navidad|natal|noel|xmas|santa claus|reindeer|snowman|jingle bell|mistletoe|sleigh|"
                r"weihnacht|villancico|baby shark|nursery|lullaby|wiegenlied|berceuse|kids|children's|infantil|"
                r"niños|bambini|cocomelon|sleep|meditation|relax|relajación|siesta|spa music|white noise|"
                r"rain sounds|nature sounds|yoga|reiki|healing|chakra|\d+ ?hz\b|binaural|asmr|for the brain|"
                r"study music|focus music|peaceful moments|karaoke|8-bit|music box")

V4 = "../data/playlist_1_full_regrouped_v4.csv"
V2 = "../data/playlist_1_full_regrouped_v2.csv"
MANUELS = ["../data/manual_testing_samples.csv", "../data/manual_testing_samples_v2.csv"]
ANCIENS_LOGS = ["Data/collecte_log.csv", "Data/collecte_supplementaires_log.csv", "Data/collecte_v4_log.csv"]
CATALOGUE = "../data/catalogue_v5.csv"
CHANSONS = "Data/chansons_v5.csv"
LOG = "Data/collecte_v5_log.csv"
SPLIT = "Data/split_deezer_v5.csv"
LOG_TESTS, LOG_TESTS_V5 = "Data/collecte_tests_log.csv", "Data/collecte_tests_v5_log.csv"
TESTS_10, TESTS_10_V5 = "Data/tests_10.csv", "Data/tests_10_v5.csv"
LOG_10, LOG_10_V5 = "Data/collecte_tests10_log.csv", "Data/collecte_tests10_v5_log.csv"
PAR_FAMILLE = 250
MAX_PAR_ARTISTE = 5
LOG_FIELDS = ["track_id", "artist", "title", "genre", "statut", "deezer_id", "deezer_artist",
              "deezer_title", "score", "fichier", "raison"]


def premier_artiste(s):
    return s.fillna("").astype(str).str.split(";").str[0].str.strip()


def lire(path):
    d = pd.read_csv(path)
    return d.drop(columns=[c for c in d.columns if c.startswith("Unnamed")])


def indesirable(d):
    """Fêtes, enfants, relaxation… d'après le titre et l'album (pas l'artiste : « Sleeping At Last »)."""
    texte = (d["track_name"].fillna("") + " " + d["album_name"].fillna("")).str.lower()
    return texte.str.contains(INDESIRABLES, regex=True)


def famille_des_artistes():
    """Pour chaque artiste (premier nommé), part de ses chansons dans chaque famille, sur tout le jeu
    Kaggle (liste v2). Sert à repérer les chansons d'un artiste rangées dans une famille qui n'est pas la sienne
    (Deep Purple en « blues », Elton John en « piano »)."""
    v2 = lire(V2).drop_duplicates("track_id")
    v2["fam"] = v2["original_genre"].map(FAMILLE)
    v2 = v2.dropna(subset=["fam"])
    return v2.groupby(premier_artiste(v2["artists"])).fam.value_counts(normalize=True)


def nettoyer(cat, parts):
    """Retire les chansons indésirables et les chansons chantées des sous-genres instrumentaux ;
    ajoute la part de la famille chez l'artiste et sa famille majoritaire."""
    n = len(cat)
    cat = cat[~indesirable(cat)]
    cat = cat[~cat["artists"].str.lower().str.contains(ARTISTES_EXCLUS, regex=True, na=False)]
    cat = cat[~cat["track_name"].str.lower().str.contains(TITRES_GADGETS, regex=True, na=False)]
    titre_album = cat["track_name"].fillna("") + " " + cat["album_name"].fillna("")
    cat = cat[~titre_album.str.lower().str.contains(BO_ANIME, regex=True)]
    cat = cat[~(titre_album + " " + cat["artists"].fillna("")).str.contains(ECRITURES_NON_LATINES, regex=True)]
    chantees = cat["original_genre"].isin(INSTRUMENTAUX) & (cat["instrumentalness"] < SEUIL_INSTRUMENTAL)
    cat = cat[~chantees].copy()
    a1 = premier_artiste(cat["artists"])
    cat["part_artiste"] = [parts.get((a, f), 0.0) for a, f in zip(a1, cat["track_genre"])]
    majoritaire = parts.groupby(level=0).idxmax().map(lambda t: t[1])
    cat["famille_artiste"] = a1.map(majoritaire)
    # opéra : interprètes classiques seulement (ceux qu'on trouve aussi en « classical ») ; la pop d'opéra
    # (Il Divo, Celtic Thunder, Josh Groban) est rangée en Pop
    v2 = lire(V2)
    classiques = set(premier_artiste(v2.loc[v2["original_genre"] == "classical", "artists"]))
    popera = (cat["original_genre"] == "opera") & ~a1.isin(classiques)
    cat.loc[popera, ["famille_artiste", "part_artiste"]] = ["Pop", 0.0]
    rock = (cat["original_genre"] == "blues") & ((cat["energy"] >= BLUES_CALME["energy"])
                                                | (cat["acousticness"] <= BLUES_CALME["acousticness"]))
    cat.loc[rock, ["famille_artiste", "part_artiste"]] = ["Rock & Metal", 0.0]
    print(f"Nettoyage : {n - len(cat)} chansons retirées ({chantees.sum()} chantées dans un sous-genre "
          f"instrumental) ; {popera.sum()} pop d'opéra et {rock.sum()} blues-rock à reclasser")
    return cat


def catalogue():
    v4 = lire(V4).drop_duplicates("track_id")
    v2 = lire(V2).drop_duplicates("track_id")
    ajout = v2[v2["original_genre"].isin(COMPLEMENT_V2) & ~v2["track_id"].isin(v4["track_id"])]
    ajout = ajout[~indesirable(ajout)]
    cat = pd.concat([v4, ajout], ignore_index=True)
    cat["track_genre_v4"] = cat["track_genre"]
    cat["track_genre"] = cat["original_genre"].map(FAMILLE)
    exclus = cat["track_genre"].isna()
    print(f"Catalogue : {len(v4)} chansons v4 + {len(ajout)} latines reprises de la v2 ; "
          f"{exclus.sum()} exclues (genre de langue, de pays ou d'humeur)")
    cat = cat[~exclus].reset_index(drop=True)
    cat = nettoyer(cat, famille_des_artistes())
    # catalogue du k-NN : une chanson rangée hors de la famille de son artiste prend la famille de l'artiste
    reclasse = (cat["part_artiste"] < SEUIL_ARTISTE) & cat["famille_artiste"].notna()
    cat["genre_kaggle"] = cat["track_genre"]
    cat.loc[reclasse, "track_genre"] = cat.loc[reclasse, "famille_artiste"]
    print(f"Catalogue : {reclasse.sum()} chansons reclassées dans la famille de leur artiste")
    return cat.reset_index(drop=True)


def selection(cat, deja):
    """Jusqu'à PAR_FAMILLE chansons par famille, en alternant les sous-genres (pondérés) pour la
    diversité ; dans un sous-genre, d'abord les chansons de la liste de Thomas, puis celles dont l'extrait
    est déjà téléchargé, puis les plus populaires (au moins POP_MIN hors de sa liste)."""
    manuels = pd.concat([lire(m) for m in MANUELS if os.path.exists(m)], ignore_index=True)
    c = cat.drop_duplicates(["track_name", "artists"]).copy()
    # entraînement : étiquettes sûres seulement (artiste cohérent, pas reclassé), chansons « normales »
    c = c[(c["part_artiste"] >= SEUIL_ARTISTE) & (c["track_genre"] == c["genre_kaggle"])]
    c = c[c["duration_ms"].between(60_000, 600_000) & (c["speechiness"] <= 0.66) & (c["tempo"] > 0)]
    c["a1"] = premier_artiste(c["artists"])
    c = c[~c["track_id"].isin(manuels["track_id"]) & ~c["a1"].isin(premier_artiste(manuels["artists"]))]
    c["thomas"] = c["track_id"].isin(lire(CURATED)["track_id"])
    c = c[c["thomas"] | (c["popularity"] >= POP_MIN)]
    c["audio"] = c["track_id"].isin(deja)
    choix = []
    for fam, d in c.groupby("track_genre"):
        files = {g: x.sort_values(["thomas", "audio", "popularity"], ascending=False)
                 for g, x in d.groupby("original_genre")}
        ordre = [g for g in files for _ in range(POIDS_SOUS_GENRE.get(g, 1))]
        pos = {g: 0 for g in files}
        par_artiste, pris = {}, []
        while len(pris) < PAR_FAMILLE and any(pos[g] < len(files[g]) for g in files):
            for g in ordre:
                while pos[g] < len(files[g]):
                    row = files[g].iloc[pos[g]]
                    pos[g] += 1
                    if par_artiste.get(row["a1"], 0) < MAX_PAR_ARTISTE:
                        par_artiste[row["a1"]] = par_artiste.get(row["a1"], 0) + 1
                        pris.append(row)
                        break
                if len(pris) >= PAR_FAMILLE:
                    break
        choix.append(pd.DataFrame(pris))
    sel = pd.concat(choix)
    print("Chansons de la liste de Thomas par famille :", sel.groupby("track_genre")["thomas"].sum().astype(int).to_dict())
    sel = sel.drop(columns=["a1", "audio", "thomas", "part_artiste", "famille_artiste", "genre_kaggle"])
    return sel


def reetiqueter_tests():
    """Tests manuels et chansons de démonstration avec leur genre v5 (exclus si genre non musical)."""
    manuels = pd.concat([lire(m) for m in MANUELS if os.path.exists(m)]).drop_duplicates("track_id")
    fam = manuels.set_index("track_id")["original_genre"].map(FAMILLE)
    if os.path.exists(LOG_TESTS):
        log = pd.read_csv(LOG_TESTS, dtype=str, keep_default_na=False)
        log["genre"] = log["track_id"].map(fam)
        log = log[log["genre"].notna()]
        log.to_csv(LOG_TESTS_V5, index=False)
        print(f"Tests manuels v5 : {(log['statut'] == 'ok').sum()} extraits gardés -> {LOG_TESTS_V5}")
    if os.path.exists(TESTS_10):
        t = pd.read_csv(TESTS_10)
        t["genre_v4"] = t["track_genre"]
        t["track_genre"] = t["original_genre"].map(FAMILLE)
        t.to_csv(TESTS_10_V5, index=False)
        if os.path.exists(LOG_10):
            l10 = pd.read_csv(LOG_10, dtype=str, keep_default_na=False)
            l10["genre"] = l10["track_id"].map(t.set_index("track_id")["track_genre"])
            l10[l10["genre"].notna()].to_csv(LOG_10_V5, index=False)
        print("Chansons de démonstration (genre v4 -> v5) :")
        for _, r in t.iterrows():
            print(f"  {r['artists'].split(';')[0][:22]:22s} {r['track_name'][:30]:30s} "
                  f"{r['genre_v4']:26s} -> {r['track_genre'] if isinstance(r['track_genre'], str) else 'exclue (' + r['original_genre'] + ')'}")


def preparer():
    cat = catalogue()
    cat.to_csv(CATALOGUE, index=False)
    print(f"-> {CATALOGUE} : {cat.drop_duplicates(['track_name', 'artists']).shape[0]} chansons distinctes")
    print(cat.drop_duplicates(["track_name", "artists"]).groupby("track_genre").size().to_string())

    anciens = pd.concat([pd.read_csv(l, dtype=str, keep_default_na=False) for l in ANCIENS_LOGS
                         if os.path.exists(l)], ignore_index=True)
    ok = anciens[anciens["statut"].isin(["ok", "exclu"])]
    ok = ok[(ok["statut"] == "exclu") | ok["fichier"].map(lambda f: os.path.exists(f.replace("\\", "/")))]
    sel = selection(cat, set(ok.loc[ok["statut"] == "ok", "track_id"]))
    sel.to_csv(CHANSONS)
    print(f"\n-> {CHANSONS} : {len(sel)} chansons")
    print(sel.groupby(["track_genre", "original_genre"]).size().to_string())

    # reprise des extraits déjà téléchargés ; le genre du log devient le genre v5
    log = ok[ok["track_id"].isin(sel["track_id"])].drop_duplicates("track_id").copy()
    log["genre"] = log["track_id"].map(sel.set_index("track_id")["track_genre"])
    if os.path.exists(LOG):                                # reprise : garder ce que la collecte v5 a déjà fait
        actuel = pd.read_csv(LOG, dtype=str, keep_default_na=False)
        log = pd.concat([actuel, log[~log["track_id"].isin(actuel["track_id"])]])
    log = log.reindex(columns=LOG_FIELDS, fill_value="")
    log.to_csv(LOG, index=False)
    reste = (~sel["track_id"].isin(log.loc[log["statut"].isin(["ok", "exclu"]), "track_id"])).sum()
    print(f"\nLog {LOG} : {(log['statut'] == 'ok').sum()} extraits repris, {reste} à télécharger")
    reetiqueter_tests()


def split(seed=42):
    chansons = pd.read_csv(CHANSONS, index_col=0)
    genre = chansons.set_index("track_id")["track_genre"]
    log = pd.read_csv(LOG, dtype=str, keep_default_na=False)
    ok = log[(log["statut"] == "ok") & log["track_id"].isin(chansons["track_id"])]
    ok = ok[ok["fichier"].map(lambda f: os.path.exists(f.replace("\\", "/")))]
    n = len(ok)
    ok = ok.drop_duplicates("deezer_id").reset_index(drop=True)       # même audio pour deux track_id
    print(f"{n} extraits ; {n - len(ok)} doublons d'audio retirés")
    genres = sorted(FAMILLES)
    songs = pd.DataFrame({"track_id": ok["track_id"], "artist": ok["artist"], "title": ok["title"],
                          "genre": ok["track_id"].map(genre), "fichier": ok["fichier"]})
    songs["label"] = songs["genre"].map({g: i for i, g in enumerate(genres)})
    fold = np.zeros(len(songs), dtype=int)
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    for k, (_, idx) in enumerate(sgkf.split(songs, songs["label"], groups=songs["artist"])):
        fold[idx] = k
    songs["split"] = np.select([fold == 0, fold == 1], ["test", "val"], default="train")
    songs[["track_id", "artist", "title", "genre", "label", "fichier", "split"]].to_csv(SPLIT, index=False)
    commun = set(songs[songs.split == "train"].artist) & set(songs[songs.split != "train"].artist)
    print(f"-> {SPLIT} : {songs['split'].value_counts().to_dict()} ; artistes partagés : {len(commun)}")
    print(songs.groupby(["genre", "split"]).size().unstack().to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("etape", choices=["preparer", "split"])
    args = p.parse_args()
    preparer() if args.etape == "preparer" else split()
