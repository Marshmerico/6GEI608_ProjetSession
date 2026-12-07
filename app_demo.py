"""
Démo du projet 6GEI608 : classification de genre (CNN) et recommandation (k-NN).

Disposition :
  - en haut à gauche, la playlist d'entrée : on ajoute des chansons avec « + »
    (un MP3 quelconque, ou une recherche dans nos chansons) ;
  - à droite, l'évaluation du CNN pour chaque chanson (genre prédit et features) ;
  - « Recommander » + nombre de chansons ;
  - en bas, la playlist recommandée : chanson, features, extrait de 30 s, lien Spotify.

Catalogue de recommandation (barre latérale) :
  - liste complète v4 (par défaut) : k-NN de scripts/train_knn.py sur 42 279 chansons distinctes,
    extraits chargés depuis Deezer à la demande ;
  - chansons collectées : 3 677 chansons de la liste v4 dont l'extrait est sur le disque
    (cnn/Data/audio_deezer/), pour écouter sans réseau.

Lancement, depuis la racine du dépôt :
    pip install streamlit
    python -m streamlit run app_demo.py
"""

import os
import sys
import tempfile
import urllib.parse

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = os.path.dirname(os.path.abspath(__file__))
CNN_DIR = os.path.join(ROOT, "cnn")
sys.path.insert(0, CNN_DIR)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)                                    # le k-NN de Thomas utilise des chemins relatifs à la racine

import predire_chanson                            # noqa: E402  (volet CNN)
import collecte_deezer                            # noqa: E402  (extraits Deezer à la demande)
from train_knn import FEATURES, GENRE_WEIGHT, recommendation   # noqa: E402  (volet k-NN)

predire_chanson.RESULTS_DIR = os.path.join(CNN_DIR, "Data", "resultats")
CATALOGUE = "data/playlist_1_full_regrouped_v4.csv"   # knn_model.pkl doit être ajusté sur ce fichier
MAX_K = 20                                        # le k-NN de Thomas est ajusté avec 20 voisins
LOGO = os.path.join(ROOT, "logo.png")             # facultatif : déposer une image logo.png à la racine


# --------------------------------------------------------------------------- modèles et données

@st.cache_resource(show_spinner="Chargement du CNN...")
def analyseur():
    return predire_chanson.AnalyseurChanson()


def _resume(res):
    res = dict(res)
    res.pop("embedding", None)
    return res


@st.cache_data(show_spinner=False)
def analyser_mp3(nom, contenu):
    """Analyse d'un fichier déposé (mise en cache : une chanson n'est analysée qu'une fois)."""
    with tempfile.NamedTemporaryFile(suffix=os.path.splitext(nom)[1] or ".mp3", delete=False) as f:
        f.write(contenu)
        chemin = f.name
    try:
        return _resume(analyseur().analyser(chemin))
    finally:
        os.remove(chemin)


@st.cache_data(show_spinner=False)
def analyser_fichier(chemin):
    return _resume(analyseur().analyser(chemin))


@st.cache_resource(show_spinner="Préparation du catalogue...")
def catalogue_local():
    """Chansons collectées (statut ok) : vraies features Spotify + chemin de l'extrait.
    k-NN construit comme dans scripts/train_knn.py : features standardisées + genre one-hot pondéré, cosinus."""
    log = pd.read_csv(os.path.join(CNN_DIR, "Data", "collecte_v4_log.csv"))
    log = log[log["statut"] == "ok"][["track_id", "fichier"]]
    chansons = pd.read_csv(os.path.join(CNN_DIR, "Data", "chansons_v4.csv"), index_col=0)
    df = chansons.drop_duplicates("track_id").merge(log, on="track_id").reset_index(drop=True)
    df["chemin"] = [os.path.join(CNN_DIR, os.path.normpath(f.replace("\\", "/"))) for f in df["fichier"]]
    df = df[[os.path.exists(c) for c in df["chemin"]]].reset_index(drop=True)
    df["etiquette"] = df["track_name"] + " - " + df["artists"].str.replace(";", ", ")

    scaler = StandardScaler().fit(df[FEATURES])
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(df[["track_genre"]])
    X = np.hstack([scaler.transform(df[FEATURES]), GENRE_WEIGHT * encoder.transform(df[["track_genre"]])])
    nn = NearestNeighbors(n_neighbors=MAX_K + 10, metric="cosine").fit(X)
    return df, scaler, encoder, nn


def chansons_test():
    """Les 10 chansons de test (cnn/Data/tests_10.csv) dont l'extrait est téléchargé.
    Pas de cache : la liste se met à jour dès qu'un extrait est ajouté."""
    liste, log = (os.path.join(CNN_DIR, "Data", f) for f in ("tests_10.csv", "collecte_tests10_log.csv"))
    if not (os.path.exists(liste) and os.path.exists(log)):
        return pd.DataFrame()
    log = pd.read_csv(log)
    log = log[log["statut"] == "ok"][["track_id", "fichier"]]
    df = pd.read_csv(liste).merge(log, on="track_id")
    df["chemin"] = [os.path.join(CNN_DIR, os.path.normpath(f.replace("\\", "/"))) for f in df["fichier"]]
    df = df[[os.path.exists(c) for c in df["chemin"]]].reset_index(drop=True)
    df["etiquette"] = df["track_name"] + " - " + df["artists"].str.replace(";", ", ")
    return df


def recommander_local(genre, features, k, exclure):
    df, scaler, encoder, nn = catalogue_local()
    q = np.hstack([scaler.transform(pd.DataFrame([features])[FEATURES]),
                   GENRE_WEIGHT * encoder.transform(pd.DataFrame({"track_genre": [genre]}))])
    distances, indices = nn.kneighbors(q)
    res = df.loc[indices[0]].copy()
    res["similarity"] = 1 - distances[0]
    return res[~res["track_id"].isin(exclure)].head(k)    # sans les chansons déjà dans la playlist


@st.cache_data(show_spinner=False)
def recommander_complet(genre, features, k):
    """k-NN de Thomas sur la liste complète (mis en cache : il relit tout le catalogue)."""
    res, _, _ = recommendation(CATALOGUE, "profil", "", genre, dict(features), k)
    res["chemin"], res["track_id"] = None, None
    return res


# Une recherche Deezer abandonnée après 5 s (au lieu de 20 s), sans pause : un seul appel par clic.
_http_get = collecte_deezer.http_get
collecte_deezer.http_get = lambda url, timeout=5: _http_get(url, timeout=min(timeout, 5))
collecte_deezer.API_DELAY = 0.0


def extrait_deezer(titre, artistes):
    """URL de l'extrait de 30 s sur Deezer, avec la même vérification que la collecte
    (bon artiste, titre semblable, pas de live ni de remix). None si introuvable."""
    try:
        match, _, _ = collecte_deezer.best_match(collecte_deezer.first_artist(artistes), titre, None)
    except Exception:                             # pas de réseau, quota Deezer...
        return None
    return match["preview"] if match else None


def lien_spotify(titre, artistes, track_id=None):
    if isinstance(track_id, str) and track_id:
        return f"https://open.spotify.com/track/{track_id}"
    return "https://open.spotify.com/search/" + urllib.parse.quote(f"{titre} {artistes.split(';')[0]}")


def resume_features(f):
    return (f"énergie {f['energy']:.2f} · danse {f['danceability']:.2f} · "
            f"valence {f['valence']:.2f} · tempo {f['tempo']:.0f}")


# --------------------------------------------------------------------------- état

st.set_page_config(page_title="Recommandation musicale", page_icon="🎵", layout="wide")
# Police Plus Jakarta Sans : déjà réglée dans .streamlit/config.toml ; ce CSS sert de filet
# de sécurité pour les versions de Streamlit qui ne lisent pas la police du thème.
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
    /* sélecteurs ciblés : un sélecteur trop large remplacerait aussi la police des icônes */
    html, body, p, li, label, h1, h2, h3, h4, button, input, textarea {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Volume commun : curseur fixé en bas à droite de la fenêtre (il suit le défilement), appliqué
# à tous les lecteurs audio de la page, y compris ceux qui apparaissent après coup.
# Le script s'exécute dans un iframe invisible et agit sur la page de Streamlit (même origine).
components.html(
    """
    <script>
    const doc = window.parent.document;
    if (!doc.getElementById("volume-commun")) {
        const boite = doc.createElement("div");
        boite.id = "volume-commun";
        boite.innerHTML = '<span style="font-size:18px">🔊</span>' +
            '<input type="range" min="0" max="100" step="1" style="width:140px;accent-color:#D83F87">' +
            '<span style="min-width:36px;text-align:right"></span>';
        Object.assign(boite.style, {
            position: "fixed", right: "24px", bottom: "24px", zIndex: 999999,
            display: "flex", alignItems: "center", gap: "10px", padding: "10px 16px",
            background: "#44318D", color: "#A4B3B6", borderRadius: "999px",
            boxShadow: "0 4px 16px rgba(0,0,0,.35)", fontFamily: "'Plus Jakarta Sans', sans-serif",
        });
        doc.body.appendChild(boite);
        const curseur = boite.querySelector("input"), texte = boite.querySelectorAll("span")[1];
        let volume = 0.8;
        try { volume = parseFloat(window.parent.localStorage.getItem("volume-commun") ?? "0.8"); } catch (e) {}
        const appliquer = () => doc.querySelectorAll("audio").forEach(a => { a.volume = volume; });
        const afficher = () => { curseur.value = Math.round(volume * 100); texte.textContent = curseur.value + " %"; };
        curseur.addEventListener("input", () => {
            volume = curseur.value / 100;
            afficher(); appliquer();
            try { window.parent.localStorage.setItem("volume-commun", volume); } catch (e) {}
        });
        afficher(); appliquer();
        new MutationObserver(appliquer).observe(doc.body, { childList: true, subtree: true });
        doc.addEventListener("play", e => { if (e.target.tagName === "AUDIO") e.target.volume = volume; }, true);
    }
    </script>
    """,
    height=0,
)
ss = st.session_state
ss.setdefault("playlist", [])          # chansons d'entrée : {cle, nom, track_id, analyse, audio}
ss.setdefault("upload_key", 0)
ss.setdefault("recommandations", None)
ss.setdefault("extraits", {})          # extraits Deezer chargés à la demande : (titre, artistes) -> URL ou None


def ajouter(entree):
    if entree["cle"] not in {c["cle"] for c in ss.playlist}:
        ss.playlist.append(entree)
        ss.recommandations = None


# --------------------------------------------------------------------------- en-tête

col_titre, col_logo = st.columns([5, 1], vertical_alignment="center")
col_titre.title("Recommandation musicale")
col_titre.caption("6GEI608 - CNN sur mel-spectrogrammes + k-NN sur features audio")
with col_logo:
    if os.path.exists(LOGO):
        st.image(LOGO, width=110)
    else:
        st.markdown("<div style='font-size:64px;text-align:center'>🎵</div>", unsafe_allow_html=True)

with st.sidebar:
    source = st.radio("Catalogue de recommandation",
                      ["Liste complète v4 (42 279 chansons)", "Chansons collectées (extraits locaux)"])

# --------------------------------------------------------------------------- playlist d'entrée + évaluation

col_entree, col_eval = st.columns([3, 2])

with col_entree:
    st.subheader("Playlist d'entrée")
    with st.container(border=True):
        if not ss.playlist:
            st.caption("Aucune chanson. Ajoutez-en avec « + ».")
        for i, c in enumerate(ss.playlist):
            ci, cg, cx = st.columns([6, 3, 1], vertical_alignment="center")
            ci.markdown(f"**{c['nom']}**")
            cg.caption(c["analyse"]["genre"])
            if cx.button("✕", key=f"retirer_{c['cle']}", help="Retirer"):
                ss.playlist.pop(i)
                ss.recommandations = None
                st.rerun()

        with st.popover("➕ Ajouter une chanson"):
            onglet_mp3, onglet_recherche, onglet_tests = st.tabs(
                ["Fichier MP3", "Rechercher dans nos chansons", "Chansons de test"])
            with onglet_mp3:
                fichier = st.file_uploader("Fichier audio", type=["mp3", "wav", "flac", "ogg"],
                                           key=f"upload_{ss.upload_key}", label_visibility="collapsed")
                if fichier is not None:
                    contenu = fichier.getvalue()
                    with st.spinner(f"Analyse de {fichier.name}..."):
                        analyse = analyser_mp3(fichier.name, contenu)
                    ajouter({"cle": f"mp3:{fichier.name}:{len(contenu)}", "nom": fichier.name,
                             "track_id": os.path.splitext(fichier.name)[0], "analyse": analyse,
                             "audio": contenu})
                    ss.upload_key += 1                  # vide le sélecteur de fichier
                    st.rerun()
            with onglet_recherche:
                df = catalogue_local()[0]
                choix = st.selectbox("Chanson", df["etiquette"].tolist(), index=None,
                                     placeholder="Tapez un titre ou un artiste...",
                                     label_visibility="collapsed")
                if choix is not None and st.button("Ajouter", type="primary"):
                    ligne = df[df["etiquette"] == choix].iloc[0]
                    with st.spinner(f"Analyse de {choix}..."):
                        analyse = analyser_fichier(ligne["chemin"])
                    ajouter({"cle": f"cat:{ligne['track_id']}", "nom": choix, "track_id": ligne["track_id"],
                             "analyse": analyse, "audio": ligne["chemin"]})
                    st.rerun()
            with onglet_tests:
                tests = chansons_test()
                isole = st.toggle("k-NN isolé : vraies features Spotify et vrai genre (sans le CNN)",
                                  key="knn_isole")
                if tests.empty:
                    st.caption("Aucun extrait de test : voir cnn/Data/tests_10.csv et collecte_deezer.py.")
                for j, t in tests.iterrows():
                    c_nom, c_btn = st.columns([5, 1], vertical_alignment="center")
                    artistes = t["artists"].replace(";", ", ")
                    c_nom.markdown(f"**{t['track_name']}**  \n{artistes} · *{t['track_genre']}*")
                    if c_btn.button("➕", key=f"test_{t['track_id']}"):
                        if isole:                   # entrée parfaite : on court-circuite le CNN
                            g = t["track_genre"]
                            analyse = {"genre": g, "top3": [(g, 1.0)],
                                       "probs": {x: float(x == g) for x in analyseur().genres},
                                       "features": {f: float(t[f]) for f in FEATURES}}
                        else:
                            with st.spinner(f"Analyse de {t['etiquette']}..."):
                                analyse = analyser_fichier(t["chemin"])
                        suffixe = " (vraies features)" if isole else ""
                        ajouter({"cle": f"test{'v' if isole else ''}:{t['track_id']}",
                                 "nom": t["etiquette"] + suffixe, "track_id": t["track_id"],
                                 "analyse": analyse, "audio": t["chemin"]})
                        st.rerun()

    col_btn, col_nb = st.columns([3, 1], vertical_alignment="bottom")
    recommander = col_btn.button("Recommander", type="primary", width="stretch", disabled=not ss.playlist)
    nb = col_nb.number_input("Nb chansons", min_value=1, max_value=MAX_K, value=10, step=1)

with col_eval:
    st.subheader("Évaluation du CNN")
    with st.container(height=420, border=True):
        if not ss.playlist:
            st.caption("Le genre prédit et les features de chaque chanson apparaîtront ici.")
        for c in ss.playlist:
            a = c["analyse"]
            st.markdown(f"**{c['nom']}**")
            st.audio(c["audio"])
            for g, proba in a["top3"]:
                st.progress(proba, text=f"{g} - {proba:.0%}")
            tableau = pd.DataFrame({"feature": list(a["features"]), "valeur": list(a["features"].values())})
            st.dataframe(tableau.round(3), hide_index=True, width="stretch")
            st.divider()

# --------------------------------------------------------------------------- recommandations

if recommander and ss.playlist:
    features = pd.DataFrame([c["analyse"]["features"] for c in ss.playlist]).mean().to_dict()
    probs = pd.DataFrame([c["analyse"]["probs"] for c in ss.playlist]).mean()
    genre = probs.idxmax()
    with st.spinner("Recherche des chansons les plus proches..."):
        if source.startswith("Chansons collectées"):
            res = recommander_local(genre, features, int(nb), {c["track_id"] for c in ss.playlist})
        else:
            res = recommander_complet(genre, tuple(sorted(features.items())), int(nb))
    ss.recommandations = {"res": res, "genre": genre, "proba": float(probs.max()), "n": len(ss.playlist)}

st.divider()
st.subheader("Playlist recommandée")
reco = ss.recommandations
if reco is None:
    st.caption("Ajoutez des chansons puis cliquez sur « Recommander ».")
else:
    st.write(f"Profil : **{reco['genre']}** ({reco['proba']:.0%}), calculé sur {reco['n']} chanson(s).")
    largeurs = [4, 3.5, 4, 1.5]                        # colonne du lien assez large pour « Spotify »
    entetes = st.columns(largeurs)
    for col, texte in zip(entetes, ["Chanson", "Features", "Extrait 30 s", "Lien Spotify"]):
        col.markdown(f"**{texte}**")
    for rang, row in enumerate(reco["res"].itertuples(), 1):
        c_chanson, c_feat, c_audio, c_lien = st.columns(largeurs, vertical_alignment="center")
        c_chanson.markdown(f"**{rang}. {row.track_name}**  \n{row.artists.replace(';', ', ')} - *{row.track_genre}*  \n"
                           f"similarité {row.similarity:.3f}")
        if all(hasattr(row, f) for f in FEATURES):
            c_feat.caption(resume_features({f: getattr(row, f) for f in FEATURES}))
        else:
            c_feat.caption("-")
        cle_extrait = (row.track_name, row.artists)
        if row.chemin:
            c_audio.audio(row.chemin)                  # extrait local
        elif cle_extrait in ss.extraits:
            if ss.extraits[cle_extrait]:
                c_audio.audio(ss.extraits[cle_extrait])
            else:
                c_audio.caption("Extrait introuvable sur Deezer")
        elif c_audio.button("▶ Charger l'extrait", key=f"extrait_{rang}_{row.track_name}"):
            # pas d'extrait local (liste complète) : une seule recherche Deezer, seulement si on clique
            with c_audio:
                with st.spinner("Recherche sur Deezer..."):
                    ss.extraits[cle_extrait] = extrait_deezer(row.track_name, row.artists)
            st.rerun()
        c_lien.link_button("Spotify", lien_spotify(row.track_name, row.artists, row.track_id), width="stretch")
