"""
Plateforme de scouting Charleroi -- v1 (recherche, filtres, fiche joueur),
onglet Monitoring (forme des N derniers jours, base charleroi_monitoring.duckdb).
===============================================================================
Lit UNIQUEMENT la base DuckDB construite par db_build.py. Aucun calcul de
score ici : la formule reste dans Charleroi_MultiPoste_ScoreV10.py, la base en
contient le resultat et ses composants. La plateforme ne doit jamais
recalculer un score a sa facon (cf. bug de calibration des vieux scripts ML).

LANCEMENT :
    streamlit run impect-scouting/app.py
    (depuis la racine du projet, ou charleroi_scouting.duckdb est situe)
"""

from __future__ import annotations

import hashlib
import html
import hmac
import os
import re
import tomllib
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from types import SimpleNamespace

try:                              # 20/12/2026 : visuels interactifs de la fiche (facultatifs)
    import fiche_visuelle as FV
except ImportError:
    FV = None
try:                              # 29/12/2026 : commentaire volume / qualite de chaque pilier (facultatif)
    import lecture_volume_qualite as LVQ
except ImportError:
    LVQ = None

_ICI = Path(__file__).resolve().parent
# =============================================================================
# DONNEES EN LIGNE (28/11/2026, audit securite)
# =============================================================================
# Le depot GitHub de deploiement est public : il ne porte plus que le code. Les
# bases sont sur un dataset PRIVE Hugging Face (secrets : [donnees] depot + jeton
# en lecture seule), telechargees dans data/ a la version exacte citee par
# donnees_version.txt (ecrit par publier.py). En local : ni ce fichier ni la
# section [donnees], rien n'est telecharge, les bases sont lues comme avant.
_DATA = _ICI / "data"


# Textes bilingues en dur : affiches avant la couche de traduction et le choix de langue.
@st.cache_resource(show_spinner="Chargement des données… / Loading data…")
def _charger_donnees(version: str, depot: str, _jeton: str | None) -> str:
    marque = _DATA / ".version"
    if marque.exists() and marque.read_text(encoding="utf-8").strip() == version:
        return version
    from huggingface_hub import HfApi, snapshot_download
    snapshot_download(depot, repo_type="dataset", revision=version, token=_jeton,
                      local_dir=str(_DATA))
    # Fichiers d'une version precedente absents de celle-ci (semaines de heatmap
    # sorties de la fenetre) : retires de cette copie locale du serveur, sinon
    # l'app continuerait de les lire. Le dataset, lui, n'est pas touche.
    attendus = set(HfApi().list_repo_files(depot, repo_type="dataset", revision=version,
                                           token=_jeton))
    for f in _DATA.iterdir():
        if f.is_file() and not f.name.startswith(".") and f.name not in attendus:
            f.unlink()
    marque.write_text(version, encoding="utf-8")
    return version


def _telecharger_donnees() -> None:
    f = _ICI / "donnees_version.txt"
    if not f.exists():
        return
    version = f.read_text(encoding="utf-8").strip()
    try:
        conf = dict(st.secrets.get("donnees", {}))
    except Exception:
        conf = {}
    if not version or not conf.get("depot"):
        return
    try:
        _charger_donnees(version, conf["depot"], conf.get("jeton"))
    except Exception as e:
        # Le jeton n'apparait jamais dans le message : seul le type d'erreur est montre.
        st.error(f"Données inaccessibles ({type(e).__name__}) : vérifie la section "
                 f"[donnees] des secrets (depot, jeton).\n\nData unavailable: check the "
                 f"[donnees] section of the secrets (depot, jeton).")
        st.stop()


_telecharger_donnees()
# data/ en ligne, a cote de app.py (ancien deploiement), a la racine du projet en local.
DB = next((p for p in (_DATA / "charleroi_scouting.duckdb", _ICI / "charleroi_scouting.duckdb",
                       _ICI.parent / "charleroi_scouting.duckdb") if p.exists()),
          _ICI / "charleroi_scouting.duckdb")
# Base du monitoring (db_build.py -> Charleroi_MultiPoste_MonitoringV10.py) :
# separee de la base de scoring, qui frole la limite de 100 Mo de GitHub.
MON_DB = next((p for p in (_DATA / "charleroi_monitoring.duckdb",
                           _ICI / "charleroi_monitoring.duckdb",
                           _ICI.parent / "charleroi_monitoring.duckdb") if p.exists()), None)
# Competitions internationales jeunes (db_build.py -> construire_base_jeunes) :
# meme schema que la base principale, lue par l'onglet « Jeunes internationaux ».
JEUNES_DB = next((p for p in (_DATA / "charleroi_jeunes.duckdb",
                              _ICI / "charleroi_jeunes.duckdb",
                              _ICI.parent / "charleroi_jeunes.duckdb") if p.exists()), None)
ARCHETYPES = {"GK": "Gardien", "CB": "Défenseur central", "FB": "Latéral", "WG": "Ailier",
              "SIX": "Milieu défensif (6)", "EIGHT": "Milieu relayeur (8)",
              "TEN": "Meneur offensif (10)", "NINE": "Avant-centre (9)"}

st.set_page_config(page_title="Scouting Impect — Charleroi", page_icon="🦓", layout="wide",
                   initial_sidebar_state="auto")

# =============================================================================
# VERSION ANGLAISE (13/10/2026)
# =============================================================================
# L'app est ecrite en francais et le reste : la version anglaise est une couche
# posee au moment de l'AFFICHAGE. Chaque fonction Streamlit qui montre du texte
# (markdown, caption, metric, boutons, tableaux, graphiques...) est enveloppee
# une fois ; en anglais, l'enveloppe traduit ses textes avant de les afficher.
# Rien d'autre ne change : les valeurs manipulees par le code (options choisies,
# cles, noms de colonnes des requetes) restent celles du francais, les options
# des listes sont traduites par format_func.
#
# Les traductions sont dans i18n_en.json, a cote de app.py :
#   s  texte francais exact -> texte anglais
#   f  gabarits des f-strings ({0}, {1}... = les valeurs inserees)
#   r  phrases venant de la base (criteres, vigilances des profils RCSC)
#   p  listes « a, b, c » a decouper avant de chercher un gabarit
#   t, b  phrases de style de la base, traduites morceau par morceau
#   h  fragments dans du HTML
# Un texte absent du fichier s'affiche en francais : ajouter une phrase a l'app
# sans la traduire ne casse rien. Sans le fichier, le bouton n'apparait pas.
import functools  # noqa: E402
import json  # noqa: E402

# --- 17/11/2026 : recherche par nom sur les 26 lettres (Östman = Ostman, Ødegaard = Odegaard, Łukasz = Lukasz) ---
# Lettres que la decomposition Unicode ne ramene pas a une lettre simple : remplacees a la main, cote SQL et cote Python.
_LETTRES_SPECIALES = {'ø': 'o', 'ł': 'l', 'đ': 'd', 'ð': 'd', 'æ': 'ae', 'œ': 'oe', 'ß': 'ss', 'ı': 'i', 'þ': 'th', 'ħ': 'h'}


def _plier(texte: str) -> str:
    """Texte tape -> minuscules sans accents ni lettres speciales (meme regle que _sql_plier)."""
    import unicodedata
    t = str(texte).lower()
    for a, b in _LETTRES_SPECIALES.items():
        t = t.replace(a, b)
    return ''.join(c for c in unicodedata.normalize('NFKD', t) if not unicodedata.combining(c)).strip()


def _sql_plier(col: str) -> str:
    """Expression DuckDB equivalente a _plier pour une colonne."""
    e = f"lower({col})"
    for a, b in _LETTRES_SPECIALES.items():
        e = f"replace({e}, '{a}', '{b}')"
    return f"strip_accents({e})"

_I18N_FICHIER = _ICI / "i18n_en.json"
_I18N_LETTRES = re.compile(r"[A-Za-zÀ-ÿ]{2}")
_I18N_CHAMP = re.compile(r"(?<!\{)\{(\d+)\}(?!\})")
_I18N_BALISE = re.compile(r"(</?[a-zA-Z][^<>]*>)")
_I18N_SEPARATEURS = ("\n\n", "  \n", "\n", " · ", " | ")


@st.cache_resource(show_spinner=False)
def _i18n_charger(date_fichier: float) -> dict:
    """Dictionnaire anglais pret a l'emploi (expressions compilees une fois)."""
    d = json.loads(_I18N_FICHIER.read_text(encoding="utf-8"))
    exact = d["s"]

    def gabarit(fr: str, en: str):
        morceaux = _I18N_CHAMP.split(fr)          # texte, n, texte, n, ... texte
        poids = sum(len(re.sub(r"[^A-Za-zÀ-ÿ]", "", x)) for x in morceaux[0::2])
        if poids < 4 or fr == en:
            return None

        def lit(x):
            return re.escape(x.replace("{{", "{").replace("}}", "}"))

        motif = "".join(lit(x) if i % 2 == 0 else f"(?P<g{x}>.*?)" for i, x in enumerate(morceaux))
        cible = _I18N_CHAMP.split(en)
        cible = [x.replace("{{", "{").replace("}}", "}") if i % 2 == 0 else x for i, x in enumerate(cible)]
        # Version « libre », pour un gabarit noye dans un texte plus long : les
        # valeurs du debut et de la fin restent en place, seul le milieu est remplace.
        libre = None
        debut, fin = morceaux[0] == "", morceaux[-1] == ""
        if (not debut or (cible[0] == "" and cible[1] == morceaux[1])) \
                and (not fin or (cible[-1] == "" and cible[-2] == morceaux[-2])) and poids >= 10:
            m2 = morceaux[2 if debut else 0:len(morceaux) - (2 if fin else 0)]
            c2 = cible[2 if debut else 0:len(cible) - (2 if fin else 0)]
            libre = (re.compile("".join(lit(x) if i % 2 == 0 else f"(?P<g{x}>[^\\n]*?)"
                                        for i, x in enumerate(m2))), c2)
        return poids, re.compile(motif, re.S), cible, libre

    gabarits = sorted((g for g in (gabarit(a, b) for a, b in d["f"]) if g), key=lambda g: -g[0])
    return dict(
        exact=exact, bas={k.lower(): v.lower() for k, v in exact.items()},
        gabarits=[(g[1], g[2]) for g in gabarits], libres=[g[3] for g in gabarits if g[3]],
        longs=sorted((k for k in exact if len(k) >= 12 and exact[k] != k), key=len, reverse=True),
        regles=[(re.compile(a), _I18N_CHAMP.split(b)) for a, b in d["r"]],
        avant=[(re.compile(a), _I18N_CHAMP.split(b)) for a, b in d["p"]],
        titres=tuple(d["t"]), subs=[(re.compile(a), b) for a, b in d["b"]], html=d["h"], cache={})


def _i18n_dico():
    try:
        return _i18n_charger(_I18N_FICHIER.stat().st_mtime)
    except (OSError, ValueError, KeyError):
        return None


def _i18n_composer(cible: list, valeur, dico: dict, prof: int) -> str:
    """Remonte la phrase anglaise : textes fixes + valeurs, elles-memes traduites."""
    return "".join(x if i % 2 == 0 else _i18n_texte(valeur(x) or "", dico, prof + 1) for i, x in enumerate(cible))


def _i18n_libres(t: str, dico: dict, prof: int) -> str:
    """Remplace les gabarits reconnus a l'interieur d'un texte plus long."""
    for motif, cible in dico["libres"]:
        t = motif.sub(lambda m, cible=cible: _i18n_composer(cible, lambda n: m.group(f"g{n}"), dico, prof), t)
    return t


def _i18n_calcul(t: str, dico: dict, prof: int) -> str:
    exact = dico["exact"]
    if t in exact:
        return exact[t]
    net = t.strip()
    if net != t and net in exact:
        return t.replace(net, exact[net])
    if net.endswith(".") and net[:-1] in exact:    # phrase connue, point final ajoute par le code
        return t.replace(net, exact[net[:-1]] + ".")
    if prof > 6 or t.lstrip().startswith("<style"):
        return t
    for motif, cible in dico["avant"]:
        if m := motif.fullmatch(t):
            return _i18n_composer(cible, lambda n: m.group(int(n)), dico, prof)
    for motif, cible in dico["gabarits"]:
        if m := motif.fullmatch(t):
            return _i18n_composer(cible, lambda n: m.group(f"g{n}"), dico, prof)
    if len(t) > 4 and t.startswith("**") and t.endswith("**") and t.count("**") == 2:
        return f"**{_i18n_texte(t[2:-2], dico, prof + 1)}**"
    if _I18N_BALISE.search(t):                     # HTML : seuls les textes entre balises sont traduits
        t = "".join(x if i % 2 else _i18n_texte(x, dico, prof + 1) for i, x in enumerate(_I18N_BALISE.split(t)))
        for fr, en in dico["html"]:
            t = t.replace(fr, en)
        return t
    if any(sep in t for sep in _I18N_SEPARATEURS):
        # Un gabarit peut contenir lui-meme un separateur : on le cherche avant de decouper.
        t = _i18n_libres(t, dico, prof)
        for sep in _I18N_SEPARATEURS:
            if sep in t:
                return sep.join(_i18n_texte(x, dico, prof + 1) for x in t.split(sep))
        return t
    # Phrases venant de la base : criteres et vigilances des profils RCSC.
    for motif, cible in dico["regles"]:
        if m := motif.fullmatch(net):
            return t.replace(net, _i18n_composer(cible, lambda n: m.group(int(n)), dico, prof))
    if net.startswith(dico["titres"]):
        for motif, en in dico["subs"]:
            t = motif.sub(en, t)
        return t
    # Enumeration de mots connus (« aérien défensif, positionnement, ... ») ou mot seul en minuscules.
    mots = net.split(", ")
    if len(mots) > 1 and max(map(len, mots)) <= 40 and 2 * sum(x.lower() in dico["bas"] for x in mots) >= len(mots):
        return t.replace(net, ", ".join(dico["bas"].get(x.lower(), x) for x in mots))
    if len(net) <= 40 and net.lower() in dico["bas"]:
        return t.replace(net, dico["bas"][net.lower()])
    # Texte assemble a partir de plusieurs phrases : remplacement des passages connus.
    if len(net) >= 12 and " " in net:
        for k in dico["longs"]:
            if k in t:
                t = t.replace(k, exact[k])
        t = _i18n_libres(t, dico, prof)
        for fr, en in dico["html"]:
            t = t.replace(fr, en)
    return t


def _i18n_texte(t: str, dico: dict, prof: int = 0) -> str:
    if not t or not _I18N_LETTRES.search(t):
        return t
    cache = dico["cache"]
    if (r := cache.get(t)) is None:
        if len(cache) > 200_000:
            cache.clear()
        r = cache[t] = _i18n_calcul(t, dico, prof)
    return r


def anglais() -> bool:
    return st.session_state.get("langue") == "en"


def tr(texte):
    """Le texte dans la langue choisie. Sans effet en francais ou sur ce qui n'est pas du texte."""
    if not isinstance(texte, str) or not anglais() or (dico := _i18n_dico()) is None:
        return texte
    return _i18n_texte(texte, dico)


_I18N_ARGUMENTS = ("label", "body", "help", "placeholder", "text", "delta")


def _i18n_tableau(a: tuple, k: dict):
    """Tableau : en-tetes et cellules de texte traduits sur une copie. Les noms de
    colonnes cites dans column_config et column_order suivent le renommage."""
    d = a[0] if a else k.get("data")
    if not isinstance(d, pd.DataFrame):
        return a, k
    d = d.copy(deep=False)
    for c in d.columns:
        if d[c].dtype != object and not isinstance(d[c].dtype, pd.StringDtype):
            continue
        try:
            table = {v: tr(v) for v in d[c].dropna().unique() if isinstance(v, str)}
        except TypeError:                          # cellules non hachables (listes)
            continue
        table = {v: w for v, w in table.items() if v != w}
        if table:
            d[c] = d[c].map(lambda v, table=table: table.get(v, v) if isinstance(v, str) else v)
    noms, pris = {}, set(d.columns)
    for c in d.columns:
        if isinstance(c, str) and (e := tr(c)) != c and e not in pris:
            noms[c] = e
            pris.add(e)
    config = k.get("column_config")
    if isinstance(config, dict):
        k["column_config"] = {noms.get(c, c): tr(v) if isinstance(v, str) else v for c, v in config.items()}
    if noms:
        d = d.rename(columns=noms)
        if k.get("column_order"):
            k["column_order"] = [noms.get(c, c) for c in k["column_order"]]
    if a:
        return (d, *a[1:]), k
    k["data"] = d
    return a, k


_I18N_CLES_FIGURE = {"text", "name", "hovertemplate", "ticktext", "x", "y", "labels", "title", "texttemplate",
                     "customdata"}


def _i18n_figure(fig):
    """Graphique Plotly : titres, legendes, annotations, categories et infobulles."""
    def parcourir(o, cle=None):
        if isinstance(o, dict):
            return {c: parcourir(v, c) for c, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [parcourir(v, cle) for v in o]
        if isinstance(o, np.ndarray) and o.dtype == object and cle in _I18N_CLES_FIGURE:
            return parcourir(o.tolist(), cle)
        return tr(o) if isinstance(o, str) and cle in _I18N_CLES_FIGURE else o

    try:
        return go.Figure(parcourir(fig.to_plotly_json()))
    except Exception:                              # figure inattendue : affichee telle quelle
        return fig


def _i18n_adapter(genre: str, a: tuple, k: dict):
    """Traduit les textes d'un appel Streamlit, selon le genre de fonction."""
    if genre == "tableau":
        return _i18n_tableau(a, k)
    if genre == "figure":
        if a and isinstance(a[0], go.Figure):
            a = (_i18n_figure(a[0]), *a[1:])
        return a, k
    if genre == "onglets":
        return ([tr(x) for x in a[0]], *a[1:]) if a else a, k
    n = 3 if genre == "metric" else 1               # metric : label, valeur, delta
    a = tuple(tr(x) if i < n else x for i, x in enumerate(a))
    for c in _I18N_ARGUMENTS + (("value",) if genre == "metric" else ()):
        if isinstance(k.get(c), str):
            k[c] = tr(k[c])
    if genre == "options":
        # Les options gardent leur valeur francaise (le code les compare) : seul
        # leur libelle a l'ecran est traduit.
        libelle = k.get("format_func", str)
        k["format_func"] = lambda o: tr(e) if isinstance(e := libelle(o), str) else e
        if k.get("captions"):
            k["captions"] = [tr(x) for x in k["captions"]]
    return a, k


_I18N_GENRES = {
    "texte": ("markdown", "caption", "title", "header", "subheader", "info", "warning", "error", "success",
              "toast", "button", "download_button", "form_submit_button", "link_button", "checkbox", "toggle",
              "text_input", "text_area", "number_input", "date_input", "slider", "expander", "popover",
              "progress", "write"),
    "metric": ("metric",),
    "options": ("radio", "selectbox", "multiselect", "segmented_control", "select_slider", "pills"),
    "onglets": ("tabs",), "tableau": ("dataframe",), "figure": ("plotly_chart",),
}


def _i18n_installer() -> None:
    """Enveloppe les fonctions d'affichage de Streamlit, une seule fois par
    processus. Les enveloppes appellent la version COURANTE de _i18n_adapter,
    reposee a chaque execution du script : une app modifiee a chaud reste a jour."""
    from streamlit.delta_generator import DeltaGenerator

    DeltaGenerator._i18n_adapter = staticmethod(_i18n_adapter)
    if getattr(DeltaGenerator, "_i18n_pose", False):
        return

    def envelopper(nom: str, genre: str) -> None:
        origine = getattr(DeltaGenerator, nom, None)
        if origine is None:
            return

        @functools.wraps(origine)
        def enveloppe(self, *a, **k):
            if st.session_state.get("langue") == "en":
                a, k = DeltaGenerator._i18n_adapter(genre, a, k)
            return origine(self, *a, **k)

        setattr(DeltaGenerator, nom, enveloppe)
        # st.markdown & co sont des methodes deja liees a l'ecran principal : on les relie.
        lie = getattr(st, nom, None)
        if isinstance(getattr(lie, "__self__", None), DeltaGenerator):
            setattr(st, nom, getattr(lie.__self__, nom))

    for genre, noms in _I18N_GENRES.items():
        for nom in noms:
            envelopper(nom, genre)

    def colonne(origine):
        @functools.wraps(origine)
        def enveloppe(*a, **k):
            if st.session_state.get("langue") == "en":
                a, k = DeltaGenerator._i18n_adapter("texte", a, k)
            return origine(*a, **k)
        return enveloppe

    for nom in dir(st.column_config):
        if nom.endswith("Column") and callable(getattr(st.column_config, nom)):
            setattr(st.column_config, nom, colonne(getattr(st.column_config, nom)))
    DeltaGenerator._i18n_pose = True


ONGLETS = ["Accueil", "Scouting saison", "Graphiques", "Tri & listes", "Monitoring", "Jeu sous pression", "Jeunes internationaux",
           "Sporting de Charleroi"]
# Sous-onglets de « Tri & listes » (25/11/2026, nouveau systeme de shortlists par poste).
TRI_ONGLETS = ["Trier", "Alertes", "Listes"]


def _i18n_basculer() -> None:
    """Change de langue. L'onglet ouvert est memorise par son libelle : on le
    transpose dans la nouvelle langue pour rester sur la meme page."""
    dico = _i18n_dico()
    ouvert = st.session_state.get("onglet")
    vers_en = st.session_state.get("langue") != "en"
    st.session_state["langue"] = "en" if vers_en else "fr"
    if dico and isinstance(ouvert, str):
        for o in ONGLETS:
            e = dico["exact"].get(o, o)
            if ouvert == (o if vers_en else e):
                st.session_state["onglet"] = e if vers_en else o


def bouton_langue(cle: str) -> None:
    """Bouton de bascule francais <-> anglais (absent si le fichier de traductions manque)."""
    if _i18n_dico() is not None:
        st.button(":material/translate: Version française" if anglais() else ":material/translate: English version", key=cle,
                  on_click=_i18n_basculer, width="stretch")


if _i18n_dico() is not None:
    _i18n_installer()

# =============================================================================
# IDENTITE VISUELLE -- RCSC, noir et blanc (02/10/2026)
# =============================================================================
# Tout tient dans app.py a dessein : le deploiement ne copie que ce fichier et
# les deux bases (cf. preparer_deploiement.py), un .streamlit/config.toml ne
# suivrait pas sur Streamlit Cloud. Le theme est donc en CSS injecte, et il
# s'adapte au mode clair ET sombre du navigateur.
#
# Charte : encre quasi noire sur papier blanc cassé, une seule couleur d'accent
# (le noir lui-meme), zero couleur decorative. Les rayures noir/blanc du
# Sporting -- les Zebres -- servent de motif de separation et d'en-tete.
# Le vert/rouge reste reserve aux ecarts chiffres (progression, verdicts).
# Ecusson officiel depose par Alex a la racine du projet (03/10/2026). On
# accepte plusieurs noms/formats : le fichier reel s'appelle
# "Sporting_de_Charleroi_(logo).svg". A defaut, _blason() dessine un
# monogramme raye de repli (cf. plus bas).
_NOMS_LOGO = ("Sporting_de_Charleroi_(logo).svg", "Sporting_de_Charleroi_(logo).png",
              "logo_rcsc.svg", "logo_rcsc.png")
LOGO_RCSC = next((d / n for d in (_ICI, _ICI.parent) for n in _NOMS_LOGO
                  if (d / n).exists()), None)

# Injecte en UNE SEULE chaine sans ligne vide : markdown ferme la balise
# de style des qu il rencontre une ligne vide, et tout le CSS suivant
# s affichait alors en texte sur la page (bug constate le 03/10/2026).
_CSS_RCSC = """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
:root{color-scheme:light;--encre:#0C0C0D;--encre-2:#3A3C40;--encre-3:#71757B;--papier:#FBFBF9;--carte:#FFFFFF;--trait:#E2E2DD;--trait-fort:#C9C9C2;--surbrillance:#F2F2EE;--mono:"JetBrains Mono",ui-monospace,SFMono-Regular,Menlo,monospace;--sans:"Inter",-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;}
html,body,.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stSidebar"],[data-testid="stSidebarContent"]{background:#FBFBF9!important;color:var(--encre);font-family:var(--sans);font-feature-settings:"ss01","cv01","tnum";}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stAppViewContainer"] .block-container{padding-top:1.4rem;max-width:1480px;}
h1,h2,h3{font-family:var(--sans);letter-spacing:-.022em;color:var(--encre);font-weight:600;}
h1{font-size:1.72rem;font-weight:700;}
h2{font-size:1.24rem;}
h3{font-size:1.04rem;}
h4,h5{font-family:var(--mono);font-size:.72rem!important;letter-spacing:.13em;text-transform:uppercase;color:var(--encre-3);font-weight:600;margin:1.5rem 0 .5rem;}
p,li,label{color:var(--encre);}
small,[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{color:var(--encre-3)!important;font-size:.795rem;line-height:1.5;}
a{color:var(--encre);text-decoration:underline;text-decoration-thickness:1px;text-underline-offset:2px;text-decoration-color:var(--trait-fort);}
a:hover{text-decoration-color:var(--encre);}
code,kbd{font-family:var(--mono);font-size:.82em;background:var(--surbrillance);padding:.08em .34em;border-radius:3px;border:1px solid var(--trait);}
.rcsc-rayures{height:5px;margin:0 0 1.15rem;background:repeating-linear-gradient(90deg,var(--encre) 0 11px,transparent 11px 22px);opacity:.9;}
.rcsc-rayures.fine{height:3px;background:repeating-linear-gradient(90deg,var(--encre) 0 7px,transparent 7px 14px);opacity:.5;margin:.35rem 0 1rem;}
.rcsc-marque{display:flex;align-items:center;gap:.7rem;margin:.1rem 0;}
.rcsc-marque svg{flex:none;display:block;}
.rcsc-marque .nom{font-family:var(--mono);font-weight:600;font-size:.86rem;letter-spacing:.1em;text-transform:uppercase;line-height:1.25;}
.rcsc-marque .sous{font-family:var(--mono);font-size:.64rem;letter-spacing:.11em;text-transform:uppercase;color:var(--encre-3);margin-top:.18rem;}
.rcsc-marque.grand{gap:1rem;}
.rcsc-marque.grand .nom{font-size:1.16rem;letter-spacing:.13em;}
.rcsc-marque.grand .sous{font-size:.72rem;}
[data-testid="stSidebar"]{border-right:1px solid var(--trait);}
[data-testid="stSidebar"] .block-container{padding-top:1.1rem;}
[data-testid="stSidebar"] label p{font-size:.775rem!important;font-weight:500;color:var(--encre-2)!important;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong{font-family:var(--mono);font-size:.7rem;letter-spacing:.13em;text-transform:uppercase;color:var(--encre-3);font-weight:600;}
[data-testid="stSidebar"] hr{border-color:var(--trait);}
[data-baseweb="input"],[data-baseweb="select"]>div,[data-baseweb="textarea"]{border-radius:4px!important;border-color:var(--trait-fort)!important;background:var(--carte)!important;}
[data-baseweb="input"]:focus-within,[data-baseweb="select"]>div:focus-within{border-color:var(--encre)!important;box-shadow:none!important;}
[data-baseweb="tag"]{background:var(--encre)!important;color:var(--papier)!important;border-radius:3px!important;font-family:var(--mono);font-size:.72rem!important;}
[data-baseweb="tag"] svg{fill:var(--papier)!important;}
.stButton>button,.stDownloadButton>button{border-radius:4px;border:1px solid var(--trait-fort);background:var(--carte);color:var(--encre);font-weight:500;font-size:.82rem;padding:.36rem .8rem;box-shadow:none;transition:border-color .12s,background .12s;}
.stButton>button p,.stDownloadButton>button p{color:inherit!important;margin:0;}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--encre);background:var(--surbrillance);color:var(--encre);}
.stButton>button[kind="primary"]{background:var(--encre);color:var(--papier);border-color:var(--encre);}
.stButton>button[kind="primary"] p,.stButton>button[kind="primary"] div,.stButton>button[kind="primary"] span{color:var(--papier)!important;}
[data-testid="stFormSubmitButton"]>button{background:var(--encre);color:var(--papier);border-color:var(--encre);font-weight:600;}
[data-testid="stFormSubmitButton"]>button p,[data-testid="stFormSubmitButton"]>button div,[data-testid="stFormSubmitButton"]>button span{color:var(--papier)!important;}
[data-testid="stFormSubmitButton"]>button:hover{background:var(--encre-2);border-color:var(--encre-2);}
/* 14/12/2026 : bouton « Très intéressant » du tri = secondaire, etoile + bordure vertes */
[class*="st-key-tri_btn_"][class*="_tres_interessant_"] button,[class*="st-key-sim_tri_"][class*="_tres_interessant_"] button{border-color:#1a9850!important;}
[class*="st-key-tri_btn_"][class*="_tres_interessant_"] button span[data-testid="stIconMaterial"],[class*="st-key-sim_tri_"][class*="_tres_interessant_"] button span[data-testid="stIconMaterial"]{color:#1a9850!important;}
/* 20/12/2026 : boutons du tri qui ouvrent le choix de la sous-liste = memes boutons, sans chevron */
[class*="st-key-tri_btn_"] [data-testid="stPopoverButton"] div[aria-hidden="true"]{display:none!important;}
/* 14/12/2026 : boutons primary = fond noir ET texte blanc (selecteur data-testid des Streamlit recents) */
[data-testid="stBaseButton-primary"],[data-testid="stBaseButton-primaryFormSubmit"]{background:var(--encre)!important;border-color:var(--encre)!important;color:var(--papier)!important;}
[data-testid="stBaseButton-primary"] *,[data-testid="stBaseButton-primaryFormSubmit"] *{color:var(--papier)!important;}
.stButton>button[kind="primary"]:hover{background:var(--encre-2);border-color:var(--encre-2);color:var(--papier);}
[data-testid="stSidebar"] .stButton>button{text-align:left;justify-content:flex-start;border:none;border-bottom:1px solid var(--trait);border-radius:0;padding:.4rem .15rem;font-size:.8rem;background:transparent;}
[data-testid="stSidebar"] .stButton>button:hover{background:var(--surbrillance);border-bottom-color:var(--encre);}
/* onglets : lisibles d abord -- ils portent la navigation principale */
.stTabs [data-baseweb="tab-list"]{gap:1.9rem;border-bottom:1px solid var(--trait);margin-bottom:.4rem;}
.stTabs [data-baseweb="tab"]{background:transparent!important;padding:.6rem 0 .65rem;font-family:var(--sans);font-size:.95rem;letter-spacing:-.01em;font-weight:500;color:var(--encre-2)!important;}
.stTabs [data-baseweb="tab"]:hover{color:var(--encre)!important;}
.stTabs [data-baseweb="tab"] p{font-size:.95rem!important;font-weight:500;color:inherit!important;}
.stTabs [aria-selected="true"]{color:var(--encre)!important;font-weight:700;}
.stTabs [aria-selected="true"] p{font-weight:700!important;color:var(--encre)!important;}
.stTabs [data-baseweb="tab-highlight"]{background:var(--encre);height:2.5px;}
.stTabs [data-baseweb="tab-border"]{display:none;}
[data-testid="stMetric"]{background:#FFFFFF;border:1px solid var(--trait);border-radius:5px;padding:.68rem .85rem;}
[data-testid="stMetricLabel"] p{font-family:var(--mono)!important;font-size:.66rem!important;letter-spacing:.11em;text-transform:uppercase;color:var(--encre-3)!important;font-weight:600;}
[data-testid="stMetricValue"]{font-family:var(--mono);font-weight:600;font-size:1.5rem;letter-spacing:-.018em;color:var(--encre);}
[data-testid="stMetricDelta"]{font-family:var(--mono);font-size:.76rem;}
[data-testid="stDataFrame"]{border:1px solid var(--trait);border-radius:5px;}
[data-testid="stDataFrame"] [role="columnheader"]{background:var(--surbrillance)!important;font-family:var(--mono)!important;font-size:.68rem!important;letter-spacing:.075em;text-transform:uppercase;color:var(--encre-3)!important;font-weight:600;}
[data-testid="stDataFrame"] [role="gridcell"]{font-size:.815rem;font-variant-numeric:tabular-nums;}
[data-testid="stExpander"]{border:1px solid var(--trait)!important;border-radius:5px;background:var(--carte);}
[data-testid="stExpander"] summary{font-size:.84rem;font-weight:500;}
div[data-testid="stAlert"]{border-radius:5px;border:1px solid var(--trait);background:var(--carte);color:var(--encre);font-size:.83rem;}
hr{border-color:var(--trait);margin:1.3rem 0;}
[data-testid="stSliderTickBarMin"],[data-testid="stSliderTickBarMax"]{font-family:var(--mono);font-size:.66rem;color:var(--encre-3);}
[data-baseweb="slider"] [role="slider"]{background:var(--encre)!important;border-color:var(--encre)!important;}
/* equipe type : cases de poste, lecture rapide */
.rcsc-case{font-family:var(--mono);font-size:.62rem;letter-spacing:.11em;text-transform:uppercase;color:var(--encre-3);font-weight:600;margin-bottom:.3rem;}
.rcsc-meta{font-size:.73rem;line-height:1.45;color:var(--encre-2);margin:.15rem 0 .45rem;}
.rcsc-meta b{color:var(--encre);}
.rcsc-vide{font-family:var(--mono);color:var(--trait-fort);font-size:1.1rem;text-align:center;padding:.5rem 0 .7rem;line-height:1.3;}
/* 09/12/2026 (V2) : equipe type sur un terrain dessine -- fond blanc, traits noirs fins, bandes de tonte
   a peine visibles ; rond et arcs a taille fixe (les lignes droites, elles, suivent la taille du bloc) */
.st-key-terrain_rcsc{max-width:900px;margin:.4rem auto 0;padding:2.6rem 2.8rem;gap:2.1rem;border-radius:6px;background:url('data:image/svg+xml,%3Csvg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"%3E%3Ccircle cx="50" cy="50" r="49" fill="none" stroke="%231a1a1a" stroke-width="1.05"/%3E%3Ccircle cx="50" cy="50" r="1.6" fill="%231a1a1a"/%3E%3C/svg%3E') center/160px 160px no-repeat,url('data:image/svg+xml,%3Csvg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 130 34"%3E%3Cpath d="M1 1 A80 80 0 0 0 129 1" fill="none" stroke="%231a1a1a" stroke-width="1.6"/%3E%3C/svg%3E') center 15.7%/130px 34px no-repeat,url('data:image/svg+xml,%3Csvg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 130 34"%3E%3Cpath d="M1 33 A80 80 0 0 1 129 33" fill="none" stroke="%231a1a1a" stroke-width="1.6"/%3E%3C/svg%3E') center 84.3%/130px 34px no-repeat,url('data:image/svg+xml,%3Csvg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" preserveAspectRatio="none"%3E%3Cg stroke="%231a1a1a" stroke-width="0.18" fill="none"%3E%3Crect x="0.6" y="0.6" width="98.8" height="98.8"/%3E%3Cline x1="0.6" y1="50" x2="99.4" y2="50"/%3E%3Crect x="20.35" y="0.6" width="59.3" height="15.1"/%3E%3Crect x="36.5" y="0.6" width="27" height="5"/%3E%3Crect x="20.35" y="84.3" width="59.3" height="15.1"/%3E%3Crect x="36.5" y="94.4" width="27" height="5"/%3E%3C/g%3E%3C/svg%3E') center/100% 100% no-repeat,linear-gradient(#f6f6f4 50%,#fff 50%) 0 0/100% 20% repeat-y,#fff;--encre:#111;--encre-2:#3a3a3a;--encre-3:#777;color:#111;}
[class*="st-key-case_rcsc_"]{background:#fff;border:1px solid #1a1a1a!important;border-radius:6px;padding:.75rem .7rem .35rem!important;gap:.35rem;box-shadow:0 2px 6px rgba(0,0,0,.06);}
.rcsc-carte{text-align:center;}
.rcsc-carte .rcsc-case{margin:0 0 .45rem;}
.rcsc-nom{font-weight:700;font-size:.97rem;line-height:1.25;color:#111;margin:0 0 .35rem;}
.rcsc-carte .rcsc-meta{margin:0;line-height:1.55;}
[class*="st-key-case_rcsc_"] [data-testid="stElementContainer"]{width:100%;}
[class*="st-key-case_rcsc_"] .stButton,[class*="st-key-case_rcsc_"] [data-testid="stButton"]{display:flex;justify-content:center;width:100%;}
[class*="st-key-case_rcsc_"] .stButton>button{border:0!important;background:transparent!important;box-shadow:none!important;min-height:0;padding:.15rem .4rem;}
[class*="st-key-case_rcsc_"] .stButton>button p{font-family:var(--mono);font-size:.68rem;letter-spacing:.1em;text-transform:uppercase;color:#111;border-bottom:1px solid #111;padding-bottom:1px;}
[class*="st-key-case_rcsc_"] .stButton>button:hover p{color:#555;border-color:#555;}
.rcsc-vide span{font-size:.66rem;letter-spacing:.06em;color:var(--encre-3);}
/* tri & listes : nom du joueur cliquable (bouton tertiaire) en titre de la fiche resume */
[class*="st-key-tri_nom_"] button{padding:0;min-height:0;justify-content:flex-start;}
[class*="st-key-tri_nom_"] button p{font-size:1.7rem;font-weight:800;letter-spacing:-.01em;line-height:1.15;text-align:left;}
[class*="st-key-tri_nom_"] button:hover p{text-decoration:underline;}
/* fiche resume (25/11, retour d'Alex) : cases plus petites, les 3 de tete un cran au-dessus, lignes serrees */
[class*="st-key-tri_carte_"] [data-testid="stMetricValue"]{font-size:1.15rem;}
[class*="st-key-tri_carte_"] [data-testid="stMetricLabel"] p{font-size:.74rem;}
[class*="st-key-tri_carte_"] [data-testid="stMetricDelta"]{font-size:.72rem;}
/* cases centrees et de meme hauteur, avec ou sans ligne sous le chiffre (retour d'Alex 25/11) */
[class*="st-key-tri_carte_"] [data-testid="stMetric"]{padding:.3rem .2rem;display:flex;flex-direction:column;
  align-items:center;justify-content:center;text-align:center;min-height:4.9rem;}
[class*="st-key-tri_carte_"] [data-testid="stMetric"] > div{width:100%;}
[class*="st-key-tri_carte_"] [data-testid="stMetricLabel"]{justify-content:center;width:100%;}
[class*="st-key-tri_carte_"] [data-testid="stMetricLabel"] > div{justify-content:center;}
[class*="st-key-tri_carte_"] [data-testid="stMetricValue"]{justify-content:center;text-align:center;width:100%;}
[class*="st-key-tri_carte_"] [data-testid="stMetricDelta"]{justify-content:center;margin:0 auto;}
/* 12/12/2026 (Alex) : cases de tete ramenees a la taille des autres (avant 6rem / 1.55rem) */
[class*="st-key-tri_carte_"] [class*="st-key-tri_tete_"] [data-testid="stMetric"]{min-height:4.9rem;}
[class*="st-key-tri_carte_"] [class*="st-key-tri_tete_"] [data-testid="stMetricValue"]{font-size:1.3rem;}
/* 12/12/2026 : case Progression de tete (fleche + chiffre colores, sans cadre) */
.tri-prog{min-height:4.9rem;display:flex;flex-direction:column;align-items:center;justify-content:center;cursor:help;}
.tri-prog-val{font-family:var(--mono);font-weight:700;font-size:1.45rem;letter-spacing:-.02em;line-height:1.1;white-space:nowrap;}
.tri-prog-sub{font-size:.68rem;color:var(--encre-3);line-height:1.35;white-space:nowrap;}
.tri-prog-fl{font-size:1rem;margin-right:.2rem;vertical-align:.12em;}
/* 12/12/2026 : case Niveau club · ligue (regle RCSC / JPL) */
.tri-niv{background:#fff;border:1px solid var(--trait);border-radius:5px;padding:.3rem .55rem .25rem;min-height:4.9rem;cursor:help;}
.tri-niv-lab{font-family:var(--mono);font-size:.66rem;letter-spacing:.11em;text-transform:uppercase;color:var(--encre-3);font-weight:600;text-align:center;}
.tri-niv svg{display:block;margin:.05rem 0;}
.tri-niv-val{display:flex;flex-wrap:wrap;justify-content:space-between;gap:0 .4rem;font-family:var(--mono);font-size:.74rem;font-weight:600;white-space:nowrap;}
/* 23/12/2026 : delta des cases de la fiche resume plus compact (titularisations + entrees) */
[class*="st-key-tri_carte_"] [data-testid="stMetricDelta"]{font-size:.72rem;}
/* 22/12/2026 : case Systeme · style (Style_Equipes) */
.tri-style{background:#fff;border:1px solid var(--trait);border-radius:5px;padding:.35rem .6rem .45rem;margin:.1rem 0 .5rem;cursor:help;}
.tri-style .tri-niv-lab{text-align:left;}
.tri-style-lab2{margin-top:.35rem;}
.tri-style-sys{font-size:.95rem;margin:.1rem 0 .15rem;display:flex;align-items:baseline;flex-wrap:wrap;gap:.2rem .6rem;}
.tri-style-sim{font-size:.82rem;margin-left:auto;white-space:nowrap;}
.tri-style-m{color:var(--encre-3);font-size:.78rem;}
.tri-style-tag{display:inline-block;border:1px solid var(--encre,#111);border-radius:10px;padding:0 .45rem;margin:.1rem .25rem .1rem 0;font-size:.76rem;line-height:1.45;}
.tri-style-lig{font-size:.8rem;line-height:1.35;}
.tri-style-tagl{border-color:var(--encre-3);color:var(--encre-2,#333);}
.tri-style-det{margin-top:.25rem;font-size:.76rem;line-height:1.35;}
.tri-style-det summary{cursor:pointer;color:var(--encre-3);font-family:var(--mono);font-size:.66rem;letter-spacing:.06em;}
.tri-style-det ul{margin:.25rem 0 0;padding-left:1rem;}
.tri-style-det li{margin-bottom:.25rem;}
.tri-style-det i{color:var(--encre-3);}
.tri-prog-lab{font-family:var(--mono);font-size:.74rem;letter-spacing:.11em;text-transform:uppercase;color:var(--encre-3);font-weight:600;margin-top:.15rem;}
[class*="st-key-tri_infos_"] p{font-size:.88rem;margin-bottom:.1rem;line-height:1.35;}
[class*="st-key-tri_infos_"] [data-testid="stVerticalBlock"]{gap:.1rem;}
/* 13/12/2026 : identite (drapeaux, blasons) et mouvements sobres */
.rcsc-drapeau{height:.82em;width:auto;border-radius:2px;box-shadow:0 0 0 1px rgba(0,0,0,.14);vertical-align:-.04em;margin-left:.32rem;}
.rcsc-drapeaux{display:inline-flex;align-items:center;white-space:nowrap;}
.rcsc-drapeaux.grand .rcsc-drapeau{height:1.05rem;margin-left:.42rem;}
.rcsc-blason{height:1.25rem;width:1.25rem;object-fit:contain;vertical-align:middle;margin-right:.4rem;}
.rcsc-lieu{display:flex;align-items:center;flex-wrap:wrap;gap:0 .1rem;color:var(--encre-3);font-size:.795rem;line-height:1.5;margin:-.15rem 0 .1rem;}
.rcsc-lieu.grand .rcsc-blason{height:1.6rem;width:1.6rem;}
.rcsc-manuel{font-family:var(--mono);font-size:.62rem;letter-spacing:.08em;text-transform:uppercase;color:var(--encre-3);border:1px solid var(--trait-fort);border-radius:3px;padding:0 .25rem;margin-left:.3rem;}
@keyframes rcsc-apparition{from{opacity:0;transform:translateY(4px);}to{opacity:1;transform:none;}}
[data-testid="stMetric"],[data-testid="stDataFrame"],[data-testid="stPlotlyChart"],[data-testid="stExpander"],[role="tabpanel"],[class*="st-key-tri_carte_"],[class*="st-key-case_rcsc_"]{animation:rcsc-apparition .28s cubic-bezier(.2,.7,.2,1) both;}
[data-testid="stMetric"],[class*="st-key-tri_carte_"],[class*="st-key-case_rcsc_"],[data-testid="stExpander"]{transition:transform .18s ease,box-shadow .18s ease,border-color .18s ease;}
[data-testid="stMetric"]:hover{transform:translateY(-1px);box-shadow:0 3px 10px rgba(12,12,13,.05);border-color:var(--trait-fort);}
[class*="st-key-case_rcsc_"]:hover{transform:translateY(-2px);box-shadow:0 6px 16px rgba(12,12,13,.09);}
[class*="st-key-tri_carte_"]:hover{box-shadow:0 4px 18px rgba(12,12,13,.05);}
.stTabs [data-baseweb="tab-highlight"]{transition:transform .26s cubic-bezier(.2,.7,.2,1),width .26s cubic-bezier(.2,.7,.2,1)!important;}
.stTabs [data-baseweb="tab"]{transition:color .15s ease,box-shadow .15s ease;}
.stTabs [data-baseweb="tab"]:not([aria-selected="true"]):hover{box-shadow:inset 0 -1px 0 var(--trait-fort);}
.modebar-container{display:none!important;}
[data-testid="stIconMaterial"]{vertical-align:-.14em;}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important;}}
/* 13/12/2026 : cases corrigeables au double-clic (contrat, taille) */
.rcsc-editable{cursor:text;}
.rcsc-editable:hover{border-color:var(--encre-3)!important;}
[class*="st-key-rcsc_double_clic"]{display:none;}
/* ecran de connexion : respiration verticale */
.rcsc-accueil{padding-top:4.5rem;}
/* 18/12/2026 feux V2 : pictos vert / orange / rouge vifs ; feu choisi = bouton plein, icone blanche */
[class*="st-key-feu_"] button:nth-of-type(1) p span{color:#16A34A!important;}
[class*="st-key-feu_"] button:nth-of-type(1)[data-selected="true"]{background:#16A34A!important;border-color:#16A34A!important;}
[class*="st-key-tri_ffeu_"] button:nth-of-type(1) p span{color:#16A34A!important;}
[class*="st-key-tri_ffeu_"] button:nth-of-type(1)[data-selected="true"]{background:#16A34A!important;border-color:#16A34A!important;}
[class*="st-key-feu_"] button:nth-of-type(2) p span{color:#F59E0B!important;}
[class*="st-key-feu_"] button:nth-of-type(2)[data-selected="true"]{background:#F59E0B!important;border-color:#F59E0B!important;}
[class*="st-key-tri_ffeu_"] button:nth-of-type(2) p span{color:#F59E0B!important;}
[class*="st-key-tri_ffeu_"] button:nth-of-type(2)[data-selected="true"]{background:#F59E0B!important;border-color:#F59E0B!important;}
[class*="st-key-feu_"] button:nth-of-type(3) p span{color:#DC2626!important;}
[class*="st-key-feu_"] button:nth-of-type(3)[data-selected="true"]{background:#DC2626!important;border-color:#DC2626!important;}
[class*="st-key-tri_ffeu_"] button:nth-of-type(3) p span{color:#DC2626!important;}
[class*="st-key-tri_ffeu_"] button:nth-of-type(3)[data-selected="true"]{background:#DC2626!important;border-color:#DC2626!important;}
[class*="st-key-feu_"] button[data-selected="true"] p span,[class*="st-key-tri_ffeu_"] button[data-selected="true"] p span{color:#fff!important;}
[class*="st-key-feu_"] button span[role="img"],[class*="st-key-tri_ffeu_"] button span[role="img"]{font-size:1.45rem!important;}
[data-testid="stApp"]::before{content:"";position:fixed;top:0;left:0;right:0;height:3px;z-index:999999;opacity:0;transition:opacity .2s .15s;background:repeating-linear-gradient(90deg,#0C0C0D 0 14px,transparent 14px 28px);background-size:28px 3px;}
[data-testid="stApp"][data-test-script-state="running"]::before{opacity:.85;animation:rcsc-defile .5s linear infinite;}
@keyframes rcsc-defile{to{background-position:28px 0;}}
@media (max-width:640px){.st-key-acc_raccourcis [data-testid="stHorizontalBlock"]{gap:.5rem;}
.st-key-acc_raccourcis [data-testid="stColumn"]{min-width:calc(50% - .5rem)!important;flex:1 1 calc(50% - .5rem)!important;}}
</style>"""
st.markdown(_CSS_RCSC, unsafe_allow_html=True)


def rayures(fine: bool = False) -> None:
    """Separateur raye noir/blanc -- le maillot du Sporting."""
    st.markdown(f"<div class='rcsc-rayures{' fine' if fine else ''}'></div>",
                unsafe_allow_html=True)


# --- Graphiques : meme charte que le reste -----------------------------------
# Plotly ne lit pas le CSS : sans template, les courbes repartent sur la
# palette par defaut (bleu/orange) et cassent l'ensemble. Un seul template
# gris/noir, enregistre comme defaut, suffit -- les traces qui imposent deja
# leur couleur (vert/rouge des ecarts) ne sont pas touchees.
_ENCRE, _PAPIER_G, _TRAIT_G, _GRIS = "#0C0C0D", "rgba(0,0,0,0)", "#E2E2DD", "#71757B"
# Serie categorielle en degrade de gris : lisible en noir et blanc, et
# differenciable a l'impression (une comparaison de 5 joueurs reste lisible).
SEQUENCE_RCSC = ["#0C0C0D", "#6B6E73", "#A8ABAF", "#3A3C40", "#8E9195"]
_THEME_RCSC = lambda: go.layout.Template(layout=dict(   # noqa: E731  (25/12/2026 : pose une seule fois)
    font=dict(family="Inter, -apple-system, Segoe UI, sans-serif", size=12, color=_ENCRE),
    paper_bgcolor=_PAPIER_G, plot_bgcolor=_PAPIER_G,
    colorway=SEQUENCE_RCSC,
    xaxis=dict(gridcolor=_TRAIT_G, zerolinecolor=_TRAIT_G, linecolor=_TRAIT_G,
               tickfont=dict(size=11, color=_GRIS), title_font=dict(size=11, color=_GRIS)),
    yaxis=dict(gridcolor=_TRAIT_G, zerolinecolor=_TRAIT_G, linecolor=_TRAIT_G,
               tickfont=dict(size=11, color=_GRIS), title_font=dict(size=11, color=_GRIS)),
    legend=dict(font=dict(size=11), bgcolor=_PAPIER_G, borderwidth=0),
    # 13/12/2026 : infobulles de la charte (texte noir, aligne a gauche, noms entiers)
    hoverlabel=dict(font=dict(family="Inter, sans-serif", size=12, color=_ENCRE),
                    bgcolor="#FFFFFF", bordercolor="#C9C9C2", align="left", namelength=-1),
    title=dict(font=dict(family="Inter, sans-serif", size=13, color=_ENCRE)),
    margin=dict(t=18, b=8, l=8, r=8),
))
if "rcsc" not in pio.templates or pio.templates.default != "plotly_white+rcsc":
    pio.templates["rcsc"] = _THEME_RCSC()
    pio.templates.default = "plotly_white+rcsc"
px.defaults.color_discrete_sequence = SEQUENCE_RCSC


@st.cache_data(show_spinner=False)
def _logo_inline(chemin: str, hauteur: int) -> str:
    """SVG de l'ecusson, injecte dans la page a la hauteur voulue.

    On retire la taille d'origine (305x575 pt) pour ne garder que le viewBox :
    c'est lui qui permet la mise a l'echelle. La largeur suit le ratio.
    """
    brut = Path(chemin).read_text(encoding="utf-8", errors="replace")
    brut = re.sub(r"<\?xml[^>]*\?>", "", brut)
    brut = re.sub(r"<!DOCTYPE[^>]*>", "", brut)
    brut = re.sub(r"<!--.*?-->", "", brut, flags=re.S)
    ouv = re.search(r"<svg[^>]*>", brut)
    if not ouv:
        return ""
    balise = ouv.group(0)
    vb = re.search(r'viewBox="([^"]+)"', balise)
    ratio = 0.55
    if vb:
        try:
            _, _, w, h = (float(x) for x in vb.group(1).replace(",", " ").split())
            ratio = w / h if h else ratio
        except ValueError:
            pass
    nouvelle = re.sub(r'\s(width|height)="[^"]*"', "", balise)
    largeur = round(hauteur * ratio)
    nouvelle = nouvelle.replace(
        "<svg", f'<svg height="{hauteur}" width="{largeur}" '
                f'style="height:{hauteur}px;width:{largeur}px;flex:none;display:block" '
                'role="img" aria-label="Sporting de Charleroi"', 1)
    return brut.replace(balise, nouvelle, 1).strip()


# Blason : monogramme raye dessine en SVG, pas le vrai ecusson (marque deposee,
# et un fichier binaire ne doit pas finir dans un depot public). Si un
# logo_rcsc.png/svg est pose a cote d'app.py ou a la racine, il prend le relais.
def _blason(taille: int = 34) -> str:
    """Ecusson raye du Sporting, dessine en SVG.

    Ce n'est PAS l'ecusson officiel : c'est une marque deposee, et le dossier
    deploiement/ part dans un depot public. Pose un logo_rcsc.png a cote
    d'app.py ou a la racine et marque() l'utilisera a la place.

    La taille est inscrite dans les attributs du SVG, pas seulement en CSS :
    sans feuille de style appliquee l'ecusson prenait toute la largeur.
    """
    h = round(taille * 44 / 40)
    return (
        f'<svg width="{taille}" height="{h}" viewBox="0 0 40 44" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" role="img" '
        'aria-label="Sporting de Charleroi" '
        f'style="width:{taille}px;height:{h}px;flex:none;display:block">'
        '<defs><clipPath id="ecu-rcsc">'
        '<path d="M3 3h34v24.5c0 7.6-7.4 11.4-17 13.5C10.4 38.9 3 35.1 3 27.5V3z"/>'
        '</clipPath></defs>'
        '<g clip-path="url(#ecu-rcsc)">'
        '<rect x="0" y="0" width="40" height="44" fill="currentColor"/>'
        '<rect x="9.5" y="0" width="4.2" height="44" fill="var(--papier,#FBFBF9)"/>'
        '<rect x="17.9" y="0" width="4.2" height="44" fill="var(--papier,#FBFBF9)"/>'
        '<rect x="26.3" y="0" width="4.2" height="44" fill="var(--papier,#FBFBF9)"/>'
        '</g>'
        '<path d="M3 3h34v24.5c0 7.6-7.4 11.4-17 13.5C10.4 38.9 3 35.1 3 27.5V3z" '
        'fill="none" stroke="currentColor" stroke-width="2.2" stroke-linejoin="round"/>'
        '</svg>'
    )


def marque(sous_titre: str = "Scouting · Impect", hauteur: int = 38,
           grand: bool = False) -> None:
    """En-tete de marque : ecusson du club + nom.

    L'ecusson officiel est portrait (plus haut que large) : on raisonne en
    HAUTEUR, la largeur suit le ratio du fichier.
    """
    classe = "rcsc-marque grand" if grand else "rcsc-marque"
    ecusson = _logo_inline(str(LOGO_RCSC), hauteur) if LOGO_RCSC else ""
    if not ecusson:
        ecusson = _blason(round(hauteur * 0.78))      # repli dessine
    st.markdown(f"<div class='{classe}'>{ecusson}"
                f"<div><div class='nom'>Sporting<br>de Charleroi</div>"
                f"<div class='sous'>{sous_titre}</div></div></div>",
                unsafe_allow_html=True)


# ----------------------------------------------------------------- acces
# Comptes definis dans .streamlit/secrets.toml (mots de passe en SHA-256,
# jamais en clair). Une connexion par session de navigateur.
def _secret(section: str) -> dict:
    """Section des secrets lue depuis st.secrets, sinon depuis un secrets.toml voisin.

    st.secrets ne cherche que dans le dossier courant et le dossier personnel :
    lancer l'app depuis un autre repertoire suffit a ne plus voir les comptes.
    On retombe donc sur les emplacements relatifs au fichier app.py.
    """
    try:
        valeurs = dict(st.secrets.get(section, {}))
        if valeurs:
            return valeurs
    except Exception:
        pass
    for dossier in (_ICI, _ICI.parent):
        f = dossier / ".streamlit" / "secrets.toml"
        if f.exists():
            try:
                return dict(tomllib.loads(f.read_text(encoding="utf-8"))[section])
            except Exception:
                continue
    return {}


def _comptes() -> dict:
    return _secret("utilisateurs")


def _mot_de_passe_ok(utilisateur: str, mot_de_passe: str) -> bool:
    attendu = _comptes().get(utilisateur)
    return bool(attendu) and hmac.compare_digest(
        str(attendu), hashlib.sha256(mot_de_passe.encode()).hexdigest())


def authentifier() -> None:
    if st.session_state.get("connecte"):
        return
    # Ecran d'accueil centre : blason, rayures, puis le formulaire. Rien d'autre.
    _, _mid, _ = st.columns([1, 1.25, 1])
    with _mid:
        st.markdown("<div class='rcsc-accueil'></div>", unsafe_allow_html=True)
        marque(tr("Plateforme de scouting"), hauteur=86, grand=True)
        rayures()
    if not _comptes():
        en_ligne = "/mount/src" in str(_ICI)
        if en_ligne:
            st.error("Aucun compte configuré **sur Streamlit Cloud**.\n\n"
                     "Les comptes ne sont pas dans le dépôt (volontairement). "
                     "Va dans **Manage app → ⋮ → Settings → Secrets** et colle "
                     "le contenu de ton `.streamlit/secrets.toml` local, "
                     "en commençant bien par la ligne `[utilisateurs]`.")
        else:
            st.error("Aucun compte configuré en local. Lance :\n\n"
                     "`python impect-scouting/gerer_comptes.py`\n\n"
                     f"Cherché dans : `{Path.cwd() / '.streamlit' / 'secrets.toml'}`, "
                     f"`{_ICI / '.streamlit' / 'secrets.toml'}`, "
                     f"`{_ICI.parent / '.streamlit' / 'secrets.toml'}`")
        st.stop()
    _, _mid, _ = st.columns([1, 1.25, 1])
    with _mid:
        with st.form("connexion", border=False):
            u = st.text_input("Utilisateur")
            m = st.text_input("Mot de passe", type="password")
            if st.form_submit_button("Se connecter", width="stretch", type="primary"):
                if _mot_de_passe_ok(u, m):
                    st.session_state["connecte"] = u
                    st.rerun()
                st.error("Identifiants incorrects.")
        st.caption("Accès réservé à la cellule recrutement.")
        bouton_langue("langue_accueil")
    st.stop()


authentifier()


# Base remplacee sous une app qui tourne (11/10/2026). Apres une publication,
# l'hebergeur peut mettre les fichiers a jour SANS redemarrer le processus : la
# connexion gardee en cache reste alors ouverte sur l'ancienne base, et les
# reponses memorisees (« la base a-t-elle les fins de contrat ? ») restent celles
# d'avant -- une nouveaute presente dans la base n'apparait jamais a l'ecran.
# On compare donc la date et la taille des bases a chaque execution, et on vide
# tous les caches des qu'elles changent.
@st.cache_resource
def _bases_vues() -> dict:
    return {"signature": None}


# 19/12/2026 : + donnees_version.txt, car une publication peut changer des parquets sans changer les bases.
_signature_bases = tuple((f.name, f.stat().st_mtime_ns, f.stat().st_size)
                         for f in (DB, MON_DB, JEUNES_DB, _ICI / "donnees_version.txt")
                         if f is not None and f.exists())
if _bases_vues()["signature"] not in (None, _signature_bases):
    st.cache_data.clear()
    st.cache_resource.clear()
_bases_vues()["signature"] = _signature_bases


def connexion():
    """02/12/2026 : un curseur par appel (meme base, memes ATTACH). La connexion partagee entre plusieurs actions
    simultanees renvoyait parfois un resultat vide (TypeError 'NoneType' sur .df())."""
    return _connexion_base().cursor()


@st.cache_resource
def _connexion_base():
    if not DB.exists():
        st.error(f"Base introuvable : {DB}\n\nLance d'abord : python impect-scouting/db_build.py")
        st.stop()
    con = duckdb.connect(str(DB), read_only=True)
    # Base en ligne decoupee (decoupe_base.py) : archives des saisons terminees a
    # cote de la base, attachees sous arch_<annee> comme l'attendent ses vues.
    # En local la base est entiere : aucun fichier ne correspond, rien n'est attache.
    for f in sorted(DB.parent.glob("charleroi_scouting_*.duckdb")):
        try:
            con.execute(f"ATTACH '{str(f).replace(chr(39), chr(39) * 2)}' AS arch_{f.stem.rsplit('_', 1)[-1]} (READ_ONLY)")
        except duckdb.Error:
            pass
    # Tables du monitoring sous le prefixe "mon." : elles se joignent ainsi
    # directement aux tables de saison (fiche, score de saison).
    if MON_DB is not None:
        try:
            con.execute(f"ATTACH '{str(MON_DB).replace(chr(39), chr(39) * 2)}' AS mon (READ_ONLY)")
        except duckdb.Error:
            pass
    return con


@st.cache_resource
def _connexion_jeunes_base():
    return duckdb.connect(str(JEUNES_DB), read_only=True)


def connexion_jeunes():
    return _connexion_jeunes_base().cursor()   # 02/12/2026 : un curseur par appel


# Base lue par requete() : la principale, ou celle des jeunes le temps de dessiner
# l'onglet « Jeunes internationaux » (la fiche joueur s'y lit alors telle quelle).
BASE_JEUNES = False


# 19/12/2026 : les bases ne changent qu'a la publication, et les caches sont alors vides (_bases_vues). Garder les
# reponses 10 min obligeait a tout recalculer sans raison. 12 h et pas plus : quelques requetes comparent des
# contrats a la date du jour. max_entries plafonne la memoire (les plus anciennes reponses sortent).
DUREE_CACHE = 12 * 3600


def _requete_directe(sql: str, params: tuple = (), base: str = "principale") -> pd.DataFrame:
    con = connexion_jeunes() if base == "jeunes" else connexion()
    return con.execute(sql, params).df()


@st.cache_data(ttl=DUREE_CACHE, max_entries=400)
def _requete(sql: str, params: tuple = (), base: str = "principale") -> pd.DataFrame:
    return _requete_directe(sql, params, base)


# ------------------------------------------------ poids de l'age et du niveau
# (06/10/2026, Alex) Le Score est ADDITIF dans la V10 :
#     score = score_performance + ajust_niveau + ajust_age
# et les deux ajustements sont stockes tels quels dans la base (verifie : 0 ecart
# sur 76 042 lignes). Changer leur poids est donc une multiplication exacte, sans
# relancer la pipeline ni rien telecharger : la plateforme recalcule a la volee
#     score = score_performance + k_niveau x ajust_niveau + k_age x ajust_age
# (le plafond de l'ajustement d'age est multiplie avec lui), puis les rangs et percentiles par archetype. A 100 % / 100 % rien n'est
# recalcule : les requetes lisent les colonnes de la base, comme avant.
#
# La ponderation est faite ICI, dans requete(), et pas requete par requete : toute
# lecture de v_joueurs, de fait_joueur_saison ou de mon.mon_joueur passe par une
# sous-requete qui remplace les colonnes derivees du Score. Classement, fiche,
# effectif, shortlists, recherche et monitoring restent ainsi coherents entre eux,
# y compris une requete ajoutee plus tard.
#
# Non concerne : la Qualite actuelle. Elle n'a pas d'ajustement d'age, et sa
# traduction au niveau JPL est une pente MESUREE sur les transferts, pas un poids
# choisi -- la multiplier n'aurait pas de sens.
POIDS_BASE = (1.0, 1.0)        # (age, niveau) tels que stockes dans la base (V10) : rien a recalculer
# 08/12/2026 : un essai a 80 % par defaut a ete abandonne le jour meme (petits clubs trop hauts dans le Score) ;
# la coherence fiche / Score passe par la taxe de niveau des piliers (taxe_niveau_piliers).
# 24/12/2026 (Alex) : 70 % / 110 % par defaut (Etude_Poids_Age_Niveau). Different de POIDS_BASE : le Score affiche
# par defaut est donc pondere a la volee ; la base et les autres livrables restent a 100 % / 100 %.
POIDS_DEFAUT = (0.7, 1.1)      # (age, niveau) du reglage par defaut de l'app


def voisins_actifs() -> bool:
    """Interrupteur « postes voisins » de la barre laterale (14/10/2026)."""
    return bool(st.session_state.get("voisins", False))


def cle_donnees() -> tuple:
    """Cle de cache des fonctions qui lisent les joueurs : poids de l'age et du
    niveau, et interrupteur des postes voisins."""
    return (*poids_courants(), voisins_actifs())


def poids_courants() -> tuple[float, float]:
    """(k_age, k_niveau) regles dans la barre laterale, pour cette session."""
    return (st.session_state.get("poids_age", round(POIDS_DEFAUT[0] * 100)) / 100,
            st.session_state.get("poids_niveau", round(POIDS_DEFAUT[1] * 100)) / 100)


# ------------------------------------------------ piliers ajustes au niveau du club
# (06/12/2026, Alex) Les percentiles de piliers sont calcules sur un pool mondial, sans tenir compte du niveau :
# a score egal, un joueur de petit championnat affichait davantage de piliers a 90 qu'un joueur de gros club.
# Etude_Piliers_Niveau/ (13 638 transferts) mesure, pilier par pilier, ce que vaut un percentile selon le rating
# effectif du club d'origine, a club d'arrivee egal (COEFS_PILIERS_NIVEAU, points de percentile par point de
# rating). Le sens depend du pilier : les piliers de volume et de progression sont gonfles en petit championnat,
# la securite balle ou la reception dans la surface le sont dans les gros clubs. Positionnement, arrets et centre
# ne suivent pas le joueur d'un club a l'autre : pas de coefficient, percentile inchange.
#
# 21/12/2026 (Alex) : deux coefficients par pilier (Etude_Piliers_Niveau/11) : niveau du championnat L et rang
# du club dans son championnat R = rating du club - L. cL jamais negatif ; malus de rang (cR < 0) reduit x0,25.
# Calcul : valeur = percentile + min(k,1) x (cL x L + cR x R) + taxe(k) x rating effectif, puis RE-PERCENTILE dans (archetype, pilier) par
# correspondance de quantiles : le rang de la valeur parmi toutes les valeurs du pool est ramene au percentile
# stocke de meme rang. La distribution des percentiles est donc inchangee (toujours 0-100, autant de 90 qu'avant),
# seul l'ordre bouge ; le point d'ancrage (haut, JPL ou Charleroi) n'a aucun effet. k = poids du niveau du club de
# la barre laterale : 0 % = piliers bruts, 100 % = coefficients mesures.
# Affichage seulement : le Score n'est pas recalcule a partir de ces piliers (le niveau compterait deux fois).
# Les metriques d'un pilier restent brutes (detail_pilier), le physique n'est pas ajuste.
# --- COEFS_PILIERS_NIVEAU : genere par Etude_Piliers_Niveau/12_appliquer_app.py, ne pas editer a la main ---
# (cL, cR) : points de percentile par point de rating du championnat (L) et par point d'ecart du club a
# la moyenne de son championnat (R). cL >= 0 ; cR < 0 deja reduit x0,25 (regles d'Alex, 21/12).
COEFS_PILIERS_NIVEAU = {
    'CB': {'aerien_defensif': (44.8, 0.0), 'aerien_offensif': (32.5, 0.0), 'dernier_tiers': (31.3, -5.4), 'pressing': (0.0, 42.7), 'progression_dribble': (12.1, 13.3), 'progression_passe': (45.0, 0.0), 'recuperation': (0.0, 44.2), 'securite_balle': (15.7, -8.9)},
    'EIGHT': {'aerien_defensif': (13.7, 0.0), 'aerien_offensif': (11.9, 0.0), 'creation': (52.1, 0.0), 'finition': (21.3, 0.0), 'interventions': (23.4, 50.7), 'pressing': (0.0, 38.4), 'progression_dribble': (40.0, 23.3), 'progression_passe': (60.0, 0.0), 'reception_box': (0.0, -6.1), 'reception_btl': (0.0, 29.7), 'securite_balle': (32.5, -8.9)},
    'FB': {'aerien_defensif': (8.5, 9.7), 'aerien_offensif': (8.3, 13.6), 'creation': (48.9, 0.0), 'interventions': (19.0, 30.7), 'pressing': (0.0, 49.6), 'progression_dribble': (21.9, 17.3), 'progression_passe': (60.0, 10.2), 'reception_large': (0.0, 37.4)},
    'GK': {'construction': (20.4, 60.0), 'jeu_aerien': (0.0, 32.6), 'relance_longue': (60.0, 0.0), 'sorties_profondeur': (0.0, 34.0)},
    'NINE': {'aerien_defensif': (19.3, 24.1), 'aerien_offensif': (9.7, 24.1), 'creation': (56.3, 0.0), 'finition': (32.4, -8.3), 'pressing': (0.0, 17.4), 'progression_dribble': (38.3, 0.0), 'progression_passe': (60.0, 23.0), 'reception_box': (0.0, -8.4), 'reception_btl': (35.4, 41.9)},
    'SIX': {'aerien_defensif': (13.7, 0.0), 'aerien_offensif': (11.9, 0.0), 'creation': (52.1, 0.0), 'finition': (21.3, 0.0), 'interventions': (21.6, 46.9), 'pressing': (0.0, 41.8), 'progression_dribble': (40.0, 23.3), 'progression_passe': (60.0, 0.0), 'reception_box': (0.0, -6.2), 'reception_btl': (0.0, 29.7), 'securite_balle': (32.5, -8.9)},
    'TEN': {'creation': (60.0, 17.2), 'pressing': (0.0, 23.5), 'progression_dribble': (39.8, 21.0), 'progression_passe': (60.0, 0.0), 'reception_box': (0.0, -7.5), 'reception_btl': (28.4, 21.8), 'reception_profondeur': (0.0, -7.9), 'securite_balle': (47.1, 0.0)},
    'WG': {'creation': (56.0, 0.0), 'finition': (51.8, 30.2), 'pressing': (0.0, 20.5), 'progression_dribble': (41.4, 60.0), 'progression_passe': (46.3, 27.7), 'reception_box': (36.2, 0.0), 'reception_btl': (60.0, 57.3), 'reception_profondeur': (50.9, 48.9), 'securite_balle': (48.8, 0.0)},
}
# --- fin COEFS_PILIERS_NIVEAU ---
_GRILLE_Q = np.linspace(0.0, 1.0, 501)


def _coef_pilier(archetype, pilier) -> tuple:
    """(cL, cR) du pilier ; (0, 0) = pilier jamais ajuste (positionnement, arrets, centre...)."""
    v = COEFS_PILIERS_NIVEAU.get(str(archetype), {}).get(str(pilier), (0.0, 0.0))
    return (float(v[0]), float(v[1]))


def _a_coef(coef) -> bool:
    return bool(coef[0] or coef[1])


# Niveau du championnat L et rang du club R d'une ligne (alias {a}) ; sans rating detaille : tout dans L, R = 0.
_SQL_L = ("CASE WHEN {a}.club_rating > 0 AND {a}.competition_avg_rating > 0 THEN {a}.competition_avg_rating "
          "ELSE {a}.club_rating_transformed END")
_SQL_R = ("CASE WHEN {a}.club_rating > 0 AND {a}.competition_avg_rating > 0 "
          "THEN {a}.club_rating - {a}.competition_avg_rating ELSE 0 END")


def _sql_decalage(kn: float, a: str, cl, cr) -> str:
    """Decalage SQL d'un pilier : min(k,1) x (cL x L + cR x R) + taxe(k) x rating effectif (alias a)."""
    return (f"({min(kn, 1.0)!r} * ({cl} * ({_SQL_L.format(a=a)}) + {cr} * ({_SQL_R.format(a=a)})) + "
            f"{taxe_niveau_piliers(kn)!r} * {a}.club_rating_transformed)")


def _base_courante() -> str:
    return "jeunes" if globals().get("BASE_JEUNES") and JEUNES_DB is not None else "principale"


def sql_quantiles_piliers(kn: float) -> str | None:
    """Requete des quantiles de piliers. Lue aussi par decoupe_base.py, qui l'execute a la publication : ne s'appuyer
    que sur COEFS_PILIERS_NIVEAU, TAXE_NIVEAU_PILIERS, taxe_niveau_piliers, _SQL_L, _SQL_R, _sql_decalage et _GRILLE_Q."""
    valeurs = ", ".join(f"('{a}', '{p}', {float(c[0])!r}, {float(c[1])!r})" for a, d in COEFS_PILIERS_NIVEAU.items()
                        for p, c in d.items() if c[0] or c[1])
    if not valeurs:
        return None
    grille = "[" + ", ".join(f"{x:.4f}" for x in _GRILLE_Q) + "]"
    return f"""SELECT f.archetype, f.pilier,
            quantile_cont(f.percentile + {_sql_decalage(kn, 's', 'cf.cl', 'cf.cr')}, {grille}) AS qv,
            quantile_cont(f.percentile, {grille}) AS qp
        FROM fait_pilier f
        JOIN fait_joueur_saison s USING (playerId, squadId, iterationId, position, archetype)
        JOIN (VALUES {valeurs}) AS cf(archetype, pilier, cl, cr) USING (archetype, pilier)
        WHERE f.percentile IS NOT NULL AND s.club_rating_transformed IS NOT NULL
        GROUP BY ALL"""


@st.cache_data(show_spinner=False)
def _quantiles_piliers(kn: float, base: str) -> dict:
    """{(archetype, pilier): (quantiles de la valeur decalee, quantiles du percentile stocke)} sur tout le pool."""
    sql = sql_quantiles_piliers(kn)
    if not sql:
        return {}
    df = None
    if base == "principale":   # 19/12/2026 : deja calcules a la publication (decoupe_base.accelerer)
        try:
            df = _requete_directe("SELECT archetype, pilier, qv, qp FROM pre_quantiles_piliers WHERE empreinte = ?",
                                  (hashlib.sha1(sql.encode("utf-8")).hexdigest(),), base)
        except duckdb.Error:   # base locale, ou base publiee avant le 19/12
            df = None
    if df is None or df.empty:
        try:
            df = _requete(sql, (), base)
        except Exception:      # base sans ces colonnes (base jeunes ancienne...) : piliers bruts
            return {}
    return {(r.archetype, r.pilier): (np.asarray(r.qv, dtype=float), np.asarray(r.qp, dtype=float))
            for r in df.itertuples()}


@st.cache_data(show_spinner=False)
def _eff_de(cles: tuple, base: str) -> dict:
    """(rating effectif, niveau du championnat L, rang R) de chaque cle (playerId, squadId, iterationId, position,
    archetype)."""
    if not cles:
        return {}
    ou = " OR ".join(["(playerId=? AND squadId=? AND iterationId=? AND position=? AND archetype=?)"] * len(cles))
    try:
        df = _requete(f"""SELECT playerId, squadId, iterationId, position, archetype, s.club_rating_transformed AS eff,
                {_SQL_L.format(a='s')} AS L, {_SQL_R.format(a='s')} AS R
            FROM fait_joueur_saison s WHERE {ou}""", tuple(v for c in cles for v in c), base)
    except Exception:
        return {}
    return {(int(r.playerId), int(r.squadId), int(r.iterationId), str(r.position), str(r.archetype)):
            (float(r.eff), float(r.L), float(r.R)) for r in df.itertuples() if pd.notna(r.eff) and pd.notna(r.L)}


def _cle_norm(c) -> tuple:
    return (int(c[0]), int(c[1]), int(c[2]), str(c[3]), str(c[4]))


# Taxe de niveau commune (08/12/2026, Etude_Piliers_Niveau/06h_calibrer_taxe.py) : points de percentile par point
# de rating effectif, ajoutes a TOUS les piliers ajustes, en plus du coefficient mesure propre a chaque pilier.
# Le Score retire 40 x k points par point de rating, les piliers mesures beaucoup moins : a Score egal, une fiche de
# petit club restait plus haute. La taxe est calibree, pour chaque valeur du curseur, pour que la moyenne des piliers
# a Score egal ne depende plus du niveau (methode exacte de l'app). Commune a tous les piliers, elle descend la fiche
# entiere sans changer l'ordre des forces du joueur (profil conserve a 0,99 ; fidelite au brut 0,977 a 100 %).
# Entre deux points : interpolation lineaire. A relancer (06h) si COEFS_PILIERS_NIVEAU change.
TAXE_NIVEAU_PILIERS = {0.0: 0.0, 0.5: 0.0, 0.6: 0.0, 0.8: 2.5, 1.0: 5.3, 1.1: 8.8, 1.2: 12.6, 1.3: 16.3, 1.5: 23.4, 1.75: 32.8, 2.0: 42.1}


def taxe_niveau_piliers(kn: float) -> float:
    xs = sorted(TAXE_NIVEAU_PILIERS)
    return float(np.interp(kn, xs, [TAXE_NIVEAU_PILIERS[x] for x in xs]))


def decalage_niveau(coef, kn: float, eff, L, R):
    """Points de percentile ajoutes avant re-percentile : min(k,1) x (cL x L + cR x R) + taxe(k) x eff.
    0 si le pilier n'a pas de coefficient (positionnement, arrets, centre : jamais ajustes). Scalaires ou series."""
    if not _a_coef(coef):
        return 0.0
    return min(kn, 1.0) * (coef[0] * L + coef[1] * R) + taxe_niveau_piliers(kn) * eff


def k_piliers() -> float:
    """Poids du niveau du club (barre laterale), qui pilote aussi les piliers : 0 = piliers bruts."""
    return poids_courants()[1]


def ajuster_piliers(df: pd.DataFrame, cles) -> pd.DataFrame:
    """Copie de df (colonnes pilier, percentile) ou percentile est ajuste au niveau du club, et percentile_brut garde
    la valeur d'origine. cles : une cle (meme joueur pour toutes les lignes) ou une serie de cles, ligne a ligne."""
    out = df.copy()
    out["percentile_brut"] = out["percentile"]
    kn = k_piliers()
    if out.empty or kn == 0 or not COEFS_PILIERS_NIVEAU:
        return out
    lignes = [cles] * len(out) if isinstance(cles, tuple) else list(cles)
    lignes = [_cle_norm(c) for c in lignes]
    base = _base_courante()
    eff = _eff_de(tuple(sorted(set(lignes))), base)
    q = _quantiles_piliers(float(kn), base)
    ajuste = []
    for c, pil, x in zip(lignes, out["pilier"], out["percentile"]):
        coef, e, qq = _coef_pilier(c[4], pil), eff.get(c), q.get((c[4], pil))
        if not _a_coef(coef) or e is None or qq is None or pd.isna(x):
            ajuste.append(x)
            continue
        qv, qp = qq
        rang = np.interp(float(x) + decalage_niveau(coef, kn, *e), qv, _GRILLE_Q)
        ajuste.append(round(float(np.interp(rang, _GRILLE_Q, qp)), 1))
    out["percentile"] = ajuste
    return out


def condition_pilier_ajuste(arch, pilier: str, seuil: float) -> tuple[str, float]:
    """Condition SQL (alias rq, joueur v_joueurs) « percentile ajuste du pilier >= seuil » et sa valeur."""
    kn, coef = k_piliers(), _coef_pilier(arch, pilier)
    qq = _quantiles_piliers(float(kn), _base_courante()).get((str(arch), pilier)) if kn and _a_coef(coef) else None
    if qq is None:
        return "rq.percentile >= ?", seuil
    qv, qp = qq
    # percentile ajuste >= seuil  <=>  rang >= rang du seuil  <=>  valeur decalee >= quantile de meme rang
    borne = float(np.interp(np.interp(float(seuil), qp, _GRILLE_Q), _GRILLE_Q, qv))
    return f"rq.percentile + {_sql_decalage(kn, 'v_joueurs', coef[0], coef[1])} >= ?", borne


@st.cache_data(show_spinner=False)
def _colonnes(table: str) -> frozenset:
    return frozenset(r[0] for r in connexion().execute(f"DESCRIBE {table}").fetchall())


def _rangs(col: str, par: str, rang: str, pct: str | None) -> str:
    """Rang (methode min, comme la pipeline) et percentile (rang moyen / effectif,
    comme rank(pct=True) de pandas) de `col` a l'interieur de `par`."""
    sql = (f"CASE WHEN {col} IS NOT NULL THEN rank() OVER (PARTITION BY {par} "
           f"ORDER BY {col} DESC NULLS LAST) END AS {rang}")
    if pct:
        sql += (f", CASE WHEN {col} IS NOT NULL THEN round(100.0 * (rank() OVER (PARTITION BY {par} "
                f"ORDER BY {col} NULLS LAST) + (count(*) OVER (PARTITION BY {par}, {col}) - 1) / 2.0) "
                f"/ count({col}) OVER (PARTITION BY {par}), 1) END AS {pct}")
    return sql


def _table_ponderee(table: str, ka: float, kn: float) -> str:
    """Sous-requete equivalente a `table`, Score et derives recalcules."""
    cols = _colonnes(table)
    # Ecrit a partir du Score STOCKE (score + (k - 1) x ajustement) et non
    # recompose depuis la performance : la pipeline arrondit le Score apres
    # l'addition, ses trois termes separement, et la somme recomposee s'en
    # ecarte de 0,01 sur un tiers des lignes. Ainsi 100 % redonne la base au
    # centieme pres, et le rang ne saute pas en quittant le reglage d'origine.
    d_niv, d_age = f"ajust_niveau * {kn - 1!r}", f"ajust_age * {ka - 1!r}"
    score = f"round(score + {d_niv} + {d_age}, 2)"
    # "+ 0.0" : un ajustement negatif multiplie par 0 donne -0.0, que la fiche
    # afficherait « -0.0 âge ».
    valeurs = [f"round(ajust_age * {ka!r}, 2) + 0.0 AS ajust_age",
               f"round(ajust_niveau * {kn!r}, 2) + 0.0 AS ajust_niveau", f"{score} AS score"]
    if table == "mon.mon_joueur":
        rangs = [_rangs("score", "periode_jours, archetype", "rang", None)]
    else:
        rangs = [_rangs("score", "archetype", "rang_archetype", "score_percentile")]
        if "score_sans_age" in cols:
            # Pas d'arrondi ici : la base stocke score - ajust_age tel quel, et
            # ses rangs sont calcules sur cette valeur non arrondie.
            valeurs.append(f"score_sans_age + {d_niv} AS score_sans_age")
            rangs.append(_rangs("score_sans_age", "archetype", "rang_sans_age", "score_sans_age_percentile"))
    return (f"(SELECT * REPLACE ({', '.join(rangs)}) "
            f"FROM (SELECT * REPLACE ({', '.join(valeurs)}) FROM {table}))")


_TABLES_PONDEREES = re.compile(
    r"\b(FROM|JOIN)\s+(v_joueurs|fait_joueur_saison|mon\.mon_joueur)\b(\s+\w+)?", re.IGNORECASE)
# Mot qui suit le nom de la table : si c'est un de ceux-ci, la table n'avait pas
# d'alias et la sous-requete prend son nom (les requetes ecrivent v_joueurs.playerId).
_MOTS_SQL = {"where", "left", "right", "inner", "cross", "join", "order", "group", "limit",
             "using", "on", "qualify", "union"}


@st.cache_data(show_spinner=False)
def _vues_ponderees(ka: float, kn: float) -> frozenset:
    """25/12/2026 : tables dont le Score a ce reglage est deja calcule dans la base publiee (decoupe_base.accelerer).
    L'empreinte est celle du SQL de _table_ponderee : un autre reglage ou un autre calcul ne correspond pas."""
    try:
        pre = dict(_requete_directe("SELECT nom, empreinte FROM pre_ponderation").itertuples(index=False))
    except duckdb.Error:                       # base locale, ou publiee avant le 25/12 : calcul a la volee
        return frozenset()
    return frozenset(t for t, e in pre.items()
                     if hashlib.sha1(_table_ponderee(t, ka, kn).encode("utf-8")).hexdigest() == e)


def sql_pondere(sql: str, ka: float, kn: float, jeunes: bool = False) -> str:
    prets = frozenset() if jeunes else _vues_ponderees(ka, kn)
    # meme regle que sql_sans_voisins, appliquee ici parce que ses rangs dependent des lignes gardees
    sv = ("_sv" if globals().get("VOISINS_DISPO") and not voisins_actifs() and not _LECTURE_JOUEUR.search(sql) else "")

    def remplace(m: re.Match) -> str:
        mot, table, suite = m.group(1), m.group(2), m.group(3) or ""
        if table.lower() in prets:
            sous = table.lower() + "_defaut" + (sv if table.lower() == "v_joueurs" else "")
        else:
            sous = _table_ponderee(table.lower(), ka, kn)
        if suite.strip() and suite.strip().lower() not in _MOTS_SQL:
            return f"{mot} {sous}{suite}"                      # alias deja ecrit dans la requete
        return f"{mot} {sous} AS {table.split('.')[-1]}{suite}"
    return _TABLES_PONDEREES.sub(remplace, sql)


# POSTES VOISINS REGROUPES (14/10/2026, Alex). La base contient, pour les joueurs
# qui n'atteignent 400 minutes a aucun poste mais les atteignent en additionnant
# deux postes voisins (ailier gauche + droit, lateral gauche + droit, meneur +
# avant-centre), une fiche « regroupee » (fusion_voisins). Elle est scoree contre
# le pool sans y entrer : aucun rang des autres joueurs n'en depend. Interrupteur
# coupe (defaut), les listes lisent v_joueurs_sans_voisins : la plateforme est
# exactement celle d'avant. Les lectures d'UN joueur (playerId = ?) ne sont pas
# filtrees : une fiche regroupee ouverte depuis le monitoring ou une shortlist
# s'affiche toujours.
_V_JOUEURS = re.compile(r"\b(FROM|JOIN)\s+v_joueurs\b(\s+\w+)?", re.IGNORECASE)
_LECTURE_JOUEUR = re.compile(r"playerId\s*(=\s*\?|IN\s*\()", re.IGNORECASE)


def sql_sans_voisins(sql: str) -> str:
    if _LECTURE_JOUEUR.search(sql):
        return sql

    def remplace(m: re.Match) -> str:
        mot, suite = m.group(1), m.group(2) or ""
        if suite.strip() and suite.strip().lower() not in _MOTS_SQL | {"as"}:
            return f"{mot} v_joueurs_sans_voisins{suite}"            # alias deja ecrit
        if suite.strip().lower() == "as":
            return f"{mot} v_joueurs_sans_voisins{suite}"
        return f"{mot} v_joueurs_sans_voisins AS v_joueurs{suite}"
    return _V_JOUEURS.sub(remplace, sql)


def requete(sql: str, params: tuple = (), memoire: bool = True) -> pd.DataFrame:
    """memoire=False : reponse volumineuse dont l'appelant garde deja le resultat en cache."""
    poids = poids_courants()
    if poids != POIDS_BASE:
        sql = sql_pondere(sql, *poids, jeunes=BASE_JEUNES and JEUNES_DB is not None)
    # Apres la ponderation : ses rangs recalcules portent alors sur la vue filtree.
    if globals().get("VOISINS_DISPO") and not voisins_actifs():
        sql = sql_sans_voisins(sql)
    _lire = _requete if memoire else _requete_directe
    _df = _lire(sql, params, "jeunes" if BASE_JEUNES and JEUNES_DB is not None else "principale")
    # 13/12/2026 : fins de contrat corrigees a la main (regle : voir contrats_effectifs)
    if "appliquer_contrats" in globals():
        _df = appliquer_pieds(appliquer_tailles(appliquer_contrats(_df)))   # 13/12 tailles, 22/12 pied fort
    return _df


# ----------------------------------------------------------------- exports
def en_csv(df: pd.DataFrame) -> bytes:
    """CSV en UTF-8 AVEC marque d'ordre (BOM). Sans elle, Excel ouvre le fichier
    en Windows-1252 et les accents sortent en « JeremÃ­as LÃ¡zaro », les smileys
    de priorite en « ðŸ”´ ». Les autres logiciels ignorent cette marque."""
    return df.to_csv(index=False).encode("utf-8-sig")


try:
    import openpyxl  # noqa: F401
    EXCEL_DISPO = True
except ImportError:          # environnement sans openpyxl : le bouton Excel n'est pas propose
    EXCEL_DISPO = False


def en_excel(df: pd.DataFrame, feuille: str) -> bytes:
    """Classeur .xlsx d'une seule feuille : en-tete figee, filtre automatique,
    colonnes a la largeur de leur contenu. Le format est Unicode de bout en bout :
    accents et smileys passent sans reglage d'encodage."""
    import io
    from openpyxl.utils import get_column_letter
    d = df.copy()
    for c in d.columns:      # Excel refuse les dates avec fuseau horaire
        if isinstance(d[c].dtype, pd.DatetimeTZDtype):
            d[c] = d[c].dt.tz_localize(None)
        # 19/12/2026 : cases-listes (feux des listes = [code] depuis le 18/12) -> texte. pd.notna(liste)
        # plantait (ValueError) ; un code de feu devient sa pastille, lisible dans Excel.
        elif str(c).startswith("feu_"):   # 19/12 : codes de feux (V3) -> pastilles
            d[c] = d[c].map(lambda v: FEUX.get(v, v) if isinstance(v, str) else v)
        elif d[c].dtype == object and d[c].map(lambda v: isinstance(v, (list, tuple, set, np.ndarray))).any():
            d[c] = d[c].map(lambda v: " ".join(FEUX.get(str(x), str(x)) for x in v)
                            if isinstance(v, (list, tuple, set, np.ndarray)) else v)
    # Nom de feuille : 31 caracteres au plus, sans  [ ] : * ? / \
    feuille = re.sub(r"[\[\]:*?/\\]", " ", feuille)
    feuille = re.sub(r" +", " ", feuille).strip()[:31].strip() or "Export"
    tampon = io.BytesIO()
    with pd.ExcelWriter(tampon, engine="openpyxl") as xw:
        d.to_excel(xw, sheet_name=feuille, index=False)
        ws = xw.sheets[feuille]
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for i, c in enumerate(d.columns, start=1):
            # Longueur calculee valeur par valeur : sur une colonne entierement
            # vide, .str.len().max() rend NaN, et int(NaN) fait planter l'export
            # (cas d'une liste dont aucun joueur n'est plus dans la base).
            contenu_max = max((len(str(v)) for v in d[c] if pd.notna(v)), default=0)
            largeur = max(len(str(c)), contenu_max) + 2
            ws.column_dimensions[get_column_letter(i)].width = min(max(largeur, 8), 60)
    return tampon.getvalue()


@st.cache_data(ttl=DUREE_CACHE)
def listes():
    comp = requete("""SELECT competition, pays, niveau, top5_europe
                      FROM dim_competition ORDER BY rating_moyen DESC""")
    saisons = requete("SELECT DISTINCT season FROM dim_saison ORDER BY season DESC")["season"].tolist()
    # Constantes du run (seuils, fiabilite...) : les phrases de la fiche les
    # citent, elles ne doivent pas diverger de Charleroi_MultiPoste_ScoreV10.py.
    params = requete("SELECT * FROM parametres").iloc[0]
    return comp, saisons, params


comp_df, saisons, PARAMS = listes()
genere_le = PARAMS["genere_le"]
# Profils RCSC et jeu sous pression : calcules des MINUTES_PROFILS, a lire avec
# precaution sous MINUTES_FIABLES (cf. profils_rcsc.py : sous 900 minutes le
# joueur est situe dans le pool de reference sans en faire partie). Une base
# d'avant le 06/10/2026 n'a pas ces parametres : les profils y commencent a 900
# minutes, les deux seuils se confondent et aucune alerte ne s'affiche.
MINUTES_PROFILS = int(PARAMS.get("profils_minutes_min", 900))
MINUTES_FIABLES = int(PARAMS.get("minutes_fiables", 900))


# Nom affiche des piliers : le nom technique sans soulignes, sauf la reception
# large des lateraux et la reception profondeur des ailiers, affichees toutes
# deux « réception profondeur/large » (14/10/2026, Alex). Chez le 9 et le 10, la
# reception profondeur garde son nom.
_PILIER_AFFICHE = {("reception_large", None): "réception profondeur/large",
                   ("positionnement", None): "positionnement défensif",   # 02/12/2026 (Alex)
                   ("reception_profondeur", "WG"): "réception profondeur/large"}


def nom_pilier(p, archetype=None) -> str:
    if not isinstance(p, str):
        return p
    return (_PILIER_AFFICHE.get((p, archetype)) or _PILIER_AFFICHE.get((p, None))
            or p.replace("_", " "))


_LIB_METRIQUES_F = _ICI / "libelles_metriques.json"
_LIB_METRIQUES = json.loads(_LIB_METRIQUES_F.read_text(encoding="utf-8")) if _LIB_METRIQUES_F.exists() else {}


# ---------------------------------------------------- contexte du pilier positionnement
# 01/12/2026 (Alex) : le pilier positionnement est surtout une mesure d'equipe. Deux informations
# separees (contexte_positionnement.py) : la defense de l'equipe (FEU) et l'effet du collectif
# sur la note (FLECHE). Feux et fleches differents expres : a Bruges, feu vert et fleche vers le bas.
FEUX_DEFENSE = {"solide": "🟢", "moyenne": "🟠", "fragile": "🔴"}
_LIB_CTX = [("p_danger", "danger par défenseur éliminé"),
            ("p_part_def", "part de défenseurs parmi les joueurs éliminés"),
            ("p_passe", "menace concédée par la passe"), ("p_dribble", "menace concédée sur dribble")]


def contexte_positionnement(cle: tuple):
    """Ligne de contexte du joueur-saison, None si la table ou la ligne manque (base jeunes, peu de coequipiers)."""
    try:
        d = requete("""SELECT * FROM fait_contexte_positionnement
            WHERE playerId=? AND squadId=? AND iterationId=?""", tuple(cle[:3]))
    except duckdb.Error:
        return None
    return None if d.empty else d.iloc[0]


def noms_piliers_feu(serie: pd.Series, arch, ctx) -> pd.Series:
    """noms_piliers, avec le feu de la defense de l'equipe sur le pilier positionnement."""
    noms = noms_piliers(serie, arch)
    if ctx is None:
        return noms
    feu = FEUX_DEFENSE.get(ctx["defense"], "")
    return noms.where(serie != "positionnement", noms.map(lambda n: f"{tr(n)} {feu}"))


def pilier_sans_feu(choix):
    if not isinstance(choix, str):
        return choix
    for feu in FEUX_DEFENSE.values():
        choix = choix.replace(feu, "")
    return choix.strip()


def lignes_cliquables(fig: go.Figure, y) -> None:
    """Barre presque transparente jusqu'a 100 : toute la ligne du pilier devient cliquable. Sans effet
    d'attenuation des autres barres apres un clic."""
    y = list(y)
    fig.add_trace(go.Bar(x=[100] * len(y), y=y, orientation="h", marker_color="rgba(0,0,0,0.03)",
                         showlegend=False, hovertemplate="%{y}<extra></extra>"))
    fig.update_layout(barmode="overlay")
    etat = dict(marker=dict(opacity=1), textfont=dict(color="#333333"))   # valeurs lisibles apres un clic
    fig.update_traces(selected=etat, unselected=etat)


def est_positionnement(choix, arch) -> bool:
    nom = nom_pilier("positionnement", arch)
    return pilier_sans_feu(choix) in (nom, tr(nom))


def fiche_contexte_positionnement(ctx) -> None:
    """Fiche du pilier positionnement : defense de l'equipe, effet du collectif, explications."""
    if ctx is None:
        st.caption("Contexte de l'équipe indisponible pour ce joueur.")
        return
    en = anglais()

    def rang(v) -> str:
        v = int(v)
        if not en:
            return f"{v}re" if v == 1 else f"{v}e"
        return f"{v}{'th' if 10 <= v % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(v % 10, 'th')}"

    feu = FEUX_DEFENSE.get(ctx["defense"], "")
    fleche, sens = {"haut": (":material/arrow_upward:", "la tire vers le haut"), "bas": (":material/arrow_downward:", "la tire vers le bas")}.get(
        ctx["sens"], (":material/arrow_forward:", "neutre"))
    plus = [f"{tr(lib)} ({ctx[c]:.0f})" for c, lib in _LIB_CTX if pd.notna(ctx[c]) and ctx[c] >= 60]
    moins = [f"{tr(lib)} ({ctx[c]:.0f})" for c, lib in _LIB_CTX if pd.notna(ctx[c]) and ctx[c] <= 40]
    with st.container(border=True):
        st.markdown(f"{feu} **{tr('Défense de l’équipe')} : {tr(ctx['defense'])}**")
        st.caption(f"{tr('Menace concédée')} {rang(ctx['rg_menace'])} · {tr('entrées dans la surface')} "
                   f"{rang(ctx['rg_surface'])} · {tr('xG concédés')} {rang(ctx['rg_xg'])} "
                   f"({int(ctx['n_clubs'])} {tr('clubs')}, {int(ctx['matchs'])} {tr('matchs')})")
        st.markdown(f"{fleche} **{tr('Effet du collectif sur la note de positionnement défensif')} : "
                    f"{tr(sens)} ({int(round(ctx['effet'])):+d})**")
        if plus:
            st.markdown(":material/add: " + " · ".join(plus))
        if moins:
            st.markdown(":material/remove: " + " · ".join(moins))
        st.markdown(":material/format_quote: *" + str(ctx["phrase_en"] if en else ctx["phrase_fr"]) + "*")
        if bool(ctx["peu_donnees"]):
            st.warning("Peu de données : moins de 10 matchs, à lire avec prudence.", icon=":material/warning:")
        st.caption("Feu : ce que l'équipe concède par match, comparé à son championnat (1re = concède le moins). "
                   "Flèche : note moyenne des coéquipiers comparée à 50, réduite quand il y a peu de matchs. "
                   ":material/add: :material/remove: : centile moyen des CB, FB et SIX du club (100 = bon pour la note).")


# 22/12/2026 (Alex) : recuperation attendue selon l'equipe (contexte_recuperation.py, Etude_Positionnement_Recuperation).
# Une equipe dominante laisse moins de ballons a recuperer : la note du pilier est lue contre ce qu'on attend dans
# ce contexte, et projetee dans le contexte actuel de Charleroi. Affichage seul, la note ne change pas.
PILIER_REC = {"CB": "recuperation", "FB": "interventions", "SIX": "interventions", "EIGHT": "interventions"}


def contexte_recuperation(cle: tuple):
    """Ligne de recuperation attendue du joueur-saison-poste, None si la table ou la ligne manque."""
    if len(cle) < 5 or cle[4] not in PILIER_REC:
        return None
    try:
        d = requete("""SELECT * FROM fait_contexte_recuperation
            WHERE playerId=? AND squadId=? AND iterationId=? AND position=? AND archetype=?""", tuple(cle[:5]))
    except duckdb.Error:
        return None
    return None if d.empty else d.iloc[0]


def _textes_recuperation(cr) -> "tuple[str, str, str, str] | None":
    """(ligne attendu ou '', cause ou '', ligne projection ou '', aide), deja traduits, sans HTML."""
    if cr is None:
        return None
    en = anglais()

    def n(v) -> str:
        return f"{v:.0f}"

    dp = ": " if en else " : "            # typographie : pas d'espace avant les deux-points en anglais
    attendu = cause = proj = ""
    if bool(cr["afficher"]):
        attendu = (f"{tr('Attendu selon son équipe')}{dp}{n(cr['attendu'])} · {tr('écart')} {cr['ecart']:+.0f} "
                   f"({tr('note brute')} {n(cr['rec'])})")
        cause = str(cr["cause_en"] if en else cr["cause_fr"])
    meme_club = int(cr["squadId"]) == 374 and pd.notna(cr.get("rc_iteration")) and int(cr["iterationId"]) == int(cr["rc_iteration"])
    if pd.notna(cr["proj_charleroi"]) and not meme_club:
        proj = f"{tr('Récupération projetée à Charleroi')}{dp}{n(cr['proj_charleroi'])}"
    beta = {"CB": 37, "FB": 49, "SIX": 47, "EIGHT": 47}.get(str(cr["archetype"]), 40)
    aide = (tr("Attendu : note moyenne du poste dans une équipe comparable au sein de son championnat (niveau face aux adversaires, "
               "solidité, possession, présence dans le camp adverse). Une équipe dominante laisse moins de ballons à récupérer.") + " "
            + tr("Projetée à Charleroi : attendu dans le contexte actuel du RSC Charleroi + {p} % de l'écart (la part "
                 "qui se retrouve après un changement de club), à niveau de championnat égal.").replace("{p}", str(beta))
            + " " + tr("Ne modifie pas la note."))
    return attendu, cause, proj, aide


def fiche_contexte_recuperation(cr) -> None:
    """Repere du pilier recuperation / interventions dans la fiche classique (clic sur le pilier)."""
    t = _textes_recuperation(cr)
    if t is None or not (t[0] or t[2]):
        return
    attendu, cause, proj, aide = t
    with st.container(border=True):
        if attendu:
            st.markdown(f"**{attendu}**")
            st.caption(cause)
        if proj:
            st.markdown(f":material/flight_land: **{proj}**")
        st.caption(aide)


def _html_contexte_recuperation(cle: tuple) -> dict:
    """Meme repere en HTML pour le panneau du camembert (nouvelle fiche)."""
    cr = contexte_recuperation(cle)
    t = _textes_recuperation(cr)
    if t is None or not (t[0] or t[2]):
        return {}
    attendu, cause, proj, aide = t
    e = html.escape
    h = ""
    if attendu:
        h += f"<p><b>{e(attendu)}</b><br><i>{e(cause)}</i></p>"
    if proj:
        h += f"<p>✈ <b>{e(proj)}</b></p>"
    return {PILIER_REC[str(cr["archetype"])]: f'<div class="ctx">{h}<p class="sous">{e(aide)}</p></div>'}


def detail_pilier(cle: tuple, arch, choix, ctx=None) -> None:
    """Metriques derriere un pilier de la fiche (23/10/2026) : valeur brute de la saison et
    centile = Phi(z), z etant le score normal V10 deja oriente (100 = meilleur)."""
    if not choix:
        st.caption("Clique sur une barre pour voir les métriques du pilier (valeur brute et centile).")
        if ctx is not None:
            st.caption("🟢 🟠 🔴 Défense de l'équipe (solide, moyenne, fragile) : clique sur le pilier "
                       "positionnement défensif pour voir ce que le collectif change à sa note.")
        return
    choix = pilier_sans_feu(choix)
    if est_positionnement(choix, arch):
        fiche_contexte_positionnement(ctx)
    elif arch in PILIER_REC and choix in (nom_pilier(PILIER_REC[arch], arch), tr(nom_pilier(PILIER_REC[arch], arch))):
        fiche_contexte_recuperation(contexte_recuperation(cle))
    met = requete("""SELECT metrique, pilier, valeur_brute, z, poids_dans_pilier, plus_haut_est_mieux
        FROM fait_metrique WHERE playerId=? AND squadId=? AND iterationId=? AND position=? AND archetype=?""", cle)
    noms = noms_piliers(met["pilier"], arch)
    met = met[(noms == choix) | (noms.map(tr) == choix)]
    if met.empty:
        st.caption("Pas de métrique enregistrée pour ce pilier (piliers physiques ou de profil).")
        return
    from statistics import NormalDist
    phi = NormalDist().cdf
    tot = met["poids_dans_pilier"].sum() or 1
    vue = pd.DataFrame({
        "métrique": [m if anglais() else _LIB_METRIQUES.get(m, m) for m in met["metrique"]],
        "valeur brute": met["valeur_brute"].round(3).to_numpy(),
        "centile": [round(phi(z) * 100) if pd.notna(z) else None for z in met["z"]],
        "poids": (met["poids_dans_pilier"] / tot * 100).round(0).to_numpy(),
        "sens": ["↑ plus haut = mieux" if h else "↓ plus bas = mieux" for h in met["plus_haut_est_mieux"]],
    }).sort_values("poids", ascending=False)
    st.markdown(f"**{choix}** — métriques du pilier")
    st.dataframe(vue, hide_index=True, width="stretch", column_config={
        "centile": st.column_config.ProgressColumn("centile", min_value=0, max_value=100, format="%d"),
        "poids": st.column_config.NumberColumn("poids", format="%d %%")})
    st.caption("Centile : rang dans le pool de référence du poste (plateforme V10), 100 = meilleur, "
               "déjà inversé quand une valeur basse est meilleure. Valeur brute : saison, par 90 min ou ratio, comme Impect. "
               "Les ratios « minutes de jeu par … » sont en minutes : plus bas = mieux (ex. 235 = 1 xG toutes les 235 min, soit 0,38 xG par 90).")
    dec = decompositions(cle, arch, met["metrique"].unique())       # 25/12/2026 : composition des scores Impect du pilier
    if dec:
        with st.expander("Composition des scores de ce pilier", icon=":material/account_tree:"):
            for r in met.sort_values("poids_dans_pilier", ascending=False).itertuples():
                if r.metrique in dec:
                    FV.bloc_decomposition(r.metrique if anglais() else _LIB_METRIQUES.get(r.metrique, r.metrique),
                                          dec[r.metrique], tr, r.valeur_brute)


def noms_piliers(serie: pd.Series, archetypes=None) -> pd.Series:
    """nom_pilier sur une colonne ; archetypes = une valeur ou une colonne alignee."""
    if archetypes is None or isinstance(archetypes, str):
        return serie.map(lambda p: nom_pilier(p, archetypes))
    return pd.Series([nom_pilier(p, a) for p, a in zip(serie, archetypes)], index=serie.index)


# Fiches de postes voisins regroupes (cf. requete).
POSTES_REGROUPES = {"LEFT_RIGHT_WINGER": "ailier gauche et ailier droit",
                    "LEFT_RIGHT_WINGBACK_DEFENDER": "latéral gauche et latéral droit",
                    "ATTACKING_MIDFIELD_CENTER_FORWARD": "meneur et avant-centre",
                    "WINGER_ATTACKING_MIDFIELD": "ailier et meneur",
                    "ATTACKING_MIDFIELD_AS_WG": "meneur noté comme ailier",
                    "LEFT_WINGER_AS_TEN": "ailier gauche noté comme meneur",
                    "RIGHT_WINGER_AS_TEN": "ailier droit noté comme meneur"}   # 23/12/2026 (db_build)
# 24/12/2026 (Alex, cas Ikanga) : fiches speciales (V10 FICHES_SPECIALES, fichier fiches_speciales.csv) -- toutes
# les minutes d'un joueur a plusieurs postes, notees avec UNE grille, hors pool. Affichees en gras.
FICHES_SPECIALES_LIB = {"SPECIALE_WG": "ailier + 10 + 9"}


def est_speciale(position) -> bool:
    return str(position or "").startswith("SPECIALE_")


def lib_speciale(position) -> str:
    return tr("fiche spéciale") + " : " + tr(FICHES_SPECIALES_LIB.get(str(position), "plusieurs postes additionnés"))
try:
    VOISINS_DISPO = "fusion_voisins" in _colonnes("v_joueurs") and \
        "v_joueurs_sans_voisins" in set(connexion().execute(
            "SELECT table_name FROM information_schema.tables").df()["table_name"])
except duckdb.Error:
    VOISINS_DISPO = False


def echantillon_reduit(minutes) -> bool:
    """Le joueur a-t-il un profil et un jeu sous pression calcules sur moins de
    MINUTES_FIABLES minutes ? C'est ce qui declenche l'alerte de la fiche."""
    return bool(pd.notna(minutes) and MINUTES_PROFILS <= minutes < MINUTES_FIABLES)


@st.cache_data(ttl=DUREE_CACHE)
def params_monitoring():
    """Parametres du monitoring (date des donnees, periodes precalculees), None
    si la base du monitoring est absente."""
    try:
        return requete("SELECT * FROM mon.mon_parametres").iloc[0]
    except (duckdb.Error, IndexError):
        return None


MON = params_monitoring()

# ----------------------------------------------------------------- onglets
# Onglets a execution paresseuse : seul l'onglet ouvert calcule sa page, et la
# barre laterale s'adapte (periode et minutes sur la periode en Monitoring).
onglet_accueil, onglet_saison, onglet_graph, onglet_tri, onglet_mon, onglet_pression, onglet_jeunes, onglet_rcsc = st.tabs(
    ONGLETS, key="onglet", on_change="rerun")
# Onglet « Tri & listes » (25/11/2026) : trois sous-onglets, paresseux eux aussi.
# Trier et Listes lisent les filtres du scouting de saison ; Alertes ceux du
# Monitoring (periode, minutes sur la periode) : elle passe donc pour le
# Monitoring dans toute la barre laterale (MONITORING vrai), mais s'affiche ici.
VUE_TRI = bool(onglet_tri.open)
TRI_VUE = None
if VUE_TRI:
    with onglet_tri:
        sous_trier, sous_alerte, sous_listes = st.tabs(TRI_ONGLETS, key="tri_onglet", on_change="rerun")
    TRI_VUE = "alerte" if sous_alerte.open else "listes" if sous_listes.open else "trier"
ALERTE = TRI_VUE == "alerte"
MONITORING = bool(onglet_mon.open) or ALERTE
# Onglet « Jeu sous pression » : classements des metriques de l'etude de pression.
# Comme l'onglet maison, il a ses propres filtres et n'utilise pas le classement.
VUE_PRESSION = bool(onglet_pression.open)
# Onglet « Jeunes internationaux » (29/10/2026) : ses propres filtres, sa propre base.
VUE_JEUNES = bool(onglet_jeunes.open)
# Onglet maison : effectif du RSC Charleroi et equipe type. Il n'utilise aucun
# des filtres de la barre laterale (poste, championnat, minutes...), on evite
# donc la grosse requete de classement quand il est ouvert.
VUE_RCSC = bool(onglet_rcsc.open)
# Onglet « Graphiques » (07/12/2026) : nuages de points par thematique (themes_graphiques.py),
# memes filtres que le Scouting saison, sans le classement de 500 lignes.
VUE_GRAPH = bool(onglet_graph.open)
# Onglet « Accueil » (13/12/2026, Alex) : tableau de bord, ouvert par defaut. Avec ?fiche=,
# ?club= ou ?comparer= dans l'URL (lien partage), il se comporte comme le Scouting saison :
# la fiche s'affiche dans l'onglet ouvert (cf. le bloc « with (...) » plus bas).
VUE_ACCUEIL = bool(onglet_accueil.open) and not any(
    k in st.query_params for k in ("fiche", "club", "comparer"))

# ----------------------------------------------------------------- filtres
with st.sidebar:
    marque("Scouting · Impect", hauteur=46)
    rayures(fine=True)
    # 11/12/2026 (Alex) : date au format européen (11-12-2026 04:39), la base stocke 2026-12-11 04:39
    _gl = pd.to_datetime(genere_le, errors="coerce")
    _gl = genere_le if pd.isna(_gl) else f"{_gl:%d-%m-%Y %H:%M}"
    st.caption(f"Données du {_gl} · {st.session_state['connecte']}")
    bouton_langue("langue_barre")
    if st.button("Se déconnecter", width="stretch"):
        _langue = st.session_state.get("langue")
        st.session_state.clear()
        if _langue:                                 # la langue choisie survit a la deconnexion
            st.session_state["langue"] = _langue
        st.rerun()
    st.markdown("**Recherche & poste**")
    if VUE_ACCUEIL or VUE_RCSC:   # 26/12/2026 (Alex) : seule la recherche reste visible, les filtres gardent leur valeur
        _garde = "".join(f":not(:has(.st-key-{k})):not(.st-key-{k})" for k in
                         ("barre_recherche", "res_recherche", "res_recherche_mon", "barre_comparaison"))
        st.markdown("<style>[data-testid='stSidebarUserContent'] [data-testid='stVerticalBlock'] > div:has(.repere-filtres) ~ *"
                    + _garde + "{display:none!important;}</style><span class='repere-filtres'></span>", unsafe_allow_html=True)

# Libelle inclus dans l'option (plutot que format_func) : identique a l'ecran,
# mais pilotable par les tests automatises de Streamlit.
_OPT_ARCH = [f"{a} — {n}" for a, n in ARCHETYPES.items()]
# Saut de poste demande ailleurs dans la page (recherche globale, shortlist) :
# un widget deja affiche ne peut plus etre modifie, la valeur est donc posee
# ici, AVANT la creation du selecteur, et consommee au rerun.
if _a := st.session_state.pop("_archetype_a_appliquer", None):
    for _o in _OPT_ARCH:
        if _o.startswith(f"{_a} —"):
            st.session_state["archetype_sel"] = _o
archetype = st.sidebar.selectbox(
    "Poste / archétype", _OPT_ARCH,
    index=1 if "archetype_sel" not in st.session_state else None,
    key="archetype_sel").split(" — ")[0]
# 18/12/2026 (Alex) : lateraux et ailiers -- tous, ou seulement ceux dont la majorite des minutes
# (avec ce club, cette saison) est a gauche / a droite (data/cotes_postes.parquet, cotes_postes.py,
# chaque nuit). AFFICHAGE SEUL : classement, Trier, Alertes, Graphiques, Listes ; fiches et scores
# inchanges. Une fiche du cote oppose (joueur qui a les deux) est masquee ; egalite = les deux cotes.
COTES_POSTES = {"FB": ("LEFT_WINGBACK_DEFENDER", "RIGHT_WINGBACK_DEFENDER"),
                "WG": ("LEFT_WINGER", "RIGHT_WINGER")}
COTES_FICHIER = next((d / "cotes_postes.parquet" for d in (_ICI / "data", _ICI)
                      if (d / "cotes_postes.parquet").exists()), None)
COTES_NOMS = {"tous": "Tous", "gauche": "Gauche", "droit": "Droit"}
cote = "tous"
if archetype in COTES_POSTES and COTES_FICHIER is not None:
    cote = st.sidebar.segmented_control(
        f"Côté · {ARCHETYPES[archetype]}", list(COTES_NOMS), default="tous", key="cote_sel",
        format_func=lambda k: tr(COTES_NOMS[k]),
        help="Gauche / Droit : seulement les joueurs dont la majorité des minutes (avec ce club, cette "
             "saison) est jouée de ce côté. Ne change que l'affichage (classement, Trier, Alertes, listes) : "
             "fiches et scores inchangés.") or "tous"


@st.cache_data(show_spinner=False)
def _cotes_table(signature: str) -> pd.DataFrame:
    """Cote majoritaire par joueur-club-saison (FB, WG). Signature = date du fichier."""
    return pd.read_parquet(COTES_FICHIER)


def cles_du_cote(arch: str, cote_: str) -> tuple[set, str]:
    """(playerId, squadId, iterationId) du cote choisi (egalites comprises), poste Impect oppose."""
    t_ = _cotes_table(str(COTES_FICHIER.stat().st_mtime))
    t_ = t_[(t_["archetype"] == arch) & t_["cote"].isin([cote_, "egal"])]
    return (set(zip(t_["playerId"].astype(int), t_["squadId"].astype(int), t_["iterationId"].astype(int))),
            COTES_POSTES[arch][0 if cote_ == "droit" else 1])
if VOISINS_DISPO and not MONITORING:
    st.sidebar.toggle(
        ":material/add: Additionner les postes voisins", key="voisins",
        help="Ajoute les joueurs qui n'atteignent 400 minutes à aucun poste mais les atteignent en "
             "additionnant deux postes voisins : ailier gauche + droit, latéral gauche + droit, "
             "meneur + avant-centre. Leur fiche est classée parmi les autres sans en déplacer aucune. "
             "Coupé : la plateforme est exactement celle d'avant.")

# Monitoring : fenetre de N jours avant la date des donnees (derniere
# synchronisation du run V10), precalculee pour chaque N de PERIODES.
if MONITORING and MON is not None:
    _fin_mon = pd.Timestamp(MON["date_reference"])
    _periodes = [int(p) for p in str(MON["periodes"]).split(",")]
    periode = st.sidebar.select_slider(
        "Période monitorée (jours)", _periodes, value=int(MON["periode_defaut"]),
        help=f"Matchs joués dans les N jours précédant le {_fin_mon:%d/%m/%Y}, date des dernières "
             "données de matchs publiées.")
    st.sidebar.caption(f"Du {_fin_mon - pd.Timedelta(days=periode):%d/%m/%Y} au {_fin_mon:%d/%m/%Y}")

# V10 : Score (formule V8) = lecture par defaut, Qualite actuelle en second
# (cf. bloc VERSION 10 du pipeline).
LECTURES = {
    "Score (performance + niveau + âge)": dict(
        col="score", rang="rang_archetype", pct="score_percentile", court="Score",
        aide="Performance terrain + ajustement linéaire du niveau du club + ajustement d'âge "
             "(formule V8). Avantage les joueurs des gros clubs."),
    "Qualité actuelle (niveau JPL)": dict(
        col="qualite_actuelle", rang="rang_qualite", pct="qualite_percentile", court="Qualité",
        aide="Performance projetée au niveau d'un club moyen de JPL, sans l'âge : "
             "ce que le joueur vaut aujourd'hui."),
    # 06/10/2026 (Alex) : le Score V8 prive de son seul ajustement d'age. Celui-ci
    # etant ADDITIF dans la formule (score = base + excellence - fragilite
    # + ajust_niveau + ajust_age), le retirer est une soustraction exacte, pas
    # une approximation -- aucune formule nouvelle n'est introduite.
    "Score sans l'âge (performance + niveau)": dict(
        col="score_sans_age", rang="rang_sans_age", pct="score_sans_age_percentile",
        court="Score hors âge",
        aide="Le Score privé de son seul ajustement d'âge : même performance, même ajustement "
             "du niveau du club, mais un joueur de 31 ans n'est plus pénalisé pour son âge. "
             "La lecture à prendre pour chercher un profil expérimenté."),
}
@st.cache_data(show_spinner=False)
def entrees_dispo() -> bool:
    """La base contient-elle la part du temps jouee en sortie de banc (29/12/2026) ?"""
    try:
        requete("SELECT part_entrees, effet_entrees FROM v_joueurs LIMIT 1")
        return True
    except duckdb.Error:
        return False


@st.cache_data(show_spinner=False)
def buts_dispo() -> bool:
    """La base contient-elle les buts / passes decisives ?

    Ajoutes le 06/10/2026 (db_build.buts_passes). Une base construite avant ne
    les a pas : la fiche doit continuer a s'afficher sans eux plutot que de
    planter sur une colonne absente.
    """
    try:
        requete("SELECT buts FROM v_joueurs LIMIT 1")
        return True
    except duckdb.Error:
        return False


@st.cache_data(show_spinner=False)
def contrat_dispo() -> bool:
    """La base contient-elle les fins de contrat (ajoutees le 10/10/2026) ?"""
    try:
        requete("SELECT contrat_annees FROM v_joueurs LIMIT 1")
        return True
    except duckdb.Error:
        return False


# Une base d'avant le 06/10/2026 n'a pas ces colonnes : sans ce retrait, choisir
# cette lecture ferait echouer toutes les requetes de classement.
try:
    requete("SELECT score_sans_age FROM v_joueurs LIMIT 1")
    SANS_AGE = True
except duckdb.Error:
    SANS_AGE = False
    LECTURES.pop("Score sans l'âge (performance + niveau)", None)
# 26/12/2026 (Alex) : cote sur 3 saisons (cote_saisons.py) comme lecture : classement, seuil et listes. La cote est par
# joueur ; rang et percentile sont donnes dans CHAQUE poste (un ailier note aussi en 10 est situe parmi les 10).
COTE_FICHIER = next((d / "cote_saisons.parquet" for d in (_ICI / "data", _ICI)
                     if (d / "cote_saisons.parquet").exists()), None)
COTE_LECTURE = "Cote 3 saisons (performance + niveau)"


@st.cache_resource(show_spinner=False)
def _cote_postes(signature: float) -> str:
    """Fichier temporaire (joueur, poste) -> points, rang, percentile, lu par les requetes de classement."""
    import tempfile
    d = pd.read_parquet(COTE_FICHIER, columns=["playerId", "archetype", "points"])
    p, blocs = d["points"].to_numpy(), []
    for a, g in d.groupby("archetype"):
        r = np.sort(g["points"].to_numpy())
        bas, haut = np.searchsorted(r, p, "left"), np.searchsorted(r, p, "right")
        blocs.append(pd.DataFrame({"c3_pid": d["playerId"], "c3_arch": a, "c3_pts": p, "c3_rang": 1 + len(r) - haut,
                                   "c3_pct": np.round(50.0 * (bas + haut) / len(r), 1)}))
    f = Path(tempfile.gettempdir()) / f"cote_postes_{os.getpid()}_{int(signature)}.parquet"
    pd.concat(blocs).to_parquet(f, index=False)
    return f.as_posix()


def sql_cote(col: str, arch: str = "archetype") -> str:
    f = _cote_postes(COTE_FICHIER.stat().st_mtime).replace("'", "''")
    return f"(SELECT max({col}) FROM read_parquet('{f}') WHERE c3_pid = playerId AND c3_arch = {arch})"


if COTE_FICHIER is not None:
    try:
        LECTURES[COTE_LECTURE] = dict(
            col=sql_cote("c3_pts"), rang=sql_cote("c3_rang"), pct=sql_cote("c3_pct"), court="Cote 3 saisons",
            aide="Performance et niveau du club sur les 3 dernières saisons, en points (1 500 = joueur moyen). "
                 "Une saison récente ou pleine pèse plus. L'âge ne compte pas. Championnats de jeunes non cotés.")
    except Exception:                      # noqa: BLE001 -- fichier illisible : la lecture n'est pas proposee
        COTE_FICHIER = None
# Monitoring : une seule lecture, le Score (la Qualite actuelle repose sur une
# calibration de saison) -- les fiches de saison ouvertes depuis l'onglet
# restent donc sur le Score.
if MONITORING:
    lecture = list(LECTURES)[0]
else:
    lecture = st.sidebar.radio("Lecture", list(LECTURES),
                               help="  \n".join(f"**{k}** : {v['aide']}" for k, v in LECTURES.items()))
# Accueil, effectif RCSC, pression, jeunes : pages au Score de saison, la cote n'y est pas proposee comme score.
if lecture == COTE_LECTURE and (VUE_RCSC or VUE_ACCUEIL or VUE_JEUNES or VUE_PRESSION):
    lecture = list(LECTURES)[0]
SC, RG, PCT, COURT = (LECTURES[lecture][k] for k in ("col", "rang", "pct", "court"))
SC_COTE = lecture == COTE_LECTURE
# Echelle et formats de la colonne « score » selon la lecture ; SC_H = score d'UNE saison (historique du joueur).
SC_MIN, SC_MAX, SC_FMT, SC_PY = (900, 2250, "%d", "{:.0f}") if SC_COTE else (0, 120, "%.1f", "{:.1f}")
SC_H, SC_COL, SC_LIB = ("score", "3 saisons", COURT) if SC_COTE else (SC, COURT, f"{COURT} saison")

# Poids de l'age et du niveau du club dans le Score (cf. requete()). Reglage de
# session : il vaut pour toute la plateforme tant que l'on reste connecte, et
# revient au reglage par defaut (POIDS_DEFAUT) a la connexion suivante.
K_AGE, K_NIVEAU = poids_courants()
POIDS_MODIFIES = (K_AGE, K_NIVEAU) != POIDS_DEFAUT


def _poids_origine() -> None:
    st.session_state["poids_age"] = round(POIDS_DEFAUT[0] * 100)
    st.session_state["poids_niveau"] = round(POIDS_DEFAUT[1] * 100)


with st.sidebar.expander(":material/tune: Poids de l'âge et du niveau" + (" · modifiés" if POIDS_MODIFIES else ""),
                         expanded=POIDS_MODIFIES):
    # Valeurs posees dans la session avant la creation des curseurs (et non en
    # valeur par defaut du widget) : le bouton de retour les modifie par la session.
    st.session_state.setdefault("poids_age", round(POIDS_DEFAUT[0] * 100))
    st.session_state.setdefault("poids_niveau", round(POIDS_DEFAUT[1] * 100))
    st.slider("Poids de l'âge", 0, 200, step=10, format="%d %%", key="poids_age",
              help="70 % = réglage par défaut. 100 % = poids du score V10. 0 % = l'âge ne compte plus dans le Score. "
                   "200 % = un joueur jeune est deux fois plus avantagé, un joueur âgé deux fois "
                   "plus pénalisé.")
    st.slider("Poids du niveau du club", 0, 200, step=10, format="%d %%", key="poids_niveau",
              help="110 % = réglage par défaut. 100 % = poids du score V10. 0 % = le niveau du club et de son championnat ne compte plus : le Score se rapproche de la performance pure. Les piliers suivent le curseur : à Score égal, leur moyenne ne dépend pas du niveau du club. Au-delà de 150 %, le niveau écrase les qualités du joueur : à utiliser comme un filtre.")
    _pente_age = float(PARAMS.get("age_pente", 1.6)) * K_AGE
    _plafond_age = float(PARAMS.get("age_plafond", 12)) * K_AGE
    _pente_niv = float(PARAMS.get("niveau_pente", 40)) * K_NIVEAU
    st.caption(
        f"**Âge** : {_pente_age:.1f} point par année d'écart à {float(PARAMS.get('age_pivot', 24)):.0f} ans "
        f"(27 pour un gardien), plafonné à ±{_plafond_age:.0f}.  \n"
        f"**Niveau** : {_pente_niv:.0f} points par point de rating du club, autour de "
        f"{float(PARAMS.get('niveau_reference', 0.49)):.2f}.  \n"
        "Score, Score hors âge, rangs et percentiles sont recalculés partout, monitoring compris. "
        "La Qualité actuelle ne change pas : sa traduction au niveau JPL est mesurée, pas réglée.")
    st.button("Revenir aux poids par défaut", on_click=_poids_origine, disabled=not POIDS_MODIFIES,
              width="stretch")


CHAMPS = f"""nom, club, competition, pays, niveau, saison, round({SC},1) AS score,
    round(qualite_actuelle,1) AS qualite, round(score,1) AS score_v8,
    round(ajust_traduction,1) AS aj_traduction, round(ajust_niveau,1) AS aj_niveau,
    role_milieu, round(age_years,1) AS age, minutes_jouees AS minutes, pied_fort,
    round(score_performance,1) AS performance,
    round(ajust_age,1) AS aj_age, round(progression_credible,1) AS progression,
    round(progression_percentile,0) AS progression_pct, progression_significative AS progression_nette,
    round(opp_coef_avg,3) AS coef_adv,
    {RG} AS rang_mondial, round({PCT},1) AS percentile,
    round(base,1) AS base, round(excellence,1) AS excellence, round(fragilite,1) AS fragilite,
    pilier_fort, pilier_faible, taille_cm, n_matches_oppw AS matchs,
    position AS poste, side, round(attdef_coef_att_avg,3) AS coef_att,
    round(attdef_coef_def_avg,3) AS coef_def, round(club_rating,3) AS rating_club,
    round(competition_avg_rating,3) AS rating_ligue,
    archetype AS archetype_courant,
    profil_principal,
    playerId, squadId, iterationId, position"""
# Buts et passes decisives : ajoutes a la liste SEULEMENT si la base les
# contient (cf. buts_dispo). Une base d'avant le 06/10/2026 n'a pas ces
# colonnes, et toutes les requetes de la plateforme passent par CHAMPS : les
# demander sans condition casserait l'application entiere.
if buts_dispo():
    CHAMPS += ", buts, passes_d, buts_penalty"
# 29/12/2026 (Alex) : part du temps jouee en sortie de banc et points retires au score pour cela (absents d'une base plus ancienne).
if entrees_dispo():
    CHAMPS += ", part_entrees, round(effet_entrees,1) AS effet_entrees"


@st.cache_data(show_spinner=False)
def gk_buts_dispo() -> bool:
    """Buts encaisses / clean sheets des gardiens (base du 15/12/2026 ou apres)."""
    try:
        requete("SELECT clean_sheets FROM v_joueurs LIMIT 1")
        return True
    except duckdb.Error:
        return False


if gk_buts_dispo():
    CHAMPS += ", buts_encaisses, clean_sheets"
if SANS_AGE:
    CHAMPS += ", round(score_sans_age,1) AS score_sans_age"
if contrat_dispo():
    CHAMPS += ", contrat_fin, round(contrat_annees,1) AS contrat_annees"


@st.cache_data(show_spinner=False)
def niveau_estime_dispo() -> bool:
    """03/12/2026 : la base marque-t-elle les ratings de club estimes (championnats de jeunes sans rating Impect) ?"""
    try:
        requete("SELECT niveau_club_estime FROM v_joueurs LIMIT 1")
        return True
    except duckdb.Error:
        return False


@st.cache_data(show_spinner=False)
def progression_dispo() -> bool:
    """26/12/2026 : fiabilite de la progression et ecart avec la saison passee (progression_saison.py)."""
    try:
        q = "SELECT progression_saison, progression_fiabilite, perf_saison_passee, saison_passee FROM v_joueurs LIMIT 1"
        _requete_directe(q)
        if JEUNES_DB is not None:              # CHAMPS sert aussi a la fiche des jeunes : les deux bases doivent suivre
            _requete_directe(q, (), "jeunes")
        return True
    except duckdb.Error:
        return False


if progression_dispo():
    CHAMPS += (", round(progression_saison,1) AS prog_saison, saison_passee, perf_saison_passee, "
               "progression_fiabilite AS prog_fiab")
if niveau_estime_dispo():
    CHAMPS += ", niveau_club_estime AS niveau_estime"


@st.cache_data(show_spinner=False)
def pivot_dispo() -> bool:
    """La base contient-elle le pivot aerien des avant-centres (Pivot_Aerien_Nine, 15/10/2026) ?"""
    try:
        requete("SELECT pivot_score FROM v_joueurs LIMIT 1")
        return True
    except duckdb.Error:
        return False


if pivot_dispo():
    CHAMPS += (", pivot_score, pivot_score_pct, pivot_n, round(pivot_par90,1) AS pivot_par90, pivot_fiabilite, "
               "pivot_fiabilite_classe")


@st.cache_data(show_spinner=False)
def cpa_dispo() -> bool:
    """La base contient-elle les piliers CPA (CPA_Joueurs, 05/11/2026) ?"""
    try:
        requete("SELECT cpa_centreur_score FROM v_joueurs LIMIT 1")
        return True
    except duckdb.Error:
        return False


if cpa_dispo():
    CHAMPS += (", cpa_centreur_score, cpa_centreur_fiabilite_classe, cpa_receveur_score, cpa_receveur_composition, "
               "cpa_rec_off_fiabilite_classe, cpa_rec_def_fiabilite_classe, cpa_cfd_score, cpa_cfd_fiabilite_classe, "
               "cpa_centreur_score_pct, cpa_receveur_score_pct, cpa_cfd_score_pct")

# Fiabilite d'un pilier CPA, en abrege pour le listing
CPA_FIAB_COURT = {"bonne": "bonne", "moyenne": "moy.", "faible": "–"}


@st.cache_data(show_spinner=False)
def pression_dispo() -> bool:
    """La base contient-elle le jeu sous pression (cf. Etude_Pression_Passes) ?"""
    try:
        requete("SELECT pct_part_prog_fp FROM v_joueurs LIMIT 1")
        return True
    except duckdb.Error:
        return False


@st.cache_data(show_spinner=False)
def pression_fiabilite() -> dict:
    """Fidelite mesuree de chaque metrique de pression (matchs pairs vs impairs,
    corrigee Spearman-Brown). Affichee dans la fiche : au-dessus de 0,6 la
    mesure decrit le joueur, en dessous elle decrit surtout son equipe."""
    try:
        f = requete("SELECT metrique, avg(fiabilite_saison) AS f FROM fiabilite_pression "
                    "GROUP BY metrique")
        return dict(zip(f["metrique"], f["f"]))
    except duckdb.Error:
        return {}


@st.cache_data(show_spinner=False)
def pression_fiabilite_reduite() -> dict:
    """Meme fidelite, mesuree sur les seuls joueurs entre 400 et 900 minutes
    (colonne ajoutee le 06/10/2026 ; vide sur une base plus ancienne)."""
    try:
        f = requete("SELECT metrique, avg(fiabilite_sous_900) AS f FROM fiabilite_pression "
                    "GROUP BY metrique HAVING avg(fiabilite_sous_900) IS NOT NULL")
        return dict(zip(f["metrique"], f["f"]))
    except duckdb.Error:
        return {}


def catalogue_profils() -> pd.DataFrame:
    """Profils RCSC du catalogue (vide si la base date d'avant les profils)."""
    try:
        return connexion().execute("SELECT * FROM dim_profil ORDER BY num").df()
    except duckdb.Error:
        return pd.DataFrame(columns=["profil_id", "num", "nom", "nom_en", "statut", "archetypes", "grille"])


CATALOGUE = catalogue_profils()
_profils_poste = CATALOGUE[CATALOGUE["archetypes"].str.split(", ").apply(lambda l: archetype in l)
                           & (CATALOGUE["statut"] != "non_calculable")]
_libelles_profils = {f"{r.num} · {r.nom}": r.profil_id for r in _profils_poste.itertuples()}
# Profils RCSC et saison : propres au scouting de saison (les profils sont
# calcules sur une saison complete).
profil_id, seuil_correspondance, tri_profil, saison = None, 50, COURT, []
_choix_profil = "Tous les profils"
# 27/11/2026 (Alex) : recherches-types Charleroi. Chaque condition = (piliers, seuil) : AU MOINS UN des
# piliers (pilier de score ou profil RCSC « profil:<id> ») au percentile / a la correspondance >= seuil.
RECHERCHES_TYPES = {
    "SIX": {"SIX Charleroi": [(["profil:mid_regulateur", "profil:mid_casseur"], 70),
                              (["progression_passe"], 60), (["securite_balle"], 70)],
            "SIX Charleroi + création": [(["profil:mid_regulateur", "profil:mid_casseur"], 70),
                                         (["progression_passe"], 60), (["securite_balle"], 70), (["creation"], 40)]},
    "TEN": {"TEN Charleroi": [(["creation"], 70), (["progression_passe"], 70), (["pressing"], 70),
                              (["reception_btl"], 50)]},
}
RECHERCHES_TYPES_AIDE = {
    "SIX": "Le 6 recherché par Charleroi (régulateur / casseur technique, type Boukamir – Khalifi) : "
           "Régulateur ou Casseur ≥ 70 de correspondance, progression passe ≥ P60, perte de balle ≥ P70 ; "
           "« + création » ajoute création ≥ P40.",
    "TEN": "Le 10 complet et travailleur (type Romsaas) : création, progression passe et pressing ≥ P70, "
           "réception entre les lignes ≥ P50.",
}
recherche_type = None
if ALERTE:
    tri_monitoring = "Score"
elif MONITORING:
    tri_monitoring = st.sidebar.radio(
        "Classer par", ["Score", "Performance"], horizontal=True,
        help="**Score** : performance sur la période + niveau du club + âge (formule du score de "
             "saison). **Performance** : la performance terrain seule.")
else:
    _choix_profil = st.sidebar.selectbox(
        "Profil RCSC", ["Tous les profils"] + list(_libelles_profils),
        help="Ne garde que les joueurs qui correspondent à ce sous-archétype, classés par correspondance.")
    profil_id = _libelles_profils.get(_choix_profil)
    # Pas de verdict binaire cote calcul (cf. profils_rcsc.py) : le curseur est un
    # simple filtre d'affichage sur la correspondance, SEUIL_PENCHANT (50) par defaut.
    seuil_correspondance = st.sidebar.slider(
        "Correspondance minimale", 0, 100, 50, step=5, disabled=profil_id is None,
        help="Ne garde que les joueurs dont la correspondance à ce profil dépasse ce seuil.")
    # La correspondance mesure un style, pas un niveau : par defaut on classe les
    # joueurs du profil par la lecture choisie, la correspondance reste affichee.
    tri_profil = st.sidebar.radio("Classer les joueurs du profil par", [COURT, "Correspondance"],
                                  horizontal=True, disabled=profil_id is None)
    # 27/11/2026 (Alex) : recherches-types Charleroi (SIX, TEN), filtres sur les percentiles de piliers.
    if archetype in RECHERCHES_TYPES:
        _rt = st.sidebar.selectbox(
            "Recherche-type Charleroi", ["Aucune", *RECHERCHES_TYPES[archetype]], format_func=tr,
            help=RECHERCHES_TYPES_AIDE[archetype])
        recherche_type = RECHERCHES_TYPES[archetype].get(_rt)
    saison = st.sidebar.multiselect("Saison", saisons, default=[s for s in saisons if s in ("26/27", "2026")])
# 11/12/2026 (Alex) : comparer la fiche resume de deux joueurs, depuis n'importe ou. Panier de 2 joueurs
# en session ; la vue de comparaison passe par ?comparer=cleX|cleY (lien partageable, prime sur ?fiche=).
def _cle_texte(cle) -> str:
    return "~".join(str(v) for v in cle)


def cmp_ouvrir(panier) -> None:
    if "fiche" in st.query_params:
        del st.query_params["fiche"]
    st.query_params["comparer"] = "|".join(_cle_texte(c) for c, _ in panier)


# 12/12/2026 (Alex) : V2. Le bouton ⚖️ ouvre une fenetre « Comparer X avec… » : Charleroi au meme poste
# (propose par defaut), recherche par nom (une saison precise du joueur) ou listes du poste (Tri & listes).
# Jusqu'a 5 joueurs compares (avant : panier de 2, le 2e ajout ouvrait la comparaison).
CMP_MAX = 5


def cmp_dialogue(cle, nom, preset: dict | None = None, differe: bool = False) -> None:
    """Prepare et ouvre la fenetre de choix. differe=True : ouverture plus bas dans le script
    (barre laterale, executee avant la definition des listes du poste)."""
    st.session_state["cmp_principal"] = (tuple(cle), str(nom))
    st.session_state["cmp_choix"] = dict(preset or {})
    if differe:
        st.session_state["cmp_dialogue_differe"] = True
    else:
        dialogue_comparer()


def bouton_comparer(pid, sid, iid, pos, arch, nom, key: str, libelle: str = ":material/compare_arrows:", differe: bool = False) -> None:
    if st.button(libelle, key=f"cmp_{key}", type="tertiary" if libelle == ":material/compare_arrows:" else "secondary",
                 help="Comparer ce joueur à d'autres (jusqu'à 5) : joueurs de Charleroi au même poste, "
                      "recherche par nom ou listes du poste"):
        cmp_dialogue((int(pid), int(sid), int(iid), str(pos), str(arch)), nom, differe=differe)


def _cmp_lib(club, saison, arch, score, minutes) -> str:
    sc = f"{score:.1f}" if pd.notna(score) else "—"
    mn = f"{minutes:.0f}" if pd.notna(minutes) else "—"
    return f"{club} · {saison} · {arch} · score {sc} · {mn} min"


def _cmp_basculer(cle, nom, lib) -> None:
    """Ajoute ou retire un joueur du choix de la fenetre (callback : etat a jour avant le rerun)."""
    choix = st.session_state.setdefault("cmp_choix", {})
    k = _cle_texte(cle)
    if k in choix:
        del choix[k]
    elif len(choix) < CMP_MAX - 1:
        choix[k] = (tuple(cle), str(nom), lib)


def _cmp_ligne(r, source: str) -> None:
    """Une ligne candidate : nom + contexte, bouton Ajouter / Ajoute."""
    cle = (int(r.playerId), int(r.squadId), int(r.iterationId), str(r.position), str(r.archetype))
    k = _cle_texte(cle)
    if k == _cle_texte(st.session_state["cmp_principal"][0]):
        return
    choix = st.session_state.get("cmp_choix", {})
    pris, plein = k in choix, len(choix) >= CMP_MAX - 1
    lib = _cmp_lib(r.club, r.saison, r.archetype, r.score, r.minutes)
    a, b = st.columns([6, 1.5], gap="small", vertical_alignment="center")
    a.markdown(f"**{r.nom}** · {lib}")
    b.button("✓ Ajouté" if pris else "＋ Ajouter", key=f"cmpd_{source}_{k}", type="primary" if pris else "secondary",
             disabled=plein and not pris, on_click=_cmp_basculer, args=(cle, str(r.nom), lib), width="stretch")


@st.cache_data(ttl=3600, show_spinner=False)
def _cmp_charleroi(arch: str, poids: tuple = POIDS_DEFAUT) -> pd.DataFrame:
    """Joueurs du RSC Charleroi (squadId 374, cf. RCSC_SQUAD_ID) evalues a ce poste sur sa saison la plus recente."""
    fin = ("(CASE WHEN saison LIKE '%/%' THEN 2000 + TRY_CAST(split_part(saison, '/', 2) AS INT) "
           "ELSE TRY_CAST(saison AS INT) END)")
    return requete(f"""SELECT nom, club, saison, archetype, position, round(score,1) AS score,
            minutes_jouees AS minutes, playerId, squadId, iterationId
        FROM v_joueurs WHERE squadId=374 AND archetype=?
          AND {fin} = (SELECT max({fin}) FROM v_joueurs WHERE squadId=374)
        QUALIFY row_number() OVER (PARTITION BY playerId ORDER BY minutes_jouees DESC) = 1
        ORDER BY minutes DESC""", (arch,))


@st.dialog("Comparer", width="large")
def dialogue_comparer() -> None:
    """Choisir avec qui comparer le joueur : jusqu'a CMP_MAX joueurs en tout."""
    cle, nom = st.session_state["cmp_principal"]
    arch = cle[4]
    choix = st.session_state.setdefault("cmp_choix", {})
    st.markdown(f"Comparer **{nom}** ({arch}) avec {CMP_MAX - 1} joueurs au plus.")
    for k, (c, nm, lib) in list(choix.items()):
        a, b = st.columns([12, 1], gap="small", vertical_alignment="center")
        a.caption(f"✓ **{nm}** · {lib}")
        b.button("✕", key=f"cmpd_ret_{k}", type="tertiary", help="Retirer de la comparaison",
                 on_click=_cmp_basculer, args=(c, nm, lib))
    o1, o2, o3 = st.tabs([tr(":material/home: Charleroi · même poste"), tr(":material/search: Recherche par nom"), tr(":material/checklist: Listes du poste")])
    with o1:
        rc = _cmp_charleroi(arch, cle_donnees())
        if rc.empty:
            st.caption("Aucun joueur de Charleroi évalué à ce poste sur la saison en cours.")
        for r in rc.itertuples():
            _cmp_ligne(r, "rc")
    with o2:
        t = st.text_input("Nom du joueur", key="cmpd_texte", placeholder="ex. Guiagon",
                          help="Toutes saisons et tous postes : chaque ligne est une fiche de saison.")
        if len(t.strip()) >= 2:
            res = chercher_partout(t.strip(), cle_donnees())
            if res.empty:
                st.caption("Aucun joueur à ce nom.")
            for r in res.head(15).itertuples():
                _cmp_ligne(r, "re")
            if len(res) > 15:
                st.caption(f"…et {len(res) - 15} autres : précise le nom.")
    with o3:
        places = tri_places(arch)
        cats = [c for c in TRI_CATEGORIES if not places.empty and (places["categorie"] == c).any()]
        if not cats:
            st.caption(f"Aucune liste {arch} pour l'instant (onglet Tri & listes).")
        else:
            cat = st.radio("Liste", cats, horizontal=True, key="cmpd_liste",
                           format_func=lambda c: f"{TRI_CATEGORIES[c][1]} {tr(TRI_CATEGORIES[c][0])} "
                                                 f"({int((places['categorie'] == c).sum())})")
            filtre = st.text_input("Filtrer par nom", key="cmpd_filtre")
            df = tri_enrichir(tuple(int(i) for i in places.loc[places["categorie"] == cat, "playerId"]), arch)
            if not df.empty:
                df = df.rename(columns={"poste": "position", "archetype_courant": "archetype"})
                if filtre.strip():
                    df = df[df["nom"].map(_plier).str.contains(_plier(filtre), regex=False)]
                df = df.sort_values("score", ascending=False)
                for r in df.head(40).itertuples():
                    _cmp_ligne(r, "li")
                if len(df) > 40:
                    st.caption(f"…et {len(df) - 40} autres : filtre par nom.")
    n = len(choix)
    if st.button(f":material/compare_arrows: Comparer ({n + 1} joueurs)", key="cmpd_go", type="primary", disabled=n == 0,
                 width="stretch"):
        panier = [(tuple(cle), nom)] + [(c, nm) for c, nm, _ in choix.values()]
        st.session_state["cmp_panier"] = panier
        cmp_ouvrir(panier)
        st.rerun()


# 26/12/2026 (Alex) : la recherche ignore TOUS les filtres (minutes, age, saison, championnat, contrat...).
_FIN_SAISON = ("(CASE WHEN saison LIKE '%/%' THEN 2000 + TRY_CAST(split_part(saison, '/', 2) AS INT) "
               "ELSE TRY_CAST(saison AS INT) END)")
recherche = st.sidebar.container(key="barre_recherche").text_input(
    "Recherche par nom", placeholder="ex. Guiagon",
    help="Cherche dans tous les postes et toutes les saisons, sans tenir compte des filtres (minutes, âge, "
         "championnat…). Un clic ouvre la fiche et bascule le classement sur le bon poste.")
RECHERCHE = recherche.strip() if recherche and len(recherche.strip()) >= 2 else ""


def _sql_nom(colonne: str, texte: str) -> tuple[str, list]:
    """Chaque mot tape doit etre dans le nom, dans n'importe quel ordre."""
    mots = _plier(texte).split()
    return (" AND ".join(f"{_sql_plier(colonne)} LIKE ?" for _ in mots) or "FALSE"), [f"%{m}%" for m in mots]


def _sql_recherche(texte: str) -> tuple[str, list]:
    """Condition sur v_joueurs. « playerId IN ( » : sql_sans_voisins ne filtre pas, les fiches regroupees (deux postes
    voisins additionnes) sortent aussi -- 1 644 joueurs n'ont que celles-la. Les fiches notees avec la grille d'un
    autre poste (« _AS_ ») feraient doublon : retirees."""
    ou, pa = _sql_nom("nom", texte)
    return f"(playerId IN (SELECT playerId FROM dim_joueur WHERE {ou}) AND NOT contains(position, '_AS_'))", pa


@st.cache_data(show_spinner=False)
def chercher_partout(texte: str, poids: tuple = POIDS_DEFAUT) -> pd.DataFrame:
    """Tous les joueurs-saison dont le nom correspond, TOUS POSTES confondus.

    L'ancien comportement ne cherchait que dans l'archetype ouvert : un joueur
    classe ailleurs restait introuvable sans avoir devine son poste. Ici on
    interroge la base entiere, et un joueur qui existe sous plusieurs
    archetypes sort autant de fois -- a lui de choisir lequel il veut voir,
    plutot que de deviner a sa place (un CB qui apparait aussi en FB n'est pas
    le meme dossier).

    poids : sert seulement de cle de cache (le Score depend des poids regles
    dans la barre laterale, appliques par requete()).
    """
    ou, pa = _sql_recherche(texte)
    return requete(f"""
        SELECT nom, club, competition, saison, archetype, position,
               round(score,1) AS score, round(score_percentile,1) AS pct,
               round(age_years,1) AS age, minutes_jouees AS minutes, rang_archetype AS rang,
               playerId, squadId, iterationId
        FROM v_joueurs WHERE {ou}
        ORDER BY {_FIN_SAISON} DESC, score DESC NULLS LAST, playerId, archetype LIMIT 200""", tuple(pa))


@st.cache_data(ttl=DUREE_CACHE, max_entries=300, show_spinner=False)
def chercher_monitoring(texte: str, periode_j: int) -> pd.DataFrame:
    """Recherche par nom DANS LE MONITORING (14/10/2026, cas Oliver Ross).

    Le monitoring classe chaque joueur sur un seul poste par periode -- celui
    ou il a le plus joue -- et n'exige pas de fiche de saison. La recherche de
    la saison (v_joueurs) l'envoyait donc vers le poste de sa derniere fiche de
    saison (ex. ailier a Aalborg en 25/26) alors qu'il est classe 9 a Silkeborg
    sur la periode : introuvable. Ici on cherche dans les lignes du monitoring
    de la periode choisie, avec le poste sous lequel il y figure."""
    return requete(f"""
        SELECT m.nom, m.club, m.competition, m.archetype, m.position, round(m.score,1) AS score,
               m.n_matchs, m.playerId, m.squadId, m.iterationId
        FROM mon.mon_joueur m
        -- Nom lu dans mon_joueur lui-meme : dim_joueur ne contient que les joueurs
        -- qui ont une fiche de saison (cas Mathys Houdayer, 14/10/2026).
        WHERE m.periode_jours = ? AND {_sql_nom('m.nom', texte)[0]}
        ORDER BY m.score DESC LIMIT 40""", (int(periode_j), *_sql_nom("m.nom", texte)[1]))


@st.cache_data(ttl=DUREE_CACHE, max_entries=300, show_spinner=False)
def chercher_sans_fiche(texte: str) -> pd.DataFrame:
    """Joueurs vus sur les 90 derniers jours sans aucune fiche (moins de 400 min a un poste, toutes saisons)."""
    ou, pa = _sql_nom("m.nom", texte)
    return requete(f"""SELECT m.playerId, any_value(m.nom) AS nom, arg_max(m.club, m.minutes) AS club, max(m.minutes) AS minutes
        FROM mon.mon_joueur m WHERE m.periode_jours = (SELECT max(periode_jours) FROM mon.mon_joueur) AND {ou}
          AND NOT (m.playerId IN (SELECT playerId FROM v_joueurs)) GROUP BY 1 ORDER BY minutes DESC LIMIT 10""", tuple(pa))


if RECHERCHE:
    st.html("""<style>
    [class*="st-key-res_recherche"] button{height:auto!important;min-height:2.4rem;padding:.35rem .6rem!important;
      justify-content:flex-start!important;text-align:left!important;}
    [class*="st-key-res_recherche"] button *{white-space:normal!important;overflow:visible!important;
      text-overflow:clip!important;text-align:left!important;line-height:1.3!important;}
    </style>""")
if RECHERCHE and MONITORING and MON is not None:
    _trouves_m = chercher_monitoring(RECHERCHE, periode)
    with st.sidebar.container(border=True, key="res_recherche_mon"):
        if _trouves_m.empty:
            st.caption(f"Aucun joueur pour « {recherche} » sur les {periode} derniers jours "
                       "(il n'a pas joué à un poste du monitoring sur la période).")
        else:
            st.caption(f"**{len(_trouves_m)} résultat(s)** sur les {periode} derniers jours. "
                       "Un clic bascule le classement sur le poste où il figure.")
            for _i, _r in enumerate(_trouves_m.head(20).itertuples()):   # 18/12 : _i = cle unique
                _ici = _r.archetype == archetype
                if st.button(f"{':material/location_on: ' if _ici else ''}{_r.nom} · **{_r.archetype}** — {_r.club} · "
                             f"{_r.n_matchs} match{'s' if _r.n_matchs > 1 else ''}",
                             key=f"gom_{_i}_{_r.playerId}_{_r.squadId}_{_r.archetype}", width="stretch",
                             help=f"{_r.competition} · {_r.position} · score période {_r.score}"):
                    st.session_state["_archetype_a_appliquer"] = _r.archetype
                    st.rerun()
if RECHERCHE:
    _trouves = chercher_partout(RECHERCHE, cle_donnees())
    _sans_fiche = chercher_sans_fiche(RECHERCHE) if MON is not None else pd.DataFrame()
    with st.sidebar.container(border=True, key="res_recherche"):
        if _trouves.empty:
            st.caption(f"Aucune fiche pour « {recherche} ».")
        else:
            _joueurs = _trouves["nom"].nunique()
            _postes = sorted(_trouves["archetype"].unique())
            st.caption(f"**{len(_trouves)} résultat(s)** · {_joueurs} joueur(s) · "
                       f"postes : {', '.join(_postes)}")
            if len(_postes) > 1:
                st.caption(":material/warning: Ce nom sort sur plusieurs postes : choisis la ligne qui t'intéresse.")
            for _i, _r in enumerate(_trouves.head(20).itertuples()):   # 18/12 : meme joueur/club/saison/poste
                # possible sur 2 positions Impect (ex. ailier gauche et droit) : _i rend les cles uniques
                _ici = _r.archetype == archetype
                _sc = f"{_r.score:.0f}" if pd.notna(_r.score) else "—"
                _cb, _cc = st.columns([6, 1], gap="small", vertical_alignment="center")
                with _cc:
                    bouton_comparer(_r.playerId, _r.squadId, _r.iterationId, _r.position, _r.archetype, _r.nom,
                                    key=f"go_{_i}_{_r.playerId}_{_r.squadId}_{_r.iterationId}_{_r.archetype}",
                                    differe=True)
                if _cb.button(
                        f"{':material/location_on: ' if _ici else ''}{_r.nom} · **{_r.archetype}** — {_r.club} "
                        f"({_r.saison}) · {_sc}",
                        key=f"go_{_i}_{_r.playerId}_{_r.squadId}_{_r.iterationId}_{_r.archetype}",
                        width="stretch",
                        help=f"{_r.competition} · {_r.position} · rang {_r.rang} de son poste · "
                             f"{_r.minutes:.0f} min · {_r.age:.0f} ans"):
                    # Bascule le classement sur le bon poste ET ouvre la fiche :
                    # le bouton "Retour" ramene donc sur la bonne liste.
                    # (ouvrir_fiche() est definie plus bas dans le fichier, on
                    # pose directement le parametre d'URL qu'elle utilise.)
                    st.session_state["_archetype_a_appliquer"] = _r.archetype
                    st.query_params["fiche"] = "~".join(str(v) for v in (
                        int(_r.playerId), int(_r.squadId), int(_r.iterationId),
                        _r.position, _r.archetype))
                    st.rerun()
            if len(_trouves) > 20:
                st.caption(f"…et {len(_trouves) - 20} autres : précise le nom.")
        if not _sans_fiche.empty:
            st.caption("Sans fiche (moins de 400 min à un poste) :  \n" + "  \n".join(
                f"{_r.nom} · {_r.club} · {_r.minutes:.0f} min" for _r in _sans_fiche.itertuples()))

if _panier_cmp := st.session_state.get("cmp_panier"):
    with st.sidebar.container(border=True, key="barre_comparaison"):
        st.markdown("**:material/compare_arrows: Comparaison**")
        for _i, (_c, _n) in enumerate(_panier_cmp):
            _ca, _cr = st.columns([6, 1], gap="small", vertical_alignment="center")
            _ca.caption(f"{_i + 1} · **{_n}** · {_c[4]}")
            if _cr.button("✕", key=f"cmp_retirer_{_i}", type="tertiary", help="Retirer de la comparaison"):
                st.session_state["cmp_panier"] = [p for k, p in enumerate(_panier_cmp) if k != _i]
                if "comparer" in st.query_params:
                    del st.query_params["comparer"]
                st.rerun()
        if len(_panier_cmp) >= 2:
            if st.button("Comparer", key="cmp_ouvrir", type="primary", width="stretch"):
                cmp_ouvrir(_panier_cmp)
                st.rerun()
        else:
            st.caption("Ajoute un 2e joueur : bouton :material/compare_arrows: d'une fiche ou d'un résultat de recherche.")

# 04/12/2026 (Alex) : championnats exclusivement composes d'equipes de jeunes (releves dans la base le 04/12/2026).
# MLS Next Pro, Regionalliga, PostNord-ligaen n'y sont pas : equipes reserves melangees a des equipes seniors.
LIGUES_JEUNES = [
    "A-Junioren Bundesliga Nord/Nordost", "A-Junioren Bundesliga Süd/Südwest", "A-Junioren Bundesliga West",
    "B-Junioren Bundesliga Nord/Nordost", "B-Junioren Bundesliga Süd/Südwest", "B-Junioren Bundesliga West",
    "U17 DFB-Nachwuchsliga", "U19 DFB-Nachwuchsliga", "U18 Premier League", "Premier League 2",
    "U23 Professional Development League", "Primavera 1", "Primavera 2 - A", "Primavera 2 - B",
]
st.sidebar.markdown("**Championnats**")
exclure_top5 = st.sidebar.checkbox("Exclure les 5 grands championnats", value=False)
# La MLS seule : MLS Next Pro (reserves) et les USL sont d'autres championnats,
# ils restent dans la liste.
exclure_mls = st.sidebar.checkbox("Exclure la MLS", value=False)
# 04/12/2026 (Alex) : championnats exclusivement composes d'equipes de jeunes (LIGUES_JEUNES)
_zone_non_appr = st.sidebar.container()   # 10/12/2026 : case « non appréciés », remplie apres sql_listes
exclure_jeunes = st.sidebar.checkbox("Exclure les championnats de jeunes", value=False,
                                     help="Retire les championnats réservés aux équipes de jeunes (U17 à U23, Primavera, Premier League 2…). MLS Next Pro, Regionalliga et autres championnats seniors avec des équipes réserves restent.")
pays_dispo = sorted([p for p in comp_df["pays"].dropna().unique()])
pays = st.sidebar.multiselect("Pays", pays_dispo)
niveaux = st.sidebar.multiselect("Niveau de division", [1, 2, 3, 4, 5],
                                 help="1 = première division. Vide = tous, y compris les non renseignés.")

# ------------------------------------------------------- shortlists / exclusions
# Les listes ne doivent survivre ni a db_build.py (qui ecrase la base de
# scoring) ni a Streamlit Cloud, dont le disque est EFFACE a chaque publication
# et a chaque redemarrage : un fichier a cote de app.py y est perdu a coup sur.
# Elles vivent donc dans une base Postgres hebergee (Neon, gratuit), dont
# l'adresse est dans les secrets, section [listes] cle url. Sans adresse, repli
# sur shortlists.duckdb : durable sur ton PC, jamais en ligne.
# SCOUTING_LISTES_DB force le fichier local (les tests automatises ecrivent
# ainsi dans un fichier temporaire, jamais dans la vraie base) ;
# SCOUTING_LISTES_URL force une adresse Postgres.
LISTES_DB = Path(os.environ.get("SCOUTING_LISTES_DB", DB.parent / "shortlists.duckdb"))
LISTES_URL = ("" if "SCOUTING_LISTES_DB" in os.environ
              else os.environ.get("SCOUTING_LISTES_URL") or _secret("listes").get("url", ""))


@st.cache_resource
def con_listes():
    if LISTES_URL:
        import psycopg
        try:
            c = psycopg.connect(LISTES_URL, autocommit=True, connect_timeout=20)
        except psycopg.Error as e:
            # Echec bruyant, sans repli sur un fichier local : un ajout qui
            # semblerait reussir puis disparaitrait au redemarrage est pire.
            st.error(f"Base des shortlists injoignable ({type(e).__name__}). "
                     "Réessaie dans une minute ; si ça persiste, vérifie l'adresse "
                     "[listes] url dans les secrets.")
            st.stop()
    else:
        c = duckdb.connect(str(LISTES_DB))
    c.execute("""CREATE TABLE IF NOT EXISTS listes (
        liste VARCHAR, playerId BIGINT, nom VARCHAR, club VARCHAR, poste VARCHAR,
        archetype VARCHAR, score DOUBLE PRECISION, ajoute_le TIMESTAMP)""")
    # Filet de securite : une liste supprimee disparait pour tous les comptes,
    # mais ses lignes sont d'abord copiees ici (qui, quand). Pas d'ecran de
    # restauration : en cas d'erreur, on la recupere a la main depuis cette table.
    c.execute("""CREATE TABLE IF NOT EXISTS listes_supprimees (
        liste VARCHAR, playerId BIGINT, nom VARCHAR, club VARCHAR, poste VARCHAR,
        archetype VARCHAR, score DOUBLE PRECISION, ajoute_le TIMESTAMP,
        supprimee_le TIMESTAMP, supprimee_par VARCHAR)""")
    # Annotations de scouting (ajoutees 02/10/2026) : une note libre et une
    # priorite par joueur dans une liste. En ADD COLUMN IF NOT EXISTS pour ne
    # rien casser sur les bases deja remplies (syntaxe commune DuckDB/Postgres).
    for _col, _type in (("note", "VARCHAR"), ("priorite", "VARCHAR")):
        c.execute(f"ALTER TABLE listes ADD COLUMN IF NOT EXISTS {_col} {_type}")
    # Nouveau systeme « Tri & listes » (25/11/2026) : tables a part, les
    # shortlists ci-dessus ne changent pas. Memes definitions que importer_screening.py.
    c.execute("""CREATE TABLE IF NOT EXISTS tri_listes (
        archetype VARCHAR, playerId BIGINT, categorie VARCHAR, nom VARCHAR, club VARCHAR,
        source VARCHAR, note VARCHAR, ajoute_le TIMESTAMP, modifie_le TIMESTAMP, modifie_par VARCHAR)""")
    # 18/12/2026 : sous-liste des deux listes de suivi (TRI_SOUS_LISTES), vide = a repartir.
    c.execute("ALTER TABLE tri_listes ADD COLUMN IF NOT EXISTS sous_liste VARCHAR")
    # 23/12/2026 (cas Odefalk) : fiche (position Impect) choisie depuis la fiche complete.
    c.execute("ALTER TABLE tri_listes ADD COLUMN IF NOT EXISTS fiche_position VARCHAR")
    c.execute("ALTER TABLE tri_listes ADD COLUMN IF NOT EXISTS fiche_archetype VARCHAR")   # vide = poste de la liste
    c.execute("""CREATE TABLE IF NOT EXISTS tri_historique (
        archetype VARCHAR, playerId BIGINT, nom VARCHAR, de VARCHAR, vers VARCHAR,
        quand TIMESTAMP, par VARCHAR)""")
    c.execute("""CREATE TABLE IF NOT EXISTS tri_screening (
        cle VARCHAR, nom_excel VARCHAR, archetype VARCHAR, couleur VARCHAR, tm_id BIGINT,
        origine VARCHAR, commentaire VARCHAR, statut VARCHAR, decision VARCHAR, playerId BIGINT,
        candidats VARCHAR, categorie_importee VARCHAR, maj_le TIMESTAMP)""")
    # Feux de decision des listes (25/11/2026) : un avis vert / orange / rouge par
    # joueur et par critere (TRI_FEUX), partage entre tous les comptes.
    # Reglages communs de l'app (10/12/2026) : liste des championnats non apprecies (JSON).
    c.execute("""CREATE TABLE IF NOT EXISTS parametres_app (
        cle VARCHAR, valeur VARCHAR, modifie_le TIMESTAMP, modifie_par VARCHAR)""")
    # 13/12/2026 : fins de contrat corrigees a la main (contrat_impect_ref = date Impect au moment
    # de la correction ; regle d'Alex : Impect ne reprend la main que s'il change de date).
    c.execute("""CREATE TABLE IF NOT EXISTS contrats_manuels (
        playerId BIGINT, contrat_manuel DATE, contrat_impect_ref DATE, modifie_le TIMESTAMP,
        modifie_par VARCHAR)""")
    # 13/12/2026 : tailles corrigees a la main, meme regle que les contrats (taille_impect_ref).
    c.execute("""CREATE TABLE IF NOT EXISTS tailles_manuelles (
        playerId BIGINT, taille_manuelle INTEGER, taille_impect_ref INTEGER, modifie_le TIMESTAMP,
        modifie_par VARCHAR)""")
    # 22/12/2026 : pied fort corrige a la main, meme regle que la taille (pied_impect_ref).
    c.execute("""CREATE TABLE IF NOT EXISTS pieds_manuels (
        playerId BIGINT, pied_manuel VARCHAR, pied_impect_ref VARCHAR, modifie_le TIMESTAMP,
        modifie_par VARCHAR)""")
    c.execute("""CREATE TABLE IF NOT EXISTS tri_feux (
        playerId BIGINT, critere VARCHAR, feu VARCHAR, modifie_le TIMESTAMP, modifie_par VARCHAR)""")
    return c


def sql_listes(sql: str, params: list = ()) -> list[tuple]:
    """Execute une requete sur la base des listes et renvoie ses lignes.

    Meme SQL pour DuckDB et Postgres, seul le marqueur de parametre change.
    Neon coupe les connexions inactives apres quelques minutes : si la
    connexion en cache est morte, on la rouvre et on rejoue une fois.
    """
    if not LISTES_URL:
        cur = con_listes().execute(sql, params)
        return cur.fetchall() if cur.description else []
    import psycopg
    sql = sql.replace("?", "%s")
    for essai in (1, 2):
        c = con_listes()
        try:
            if c.closed:
                raise psycopg.OperationalError("connexion fermee")
            cur = c.execute(sql, params)
            return cur.fetchall() if cur.description else []
        except (psycopg.OperationalError, psycopg.InterfaceError):
            con_listes.clear()
            if essai == 2:
                raise


_txt = lambda v: None if pd.isna(v) else str(v)

# 10/12/2026 (Alex) : championnats hors de nos marches, liste par defaut (releves dans la base le
# 10/12/2026) : divisions inferieures americaines, 2es divisions d'Amerique latine hors Bresil,
# 2e division islandaise, Arabie saoudite (les deux divisions). Variantes Clausura / II ajoutees
# d'avance (meme championnat, autre moitie de saison). Modifiable dans l'app (parametres_app).
LIGUES_NON_APPRECIEES_DEFAUT = [
    "MLS Next Pro", "USL Championship", "USL League One",
    "Primera Nacional",                                                    # Argentine D2
    "Torneo DIMAYOR I", "Torneo DIMAYOR II",                               # Colombie D2
    "Liga de Expansión MX Apertura", "Liga de Expansión MX Clausura",      # Mexique D2
    "Lengjudeild",                                                         # Islande D2
    "Saudi Pro League", "Saudi First Division League",
]
_CLE_NON_APPR = "ligues_non_appreciees"


def ligues_non_appreciees() -> list[str]:
    """Liste enregistree (base des listes), lue une fois par session ; defaut sinon.
    Base injoignable : on garde la liste par defaut plutot que de bloquer la barre laterale."""
    if "_ligues_non_appr" not in st.session_state:
        liste = LIGUES_NON_APPRECIEES_DEFAUT
        try:
            r = sql_listes("SELECT valeur FROM parametres_app WHERE cle=? ORDER BY modifie_le DESC LIMIT 1",
                           [_CLE_NON_APPR])
            if r:
                liste = json.loads(r[0][0])
        except Exception:
            pass
        st.session_state["_ligues_non_appr"] = list(liste)
    return st.session_state["_ligues_non_appr"]


def ligues_non_appreciees_enregistrer(liste: list[str]) -> None:
    liste = sorted(set(liste))
    sql_listes("DELETE FROM parametres_app WHERE cle=?", [_CLE_NON_APPR])
    sql_listes("INSERT INTO parametres_app (cle, valeur, modifie_le, modifie_par) VALUES (?,?,now(),?)",
               [_CLE_NON_APPR, json.dumps(liste, ensure_ascii=False), st.session_state.get("connecte", "?")])
    st.session_state["_ligues_non_appr"] = liste
    st.session_state.pop("lna_choix", None)    # le menu repart de la liste enregistree


def _aide_non_appr() -> str:
    """Aide au survol : la liste en cours, championnat par championnat."""
    lna = ligues_non_appreciees()
    return (tr("Championnats retirés (liste modifiable avec « Modifier la liste » sous la case) :")
            + "\n\n" + ("\n".join(f"- {c_}" for c_ in sorted(lna)) if lna else tr("(liste vide)")))


with _zone_non_appr:
    exclure_non_appr = st.checkbox("Exclure les championnats non appréciés", value=False,
                                   help=_aide_non_appr())
with _zone_non_appr.popover("Modifier la liste", icon=":material/edit:", width="stretch"):
    _lna = ligues_non_appreciees()
    _lna_choix = st.multiselect("Championnats non appréciés", sorted(set(comp_df["competition"].dropna()) | set(_lna)),
                                default=sorted(_lna), key="lna_choix",
                                help="Ajoute ou retire des championnats, puis enregistre. La liste est commune "
                                     "à tous les comptes.")
    _l1, _l2 = st.columns(2)
    if _l1.button("Enregistrer", key="lna_ok", type="primary", width="stretch",
                  disabled=sorted(_lna_choix) == sorted(_lna)):
        ligues_non_appreciees_enregistrer(_lna_choix)
        st.rerun()
    if _l2.button("Liste par défaut", key="lna_defaut", width="stretch",
                  disabled=sorted(_lna) == sorted(LIGUES_NON_APPRECIEES_DEFAUT)):
        ligues_non_appreciees_enregistrer(LIGUES_NON_APPRECIEES_DEFAUT)
        st.rerun()


def listes_noms() -> list[str]:
    return [r[0] for r in sql_listes(
        "SELECT DISTINCT liste FROM listes WHERE liste <> 'exclus' ORDER BY liste")]


def contenu(liste: str) -> pd.DataFrame:
    return pd.DataFrame(sql_listes(
        "SELECT nom, club, poste, archetype, score, playerId, note, priorite, ajoute_le "
        "FROM listes WHERE liste=? ORDER BY score DESC", [liste]),
        columns=["nom", "club", "poste", "archetype", "score", "playerId",
                 "note", "priorite", "ajoute_le"])


PRIORITES = ["", "🔴 Priorité", "🟡 À suivre", "🔵 Vivier"]
# Export Excel d'une liste : colonne de la liste -> intitule, dans l'ordre du fichier.
EXPORT_LISTE = {
    "priorite": "Priorité", "nom": "Nom", "archetype": "Poste", "club": "Club",
    "competition": "Championnat", "pays": "Pays", "saison": "Saison", "score_actuel": "Score",
    "performance": "Performance", "qualite": "Qualité actuelle", "progression": "Progression",
    "age": "Âge", "minutes": "Minutes", "pied_fort": "Pied fort", "taille_cm": "Taille (cm)",
    "profil_principal": "Profil RCSC", "pilier_fort": "Point fort", "pilier_faible": "Point faible",
    "rang": "Rang mondial", "note": "Note", "ajoute_le": "Ajouté le",
}


def annoter(liste: str, player_id: int, note: str | None, priorite: str | None) -> None:
    sql_listes("UPDATE listes SET note=?, priorite=? WHERE liste=? AND playerId=?",
               [note or None, priorite or None, liste, int(player_id)])


def deplacer(src: str, dest: str, player_ids: list[int], copier: bool = False) -> int:
    """Copie (ou deplace) des joueurs d'une liste vers une autre.

    Ecrase la cible pour ces joueurs plutot que de creer un doublon : la meme
    ligne deux fois dans une liste n'a aucun sens et casse les retraits.
    """
    n = 0
    for pid in player_ids:
        ligne = sql_listes("SELECT nom, club, poste, archetype, score, note, priorite "
                           "FROM listes WHERE liste=? AND playerId=?", [src, int(pid)])
        if not ligne:
            continue
        nom, club, poste, arch, score, note, prio = ligne[0]
        sql_listes("DELETE FROM listes WHERE liste=? AND playerId=?", [dest, int(pid)])
        sql_listes("INSERT INTO listes (liste, playerId, nom, club, poste, archetype, score, "
                   "ajoute_le, note, priorite) VALUES (?,?,?,?,?,?,?,now(),?,?)",
                   [dest, int(pid), nom, club, poste, arch, score, note, prio])
        if not copier:
            sql_listes("DELETE FROM listes WHERE liste=? AND playerId=?", [src, int(pid)])
        n += 1
    return n


def ids_exclus() -> list[int]:
    return [r[0] for r in sql_listes("SELECT DISTINCT playerId FROM listes WHERE liste='exclus'")]


def ajouter(liste: str, j) -> None:
    sql_listes("DELETE FROM listes WHERE liste=? AND playerId=?", [liste, int(j.playerId)])
    # Colonnes nommees : la table gagne des colonnes au fil des versions
    # (note, priorite), un INSERT positionnel casserait a la prochaine.
    sql_listes("INSERT INTO listes (liste, playerId, nom, club, poste, archetype, score, ajoute_le) "
               "VALUES (?,?,?,?,?,?,?,now())",
               [liste, int(j.playerId), _txt(j.nom), _txt(j.club), _txt(j.poste),
                _txt(j.archetype_courant), None if pd.isna(_s := j.get("score_v8") if SC_COTE else j.score) else float(_s)])


def retirer(liste: str, player_id: int) -> None:
    sql_listes("DELETE FROM listes WHERE liste=? AND playerId=?", [liste, int(player_id)])


def renommer_liste(ancien: str, nouveau: str) -> str | None:
    """Renomme une shortlist pour TOUS les comptes. Renvoie le motif du refus, sinon None.

    Refuse un nom deja pris (casse ignoree) plutot que de fusionner : deux
    listes melangees sans le vouloir ne se demelent plus.
    """
    nouveau = nouveau.strip()
    if not nouveau:
        return "Le nom ne peut pas être vide."
    if nouveau.casefold() == "exclus":
        return "« exclus » est réservé à la liste des joueurs exclus."
    if nouveau == ancien:
        return None
    if any(n.casefold() == nouveau.casefold() and n != ancien for n in listes_noms()):
        return f"Une liste « {nouveau} » existe déjà : choisis un autre nom."
    sql_listes("UPDATE listes SET liste=? WHERE liste=?", [nouveau, ancien])
    return None


def supprimer_liste(liste: str, par: str) -> None:
    """Supprime une shortlist pour TOUS les comptes, apres l'avoir archivee
    dans listes_supprimees (cf. con_listes)."""
    sql_listes("""INSERT INTO listes_supprimees
        SELECT liste, playerId, nom, club, poste, archetype, score, ajoute_le,
               now(), CAST(? AS VARCHAR)
        FROM listes WHERE liste=?""", [par, liste])
    sql_listes("DELETE FROM listes WHERE liste=?", [liste])


st.sidebar.markdown("**Listes**")
if not LISTES_URL and "/mount/src" in str(_ICI):
    st.sidebar.warning(":material/warning: Listes **non durables** : elles seront effacées à la prochaine "
                       "publication ou au prochain redémarrage. Ajoute la section "
                       "`[listes]` dans Settings → Secrets.")
if _message := st.session_state.pop("_message_listes", None):
    st.toast(_message)
# 13/12/2026 (Alex) : anciennes shortlists retirees de l'interface (selecteur, creation,
# renommage, suppression) -- seules restent les listes par poste de « Tri & listes ».
# Les donnees de la table `listes` sont conservees.
masquer_exclus = st.sidebar.checkbox("Masquer les joueurs exclus", value=True)

st.sidebar.markdown("**Profil**")
age_max = st.sidebar.slider("Âge maximum", 16, 40, 40)
if ALERTE:
    # Alertes : seuil d'entree 400 min au poste sur la periode (toutes positions du poste additionnees).
    minutes_min = st.sidebar.slider(
        "Minutes minimum sur la période", 400, 1200, 400, step=30,
        help="Un joueur entre dans les alertes dès que ses minutes à ce poste sur la période atteignent ce seuil.")
elif MONITORING:
    # Seuil d'entree du monitoring : 30 min au poste sur la periode (cf.
    # Charleroi_MultiPoste_MonitoringV10.MINUTES_MIN).
    _min_mon = int(MON["minutes_min"]) if MON is not None else 30
    minutes_min = st.sidebar.slider("Minutes minimum sur la période", _min_mon, 1200, _min_mon, step=30)
else:
    minutes_min = st.sidebar.slider(
        "Minutes minimum", 400, 3000, 900, step=100,
        help=f"Sous {MINUTES_FIABLES} minutes, le profil RCSC et le jeu sous pression d'un joueur "
             "reposent sur un échantillon réduit : ils sont affichés, avec une alerte sur la fiche "
             "et un ⚠ dans le classement." if MINUTES_PROFILS < MINUTES_FIABLES else None)
pieds = st.sidebar.multiselect("Pied fort", ["droit", "gauche", "les deux"])

# ============================================================ identite et contrats
# 13/12/2026 (Alex) : drapeaux des nationalites et blason du club (Impect, via
# collecte_identite.py -> dim_joueur.nationalites / dim_club.blason). Base sans ces
# colonnes (avant le premier cycle qui les construit) : rien ne s'affiche, rien ne casse.
# 17/12/2026 : cache_resource et non cache_data. cache_data renvoie une COPIE (pickle) a chaque
# appel : url_blason / html_drapeaux, appeles une fois par ligne de tableau, re-deserialisaient
# tout le dictionnaire a chaque ligne (3 272 alertes « Tout afficher » = 84 s mesures). Les
# appelants ne font que lire (.get) : l'objet partage ne risque rien.
@st.cache_resource(show_spinner=False)
def _identite() -> tuple[dict, dict]:
    nat, bla = {}, {}
    for con in (connexion,) + ((connexion_jeunes,) if JEUNES_DB is not None else ()):
        try:
            for pid, codes, noms in con().execute(
                    "SELECT playerId, nationalites, pays_noms FROM dim_joueur WHERE nationalites IS NOT NULL").fetchall():
                nat.setdefault(int(pid), (codes, noms or ""))
            for sid, url in con().execute("SELECT squadId, blason FROM dim_club WHERE blason IS NOT NULL").fetchall():
                bla.setdefault(int(sid), url)
        except Exception:                   # colonnes absentes (base d'avant le 13/12/2026)
            pass
    return nat, bla


def html_drapeaux(pid, grand: bool = False) -> str:
    """Drapeaux (SVG flagcdn) des nationalites Impect du joueur, nom du pays au survol."""
    try:
        codes, noms = _identite()[0].get(int(pid), ("", ""))
    except (TypeError, ValueError):
        return ""
    if not codes:
        return ""
    noms = (noms or "").split("|")
    imgs = "".join(f'<img class="rcsc-drapeau" src="https://flagcdn.com/{c}.svg" alt="{c}" '
                   f'title="{tr(noms[i]) if i < len(noms) else c}">'
                   for i, c in enumerate(codes.split("|")) if c)
    return f'<span class="rcsc-drapeaux{" grand" if grand else ""}">{imgs}</span>'


def url_blason(sid) -> str | None:
    try:
        return _identite()[1].get(int(sid))
    except (TypeError, ValueError):
        return None


def html_blason(sid) -> str:
    u = url_blason(sid)
    return f'<img class="rcsc-blason" src="{u}" alt="">' if u else ""


def ligne_lieu(j, texte: str, grand: bool = False) -> None:
    """Ligne de contexte sous le nom : blason du club, puis le texte (meme gris que les legendes)."""
    st.markdown(f'<div class="rcsc-lieu{" grand" if grand else ""}">{html_blason(j.squadId)}'
                f'<span>{html.escape(texte)}</span></div>', unsafe_allow_html=True)


# Fins de contrat corrigees a la main (13/12/2026, Alex). L'API Impect ne renvoie plus les
# contrats depuis le 18/11 (403) et ses dates sont parfois fausses (vu sur Transfermarkt).
# REGLE : on garde, avec la date manuelle, la date qu'Impect donnait au moment de la
# correction (contrat_impect_ref). Tant qu'Impect renvoie cette meme date, la date manuelle
# l'emporte ; s'il renvoie une autre date (contrat reellement mis a jour chez Impect),
# Impect reprend la main. Partage entre tous les comptes (base des listes).
@st.cache_data(ttl=60, show_spinner=False)
def _contrats_manuels() -> pd.DataFrame:
    try:
        r = sql_listes("SELECT playerId, contrat_manuel, contrat_impect_ref, modifie_le, modifie_par "
                       "FROM contrats_manuels")
    except Exception:
        r = []
    return pd.DataFrame(r, columns=["playerId", "contrat_manuel", "contrat_impect_ref", "modifie_le", "modifie_par"])


def _date_ou_none(v):
    t = pd.to_datetime(v, errors="coerce")
    return None if pd.isna(t) else t.date()


@st.cache_data(ttl=60, show_spinner=False)
def _contrat_impect(pids: tuple) -> dict:
    """Date de fin de contrat Impect (celle de la base) des joueurs cites."""
    out = {}
    if not pids:
        return out
    liste = ",".join(str(int(p)) for p in pids)
    for con in (connexion,) + ((connexion_jeunes,) if JEUNES_DB is not None else ()):
        try:
            for pid, fin in con().execute(
                    f"SELECT playerId, contrat_fin FROM dim_joueur WHERE playerId IN ({liste})").fetchall():
                out.setdefault(int(pid), _date_ou_none(fin))
        except Exception:
            pass
    return out


def contrats_effectifs() -> dict:
    """{playerId: date manuelle} pour les corrections qui tiennent encore (regle ci-dessus)."""
    m = _contrats_manuels()
    if m.empty:
        return {}
    imp = _contrat_impect(tuple(sorted(int(p) for p in m["playerId"])))
    eff = {}
    for r in m.itertuples():
        pid = int(r.playerId)
        if pid in imp and imp[pid] != _date_ou_none(r.contrat_impect_ref):
            continue                         # Impect a change de date : il reprend la main
        d = _date_ou_none(r.contrat_manuel)
        if d is not None:
            eff[pid] = d
    return eff


def contrat_manuel_info(pid) -> dict | None:
    """Correction en vigueur pour ce joueur : date manuelle, date Impect, auteur, date de saisie."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None
    if pid not in contrats_effectifs():
        return None
    r = _contrats_manuels().set_index("playerId").loc[pid]
    if isinstance(r, pd.DataFrame):
        r = r.iloc[-1]
    return {"manuel": _date_ou_none(r.contrat_manuel), "impect": _date_ou_none(r.contrat_impect_ref),
            "par": r.modifie_par, "le": pd.to_datetime(r.modifie_le, errors="coerce")}


def appliquer_contrats(df: pd.DataFrame) -> pd.DataFrame:
    """Remplace contrat_fin (et contrat_annees) par la date manuelle quand elle tient."""
    if not isinstance(df, pd.DataFrame) or df.empty or "contrat_fin" not in df or "playerId" not in df:
        return df
    eff = contrats_effectifs()
    if not eff:
        return df
    pids = pd.to_numeric(df["playerId"], errors="coerce")
    masque = pids.isin(list(eff))
    if not masque.any():
        return df
    df = df.copy()
    nouv = pids[masque].astype("int64").map(eff)
    if pd.api.types.is_datetime64_any_dtype(df["contrat_fin"]):
        nouv = pd.to_datetime(nouv)
    else:
        df["contrat_fin"] = df["contrat_fin"].astype(object)
    df.loc[masque, "contrat_fin"] = nouv
    if "contrat_annees" in df:
        jours = (pd.to_datetime(df.loc[masque, "contrat_fin"]) - pd.Timestamp.today().normalize()).dt.days
        df.loc[masque, "contrat_annees"] = (jours.clip(lower=0) / 365.25).round(1)
    return df


def sql_contrat(colonne: str = "contrat_fin") -> str:
    """Expression SQL de la fin de contrat effective (corrections manuelles comprises), pour les filtres.
    La table de valeurs n'a pas de colonne playerId : `playerId` designe la table de la requete."""
    eff = contrats_effectifs()
    if not eff:
        return colonne
    valeurs = ",".join(f"({int(p)},DATE '{d.isoformat()}')" for p, d in eff.items())
    return (f"coalesce((SELECT cm_d FROM (VALUES {valeurs}) cm(cm_p, cm_d) WHERE cm_p = playerId), {colonne})")


def contrat_enregistrer(pid, date_manuelle, date_impect) -> None:
    sql_listes("DELETE FROM contrats_manuels WHERE playerId=?", [int(pid)])
    if date_manuelle is not None:
        sql_listes("INSERT INTO contrats_manuels (playerId, contrat_manuel, contrat_impect_ref, modifie_le, "
                   "modifie_par) VALUES (?,?,?,now(),?)",
                   [int(pid), date_manuelle, date_impect, st.session_state.get("connecte", "?")])
    _contrats_manuels.clear()


# Tailles corrigees a la main (13/12/2026, Alex) : la taille Impect n'est pas toujours fiable.
# MEME REGLE que les contrats : taille_impect_ref = taille Impect au moment de la correction ; la
# taille manuelle tient tant qu'Impect renvoie cette taille, sinon Impect reprend la main.
@st.cache_data(ttl=60, show_spinner=False)
def _tailles_manuelles() -> pd.DataFrame:
    try:
        r = sql_listes("SELECT playerId, taille_manuelle, taille_impect_ref, modifie_le, modifie_par "
                       "FROM tailles_manuelles")
    except Exception:
        r = []
    return pd.DataFrame(r, columns=["playerId", "taille_manuelle", "taille_impect_ref", "modifie_le", "modifie_par"])


def _cm_ou_none(v):
    v = pd.to_numeric(v, errors="coerce")
    return None if pd.isna(v) else int(round(float(v)))


@st.cache_data(ttl=60, show_spinner=False)
def _taille_impect(pids: tuple) -> dict:
    """Taille Impect (celle de la base) des joueurs cites, en cm entiers."""
    out = {}
    if not pids:
        return out
    liste = ",".join(str(int(p)) for p in pids)
    for con in (connexion,) + ((connexion_jeunes,) if JEUNES_DB is not None else ()):
        try:
            for pid, t in con().execute(
                    f"SELECT playerId, taille_cm FROM dim_joueur WHERE playerId IN ({liste})").fetchall():
                out.setdefault(int(pid), _cm_ou_none(t))
        except Exception:
            pass
    return out


def tailles_effectives() -> dict:
    """{playerId: taille manuelle (cm)} pour les corrections qui tiennent encore."""
    m = _tailles_manuelles()
    if m.empty:
        return {}
    imp = _taille_impect(tuple(sorted(int(p) for p in m["playerId"])))
    eff = {}
    for r in m.itertuples():
        pid = int(r.playerId)
        if pid in imp and imp[pid] != _cm_ou_none(r.taille_impect_ref):
            continue                         # Impect a change de taille : il reprend la main
        if (t := _cm_ou_none(r.taille_manuelle)) is not None:
            eff[pid] = t
    return eff


def taille_manuelle_info(pid) -> dict | None:
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None
    if pid not in tailles_effectives():
        return None
    r = _tailles_manuelles().set_index("playerId").loc[pid]
    if isinstance(r, pd.DataFrame):
        r = r.iloc[-1]
    return {"manuel": _cm_ou_none(r.taille_manuelle), "impect": _cm_ou_none(r.taille_impect_ref),
            "par": r.modifie_par, "le": pd.to_datetime(r.modifie_le, errors="coerce")}


def appliquer_tailles(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame) or df.empty or "taille_cm" not in df or "playerId" not in df:
        return df
    eff = tailles_effectives()
    if not eff:
        return df
    pids = pd.to_numeric(df["playerId"], errors="coerce")
    masque = pids.isin(list(eff))
    if not masque.any():
        return df
    df = df.copy()
    df.loc[masque, "taille_cm"] = pids[masque].astype("int64").map(eff).astype(float)
    return df


def taille_enregistrer(pid, taille_manuelle, taille_impect) -> None:
    sql_listes("DELETE FROM tailles_manuelles WHERE playerId=?", [int(pid)])
    if taille_manuelle is not None:
        sql_listes("INSERT INTO tailles_manuelles (playerId, taille_manuelle, taille_impect_ref, modifie_le, "
                   "modifie_par) VALUES (?,?,?,now(),?)",
                   [int(pid), int(taille_manuelle), taille_impect, st.session_state.get("connecte", "?")])
    _tailles_manuelles.clear()


# Pied fort corrige a la main (22/12/2026, Alex) : le pied Impect n'est pas toujours juste.
# MEME REGLE que la taille : pied_impect_ref = pied Impect au moment de la correction ; si Impect
# change de pied, c'est le sien qui reprend la main.
PIEDS_VALEURS = ["droit", "gauche", "les deux"]


@st.cache_data(ttl=60, show_spinner=False)
def _pieds_manuels() -> pd.DataFrame:
    try:
        r = sql_listes("SELECT playerId, pied_manuel, pied_impect_ref, modifie_le, modifie_par FROM pieds_manuels")
    except Exception:
        r = []
    return pd.DataFrame(r, columns=["playerId", "pied_manuel", "pied_impect_ref", "modifie_le", "modifie_par"])


def _pied_ou_none(v):
    return v if isinstance(v, str) and v in PIEDS_VALEURS else None


def pied_texte(v) -> str:
    """Pied fort a afficher : « — » si vide ou NaN (22/12 : NaN est vrai pour `or` -> float + str plantait)."""
    return v.strip() if isinstance(v, str) and v.strip() else "—"


@st.cache_data(ttl=60, show_spinner=False)
def _pied_impect(pids: tuple) -> dict:
    """Pied fort Impect (celui de la base) des joueurs cites."""
    out = {}
    if not pids:
        return out
    liste = ",".join(str(int(p)) for p in pids)
    for con in (connexion,) + ((connexion_jeunes,) if JEUNES_DB is not None else ()):
        try:
            for pid, p in con().execute(
                    f"SELECT playerId, pied_fort FROM dim_joueur WHERE playerId IN ({liste})").fetchall():
                out.setdefault(int(pid), _pied_ou_none(p))
        except Exception:
            pass
    return out


def pieds_effectifs() -> dict:
    """{playerId: pied manuel} pour les corrections qui tiennent encore."""
    m = _pieds_manuels()
    if m.empty:
        return {}
    imp = _pied_impect(tuple(sorted(int(p) for p in m["playerId"])))
    eff = {}
    for r in m.itertuples():
        pid = int(r.playerId)
        if pid in imp and imp[pid] != _pied_ou_none(r.pied_impect_ref):
            continue                         # Impect a change de pied : il reprend la main
        if (p := _pied_ou_none(r.pied_manuel)) is not None:
            eff[pid] = p
    return eff


def pied_manuel_info(pid) -> dict | None:
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None
    if pid not in pieds_effectifs():
        return None
    r = _pieds_manuels().set_index("playerId").loc[pid]
    if isinstance(r, pd.DataFrame):
        r = r.iloc[-1]
    return {"manuel": _pied_ou_none(r.pied_manuel), "impect": _pied_ou_none(r.pied_impect_ref),
            "par": r.modifie_par, "le": pd.to_datetime(r.modifie_le, errors="coerce")}


def appliquer_pieds(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame) or df.empty or "pied_fort" not in df or "playerId" not in df:
        return df
    eff = pieds_effectifs()
    if not eff:
        return df
    pids = pd.to_numeric(df["playerId"], errors="coerce")
    masque = pids.isin(list(eff))
    if not masque.any():
        return df
    df = df.copy()
    df["pied_fort"] = df["pied_fort"].astype(object)
    df.loc[masque, "pied_fort"] = pids[masque].astype("int64").map(eff)
    return df


def sql_pied(colonne: str = "pied_fort") -> str:
    """Expression SQL du pied fort effectif (corrections manuelles comprises), pour le filtre.
    La table de valeurs n'a pas de colonne playerId : `playerId` designe la table de la requete."""
    eff = pieds_effectifs()
    if not eff:
        return colonne
    valeurs = ",".join(f"({int(p)},'{v}')" for p, v in eff.items() if v in PIEDS_VALEURS)
    return f"coalesce((SELECT pm_v FROM (VALUES {valeurs}) pm(pm_p, pm_v) WHERE pm_p = playerId), {colonne})"


def pied_enregistrer(pid, pied_manuel, pied_impect) -> None:
    sql_listes("DELETE FROM pieds_manuels WHERE playerId=?", [int(pid)])
    if pied_manuel is not None:
        sql_listes("INSERT INTO pieds_manuels (playerId, pied_manuel, pied_impect_ref, modifie_le, "
                   "modifie_par) VALUES (?,?,?,now(),?)",
                   [int(pid), pied_manuel, pied_impect, st.session_state.get("connecte", "?")])
    _pieds_manuels.clear()


# Double-clic sur une case « Fin de contrat » / « Taille » (13/12/2026, Alex : pas de bouton en plus),
# « Pied » depuis le 22/12/2026.
# Les fiches inscrivent leur joueur dans FICHES_EDITABLES et posent leurs cases dans un bloc
# `rcsc_edit_<playerId>_<contexte>` ; ecoute_double_clic(), en bas de page, monte un composant JS
# invisible qui renvoie « champ:playerId:horodatage » et ouvre la fenetre de correction.
FICHES_EDITABLES: dict[int, object] = {}


def cle_edition(j, ctx: str) -> str:
    FICHES_EDITABLES[int(j.playerId)] = j
    return f"rcsc_edit_{int(j.playerId)}_{re.sub(r'[^A-Za-z0-9]', '', str(ctx))}"


_JS_DOUBLE_CLIC = """
export default function(component) {
  const { setTriggerValue, data } = component;
  window.__rcscCorriger = setTriggerValue;
  const champ = (m) => {
    const lab = ((m.querySelector('[data-testid="stMetricLabel"]') || {}).innerText || '').trim().toLowerCase();
    if (lab.startsWith('fin de contrat') || lab.startsWith('contract')) return 'contrat';
    if (lab.startsWith('taille') || lab.startsWith('height')) return 'taille';
    if (lab === 'pied' || lab === 'foot') return 'pied';
    return null;
  };
  const marquer = () => document.querySelectorAll('[class*="st-key-rcsc_edit_"] [data-testid="stMetric"]')
    .forEach((m) => { if (champ(m)) { m.classList.add('rcsc-editable'); m.title = (data && data.aide) || ''; } });
  setTimeout(marquer, 150); setTimeout(marquer, 900); setTimeout(marquer, 2500);
  if (!window.__rcscEcoute) {
    window.__rcscEcoute = true;
    document.addEventListener('dblclick', (e) => {
      const m = e.target.closest && e.target.closest('[data-testid="stMetric"]');
      if (!m) return;
      const bloc = m.closest('[class*="st-key-rcsc_edit_"]');
      const c = champ(m);
      if (!bloc || !c) return;
      const k = [...bloc.classList].find((x) => x.startsWith('st-key-rcsc_edit_'));
      const pid = k ? k.split('_')[2] : null;
      if (!pid) return;
      if (window.getSelection) window.getSelection().removeAllRanges();
      window.__rcscCorriger('corriger', c + ':' + pid + ':' + Date.now());
    });
  }
}
"""


@st.cache_resource
def _composant_double_clic():
    return st.components.v2.component("rcsc_double_clic", js=_JS_DOUBLE_CLIC)


@st.dialog("Fin de contrat")
def _dialogue_contrat(j) -> None:
    info = contrat_manuel_info(j.playerId)
    imp = _contrat_impect((int(j.playerId),)).get(int(j.playerId))
    st.markdown(f"**{j.nom}**")
    st.caption(f"Impect : {imp:%d/%m/%Y}" if imp else "Impect : non renseignée")
    if info:
        st.caption(f"Corrigée à la main : {info['manuel']:%d/%m/%Y}"
                   + (f" · {info['par']}" if info.get("par") else "")
                   + (f", le {info['le']:%d/%m/%Y}" if pd.notna(info.get("le")) else ""))
    _auj = pd.Timestamp.today().date()
    val = (info or {}).get("manuel") or imp or _auj.replace(month=6, day=30)
    d = st.date_input("Nouvelle date", value=val, format="DD/MM/YYYY", key="ct_dlg_date",
                      min_value=_auj.replace(year=_auj.year - 3), max_value=_auj.replace(year=_auj.year + 10))
    st.caption("La date corrigée tient tant qu'Impect renvoie sa date actuelle. Si Impect change "
               "de date, c'est la sienne qui reprend la main.")
    c1, c2 = st.columns(2)
    if c1.button("Enregistrer", key="ct_dlg_ok", type="primary", width="stretch"):
        try:
            contrat_enregistrer(j.playerId, d, imp)
            st.toast(f"Contrat de {j.nom} : {d:%d/%m/%Y}", icon=":material/check:")
            st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(f"Enregistrement impossible : {type(e).__name__}")
    if info and c2.button("Revenir à Impect", key="ct_dlg_rz", width="stretch"):
        try:
            contrat_enregistrer(j.playerId, None, None)
            st.toast(f"Contrat de {j.nom} : date Impect", icon=":material/undo:")
            st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(f"Enregistrement impossible : {type(e).__name__}")


@st.dialog("Taille")
def _dialogue_taille(j) -> None:
    info = taille_manuelle_info(j.playerId)
    imp = _taille_impect((int(j.playerId),)).get(int(j.playerId))
    st.markdown(f"**{j.nom}**")
    st.caption(f"Impect : {imp} cm" if imp else "Impect : non renseignée")
    if info:
        st.caption(f"Corrigée à la main : {info['manuel']} cm"
                   + (f" · {info['par']}" if info.get("par") else "")
                   + (f", le {info['le']:%d/%m/%Y}" if pd.notna(info.get("le")) else ""))
    val = (info or {}).get("manuel") or imp or 180
    t = st.number_input("Nouvelle taille (cm)", min_value=140, max_value=215, value=int(val), step=1,
                        key="tl_dlg_val")
    st.caption("La taille corrigée tient tant qu'Impect renvoie sa taille actuelle. Si Impect change "
               "de taille, c'est la sienne qui reprend la main.")
    c1, c2 = st.columns(2)
    if c1.button("Enregistrer", key="tl_dlg_ok", type="primary", width="stretch"):
        try:
            taille_enregistrer(j.playerId, t, imp)
            st.toast(f"Taille de {j.nom} : {t} cm", icon=":material/check:")
            st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(f"Enregistrement impossible : {type(e).__name__}")
    if info and c2.button("Revenir à Impect", key="tl_dlg_rz", width="stretch"):
        try:
            taille_enregistrer(j.playerId, None, None)
            st.toast(f"Taille de {j.nom} : taille Impect", icon=":material/undo:")
            st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(f"Enregistrement impossible : {type(e).__name__}")


@st.dialog("Pied fort")
def _dialogue_pied(j) -> None:
    info = pied_manuel_info(j.playerId)
    imp = _pied_impect((int(j.playerId),)).get(int(j.playerId))
    st.markdown(f"**{j.nom}**")
    st.caption(f"Impect : {tr(imp)}" if imp else "Impect : non renseigné")
    if info:
        st.caption(f"Corrigé à la main : {tr(info['manuel'])}"
                   + (f" · {info['par']}" if info.get("par") else "")
                   + (f", le {info['le']:%d/%m/%Y}" if pd.notna(info.get("le")) else ""))
    val = (info or {}).get("manuel") or imp or "droit"
    p = st.radio("Nouveau pied fort", PIEDS_VALEURS, index=PIEDS_VALEURS.index(val), horizontal=True,
                 format_func=tr, key="pf_dlg_val")
    st.caption("Le pied corrigé tient tant qu'Impect renvoie son pied actuel. Si Impect change "
               "de pied, c'est le sien qui reprend la main.")
    c1, c2 = st.columns(2)
    if c1.button("Enregistrer", key="pf_dlg_ok", type="primary", width="stretch"):
        try:
            pied_enregistrer(j.playerId, p, imp)
            st.toast(f"Pied fort de {j.nom} : {tr(p)}", icon=":material/check:")
            st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(f"Enregistrement impossible : {type(e).__name__}")
    if info and c2.button("Revenir à Impect", key="pf_dlg_rz", width="stretch"):
        try:
            pied_enregistrer(j.playerId, None, None)
            st.toast(f"Pied fort de {j.nom} : pied Impect", icon=":material/undo:")
            st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(f"Enregistrement impossible : {type(e).__name__}")


def ecoute_double_clic() -> None:
    """En bas de page : composant invisible ; un double-clic sur une case corrigeable ouvre sa fenetre."""
    if not FICHES_EDITABLES:
        return
    try:
        r = _composant_double_clic()(key="rcsc_double_clic", data={"aide": tr("Double-clic pour corriger")},
                                     on_corriger_change=lambda: None)
    except Exception:                       # noqa: BLE001 -- composant indisponible : rien a faire
        return
    v = getattr(r, "corriger", None)
    if not v or not isinstance(v, str) or v.count(":") < 2:
        return
    champ, pid = v.split(":")[:2]
    j = FICHES_EDITABLES.get(int(pid)) if pid.isdigit() else None
    if j is None:
        return
    if champ == "contrat" and contrat_dispo():
        _dialogue_contrat(j)
    elif champ == "taille":
        _dialogue_taille(j)
    elif champ == "pied":
        _dialogue_pied(j)



# Fin de contrat : un calendrier, on choisit la plage de dates dans laquelle le
# contrat du joueur se termine (ex. du 01/06/2027 au 30/06/2028). Tant que les deux
# dates ne sont pas choisies, le filtre est inactif. Un joueur sans date de fin
# connue ne peut etre dans aucune plage : il sort de la liste des que le filtre
# est actif, sauf si la case ci-dessous le rattrape.
contrat_plage, avec_sans_date = (), False
sans_contrat_depasse = False
if contrat_dispo():
    _auj = pd.Timestamp.now().date()
    contrat_plage = st.sidebar.date_input(
        "Fin de contrat entre", value=(), min_value=_auj.replace(year=_auj.year - 5),
        max_value=_auj.replace(year=_auj.year + 10), format="DD/MM/YYYY", key="contrat_plage",
        help="Clique une première date puis une seconde : seuls restent les joueurs dont le contrat "
             "se termine entre les deux. Vide = pas de filtre. Pour l'effacer, la croix à droite du champ.")
    contrat_plage = tuple(contrat_plage) if isinstance(contrat_plage, (tuple, list)) else (contrat_plage,)
    if len(contrat_plage) == 1:
        st.sidebar.caption("Choisis la seconde date pour activer le filtre.")
    avec_sans_date = st.sidebar.checkbox(
        "Garder aussi les joueurs sans date", value=False, disabled=len(contrat_plage) != 2,
        help="Impect ne donne pas de date de fin pour environ 8 % des joueurs. Décoché, ils sortent de "
             "la liste dès qu'une plage est choisie.")
    # Date depassee = fiche Impect pas a jour, ou joueur libre : on ne sait pas
    # lequel. Les joueurs SANS date ne sont pas concernes par cette case.
    sans_contrat_depasse = st.sidebar.checkbox(
        "Exclure les fins de contrat dépassées", value=False,
        help="Retire les joueurs dont la date de fin de contrat est déjà passée (fiche Impect pas à "
             "jour, ou joueur libre). Les joueurs sans aucune date restent dans la liste.")
score_min = (st.sidebar.slider(f"{COURT} minimum", 800, 2200, 800, step=50) if SC_COTE else
             st.sidebar.slider(f"{COURT} minimum", 0, 100, 0, step=5))

# Jeu sous pression (Etude_Pression_Passes) : filtre de STYLE, il ne change
# aucun score ni aucun classement, il restreint seulement la liste.
PRESSION_FILTRES = {
    "—": None,
    "Progresse sous pression (P≥70)": "pct_part_prog_fp >= 70",
    "Garde son ambition sous pression (P≥70)": "pct_part_prog_fp >= 70 AND maintien_ambition >= 0.8",
    "Résiste sous pression (P≥70)": "pct_reussite_fp_vs_attendu_100 >= 70",
    "Élimine des adversaires (P≥70)": "pct_bypassed_vs_attendu_p90 >= 70",
    "Prudent sous pression (P≤30)": "pct_part_prog_fp BETWEEN 0 AND 30",
}
filtre_pression = "—"
if not MONITORING and pression_dispo():
    filtre_pression = st.sidebar.selectbox(
        "Jeu sous pression", list(PRESSION_FILTRES),
        help="Filtre de style, descriptif : il ne modifie ni le score ni le classement. "
             "Percentiles calculés par poste sur une centaine de championnats.")

# Pivot aerien (Pivot_Aerien_Nine) : avant-centres seulement. Classement au choix
# et filtre de fiabilite (nombre de ballons aeriens disputes dans la zone).
tri_pivot, fiab_pivot = False, "Toutes"
PIVOT_FIABILITE = {"Toutes": None, "Moyenne ou bonne": "pivot_fiabilite_classe IN ('moyenne', 'bonne')",
                   "Bonne seulement": "pivot_fiabilite_classe = 'bonne'"}
if not MONITORING and archetype == "NINE" and pivot_dispo():
    tri_pivot = st.sidebar.radio(
        "Classer les avant-centres par", [COURT, "Pivot aérien"], horizontal=True,
        help="Pivot aérien : ballons aériens joués vers l'avant entre le milieu de notre moitié et la "
             "surface adverse, dont il est le premier concerné. Gagner le ballon, le garder, être "
             "précis, faire progresser le jeu, créer le danger. Score en bêta, encore en validation. "
             "Détail dans la fiche.") == "Pivot aérien"
    fiab_pivot = st.sidebar.selectbox(
        "Fiabilité du pivot aérien", list(PIVOT_FIABILITE),
        help="Bonne = assez de ballons disputés pour une lecture stable ; faible = trop peu, le score "
             "est ramené vers la moyenne (50).")

# Filtres TransferRoom (04/11/2026) : tout en bas de la barre laterale. Ne
# concernent que les joueurs relies a une fiche TransferRoom (Superliga danoise
# pour l'instant). Actives, ils retirent tous les autres joueurs. Lus directement
# dans transferroom_fiche.parquet : pas besoin de refaire la base.
TR_WHERE, TR_PARAMS = [], []
_tr_fichier = next((d / "transferroom_fiche.parquet" for d in (_ICI / "data", _ICI)
                    if (d / "transferroom_fiche.parquet").exists()), None)
if _tr_fichier is not None:
    _trf = pd.read_parquet(_tr_fichier, columns=["xTV", "EstimatedSalary_max"])
    with st.sidebar.container(border=True):
        st.markdown("**TransferRoom**")
        tr_actif = st.toggle(
            "Seulement les joueurs avec données TransferRoom", value=False,
            help="Active les filtres ci-dessous. Seuls restent les joueurs reliés à une fiche "
                 "TransferRoom (Superliga danoise et Super League suisse). Valeurs et salaires = estimations TransferRoom.")
        if tr_actif:
            _xtv_haut = max(1.0, float(np.ceil((_trf["xTV"].max() or 0) / 1e6)))
            tr_xtv = st.slider("Valeur estimée (xTV) maximum, M€", 0.0, _xtv_haut, _xtv_haut, step=0.25,
                               help="Budget : écarte les joueurs dont la valeur estimée dépasse ce montant.")
            _sal_haut = max(100, int(np.ceil((_trf["EstimatedSalary_max"].max() or 0) / 1e5) * 100))
            tr_salaire = st.slider("Salaire brut estimé maximum, k€/an", 0, _sal_haut, _sal_haut, step=50,
                                   help="Haut de la fourchette estimée par TransferRoom. Les joueurs sans "
                                        "estimation sont gardés.")
            tr_contrat = st.selectbox(
                "Fin de contrat (TransferRoom)", ["Toutes", "≤ 6 mois", "≤ 12 mois", "≤ 18 mois", "≤ 24 mois"],
                help="Opportunité de marché : un contrat qui se termine fait baisser le prix (ou libre).")
            tr_note = st.slider("Note TR minimum", 0, 100, 0, step=1,
                                help="Note TransferRoom actuelle du joueur.")
            tr_marge = st.slider("Marge de progression minimum (potentiel − note)", 0, 20, 0,
                                 help="Écart entre la note potentielle et la note actuelle TransferRoom : "
                                      "joueurs à fort potentiel encore en développement.")
            tr_tendance = st.selectbox(
                "Tendance de la valeur sur 12 mois",
                ["Toutes", "En hausse (≥ +20 %)", "Stable (−20 à +20 %)", "En baisse (≤ −20 %)"],
                help="En baisse = prix en recul, souvent une opportunité. En hausse = joueur qui monte, "
                     "à acheter avant que le prix ne grimpe encore.")
            tr_minutes = st.slider("Minutes récentes au club maximum (%)", 0, 100, 100, step=5,
                                   help="Part des minutes disponibles jouées récemment. Bas = joueur sous-utilisé, "
                                        "club plus enclin à vendre ou à prêter.")
            tr_pret = st.selectbox("Situation", ["Tous", "Prêtés seulement", "Hors prêts"],
                                   help="Prêté = le club actuel n'est pas le club propriétaire.")
            tr_agence = st.selectbox("Agence", ["Toutes", "Sans agence connue", "Agence vérifiée"],
                                     help="Sans agence connue : approche directe possible. Vérifiée = lien "
                                          "confirmé par l'agence sur TransferRoom.")

            _c = ["TRUE"]
            if tr_xtv < _xtv_haut:
                _c.append("xTV <= ?"); TR_PARAMS.append(tr_xtv * 1e6)
            if tr_salaire < _sal_haut:
                _c.append("(EstimatedSalary_max IS NULL OR EstimatedSalary_max <= ?)"); TR_PARAMS.append(tr_salaire * 1e3)
            if tr_contrat != "Toutes":
                _c.append("ContractExpiration <= current_date + to_months(?)")
                TR_PARAMS.append(int(tr_contrat.split()[1]))
            if tr_note:
                _c.append("rating >= ?"); TR_PARAMS.append(tr_note)
            if tr_marge:
                _c.append("Potential - rating >= ?"); TR_PARAMS.append(tr_marge)
            _c += {"En hausse (≥ +20 %)": ["xTVChange12mPerc >= 20"],
                   "Stable (−20 à +20 %)": ["xTVChange12mPerc > -20 AND xTVChange12mPerc < 20"],
                   "En baisse (≤ −20 %)": ["xTVChange12mPerc <= -20"]}.get(tr_tendance, [])
            if tr_minutes < 100:
                _c.append("CurrentClubRecentMinsPerc <= ?"); TR_PARAMS.append(tr_minutes)
            _c += {"Prêtés seulement": ["ParentSquadId IS NOT NULL AND ParentSquadId <> CurrentSquadId"],
                   "Hors prêts": ["(ParentSquadId IS NULL OR ParentSquadId = CurrentSquadId)"]}.get(tr_pret, [])
            _c += {"Sans agence connue": ["Agency IS NULL"],
                   "Agence vérifiée": ["AgencyVerified = 'Yes'"]}.get(tr_agence, [])
            _chemin = str(_tr_fichier).replace("'", "''")
            TR_WHERE.append(f"playerId IN (SELECT playerId FROM read_parquet('{_chemin}') "
                            f"WHERE {' AND '.join(_c)})")

# SkillCorner (02/12/2026) : scores physiques individuels (SkillCorner_API/03_joueurs_plateforme.py), centile tous
# championnats SkillCorner confondus depuis le 14/12/2026 (joueurs de champ). Lus dans skillcorner_joueurs.parquet hors base, comme TransferRoom : pas de db_build.
SCK_WHERE, SCK_PARAMS, SCK_SELECT, SCK_CONFIG, sck_tri = [], [], "", {}, None
SCK_SCORES = [("global", "Physique global"), ("volume", "Volume (mètres / 90 min)"), ("intensite", "Intensité (> 20 km/h)"),
              ("vitesse", "Vitesse"), ("explosivite", "Explosivité"), ("cod", "Changements de direction"),
              ("avec", "Courses équipe avec ballon"), ("sans", "Courses équipe sans ballon")]
SCK_FICHIER = next((d / "skillcorner_joueurs.parquet" for d in (_ICI / "data", _ICI)
                    if (d / "skillcorner_joueurs.parquet").exists()), None)
if SCK_FICHIER is not None:
    _sck_chemin = str(SCK_FICHIER).replace("'", "''")
    # meme joueur, meme saison (format v_joueurs : 26/27 ou 2026) ; plusieurs clubs dans la saison : le meilleur
    SCK_SELECT = "".join(
        f", (SELECT round(max(s.s_{k}), 0) FROM read_parquet('{_sck_chemin}') s WHERE s.playerId = v_joueurs.playerId "
        f"AND s.saison = v_joueurs.saison) AS sc_{k}" for k, _ in SCK_SCORES)
    SCK_CONFIG = {f"sc_{k}": st.column_config.ProgressColumn(
        f"{lib} (SC)", min_value=0, max_value=100, format="%.0f",
        help="Score physique SkillCorner (0-100) : centile parmi les joueurs de champ de tous les "
             "championnats SkillCorner de la saison (D1 et D2 belges, Maroc, Corée...), avec 3 matchs et 270 minutes et plus. Détail dans la fiche.") for k, lib in SCK_SCORES}
    with st.sidebar.container(border=True):
        st.markdown("**SkillCorner (physique)**")
        _sck_choix = {"Aucun": None, **{lib: k for k, lib in SCK_SCORES}}
        sck_tri = _sck_choix[st.selectbox(
            "Trier par un score SkillCorner", list(_sck_choix),
            help="Classe les joueurs par ce score physique SkillCorner (centile tous championnats SkillCorner confondus), puis par le "
                 "score habituel. Les joueurs sans données SkillCorner passent en fin de liste.")]
        if st.toggle("Filtrer sur les scores SkillCorner", value=False,
                     help="Active les seuils ci-dessous. Seuls restent les joueurs avec données SkillCorner "
                          "(championnats couverts par l'abonnement)."):
            _c = ["TRUE"]
            for _k, _lib in SCK_SCORES:
                _v = st.slider(f"{_lib} : minimum", 0, 100, 0, step=5, key=f"sck_min_{_k}")
                if _v:
                    _c.append(f"s_{_k} >= ?"); SCK_PARAMS.append(_v)
            SCK_WHERE.append(f"playerId IN (SELECT playerId FROM read_parquet('{_sck_chemin}') "
                             f"WHERE {' AND '.join(_c)})")

# Memes filtres pour les deux onglets ; seuls le volume (saison / periode) et
# l'age different : le monitoring garde les joueurs sans date de naissance
# tant que l'age maximum n'est pas regle.
if MONITORING:
    where, params = ["archetype = ?", "periode_jours = ?", "minutes >= ?", "score >= ?"], \
                    [archetype, periode if MON is not None else 0, minutes_min, score_min]
    if age_max < 40:
        where.append("age_years <= ?"); params.append(age_max)
else:
    where, params = ["archetype = ?", "minutes_jouees >= ?", "age_years <= ?", f"{SC} >= ?"], \
                    [archetype, minutes_min, age_max, score_min]
if saison:
    where.append(f"saison IN ({','.join('?' * len(saison))})"); params += saison
if RECHERCHE:
    _ou_nom, _pa_nom = _sql_nom("nom", RECHERCHE)
    where.append(f"({_ou_nom})"); params += _pa_nom
if exclure_top5:
    # 03/11/2026 : exclut aussi les clubs du top 5 sur leurs matchs de coupe
    # (ex. Manchester City en EFL Cup, ligne top5_europe = False), quel que soit l'adversaire.
    # Club du top 5 = equipe presente dans un des 5 grands championnats la saison la plus recente.
    where.append("NOT top5_europe AND squadId NOT IN (SELECT DISTINCT squadId FROM v_joueurs "
                 "WHERE top5_europe AND saison = (SELECT max(saison) FROM v_joueurs WHERE top5_europe))")
if exclure_mls:
    where.append("competition <> 'Major League Soccer'")
if exclure_non_appr and ligues_non_appreciees():
    where.append(f"competition NOT IN ({','.join('?' * len(ligues_non_appreciees()))})")
    params += ligues_non_appreciees()
if exclure_jeunes:
    where.append(f"competition NOT IN ({','.join('?' * len(LIGUES_JEUNES))})"); params += LIGUES_JEUNES
if pays:
    where.append(f"pays IN ({','.join('?' * len(pays))})"); params += pays
if niveaux:
    where.append(f"niveau IN ({','.join('?' * len(niveaux))})"); params += [float(n) for n in niveaux]
if pieds:
    where.append(f"{sql_pied()} IN ({','.join('?' * len(pieds))})"); params += pieds   # 22/12 : pied corrige
# La table du monitoring n'a pas la date de fin de contrat : en Monitoring le
# filtre passe par la table des joueurs (dim_joueur), a laquelle la date est
# rattachee. Meme regle dans les deux onglets.
if len(contrat_plage) == 2:
    _d1, _d2 = sorted(contrat_plage)
    if MONITORING:
        where.append(f"(playerId IN (SELECT playerId FROM dim_joueur WHERE {sql_contrat()} BETWEEN ? AND ?)"
                     + (f" OR playerId NOT IN (SELECT playerId FROM dim_joueur WHERE {sql_contrat()} IS NOT NULL))"
                        if avec_sans_date else ")"))
    else:
        where.append(f"({sql_contrat()} BETWEEN ? AND ?" + (f" OR {sql_contrat()} IS NULL)" if avec_sans_date else ")"))
    params += [_d1, _d2]
if sans_contrat_depasse:
    where.append(f"playerId NOT IN (SELECT playerId FROM dim_joueur WHERE {sql_contrat()} < current_date)"
                 if MONITORING else f"({sql_contrat()} IS NULL OR {sql_contrat()} >= current_date)")
if PRESSION_FILTRES.get(filtre_pression):
    where.append(PRESSION_FILTRES[filtre_pression])
if PIVOT_FIABILITE.get(fiab_pivot):
    where.append(PIVOT_FIABILITE[fiab_pivot])
where += TR_WHERE; params += TR_PARAMS
where += SCK_WHERE; params += SCK_PARAMS
if cote != "tous":   # 18/12/2026 : cote majoritaire des lateraux / ailiers (affichage seul)
    _cotes_chemin = str(COTES_FICHIER).replace("'", "''")
    where.append(f"(playerId, squadId, iterationId) IN (SELECT playerId, squadId, iterationId "
                 f"FROM read_parquet('{_cotes_chemin}') WHERE archetype = ? AND cote IN (?, 'egal')) "
                 f"AND position <> ?")
    params += [archetype, cote, COTES_POSTES[archetype][0 if cote == "droit" else 1]]
_exclus = ids_exclus()
if masquer_exclus and _exclus:
    where.append(f"playerId NOT IN ({','.join('?' * len(_exclus))})"); params += _exclus

# 26/12/2026 (Alex) : un nom tape l'emporte sur tous les filtres (Graphiques gardes tels quels). Les quatre
# premieres conditions du monitoring gardent leur place (tri_file_alerte modifie where[2]).
if RECHERCHE and not VUE_GRAPH:
    if MONITORING:
        where, params = where[:4] + [f"({_ou_nom})"], [archetype, params[1], 0, 0] + _pa_nom
    else:
        where, params = ["archetype = ?", _sql_recherche(RECHERCHE)[0]], [archetype] + _pa_nom
        profil_id, tri_pivot, sck_tri, recherche_type = None, False, None, None

# Pagination : on ne descend jamais plus de PAR_PAGE lignes de la base, sinon
# l'affichage d'un archetype peu filtre (plusieurs milliers de joueurs) rame.
# Le classement reste global : la page 2 donne bien les 501e a 1000e meilleurs.
PAR_PAGE = 500


def page_courante(filtre: str) -> int:
    """Page affichee ; tout changement de filtre ramene a la page 1."""
    if st.session_state.get("_filtre_courant") != filtre:
        st.session_state["_filtre_courant"] = filtre
        st.session_state["page"] = 0
    return st.session_state.get("page", 0)


if not MONITORING and not VUE_RCSC and not VUE_PRESSION and not VUE_JEUNES and not VUE_ACCUEIL:
    # Profil RCSC : meme joueur-saison, meme pool. Plus de verdict : filtre sur
    # le score de correspondance lui-meme (cf. profils_rcsc.py).
    _SOUS_PROFIL = """FROM fait_profil p WHERE p.playerId = v_joueurs.playerId AND p.squadId = v_joueurs.squadId
        AND p.iterationId = v_joueurs.iterationId AND p.position = v_joueurs.position
        AND p.archetype = v_joueurs.archetype AND p.profil_id = ?"""
    _extra_select, _extra_params, _ordre = "", [], f"{SC} DESC"
    if profil_id:
        where.append(f"EXISTS (SELECT 1 {_SOUS_PROFIL} AND p.correspondance >= ?)")
        params += [profil_id, seuil_correspondance]
        _extra_select = f", (SELECT round(p.correspondance, 0) {_SOUS_PROFIL}) AS corr_profil"
        _extra_params = [profil_id]
        _ordre = f"corr_profil DESC, {SC} DESC" if tri_profil == "Correspondance" else f"{SC} DESC, corr_profil DESC"
    if tri_pivot:
        _ordre = f"pivot_score DESC NULLS LAST, {SC} DESC"
    if SCK_SELECT:   # 02/12/2026 : scores SkillCorner (colonnes + tri)
        _extra_select += SCK_SELECT
        if sck_tri:
            _ordre = f"sc_{sck_tri} DESC NULLS LAST, {SC} DESC"
    # Recherche-type Charleroi : meme joueur-saison, meme pool (cles de v_joueurs).
    _CLE = ("{t}.playerId = v_joueurs.playerId AND {t}.squadId = v_joueurs.squadId AND {t}.iterationId = "
            "v_joueurs.iterationId AND {t}.position = v_joueurs.position AND {t}.archetype = v_joueurs.archetype")
    for _noms, _seuil in (recherche_type or []):
        _ou = []
        for _n in _noms:
            if _n.startswith("profil:"):
                _ou.append(f"EXISTS (SELECT 1 FROM fait_profil rp WHERE {_CLE.format(t='rp')} "
                           "AND rp.profil_id = ? AND rp.correspondance >= ?)")
                params += [_n.split(":", 1)[1], _seuil]
            else:
                # 06/12/2026 : seuil sur le percentile ajuste au niveau du club, comme la fiche
                _cond, _borne = condition_pilier_ajuste(archetype, _n, _seuil)
                _ou.append(f"EXISTS (SELECT 1 FROM fait_pilier rq WHERE {_CLE.format(t='rq')} "
                           f"AND rq.pilier = ? AND {_cond})")
                params += [_n, _borne]
        where.append("(" + " OR ".join(_ou) + ")")

    # Tri & listes et Graphiques : memes filtres, mais pas le classement de 500 lignes.
    if not VUE_TRI and not VUE_GRAPH:
        if RECHERCHE:      # 26/12/2026 : Scouting = tous les postes et toutes les saisons, la plus recente d'abord
            where, params, _ordre = [_sql_recherche(RECHERCHE)[0]], list(_pa_nom), f"{_FIN_SAISON} DESC, {SC} DESC NULLS LAST, playerId"
        page = page_courante(f"{' AND '.join(where)}|{params}")
        _une_ligne = (f" QUALIFY row_number() OVER (PARTITION BY playerId ORDER BY {_FIN_SAISON} DESC, minutes_jouees DESC) = 1"
                      if SC_COTE and not RECHERCHE else "")

        # Les statistiques portent sur TOUS les joueurs filtres, pas sur la page affichee.
        stats = requete(f"""SELECT count(*) AS n, median({SC}) AS med, max({SC}) AS max_,
                                   median(age_years) AS age_med
                            FROM (SELECT * FROM v_joueurs WHERE {' AND '.join(where)}{_une_ligne}) v_joueurs""",
                        tuple(params)).iloc[0]
        total = int(stats["n"])
        n_pages = max(1, -(-total // PAR_PAGE))   # division entière arrondie au-dessus
        page = min(page, n_pages - 1)
        st.session_state["page"] = page

        # Le classement lit EXACTEMENT les memes colonnes que la fiche : c'est de
        # cette requete que sort la ligne passee a carte_joueur quand on clique un
        # joueur. Elle dupliquait la liste a la main, et chaque colonne ajoutee a
        # CHAMPS (buts, passes decisives, score hors age...) manquait donc dans la
        # fiche ouverte depuis le classement -- le chemin le plus frequent.
        res = requete(f"""
            SELECT {CHAMPS}{_extra_select}
            FROM v_joueurs WHERE {' AND '.join(where)}{_une_ligne}
            ORDER BY {_ordre} LIMIT {PAR_PAGE} OFFSET {page * PAR_PAGE}""", tuple(_extra_params + params))

# ----------------------------------------------------------------- fiche joueur
n_ = lambda v, f="{:.1f}", d="—": (f.format(v) if pd.notna(v) else d)
_date = lambda v: pd.Timestamp(v).strftime("%d/%m/%y") if pd.notna(v) else "?"
TEAL, GRIS, AUTRE_SAISON = "#1F6F6B", "#9AA5A4", "#8C9A99"
PALIERS = {"bas": "Bas de tableau", "milieu": "Milieu de tableau", "haut": "Top du championnat"}
COULEUR_PALIER = {"bas": "#A9C9C6", "milieu": "#5F9E99", "haut": TEAL}
NIVEAU_AIDE = ("**Niveau** = score de performance du poste : 50 = joueur médian, "
               "~67 = top 10 %, déjà corrigé de la difficulté de chaque match.")
MISE_EN_PAGE = dict(height=340, margin=dict(l=50, r=10, t=40, b=50),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=11)))


def lignes_joueur(table: str, cle: tuple, ordre: str) -> pd.DataFrame:
    return requete(f"""SELECT * FROM {table}
        WHERE playerId=? AND squadId=? AND iterationId=? AND position=? AND archetype=?
        ORDER BY {ordre}""", cle)


def fin_saison(valeur) -> int:
    """'25/26' -> 2026, '2026' -> 2026 : meme regle que season_end_year de V8,
    pour classer ensemble les deux formats de saison d'Impect."""
    s = str(valeur).strip()
    if "/" in s:
        fin = s.split("/")[-1].strip()
        if fin.isdigit():
            return 2000 + int(fin) if len(fin) == 2 else int(fin)
    return int(s[:4]) if s[:4].isdigit() else 0


# --- Continuite entre saisons ------------------------------------------------
# Le graphe Adversaires ajoute les AUTRES saisons du joueur quand il y jouait
# au MEME poste, dans le MEME club et la MEME division (la courbe Evolution va
# plus loin, cf. lignes_forme_etendue plus bas).
# Pourquoi c'est comparable : db_build.py score chaque archetype contre une
# reference commune a toutes les saisons et tous les championnats, un niveau
# 55 en 24/25 vaut donc un niveau 55 en 25/26. Pourquoi ces trois conditions :
# un changement de club, de division ou de poste change le contexte (systeme,
# adversite, role) et rendrait la courbe trompeuse. Le verdict affiche reste
# celui de la saison de la fiche.
def lignes_continuite(table: str, cle: tuple, ordre: str) -> pd.DataFrame:
    """Lignes de `table` pour la saison de la fiche et les saisons continues."""
    player_id, squad_id, iteration_id, position, arch = cle
    return requete(f"""SELECT t.*, s.season AS saison, f.score_performance
        FROM {table} t
        JOIN dim_saison s USING (iterationId)
        JOIN fait_joueur_saison f USING (playerId, squadId, iterationId, position, archetype)
        WHERE t.playerId=? AND t.squadId=? AND t.position=? AND t.archetype=?
          AND s.competition = (SELECT competition FROM dim_saison WHERE iterationId=?)
        ORDER BY {ordre}""", (player_id, squad_id, position, arch, iteration_id))


def autres_saisons(lignes: pd.DataFrame, iteration: int) -> list[str]:
    s = lignes.loc[lignes["iterationId"] != iteration, "saison"].drop_duplicates()
    return sorted(s, key=fin_saison)


def historique(j, arch: str) -> pd.DataFrame:
    """Toutes les saisons du joueur a cet archetype, la plus recente en tete.
      continuite : meme poste, club et division -> dans les DEUX graphes ;
      courbe     : meme poste, autre club et/ou championnat -> courbe Evolution seule."""
    h = requete(f"""SELECT saison, club, competition, position AS poste, round({SC_H},1) AS score,
            minutes_jouees AS minutes, playerId, squadId, iterationId, position
        FROM v_joueurs WHERE playerId=? AND archetype=?""", (int(j.playerId), arch))
    h = (h.assign(fin=h["saison"].map(fin_saison))
          .sort_values(["fin", "minutes"], ascending=False).reset_index(drop=True))
    h["courante"] = ((h["iterationId"] == int(j.iterationId)) & (h["squadId"] == int(j.squadId))
                     & (h["position"] == j.position))
    h["continuite"] = ((h["squadId"] == int(j.squadId)) & (h["competition"] == j.competition)
                       & (h["position"] == j.position) & ~h["courante"])
    h["courbe"] = (h["position"] == j.position) & ~h["courante"] & ~h["continuite"]
    return h


# --- Courbe Evolution etendue (demande Alex, 15/09/2026) ----------------------
# Contrairement au graphe Adversaires, la courbe Evolution accepte aussi les
# saisons dans un AUTRE club et/ou championnat (meme poste toujours), pour
# suivre la trajectoire du joueur. Limite a afficher : le niveau est corrige de
# la difficulte de chaque match, PAS de la force du championnat (celle-ci
# n'entre dans la qualite actuelle que via la traduction au niveau JPL) -- un
# 60 en Equateur ne vaut pas un 60 en JPL.
COULEUR_AUTRE_CONTEXTE = "#C27C2C"


def lignes_forme_etendue(cle: tuple, competition: str) -> pd.DataFrame:
    """Blocs de forme de la fiche et de toutes les saisons du joueur au meme
    poste. contexte : fiche / meme (club + division) / autre."""
    player_id, squad_id, iteration_id, position, arch = cle
    b = requete("""SELECT t.*, s.season AS saison, s.competition, c.club, f.ajust_traduction
        FROM fait_forme t
        JOIN dim_saison s USING (iterationId)
        JOIN dim_club c USING (squadId)
        JOIN fait_joueur_saison f USING (playerId, squadId, iterationId, position, archetype)
        WHERE t.playerId=? AND t.position=? AND t.archetype=?""", (player_id, position, arch))
    fiche = (b["iterationId"] == iteration_id) & (b["squadId"] == squad_id)
    meme = (b["squadId"] == squad_id) & (b["competition"] == competition) & ~fiche
    b["contexte"] = ["fiche" if f else ("meme" if m else "autre") for f, m in zip(fiche, meme)]
    return b


def ouvrir_fiche(player_id, squad_id, iteration_id, position, arch) -> None:
    """Ouvre la fiche d'une autre saison. Le lien reste partageable (?fiche=...)."""
    if "comparer" in st.query_params:            # 11/12/2026 : depuis la comparaison, la fiche prend la main
        del st.query_params["comparer"]
    st.query_params["fiche"] = "~".join(
        str(v) for v in (int(player_id), int(squad_id), int(iteration_id), position, arch))
    st.rerun()


def _vrai(v) -> bool:
    return pd.notna(v) and bool(v)


def _legende_ligne(fig: go.Figure, nom: str, style: str, couleur: str) -> None:
    """Ligne de reference nommee en legende : des etiquettes posees sur les
    lignes se chevauchent des que deux valeurs sont proches."""
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=nom,
                             line=dict(dash=style, color=couleur, width=1.5)))


def _mediane(fig: go.Figure) -> None:
    fig.add_hline(y=50, line_dash="dot", line_color=GRIS, line_width=1.5)
    _legende_ligne(fig, "Médiane du poste : 50", "dot", GRIS)


def verdict_forme(d, blocs: pd.DataFrame) -> tuple[str, str]:
    """Titre colore + phrase de lecture de l'evolution recente.
    d : ligne de fait_joueur_saison ; blocs : lignes de fait_forme."""
    if pd.isna(d.progression):
        m, m2 = int(PARAMS["progression_min_minutes"]), 225      # progression_saison.AVANT_MIN
        return (":gray[**Évolution non mesurable**]",
                f"Il faut au moins {m} minutes sur ses derniers matchs **et** {m2} minutes "
                "avant pour comparer deux périodes.")
    p, c = d.progression_percentile, d.progression_credible
    nette = _vrai(d.progression_significative)
    if nette:
        titre = ":green[**:material/trending_up: En nette hausse**]" if c > 0 else ":red[**:material/trending_down: En nette baisse**]"
    elif p >= 80 and c > 0:
        titre = ":green[**↗ Plutôt en hausse**]"
    elif p <= 20 and c < 0:
        titre = ":orange[**↘ Plutôt en baisse**]"
    else:
        titre = ":gray[**→ Stable**]"
    recents = blocs[blocs["bloc"] <= 1]
    periode = (f", du {_date(recents['date_debut'].min())} au {_date(recents['date_fin'].max())}"
               if not recents.empty else "")
    _fi = d.get("progression_fiabilite")         # 26/12/2026 : selon les minutes (base ancienne : 25 % fixe)
    hasard = round(100 * (1 - (_fi if pd.notna(_fi) else PARAMS["progression_fiabilite"])))
    phrase = (f"Sur ses **{d.matchs_recent:.0f} derniers matchs** ({d.minutes_recent:.0f} min{periode}), "
              f"niveau **{d.perf_recent:.0f}**, contre **{d.perf_avant:.0f}** sur ses "
              f"{d.matchs_avant:.0f} matchs précédents ({d.minutes_avant:.0f} min). "
              f"Écart mesuré : **{d.progression:+.0f}**. Sur si peu de matchs, environ {hasard} % "
              f"d'un tel écart relève du hasard : la progression réelle est estimée à "
              f"**{c:+.1f} pt**")
    phrase += (", un écart qui dépasse nettement ce que produit le hasard." if nette else ".")
    phrase += f" Évolution plus favorable que **{p:.0f} %** des joueurs du poste."
    return titre, phrase


def graphe_forme(blocs: pd.DataFrame) -> go.Figure:
    """Niveau par blocs de ~5 matchs. `blocs` : lignes_forme_etendue (colonne contexte).
    Une courbe par saison ET par club, jamais reliees : l'intersaison ou un
    transfert n'est pas une continuite de forme. Couleur selon le contexte :
    saison de la fiche (vert), meme club + division (gris), autre club et/ou
    championnat (orange pointille, club indique)."""
    style = {"fiche": (TEAL, "solid", "circle", 3),
             "meme": (AUTRE_SAISON, "solid", "diamond", 2),
             "autre": (COULEUR_AUTRE_CONTEXTE, "dot", "circle-open", 2)}
    groupe = ["iterationId", "squadId"]
    b = (blocs.assign(fin=blocs["saison"].map(fin_saison),
                      _debut=blocs.groupby(groupe)["date_debut"].transform("min"))
              .sort_values(["fin", "_debut", "bloc"], ascending=[True, True, False])
              .reset_index(drop=True))
    b["x"] = range(len(b))
    plusieurs = b.groupby(groupe).ngroups > 1
    fig = go.Figure()
    ticks = []
    for _, g in b.groupby(groupe, sort=False):
        contexte = g["contexte"].iloc[0]
        courante = contexte == "fiche"
        couleur, trait, symbole, epaisseur = style[contexte]
        saison, club = g["saison"].iloc[0], g["club"].iloc[0]
        club_court = club if len(club) <= 18 else club[:17] + "…"
        libelle = f"{saison} · {club_court}" if contexte == "autre" else saison
        debut, fin = g["date_debut"].map(_date).tolist(), g["date_fin"].map(_date).tolist()
        ticks += [f"{a}<br>→ {z}" for a, z in zip(debut, fin)]
        fig.add_trace(go.Scatter(
            x=g["x"], y=g["performance"], mode="lines+markers+text", showlegend=False,
            text=g["performance"].round(0).astype(int), textposition="top center",
            textfont=dict(color=couleur),
            line=dict(color=couleur, width=epaisseur, dash=trait),
            marker=dict(size=9 if courante else 8, color=couleur, symbol=symbole,
                        line=dict(color=couleur, width=2)),
            customdata=[(f"{saison} · {club} ({g['competition'].iloc[0]})", a, z, m, mi)
                        for a, z, m, mi in zip(debut, fin, g["matchs"], g["minutes"])],
            hovertemplate="%{customdata[0]}<br>Du %{customdata[1]} au %{customdata[2]}<br>"
                          "%{customdata[3]:.0f} matchs · %{customdata[4]:.0f} min<br>"
                          "Niveau <b>%{y:.0f}</b><extra></extra>"))
        # Reference = moyenne (ponderee en minutes) de SES blocs, pas le score de
        # saison : un bloc de ~5 matchs est calcule avec une confiance plus
        # faible, donc tire vers la mediane. Mesure du 15/09/2026 sur toute la
        # base : a 70 de niveau de saison, les blocs sont en moyenne 11 points
        # plus bas ; a 20, 4 points plus hauts. Comparer les points au score de
        # saison ferait croire que tout bon joueur sous-performe en permanence.
        niveau = (g["performance"] * g["minutes"]).sum() / g["minutes"].sum()
        fig.add_trace(go.Scatter(
            x=[g["x"].min() - 0.4, g["x"].max() + 0.4], y=[niveau, niveau], mode="lines",
            hoverinfo="skip", line=dict(dash="dash", color=couleur, width=1.5),
            name=(f"Moyenne des blocs {libelle}"
                  + (" (cette fiche)" if courante and plusieurs else "") + f" : {niveau:.0f}")))
        if plusieurs:
            if g["x"].min() > 0:
                fig.add_vline(x=g["x"].min() - 0.5, line_color=GRIS, line_width=1)
            fig.add_annotation(x=(g["x"].min() + g["x"].max()) / 2, y=0.99, yref="paper",
                               yanchor="top", showarrow=False,
                               text=f"<b>{saison}</b>" + (f"<br>{club_court}" if contexte == "autre" else ""),
                               font=dict(color=couleur, size=12 if contexte != "autre" else 11))
        recents = g[g["bloc"] <= 1]
        if courante and not recents.empty:
            fig.add_vrect(x0=recents["x"].min() - 0.5, x1=recents["x"].max() + 0.5,
                          fillcolor=TEAL, opacity=0.08, line_width=0,
                          annotation_text="~10 derniers matchs",
                          annotation_position="bottom left" if plusieurs else "top left")
    _mediane(fig)
    valeurs = b["performance"].tolist() + [50]
    if len(b) > 8:
        # Au-dela de 8 blocs, "debut -> fin" deborde sous l'axe : date de debut
        # seule (l'annee se lit dans l'etiquette de saison, la periode au survol).
        ticks = [t.split("<br>")[0] for t in ticks]
    fig.update_layout(**MISE_EN_PAGE,
                      xaxis=dict(tickvals=b["x"].tolist(), ticktext=ticks, zeroline=False,
                                 tickfont=dict(size=10 if len(b) > 8 else 12)),
                      yaxis=dict(title="Niveau", range=[max(0, min(valeurs) - 12), max(valeurs) + 14]))
    return fig


# 26/12/2026 (Alex) : regularite, petite information sous « contre les gros ». Ecart-type du niveau entre ses blocs
# de ~5 matchs (fait_forme), compare aux joueurs qui ont autant de blocs (quartiles mesures le 26/12/2026, 68 163 fiches).
# Mesure aussi : ne se repete pas d'une saison a l'autre (r = -0,03) -> decrit SA SAISON, jamais le joueur.
REGULARITE_QUARTILES = {3: (5.0, 11.1), 4: (5.8, 10.9), 5: (6.3, 10.8), 6: (6.6, 11.0), 7: (7.2, 11.6), 8: (7.6, 12.5)}


def regularite(cle: tuple) -> tuple[str, float, float] | None:
    """('reguliere' | 'irreguliere' | 'normale', pire bloc, meilleur bloc) ; None sous 3 blocs."""
    b = requete("""SELECT performance FROM fait_forme WHERE playerId=? AND squadId=? AND iterationId=? AND position=?
        AND archetype=? AND performance IS NOT NULL""", tuple(cle))["performance"]
    if len(b) < 3:
        return None
    bas, haut = REGULARITE_QUARTILES[min(len(b), 8)]
    e = float(b.std())
    return ("reguliere" if e <= bas else "irreguliere" if e >= haut else "normale"), float(b.min()), float(b.max())


def texte_regularite(cle: tuple) -> str | None:
    r = regularite(cle)
    if r is None:
        return None
    mot = {"reguliere": "**saison régulière**", "irreguliere": "**saison irrégulière**", "normale": "**dans la moyenne**"}[r[0]]
    return f"{tr(mot)} {tr('(niveau par blocs de 5 matchs : de {a} à {b})').format(a=f'{r[1]:.0f}', b=f'{r[2]:.0f}')}"


# 28/12/2026 (Alex) : « gros matchs » neutre par defaut. L'ancienne regle (quart du haut / du bas de l'ecart) etiquetait
# 50 % des fiches alors que l'ecart est presque du hasard (fiabilite 0,08 ; r = 0,03 d'une saison a l'autre, 92 440 fiches,
# ../Etude_Gros_Matchs). Etiquette seulement si l'ecart match par match depasse la marge du hasard (z >= 1,65), avec au
# moins 5 gros matchs et 5 autres, et si le top est bien son pire (ou son meilleur) palier : environ 8 % des fiches.
GROS_MATCHS_Z, GROS_MATCHS_MIN, GROS_MATCHS_MOYENNE = 1.65, 5, -1.2


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def _gros_matchs_z(pid: int, sq: int, it: int, position: str, arch: str) -> float | None:
    """Ecart de niveau (matchs contre le top - autres matchs) divise par sa marge d'erreur ; None si trop peu de matchs."""
    if not MATCHS_F:
        return None
    import duckdb
    m = duckdb.execute("""SELECT matchId, position, any_value(palier) AS palier, avg(niveau) AS niveau
        FROM read_parquet(?, union_by_name=true) WHERE playerId = ? AND squadId = ? AND iterationId = ? AND archetype = ?
          AND minutes >= 45 AND palier IS NOT NULL AND niveau IS NOT NULL GROUP BY 1, 2""",
                       [[str(f) for f in MATCHS_F], pid, sq, it, arch]).df()
    au_poste = m[m["position"].isin(HEATMAP_POSTES_FICHE.get(position, (position,)))]
    m = (au_poste if len(au_poste) else m).groupby("matchId").agg(palier=("palier", "first"), niveau=("niveau", "mean"))
    top, autres_ = m.loc[m["palier"] == "haut", "niveau"], m.loc[m["palier"] != "haut", "niveau"]
    if min(len(top), len(autres_)) < GROS_MATCHS_MIN:
        return None
    marge = float(np.sqrt(top.var() / len(top) + autres_.var() / len(autres_)))
    return (float(top.mean() - autres_.mean()) - GROS_MATCHS_MOYENNE) / marge if marge > 0 else None


def sens_gros_matchs(cle: tuple, ecart, paliers: pd.DataFrame) -> str:
    """'eleve', 'moins' ou 'neutre' (par defaut)."""
    p = paliers.set_index("palier")["performance"]
    if pd.isna(ecart) or not {"bas", "milieu", "haut"} <= set(p.dropna().index):
        return "neutre"
    z = _gros_matchs_z(int(cle[0]), int(cle[1]), int(cle[2]), str(cle[3]), str(cle[4]))
    if z is None:
        return "neutre"
    if z >= GROS_MATCHS_Z and ecart > 0 and p["haut"] > max(p["bas"], p["milieu"]):
        return "eleve"
    if z <= -GROS_MATCHS_Z and ecart < 0 and p["haut"] < min(p["bas"], p["milieu"]):
        return "moins"
    return "neutre"


def verdict_adversaire(d, paliers: pd.DataFrame, cle: tuple) -> tuple[str, str]:
    """Titre colore + phrase de lecture du niveau selon l'adversaire."""
    haut = paliers[paliers["palier"] == "haut"]
    if haut.empty or pd.isna(d.adv_ecart_haut):
        m = int(PARAMS["adv_min_minutes"])
        return (":gray[**Pas assez de matchs pour comparer**]",
                f"Il faut au moins {m} minutes (~{m // 90} matchs pleins) contre le top du "
                "championnat **et** contre les autres adversaires.")
    h, e = haut.iloc[0], d.adv_ecart_haut
    titre, lecture = {
        "eleve": (":green[**:material/arrow_upward: Élève son niveau contre les gros, cette saison**]",
                  "écart net, mais il ne se répète en général pas la saison suivante."),
        "moins": (":orange[**:material/arrow_downward: Moins bon contre les gros, cette saison**]",
                  "écart net, mais il ne se répète en général pas la saison suivante."),
        "neutre": (":gray[**= Neutre face aux grosses équipes**]",
                   "écart trop incertain pour en tirer une conclusion."),
    }[sens_gros_matchs(cle, e, paliers)]
    p = paliers.set_index("palier")
    detail = [(f"**{p.loc[k, 'performance']:.0f}** contre le {nom.lower()} "
               f"({p.loc[k, 'matchs']:.0f} matchs{', peu fiable' if p.loc[k, 'matchs'] < 5 else ''})")
              if k in p.index else f"trop peu de matchs contre le {nom.lower()}"
              for k, nom in PALIERS.items()]
    phrase = ("Niveau " + ", ".join(detail) + ". "
              f"Face au top, il est à **{e:+.0f}** de son niveau contre les autres adversaires "
              f"({h.performance - e:.0f}) : {tr(lecture)} Dans l'absolu, face au top, il fait mieux que **{h.percentile:.0f} %** "
              "des joueurs du poste.")
    return titre, phrase


def graphe_adversaire(paliers: pd.DataFrame, iteration: int, niveau_saison: float) -> go.Figure:
    """Niveau par palier d'adversaire. `paliers` : lignes_continuite('fait_adversaire').
    Une serie de barres par saison, la saison de la fiche en couleur, les
    saisons continues en gris hache."""
    saisons_ = (paliers[["iterationId", "saison"]].drop_duplicates()
                .assign(fin=lambda s: s["saison"].map(fin_saison)).sort_values("fin"))
    plusieurs = len(saisons_) > 1
    fig = go.Figure()
    hauteurs = [niveau_saison, 50]
    for it, saison in zip(saisons_["iterationId"], saisons_["saison"]):
        p = paliers[paliers["iterationId"] == it].set_index("palier")
        courante = it == iteration
        ok = [k in p.index for k in PALIERS]
        perf = [float(p.loc[k, "performance"]) if o else (0.0 if courante else None)
                for k, o in zip(PALIERS, ok)]
        if courante:
            couleurs = [(TEAL if plusieurs else COULEUR_PALIER[k]) if o else "#E3E7E6"
                        for k, o in zip(PALIERS, ok)]
        else:
            couleurs = AUTRE_SAISON
        hauteurs += [v for v in perf if v]
        fig.add_trace(go.Bar(
            x=list(PALIERS.values()), y=perf, marker_color=couleurs,
            marker_pattern_shape="" if courante else "/",
            name=f"{saison} (cette fiche)" if courante else f"{saison} · même club, même division",
            showlegend=plusieurs,
            text=[f"<b>{p.loc[k, 'performance']:.0f}</b><br>{p.loc[k, 'matchs']:.0f} matchs" if o
                  else ("trop peu<br>de matchs" if courante else "") for k, o in zip(PALIERS, ok)],
            textposition="outside", cliponaxis=False, textfont=dict(size=10 if plusieurs else 12),
            customdata=[(saison, p.loc[k, "minutes"], p.loc[k, "percentile"]) if o else (saison, 0, 0)
                        for k, o in zip(PALIERS, ok)],
            hovertemplate="Saison %{customdata[0]} · %{x}<br>%{customdata[1]:.0f} min<br>"
                          "Niveau <b>%{y:.0f}</b> (mieux que %{customdata[2]:.0f} % du poste)"
                          "<extra></extra>"))
    # Reference = moyenne (ponderee en minutes) des paliers de la saison de la
    # fiche, pas son score de saison : meme biais que les blocs de forme (moins
    # de matchs par palier -> tire vers la mediane ; mesure du 15/09/2026 : -10
    # points a 70 de niveau de saison, +4 a 20).
    courante = paliers[paliers["iterationId"] == iteration]
    if not courante.empty:
        moyenne = (courante["performance"] * courante["minutes"]).sum() / courante["minutes"].sum()
        fig.add_hline(y=moyenne, line_dash="dash", line_color=TEAL, line_width=1.5)
        _legende_ligne(fig, f"Moyenne de ses paliers {courante['saison'].iloc[0]} : {moyenne:.0f}",
                       "dash", TEAL)
    _mediane(fig)
    fig.update_layout(**MISE_EN_PAGE, barmode="group",
                      yaxis=dict(title="Niveau", range=[0, max(hauteurs) + 20]))
    return fig


def _texte_continuite(autres: list[str], saison_fiche: str, forme: str) -> str:
    return (f"  \n**En gris : saison{'s' if len(autres) > 1 else ''} {', '.join(autres)}**, "
            f"où il jouait aussi à ce poste, dans ce club et cette division. Même échelle de niveau "
            f"(référence commune à toutes les saisons), donc directement comparable. {forme}"
            f"Le verdict ci-dessus ne porte que sur la saison {saison_fiche}.")


def _texte_autre_contexte(tous: pd.DataFrame, d, saison_fiche: str) -> str:
    """Mise en garde pour les saisons ajoutees dans un autre club et/ou championnat."""
    autres = (tous[tous["contexte"] == "autre"].drop_duplicates(["iterationId", "squadId"])
              .assign(fin=lambda x: x["saison"].map(fin_saison)).sort_values("fin"))
    if autres.empty:
        return ""
    liste = ", ".join(f"{r.saison} à {r.club} ({r.competition})" for r in autres.itertuples())
    reperes = ", ".join(f"{r.ajust_traduction:+.1f} en {r.saison} à {r.club}" for r in autres.itertuples())
    return (f"  \n**En orange : {liste}**, au même poste mais dans un autre club et/ou un autre "
            "championnat. :material/warning: Le niveau y est corrigé de la difficulté de chaque match, **pas de la "
            "force du championnat** : un même chiffre ne vaut pas la même chose dans deux ligues de "
            "force différente. Repère, la traduction au niveau JPL de sa qualité actuelle (force du "
            f"club et du championnat) : {d.ajust_traduction:+.1f} en {saison_fiche} ici, {reperes}. Les courbes ne "
            "sont jamais reliées d'un club ou d'une saison à l'autre.")


# ================================================================= fiche visuelle (20/12/2026, Alex)
# Camembert des piliers, bandes de distribution, evolution cliquable : fiche_visuelle.py dessine, ici on
# prepare les donnees. Reperes et matchs : reperes_distribution.py et matchs_saison.py (parquets de data/).
REPERES_F = _DATA / "reperes_distribution.parquet"
MATCHS_F = [f for f in (_DATA / "matchs_joueurs_passe.parquet", _DATA / "matchs_joueurs_cours.parquet") if f.exists()]
CALENDRIER_F, FEUILLES_F = _DATA / "matchs_calendrier.parquet", _DATA / "matchs_feuille.parquet"


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def titularisations(pid: int, sq: int, it: int) -> dict:
    """22/12/2026 : {'T': titularisations, 'E': entrees en jeu} du joueur pour ce club et cette saison.
    DuckDB direct (pas requete() : sa reecriture SQL ne vise que la base)."""
    # 22/12/2026 : + style_titulaires.parquet (fiches de match de toutes les ligues, Style_Equipes) ;
    # matchs_feuille ne couvrait que 4 competitions de la saison en cours. Un match compte une seule fois.
    sources = [str(f) for f in (FEUILLES_F, _DATA / "style_titulaires.parquet") if f.exists()]
    if not sources or not CALENDRIER_F.exists():
        return {}
    import duckdb
    d = duckdb.execute("""SELECT statut, COUNT(DISTINCT matchId) AS n FROM (
            SELECT f.matchId, f.statut::VARCHAR AS statut FROM read_parquet(?, union_by_name=true) f
            WHERE f.playerId = ? AND f.squadId = ? AND f.statut::VARCHAR IN ('T', 'E')) x
        WHERE matchId IN (SELECT matchId FROM read_parquet(?) WHERE iterationId = ?)
        GROUP BY 1""", [sources, pid, sq, str(CALENDRIER_F), it]).df()
    return dict(zip(d["statut"], d["n"].astype(int)))


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def titularisations_poste(pid: int, sq: int, it: int, position: str) -> dict:
    """23/12/2026 (Alex) : comme titularisations(), mais seulement sur les matchs joues AU POSTE de la fiche
    (les minutes de la fiche sont celles du poste). Postes voisins regroupes : « WINGER_ATTACKING_MIDFIELD »
    couvre LEFT/RIGHT_WINGER et ATTACKING_MIDFIELD. Source des matchs par poste : matchs_joueurs_*.parquet."""
    sources = [str(f) for f in (FEUILLES_F, _DATA / "style_titulaires.parquet") if f.exists()]
    if not sources or not MATCHS_F:
        return titularisations(pid, sq, it)
    import duckdb
    # 23/12/2026 (cas Anzai) : postes de base de la fiche, pas « tout ailier » : gauche seul, droit seul,
    # ou gauche + droit pour la fiche regroupee -- comme les minutes de la fiche.
    bases = list(HEATMAP_POSTES_FICHE.get(position, (position,)))
    d = duckdb.execute("""SELECT statut, COUNT(DISTINCT matchId) AS n FROM (
            SELECT f.matchId, f.statut::VARCHAR AS statut FROM read_parquet(?, union_by_name=true) f
            WHERE f.playerId = ? AND f.squadId = ? AND f.statut::VARCHAR IN ('T', 'E')) x
        WHERE matchId IN (SELECT matchId FROM read_parquet(?, union_by_name=true)
                          WHERE playerId = ? AND squadId = ? AND iterationId = ?
                            AND list_contains(?, position))
        GROUP BY 1""", [sources, pid, sq, [str(f) for f in MATCHS_F], pid, sq, it, bases]).df()
    if d.empty and position in HEATMAP_REPLI_POSTE:      # fiche 10 tiree des matchs de milieu central
        return titularisations_poste(pid, sq, it, HEATMAP_REPLI_POSTE[position])
    return dict(zip(d["statut"], d["n"].astype(int)))
JEU_SAISONS = {"25/26": "passe", "2025": "passe", "26/27": "cours", "2026": "cours"}   # SETS de Pivot_Aerien_Nine
POSTES_COURTS = {"GOALKEEPER": "Gardien", "CENTRAL_DEFENDER": "Défenseur central", "LEFT_WINGBACK_DEFENDER": "Latéral gauche",
                 "RIGHT_WINGBACK_DEFENDER": "Latéral droit", "DEFENSE_MIDFIELD": "Milieu défensif",
                 "CENTRAL_MIDFIELD": "Milieu central", "DEFENSE_CENTRAL_MIDFIELD": "Milieu central",
                 "ATTACKING_MIDFIELD": "Meneur", "LEFT_WINGER": "Ailier gauche", "RIGHT_WINGER": "Ailier droit",
                 "CENTER_FORWARD": "Avant-centre"}


PRESENTATION_DEFAUT = "Nouvelle"      # "Classique" pour revenir a l'ancienne fiche a l'ouverture


def fiche_nouvelle() -> bool:
    """Presentation « Nouvelle » de la fiche complete (onglets, moins de texte)."""
    return FV is not None and st.session_state.get("pref_fiche", PRESENTATION_DEFAUT) == "Nouvelle"


def choix_presentation(cle_w: str) -> None:
    if FV is None:
        return
    k = f"pres_{cle_w}"
    st.session_state[k] = st.session_state.get("pref_fiche", PRESENTATION_DEFAUT)

    def memoriser():
        st.session_state["pref_fiche"] = st.session_state.get(k) or PRESENTATION_DEFAUT

    st.segmented_control("Présentation", ["Classique", "Nouvelle"], key=k, on_change=memoriser,
                         label_visibility="collapsed", width="content",
                         help="Nouvelle : fiche par onglets, piliers en camembert, moins de texte, "
                              "chaque chiffre situé parmi les joueurs du poste.")


def piliers_camembert(defaut: bool = False) -> bool:
    return FV is not None and st.session_state.get("pref_piliers", "Camembert" if defaut else "Barres") == "Camembert"


def choix_vue_piliers(cle_w: str, defaut: bool = False) -> bool:
    """Bascule Barres / Camembert, la meme partout dans l'app. Renvoie True pour le camembert."""
    if FV is None:
        return False
    k = f"vuep_{cle_w}"
    st.session_state[k] = "Camembert" if piliers_camembert(defaut) else "Barres"

    def memoriser():
        st.session_state["pref_piliers"] = st.session_state.get(k) or "Barres"

    st.segmented_control("Piliers", ["Barres", "Camembert"], key=k, on_change=memoriser,
                         label_visibility="collapsed", width="content",
                         format_func=lambda x: {"Barres": ":material/bar_chart: ", "Camembert": ":material/donut_large: "}[x] + tr(x))
    return piliers_camembert(defaut)


@st.cache_resource(show_spinner=False)
def _reperes(_mtime: float) -> dict:
    d = pd.read_parquet(REPERES_F)
    q = d[[f"q{i}" for i in range(101)]].to_numpy(float)
    return {(s, g, m): q[i] for i, (s, g, m) in enumerate(zip(d["source"], d["groupe"], d["mesure"]))}


def repere(source: str, groupe, mesure: str):
    """101 quantiles de la population de comparaison, ou None."""
    if not REPERES_F.exists():
        return None
    return _reperes(REPERES_F.stat().st_mtime).get((source, str(groupe), mesure))


def _refs_rcsc(arch: str) -> pd.DataFrame:
    """Joueurs du RCSC a ce poste cette saison : triangles noirs sous les courbes."""
    return requete(f"""SELECT playerId, squadId, iterationId, position, nom FROM v_joueurs
        WHERE squadId=374 AND archetype=? AND {FIN_SAISON_SQL} =
              (SELECT max({FIN_SAISON_SQL}) FROM v_joueurs WHERE squadId=374)
        QUALIFY row_number() OVER (PARTITION BY playerId ORDER BY minutes_jouees DESC) = 1""", (arch,))


def _refs_metriques(arch: str) -> dict:
    """metrique -> [(nom, valeur)] des joueurs du RCSC a ce poste."""
    r = _refs_rcsc(arch)
    if r.empty:
        return {}
    v = requete("""SELECT playerId, iterationId, position, metrique, valeur_brute FROM fait_metrique
        WHERE squadId=374 AND iterationId=? AND archetype=?""", (int(r["iterationId"].iloc[0]), arch))
    v = v.merge(r, on=["playerId", "iterationId", "position"])
    return {m: list(zip(g["playerId"], g["nom"], g["valeur_brute"])) for m, g in v.groupby("metrique")}


# 25/12/2026 (Alex) : composition des scores Impect (clic sur la metrique). Donnees privees decomposition_*.parquet, construites
# par decomposition_scores.py ; AFFICHAGE SEUL, n'entre pas dans la note.
DECOMP_F, DECOMP_REP_F = _DATA / "decomposition_scores.parquet", _DATA / "decomposition_reperes.parquet"
_CORRIGES = {f"{x}_PASS_SCORE_CORR": f"{x}_PASS_SCORE" for x in ("LOW", "DIAGONAL", "CHIPPED")}
_AILES, _AXES = ["LEFT_WINGER", "RIGHT_WINGER"], ["ATTACKING_MIDFIELD", "CENTER_FORWARD"]
_POSTES_IMPECT = {"DEFENSE_CENTRAL_MIDFIELD": ["DEFENSE_MIDFIELD", "CENTRAL_MIDFIELD"], "LEFT_RIGHT_WINGER": _AILES,
                  "LEFT_RIGHT_WINGBACK_DEFENDER": ["LEFT_WINGBACK_DEFENDER", "RIGHT_WINGBACK_DEFENDER"],
                  "ATTACKING_MIDFIELD_CENTER_FORWARD": _AXES, "WINGER_ATTACKING_MIDFIELD": _AILES + _AXES[:1],
                  "ATTACKING_MIDFIELD_AS_WG": _AXES[:1], "LEFT_WINGER_AS_TEN": _AILES[:1], "RIGHT_WINGER_AS_TEN": _AILES[1:],
                  "SPECIALE_WG": _AILES + _AXES}


@st.cache_resource(show_spinner=False)
def _decomp_reperes(_mtime: float) -> dict:
    return {k: g for k, g in pd.read_parquet(DECOMP_REP_F).groupby(["archetype", "score"])}


def decompositions(cle: tuple, arch: str, metriques) -> dict:
    """metrique -> composition du score Impect de la saison (fiche_visuelle.decomposer). Vide si donnees absentes."""
    if FV is None or not hasattr(FV, "decomposer") or not (DECOMP_F.exists() and DECOMP_REP_F.exists()):
        return {}
    try:
        rep = _decomp_reperes(DECOMP_REP_F.stat().st_mtime)
        utiles = {m: rep[(arch, _CORRIGES.get(m, m))] for m in metriques if (arch, _CORRIGES.get(m, m)) in rep}
        if not utiles:
            return {}
        v = requete("SELECT * FROM read_parquet(?) WHERE playerId=? AND squadId=? AND iterationId=?",
                    (str(DECOMP_F), int(cle[0]), int(cle[1]), int(cle[2])))
        v = v[v["position"].isin(_POSTES_IMPECT.get(str(cle[3]), [str(cle[3])]))]
        d = {m: FV.decomposer(v, r, anglais()) for m, r in utiles.items()}
        return {m: x for m, x in d.items() if x}
    except Exception:                                           # noqa: BLE001 -- la fiche reste lisible sans ce detail
        return {}


def mesures_piliers(cle: tuple, arch: str) -> dict:
    """pilier (nom technique) -> ses metriques, pretes pour fiche_visuelle.bande."""
    from statistics import NormalDist
    phi = NormalDist().cdf
    met = requete("""SELECT metrique, pilier, valeur_brute, z, poids_dans_pilier, plus_haut_est_mieux
        FROM fait_metrique WHERE playerId=? AND squadId=? AND iterationId=? AND position=? AND archetype=?
        ORDER BY poids_dans_pilier DESC""", cle)
    refs, out, dec = _refs_metriques(arch), {}, decompositions(cle, arch, met["metrique"].unique())
    for p, g in met.groupby("pilier", sort=False):
        tot = g["poids_dans_pilier"].sum() or 1
        out[p] = [dict(libelle=r.metrique if anglais() else _LIB_METRIQUES.get(r.metrique, r.metrique),
                       valeur=r.valeur_brute, pct=round(phi(r.z) * 100) if pd.notna(r.z) else None,
                       q=repere("metrique", arch, r.metrique), inverse=not r.plus_haut_est_mieux,
                       aide=f"{r.poids_dans_pilier / tot * 100:.0f} % " + tr("du pilier") + ". "
                            + tr("Plus haut = mieux." if r.plus_haut_est_mieux else "Plus bas = mieux : l'échelle est retournée, "
                                 "la droite reste le bon côté."),
                       reperes=[(n, v) for pid, n, v in refs.get(r.metrique, []) if int(pid) != cle[0]],
                       dec=dec.get(r.metrique))
                  for r in g.itertuples() if pd.notna(r.valeur_brute)]
    return out


def _html_contexte_positionnement(ctx) -> dict:
    """Fiche de la defense de l'equipe, pour le panneau « positionnement » du camembert (20/12/2026). Meme contenu que
    fiche_contexte_positionnement, en HTML : le camembert ne peut pas afficher de widgets Streamlit."""
    if ctx is None:
        return {}
    en, e = anglais(), html.escape

    def rang(v) -> str:
        v = int(v)
        if not en:
            return f"{v}re" if v == 1 else f"{v}e"
        return f"{v}{'th' if 10 <= v % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(v % 10, 'th')}"

    fleche, sens = {"haut": ("↑", "la tire vers le haut"), "bas": ("↓", "la tire vers le bas")}.get(ctx["sens"], ("→", "neutre"))
    plus = [f"{tr(lib)} ({ctx[c]:.0f})" for c, lib in _LIB_CTX if pd.notna(ctx[c]) and ctx[c] >= 60]
    moins = [f"{tr(lib)} ({ctx[c]:.0f})" for c, lib in _LIB_CTX if pd.notna(ctx[c]) and ctx[c] <= 40]
    t = (f"<p>{FEUX_DEFENSE.get(ctx['defense'], '')} <b>{e(tr('Défense de l’équipe'))} : {e(tr(ctx['defense']))}</b><br>"
         f"{e(tr('Menace concédée'))} {rang(ctx['rg_menace'])} · {e(tr('entrées dans la surface'))} {rang(ctx['rg_surface'])} · "
         f"{e(tr('xG concédés'))} {rang(ctx['rg_xg'])} ({int(ctx['n_clubs'])} {e(tr('clubs'))}, {int(ctx['matchs'])} {e(tr('matchs'))})</p>"
         f"<p>{fleche} <b>{e(tr('Effet du collectif sur la note de positionnement défensif'))} : {e(tr(sens))} "
         f"({int(round(ctx['effet'])):+d})</b>")
    t += "".join(f"<br>{s} {e(' · '.join(x))}" for s, x in (("+", plus), ("−", moins)) if x) + "</p>"
    t += f"<p><i>{e(str(ctx['phrase_en'] if en else ctx['phrase_fr']))}</i></p>"
    if bool(ctx["peu_donnees"]):
        t += f"<p>⚠️ {e(tr('Peu de données : moins de 10 matchs, à lire avec prudence.'))}</p>"
    aide = tr("Feu : ce que l'équipe concède par match, comparé à son championnat (1re = concède le moins). "
              "Flèche : note moyenne des coéquipiers comparée à 50, réduite quand il y a peu de matchs. "
              "➕ ➖ : centile moyen des CB, FB et SIX du club (100 = bon pour la note).").replace("➕ ➖", "+ −")
    return {"positionnement": f'<div class="ctx">{t}<p class="sous">{e(aide)}</p></div>'}


# 21/12/2026 : qualite de frappe estimee (qualite_frappe.py -> data/qualite_frappe.parquet), AFFICHAGE SEUL dans le zoom
# finition. Ecart xG post-tir - xG de toute la carriere connue, retreci vers la moyenne selon le nombre de tirs
# (Etude_Finition_Attaquants/08-09 : sur une saison, cet ecart est presque entierement du hasard).
@st.cache_resource(show_spinner=False)
def _qualite_frappe() -> pd.DataFrame:
    f = _DATA / "qualite_frappe.parquet"
    return pd.read_parquet(f).set_index("playerId") if f.exists() else pd.DataFrame()


def _html_qualite_frappe(player_id) -> dict:
    q, e = _qualite_frappe(), html.escape
    if q.empty or player_id not in q.index:
        return {}
    r = q.loc[player_id]
    if r["tirs"] < 20:
        return {"finition": f'<div class="ctx"><p><b>{e(tr("Qualité de frappe estimée"))}</b> : '
                            f'{e(tr("trop peu de tirs pour l’estimer"))} ({r["tirs"]:.0f})</p></div>'}
    f = r["fiabilite"]
    niveau = tr("faible") if f < 0.2 else tr("moyenne") if f < 0.4 else tr("correcte")
    b = r["buts_saison"]
    sens = tr("au-dessus de la moyenne") if b > 0.05 else tr("en dessous de la moyenne") if b < -0.05 else tr("dans la moyenne")
    t = (f'<p><b>{e(tr("Qualité de frappe estimée"))} ({e(tr("hors note"))}) : {b:+.1f} {e(tr("buts par saison"))}</b> · '
         f'{e(sens)}<br>{e(tr("Écart xG post-tir − xG sur sa carrière connue"))} : {r["ecart_brut"]:+.3f} {e(tr("par tir"))} '
         f'({r["tirs"]:.0f} {e(tr("tirs hors penalty"))}, {int(r["saisons"])} {e(tr("saisons"))}) · '
         f'{e(tr("fiabilité"))} {e(niveau)} ({f:.0%})</p>')
    if not anglais():                                   # virgule decimale en francais
        t = t.replace(f"{b:+.1f}", f"{b:+.1f}".replace(".", ",")).replace(f"{r['ecart_brut']:+.3f}", f"{r['ecart_brut']:+.3f}".replace(".", ","))
    aide = tr("Le joueur cadre-t-il mieux que ses occasions ne le laissent prévoir ? Sur une saison, cet écart est "
              "surtout du hasard : la valeur est ramenée vers la moyenne selon le nombre de tirs (la moitié est retenue "
              "à partir d’environ 600 tirs). N’entre pas dans la note.")
    return {"finition": f'<div class="ctx">{t}<p class="sous">{e(aide)}</p></div>'}


# 29/12/2026 (Alex) : le score est un modele de volume ; ce commentaire dit si le joueur obtient sa note avec beaucoup
# d'actions ou avec des actions bien faites (lecture_volume_qualite.py, KPI de fait_kpi_theme). AFFICHAGE SEUL.
@st.cache_resource(show_spinner=False, ttl=21600)
def _ref_volume_qualite(arch: str) -> dict:
    """Repartition chez les joueurs du poste, toutes ligues et saisons de la base, 900 minutes et plus."""
    kpi = ", ".join(LVQ.colonnes())
    return LVQ.reference(requete(
        f"SELECT minutes_kpi, {kpi} FROM fait_kpi_theme WHERE minutes_kpi >= 900 "
        "AND position IN (SELECT DISTINCT position FROM v_joueurs WHERE archetype = ?)", (arch,), memoire=False))


def lecture_volume_qualite(cle: tuple, arch: str) -> dict:
    """pilier -> lecture (phrase, detail, fiabilite, centiles) ; vide si la base n'a pas les KPI."""
    if LVQ is None:
        return {}
    met = requete("""SELECT pilier, metrique, z FROM fait_metrique WHERE playerId=? AND squadId=? AND iterationId=? AND position=? AND archetype=?
        AND z IS NOT NULL ORDER BY poids_dans_pilier DESC""", tuple(cle))      # positionnement, dernier tiers, gardiens
    from statistics import NormalDist
    lu = LVQ.lire_metriques({p: [(r.metrique, 100 * NormalDist().cdf(r.z)) for r in g.itertuples()] for p, g in met.groupby("pilier", sort=False)}, arch, anglais())
    if arch == "GK" or not kpi_theme_dispo() or not set(LVQ.colonnes()) <= _colonnes("fait_kpi_theme"):
        return lu
    d = requete("SELECT * FROM fait_kpi_theme WHERE playerId=? AND squadId=? AND iterationId=? AND position=?",
                (*cle[:3], str(cle[3]).split("_AS_")[0]))      # carte « ailier vu en 10 » : KPI rangés sous le vrai poste
    if d.empty:
        return lu
    pil = requete("""SELECT pilier FROM fait_pilier
        WHERE playerId=? AND squadId=? AND iterationId=? AND position=? AND archetype=? ORDER BY poids DESC""", tuple(cle))
    lu |= LVQ.lire(d, _ref_volume_qualite(arch), pil["pilier"].tolist(), arch, anglais())
    return {p: lu[p] for p in pil["pilier"] if p in lu}


def bloc_volume_qualite(cle: tuple, arch: str) -> None:
    """Tableau « Volume ou qualite ? » sous les piliers."""
    lu = lecture_volume_qualite(tuple(cle), arch)
    if not lu:
        return
    # commentaires_clairs (29/12/2026)
    with st.expander("Quantité ou qualité ? Comment il obtient chaque pilier", icon=":material/balance:"):
        c = lambda v: None if v is None else round(v)
        d = pd.DataFrame([{"Pilier": FV.nom(p, tr, nom_pilier(p, arch)) if FV else tr(nom_pilier(p, arch)), "Lecture": x["titre"], "Quantité": c(x["cv"]),
                           "Qualité": c(x["cq"]), "Réussite": c(x["cr"]),
                           "Tendance stable ?": "–" if x["cq"] is None else "non" if not x["juge"] else "oui" if x["fiable"] else "en partie"}
                          for p, x in lu.items()])
        barre = lambda aide: st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d", help=aide)
        st.dataframe(d, hide_index=True, width="stretch", column_config={
            "Lecture": st.column_config.TextColumn(width="large"),
            "Quantité": barre("Nombre d'actions par 90 minutes, en centile du poste."),
            "Qualité": barre("Ce que rapporte une action (adversaires éliminés, xG par tir, ballons gardés), en centile du poste."),
            "Réussite": barre("Part d'actions réussies, en centile du poste.")})
        st.caption("Le score, lui, reste fondé sur le volume : ce tableau n'y change rien. Centiles bruts, non corrigés du niveau du "
                   "championnat. « Tendance stable » : la qualité se répète d'une moitié de saison à l'autre chez les joueurs du poste.")


def piliers_en_camembert(cle: tuple, arch: str, ctx, cle_w: str, centre=None, compact: bool = False) -> bool:
    pil = requete("""SELECT pilier, percentile, poids FROM fait_pilier
        WHERE playerId=? AND squadId=? AND iterationId=? AND position=? AND archetype=? ORDER BY poids DESC""", cle)
    if pil.empty:
        return False
    pil = ajuster_piliers(pil, tuple(cle))
    extra = {p: LVQ.bloc_html(x) for p, x in lecture_volume_qualite(tuple(cle), arch).items()}   # 29/12/2026
    for blocs in (_html_contexte_positionnement(ctx), _html_qualite_frappe(cle[0]), _html_contexte_recuperation(tuple(cle))):
        for p, h in blocs.items():
            extra[p] = extra.get(p, "") + h
    FV.camembert(f"{cle_w}_{_cle_texte(cle)}{'_en' if anglais() else ''}", pil, arch,
                 {p: tr(nom_pilier(p, arch)) for p in pil["pilier"]}, mesures_piliers(cle, arch), tr, centre=centre,
                 compact=compact, extra=extra,
                 feux={} if ctx is None else {"positionnement": FEUX_DEFENSE.get(ctx["defense"], "")},
                 legende_feux=tr("🟢 🟠 🔴 Défense de l'équipe : clique sur positionnement défensif pour sa fiche."))
    return True


def _neutre(mesure: str) -> bool:
    """Mesures de role ou de volume : ni qualite ni defaut, jamais dans « Ressort / À surveiller »."""
    return mesure.startswith("pression_") or mesure in ("part_air_fp", "volume")


def afficher_mesures(lignes: list[dict], titre_pct: str) -> None:
    """Lignes indicateur / valeur / percentile / lecture des blocs Sous pression, Pivot et CPA : tableau (fiche
    classique) ou bandes de distribution (nouvelle fiche). « _m » = (valeur, format, source, groupe, mesure, refs)."""
    if fiche_nouvelle() and all("_m" in x for x in lignes):
        ms = []
        for x in lignes:
            val, fmt, source, groupe, mesure, refs = x["_m"]
            q, pct, pos, note = repere(source, groupe, mesure), x["percentile"], val, None
            f = fmt.format
            # Pivot et CPA : le percentile porte sur la valeur ramenee vers la mediane quand le volume est petit.
            # La place sur la courbe suit le percentile ; la valeur retenue est ecrite si elle differe nettement.
            if q is not None and source in ("pivot", "cpa") and mesure != "volume" and pct is not None:
                pos = float(np.interp(pct, np.arange(101), q))
                if abs(pos - val) > 0.25 * (q[90] - q[10]):
                    note = f"{tr('retenu')} {f(pos)}"
            ms.append(dict(libelle=tr(x["indicateur"]), valeur=val, pct=pct, q=q, x=pos, fmt=f, aide=tr(x["lecture"]),
                           note=note, reperes=refs, neutre=_neutre(mesure)))
        FV.bandes(ms, tr)
        return
    st.dataframe(pd.DataFrame([{k: v for k, v in x.items() if k != "_m"} for x in lignes]), hide_index=True, width="stretch",
                 column_config={
                     "indicateur": st.column_config.TextColumn("Indicateur"),
                     "valeur": st.column_config.TextColumn("Valeur", width="small"),
                     "percentile": st.column_config.ProgressColumn(titre_pct, min_value=0, max_value=100, format="P%.0f"),
                     "lecture": st.column_config.TextColumn("Comment le lire", width="large")})


def notes_fiche(texte: str, courbes: bool = True) -> None:
    """Explications longues : sous le bloc (classique) ou repliees sous une fleche (nouvelle fiche)."""
    if not texte:
        return
    if fiche_nouvelle():
        with st.expander("Comprendre ces chiffres", icon=":material/help:"):
            if courbes:
                st.markdown("Courbe grise : répartition des joueurs du poste. Pointillés : médiane. Trait vert : seuil du "
                            "top 10 %. Rond : le joueur. Triangles noirs : joueurs du Sporting au même poste.")
            st.caption(texte)
    else:
        st.caption(texte)


def resume_en_clair(j, cle: tuple, arch: str, piliers: pd.DataFrame) -> None:
    """Deux ou trois phrases simples : niveau, qualites, limites, solidite de la lecture."""
    phrases = []
    poste = tr(ARCHETYPES[arch]).lower()
    if pd.notna(j.get("percentile")):
        p = float(j.percentile)
        phrases.append(f"{tr('Niveau')} {tr(FV.mot(p))} : {tr('son score dépasse celui de')} {p:.0f} % "
                       f"{tr('des joueurs évalués au poste')} ({poste}), {tr('tous championnats confondus')}.")
    d = piliers.dropna(subset=["percentile"])
    nom = lambda x: f"{FV.nom(x.pilier, tr, nom_pilier(x.pilier, arch)).lower()} ({x.percentile:.0f})"   # noqa: E731
    haut = d[d["percentile"] >= 65].sort_values("percentile", ascending=False).head(3)
    bas = d[d["percentile"] <= 35].sort_values("percentile").head(3)
    if len(haut):
        phrases.append(f"{tr('Ce qu’il fait le mieux')} : " + ", ".join(nom(x) for x in haut.itertuples()) + ".")
    if len(bas):
        phrases.append(f"{tr('Là où il est moins bon')} : " + ", ".join(nom(x) for x in bas.itertuples()) + ".")
    if echantillon_reduit(j.minutes):
        phrases.append(f"{tr('À confirmer : seulement')} {j.minutes:.0f} {tr('minutes jouées à ce poste')}.")
    if phrases:
        FV.en_clair(phrases, tr)


def _matchs_joueur(pid: int) -> pd.DataFrame:
    """Tous ses matchs joues (une ligne par match x archetype), toutes saisons."""
    if not MATCHS_F or not CALENDRIER_F.exists():
        return pd.DataFrame()
    return requete("""SELECT m.*, c.date, c.domicile, c.exterieur, c.buts_dom, c.buts_ext
        FROM read_parquet(?) m JOIN read_parquet(?) c USING (iterationId, matchId)
        WHERE m.playerId = ? ORDER BY c.date""", ([str(f) for f in MATCHS_F], str(CALENDRIER_F), int(pid)))


def _saisons_evolution(cle: tuple, tous: pd.DataFrame) -> tuple[list, str]:
    """Saisons du joueur pour fiche_visuelle.evolution : blocs de forme et calendrier complet de son club."""
    pid, sid, iid, _, arch = cle
    m = _matchs_joueur(pid)
    if m.empty:
        return [], ""
    qm, qb = repere("niveau", arch, "match"), repere("niveau", arch, "bloc")
    centile = lambda v, q: float(np.interp(v, q, np.arange(101))) if q is not None else 50.0   # noqa: E731
    info = requete("SELECT iterationId, season, competition FROM dim_saison").set_index("iterationId")
    clubs = requete("SELECT squadId, club FROM dim_club").set_index("squadId")["club"].to_dict()
    out = []
    for (it, sq), g in m.groupby(["iterationId", "squadId"]):
        if it not in info.index:
            continue
        s, comp = info.loc[it, "season"], info.loc[it, "competition"]
        cal = requete("""SELECT * FROM read_parquet(?) WHERE iterationId = ? AND (domicile = ? OR exterieur = ?) AND collecte
            ORDER BY date""", (str(CALENDRIER_F), int(it), int(sq), int(sq)))
        feuille = requete("SELECT matchId, playerId, statut FROM read_parquet(?) WHERE squadId = ?",
                          (str(FEUILLES_F), int(sq))) if FEUILLES_F.exists() else pd.DataFrame(columns=["matchId", "playerId"])
        feuille = feuille[feuille["matchId"].isin(cal["matchId"])]
        couverts = set(feuille["matchId"])
        groupe_ = set(feuille.loc[feuille["playerId"] == pid, "matchId"])
        par_match = dict(tuple(g.groupby("matchId")))
        # Transfert : les matchs non joues de l'ancien club s'arretent a son premier match ailleurs, ceux du nouveau
        # commencent apres son dernier match ailleurs (sinon tout le reste de la saison passerait pour « pas joue »).
        ailleurs = m[m["squadId"] != sq]["date"]
        apres, avant = ailleurs[ailleurs > g["date"].max()].min(), ailleurs[ailleurs < g["date"].min()].max()
        lm = []
        for c in cal.itertuples():
            dom = int(c.domicile) == int(sq)
            adv = int(c.exterieur if dom else c.domicile)
            bp, bc = (c.buts_dom, c.buts_ext) if dom else (c.buts_ext, c.buts_dom)
            x = dict(id=int(c.matchId), d=f"{c.date:%Y-%m-%d}", adv=clubs.get(adv, "?"), img=url_blason(adv),
                     lieu=tr("dom.") if dom else tr("ext."), min=0,
                     sc=f"{int(bp)}-{int(bc)}" if pd.notna(bp) and pd.notna(bc) else "")
            j_ = par_match.get(c.matchId)
            if j_ is None:
                if (pd.notna(apres) and c.date >= apres) or (pd.notna(avant) and c.date <= avant):
                    continue
                code = "B" if c.matchId in groupe_ else "H" if c.matchId in couverts else "?"
                x.update(code=code, st=tr({"B": "Sur le banc, pas entré", "H": "Hors du groupe", "?": "N'a pas joué"}[code]))
            else:
                # Au poste de la fiche si possible ; sinon le poste ou il a le plus joue ce jour-la (barre pale).
                ici = j_[j_["archetype"] == arch]
                r_ = (ici if not ici.empty else j_).sort_values("minutes", ascending=False)
                w = r_["minutes"].clip(lower=1)
                niv = float((r_["niveau"] * w).sum() / w.sum()) if not ici.empty else float(r_["niveau"].iloc[0])
                a_ = arch if not ici.empty else str(r_["archetype"].iloc[0])
                q_ = qm if a_ == arch else repere("niveau", a_, "match")
                mn = int(j_.drop_duplicates("position")["minutes"].sum())
                x.update(min=max(mn, 1), niv=round(niv, 1), coul=FV.couleur(centile(niv, q_)), autre=ici.empty,
                         pal=tr({"haut": "Top", "milieu": "Mid" if anglais() else "Milieu", "bas": "Bas"}.get(str(r_["palier"].iloc[0]), "")),
                         po=tr(POSTES_COURTS.get(str(r_["position"].iloc[0]), str(r_["position"].iloc[0]))))
            lm.append(x)
        b = tous[(tous["iterationId"] == it) & (tous["squadId"] == sq)].sort_values("bloc", ascending=False) \
            if not tous.empty else pd.DataFrame()
        blocs = [dict(d0=f"{pd.Timestamp(r.date_debut):%Y-%m-%d}", d1=f"{pd.Timestamp(r.date_fin):%Y-%m-%d}",
                      niv=round(float(r.performance), 1), min=int(r.minutes), n=int(r.matchs),
                      coul=FV.couleur(centile(r.performance, qb))) for r in b.itertuples()]
        out.append(dict(id=f"{it}-{sq}", nom=f"{s} · {clubs.get(int(sq), '?')}", court=str(s), comp=str(comp), blocs=blocs,
                        matchs=lm, _fin=(fin_saison(s), str(g["date"].max()))))
    out.sort(key=lambda x: x.pop("_fin"))
    noms = [x["nom"] for x in out]
    for x in out:                       # deux competitions la meme saison (championnat et coupe d'Europe)
        if noms.count(x["nom"]) > 1:
            x["nom"] = f"{x['nom']} · {x['comp']}"
    defaut = f"{int(iid)}-{int(sid)}"
    if defaut not in {x["id"] for x in out}:
        return [], ""
    garder = [x for x in out if x["id"] == defaut or x in out[-6:]]
    return garder, defaut


def evolution_interactive(cle: tuple, tous: pd.DataFrame) -> bool:
    """Graphique « Évolution » cliquable. False : donnees absentes, l'ancien graphique prend le relais."""
    if FV is None or BASE_JEUNES:
        return False
    try:
        saisons_, defaut = _saisons_evolution(cle, tous)
    except duckdb.Error:
        return False
    if not saisons_:
        return False
    qm, qb = repere("niveau", cle[-1], "match"), repere("niveau", cle[-1], "bloc")
    FV.evolution(f"{_cle_texte(cle)}{'_en' if anglais() else ''}", saisons_, defaut,
                 {"match": float(qm[50]) if qm is not None else 40.0, "bloc": float(qb[50]) if qb is not None else 50.0}, tr)
    return True


def fiabilite_progression(v) -> str:
    """Repere en clair ; meme 1 350 min ne donnent que 20 a 35 % : jamais « bonne »."""
    return "" if v is None or pd.isna(v) else tr("fiabilité faible") if v < .15 else tr("fiabilité moyenne")


def section_forme(cle: tuple, d, piliers: pd.DataFrame, saison_fiche: str, competition: str) -> None:
    st.markdown("##### :material/show_chart: Évolution sur la saison")
    blocs = lignes_joueur("fait_forme", cle, "bloc")
    titre, phrase = verdict_forme(d, blocs)
    if fiche_nouvelle():        # 20/12/2026 : une ligne, le reste dans le volet « Comprendre ces chiffres »
        st.markdown(titre + (f" · niveau **{d.perf_recent:.0f}** sur ses {d.matchs_recent:.0f} derniers matchs, "
                             f"**{d.perf_avant:.0f}** avant" if pd.notna(d.progression) else ""))
    else:
        st.markdown(f"{titre}  \n{phrase}")
    _l = []                                     # 26/12/2026 (Alex) : fiabilite, et ecart avec la saison passee
    if pd.notna(d.progression) and (_fb := fiabilite_progression(d.get("progression_fiabilite"))):
        _l.append(f"{tr('Progression estimée')} **{d.progression_credible:+.1f}** ({_fb}, "
                  f"{100 * d.progression_fiabilite:.0f} %)")
    if pd.notna(d.get("progression_saison")):
        _l.append(f"{tr('Contre la saison passée')} ({d.saison_passee}) **{d.progression_saison:+.1f}** : "
                  f"{tr('performance')} {d.perf_saison_passee:.0f} → {d.score_performance:.0f}, "
                  + tr("niveau du club et âge pris en compte"))
    if _l:
        st.markdown(" · ".join(_l), help="Ce qu'il fait en ce moment, pas ce qu'il va faire : une hausse ne se prolonge "
                    "presque jamais telle quelle. Moins il a joué, plus les écarts sont ramenés vers zéro.")
    tous = lignes_forme_etendue(cle, competition)
    autres = sorted(tous.loc[tous["contexte"] == "meme", "saison"].unique(), key=fin_saison)
    _interactif = evolution_interactive(cle, tous)
    if len(tous) >= 2:
        if not _interactif:
            st.plotly_chart(graphe_forme(tous), width="stretch", key=f"forme_{cle}")
        bloc = int(PARAMS["forme_bloc_minutes"])
        ecart = requete("""SELECT stddev(performance - moyenne) AS s FROM (
            SELECT performance, sum(performance * minutes) OVER w / sum(minutes) OVER w AS moyenne
            FROM fait_forme WHERE archetype = ?
            WINDOW w AS (PARTITION BY playerId, squadId, iterationId, position))""",
                        (cle[-1],))["s"].iloc[0]
        texte = (f"{NIVEAU_AIDE} Chaque point = un bloc d'environ {bloc} min "
                 f"(~{bloc // 90} matchs pleins), du plus ancien à gauche au plus récent à droite. "
                 f"Un bloc s'écarte en moyenne de ±{ecart:.0f} points de la moyenne de ses blocs sans "
                 "que rien ne change vraiment : c'est la **tendance** qui compte, pas un point isolé. "
                 f"La ligne en tirets est cette moyenne, pas son score de saison "
                 f"({d.score_performance:.0f}) : calculé sur ~5 matchs seulement, un bloc est "
                 "mécaniquement tiré vers 50, on le compare donc à ses pareils.")
        mouv = piliers.dropna(subset=["progression"])
        if not mouv.empty and pd.notna(d.progression):
            hausse = mouv.loc[mouv["progression"].idxmax()]
            baisse = mouv.loc[mouv["progression"].idxmin()]
            texte += (f"  \nPiliers qui ont le plus bougé sur les ~10 derniers matchs : "
                      f"**{hausse.pilier}** ({hausse.progression:+.0f} pts de percentile) et "
                      f"**{baisse.pilier}** ({baisse.progression:+.0f}). Écarts bruts, encore plus "
                      "bruités que le niveau global : une piste à vérifier en vidéo, pas une conclusion.")
        autre_contexte = _texte_autre_contexte(tous, d, saison_fiche)
        if autres:
            texte += _texte_continuite(autres, saison_fiche, "" if autre_contexte else
                                       "Les courbes ne sont pas reliées d'une saison à l'autre. ")
        texte += autre_contexte
        if autre_contexte and not autres:
            texte += f" Le verdict ci-dessus ne porte que sur la saison {saison_fiche}."
        if fiche_nouvelle():
            with st.expander("Comprendre ces chiffres", icon=":material/help:"):
                st.markdown(phrase)
                st.caption(texte)
        else:
            st.caption(texte)
    elif not tous.empty and not _interactif:
        st.caption("Un seul bloc de matchs disponible : pas de courbe possible.")


def section_adversaire(cle: tuple, d, saison_fiche: str) -> None:
    st.markdown("##### :material/equalizer: Selon le niveau de l'adversaire")
    paliers = lignes_joueur("fait_adversaire", cle, "ordre")
    titre, phrase = verdict_adversaire(d, paliers, cle)
    st.markdown(f"{titre}  \n{phrase}")
    if _reg := texte_regularite(cle):
        st.caption(f"{tr('Régularité')} : {_reg}",
                   help="Écart de niveau entre ses blocs de 5 matchs, comparé aux joueurs du même volume. Décrit cette "
                        "saison seulement : mesuré sur 9 595 joueurs, être régulier une saison n'annonce rien pour la suivante.")
    tous = lignes_continuite("fait_adversaire", cle, "ordre")
    if not tous.empty:
        st.plotly_chart(graphe_adversaire(tous, cle[2], d.score_performance), width="stretch",
                        key=f"adv_{cle}")
        texte = (f"{NIVEAU_AIDE} Paliers = tiers des adversaires selon leur rating Impect à la "
                 "date du match, dans ce championnat. La difficulté étant déjà compensée, un 50 "
                 "face au top vaut un joueur médian du poste. Peu de matchs par palier : "
                 "c'est une tendance, pas une preuve. La ligne en tirets est la moyenne de ses "
                 f"paliers, pas son score de saison ({d.score_performance:.0f}) : calculé sur moins "
                 "de matchs, un palier est mécaniquement tiré vers 50, on le compare donc à ses pareils.")
        autres = autres_saisons(tous, cle[2])
        if autres:
            texte += _texte_continuite(autres, saison_fiche, "Barres grises hachurées. ")
        if fiche_nouvelle():
            with st.expander("Comprendre ces chiffres", icon=":material/help:"):
                st.caption(texte)
        else:
            st.caption(texte)


STATUT_PROFIL = {"partiel": "partiel : une partie du profil n'est pas mesurée",
                 "derive": "règle dérivée des autres profils du poste"}


def _morceaux(texte) -> list[str]:
    return [] if pd.isna(texte) or not texte else [t for t in str(texte).split(" · ") if t]


def section_profils(cle: tuple, minutes=None) -> None:
    """Profils RCSC (sous-archetypes) du joueur dans ce pool : les 3 plus proches
    par correspondance, puis le detail de tous les profils du poste. Pas de
    verdict ni d'exclusion (cf. profils_rcsc.py) : le classement se fait
    uniquement sur le score de correspondance, avec des points d'attention
    (vigilance) sur les non-négociables et une info de style à part."""
    arch = cle[-1]
    try:
        prof = requete("""SELECT p.correspondance, p.rang_pct, p.criteres_ok, p.vigilance,
                                 p.info_style, d.num, d.nom, d.statut, f.erreur_type
            FROM fait_profil p JOIN dim_profil d USING (profil_id)
            LEFT JOIN fiabilite_profil f USING (archetype, profil_id)
            WHERE p.playerId=? AND p.squadId=? AND p.iterationId=? AND p.position=? AND p.archetype=?""", cle)
    except duckdb.Error:
        return   # base construite avant les profils
    st.markdown("#### :material/extension: Profils RCSC")
    if prof.empty:
        st.caption(f"Profils calculés à partir de {MINUTES_PROFILS} minutes jouées à ce poste.")
        return
    prof = prof.sort_values("correspondance", ascending=False).reset_index(drop=True)
    retenus = prof.head(3)
    for col, r in zip(st.columns(3), retenus.itertuples()):
        with col.container(border=True):
            statut = f"  \n:gray[{STATUT_PROFIL[r.statut]}]" if r.statut in STATUT_PROFIL else ""
            st.markdown(f"**{r.num} · {r.nom}**{statut}")
            if pd.notna(r.correspondance):
                st.progress(min(max(r.correspondance / 100, 0.0), 1.0),
                            text=f"Correspondance {r.correspondance:.0f} · P{r.rang_pct:.0f} du pool")
            lignes = ([f"✓ {t}" for t in _morceaux(r.criteres_ok)]
                      + [f"⚠ {t}" for t in _morceaux(r.vigilance)]
                      + [f"· {t}" for t in _morceaux(r.info_style)])
            if fiche_nouvelle():
                with st.expander("Pourquoi"):
                    st.caption("  \n".join(lignes))
            else:
                st.caption("  \n".join(lignes))

    notes = []
    if echantillon_reduit(minutes):
        notes.append(f":material/warning: **Moins de {MINUTES_FIABLES} minutes** : ses correspondances sont situées par "
                     f"rapport aux joueurs à {MINUTES_FIABLES} minutes et plus, dont il ne fait pas partie. "
                     "Elles lisent des percentiles de piliers calculés sur moins de dix matchs pleins : "
                     "un écart de quelques points entre deux profils ne les départage pas.")
    if len(retenus) >= 2 and pd.notna(retenus.iloc[0]["erreur_type"]):
        ecart = abs(retenus.iloc[0]["correspondance"] - retenus.iloc[1]["correspondance"])
        if ecart < retenus.iloc[0]["erreur_type"]:
            notes.append(f"**{retenus.iloc[0]['nom']}** et **{retenus.iloc[1]['nom']}** : {ecart:.0f} point(s) "
                         f"d'écart, sous l'erreur type de la correspondance (~{retenus.iloc[0]['erreur_type']:.0f}) : "
                         "profils équivalents, pas classés.")
    if arch == "CB":
        notes.append("Défenseur couvreur (06) non calculé : vitesse, anticipation et 1v1 lancé ne sont pas "
                     "mesurés par Impect.")
    if arch in ("SIX", "EIGHT", "TEN"):
        notes.append(f"Lecture dans le pool {arch} : dans un autre pool de milieu, ses profils peuvent différer.")
    notes.append("Correspondance = ressemblance de style (0-100), pas un niveau : le niveau reste le score. "
                 "Vigilance = point d'attention sur un non-négociable du profil ; l'info de style (zones de "
                 "touches, jeu en retrait, jeu sous pression) est descriptive, elle ne compte pas dans le "
                 "score.")
    notes_fiche("  \n".join(notes), courbes=False)

    with st.expander(f"Détail des {len(prof)} profils du poste"):
        st.dataframe(
            prof[["num", "nom", "correspondance", "rang_pct", "criteres_ok", "vigilance", "info_style"]],
            hide_index=True, width="stretch",
            column_config={
                "num": st.column_config.TextColumn("N°"),
                "nom": st.column_config.TextColumn("Profil"),
                "correspondance": st.column_config.ProgressColumn("Correspondance", min_value=0, max_value=100,
                                                                  format="%.0f"),
                "rang_pct": st.column_config.NumberColumn("Percentile", format="P%.0f"),
                "criteres_ok": st.column_config.TextColumn("Critères validés"),
                "vigilance": st.column_config.TextColumn("Vigilance"),
                "info_style": st.column_config.TextColumn("Style (info)"),
            })


PRESSION_LIGNES = [
    ("pct_pression_passe", "pression_passe", "Pression subie à la passe", "{:.1f}",
     "Pression adverse moyenne (0-100) au moment où il donne le ballon. Décrit surtout son rôle "
     "et sa zone de jeu."),
    ("pct_part_prog_fp", "part_prog_fp", "Passes progressives sous pression", "{:.0f} %",
     "Part de ses passes sous forte pression (≥ 50) qui gagnent du terrain vers le but. C'est "
     "l'audace : sous pression, la moyenne des championnats tombe à 23 %."),
    (None, "maintien_ambition", "Maintien de l'ambition", "{:.2f}",
     "Cette part rapportée à la même part sans pression. 1,00 = il joue pareil pressé ou libre ; "
     "0,69 est la médiane des championnats."),
    ("pct_reussite_fp_vs_attendu_100", "reussite_fp_vs_attendu_100", "Réussite sous pression vs attendu",
     "{:+.1f}", "Passes réussies au-dessus de l'attendu, pour 100 passes sous forte pression, à poste, "
     "zone et distance comparables."),
    ("pct_bypassed_vs_attendu_p90", "bypassed_vs_attendu_p90", "Adversaires éliminés vs attendu / 90",
     "{:+.1f}", "Packing : adversaires entre le ballon et le but qu'il supprime par ses passes, "
     "au-dessus de l'attendu."),
    ("pct_prog_fp_p90", "prog_fp_p90", "Passes progressives sous pression / 90", "{:.1f}",
     "Volume brut, très dépendant du volume de jeu de l'équipe."),
    (None, "entrees_surface_p90", "Entrées dans la surface / 90", "{:.2f}",
     "Passes réussies qui font entrer le ballon dans la surface adverse."),
]


# Sous cette fidelite (matchs pairs vs impairs, joueurs de 400 a 900 minutes), une
# mesure de pression n'est pas affichee sur une fiche a echantillon reduit.
FIDELITE_MIN_REDUIT = 0.20


PIVOT_LIGNES = [
    # (centile, valeur, libelle, format, aide)
    ("pct_pivot_contact", "pivot_contact", "1er ballon gagné", "{:.0%}",
     "Part des ballons dont il fait le premier contact (contrôle, tête, remise), duels aériens compris. "
     "Un ballon touché par un adversaire sans duel n'est compté pour personne."),
    ("pct_pivot_duel", "pivot_duel", "Duels aériens gagnés", "{:.0%}",
     "Sur ces seuls ballons, part des duels aériens gagnés (Impect note le duel chez le gagnant)."),
    ("pct_pivot_conservation", "pivot_conservation", "Conservation après le contact", "{:.0%}",
     "Ballon gagné : son équipe le garde après son action (coéquipier, faute subie ou tir). Perdu : "
     "adversaire, sortie, hors-jeu."),
    ("pct_pivot_precision", "pivot_precision", "Précision des passes", "{:.0%}",
     "Passes réussies après le contact, remises de la tête comprises."),
    ("pct_pivot_progression", "pivot_pxt", "Progression (pxT par ballon)", "{:+.4f}",
     "Menace (pxT Impect) gagnée entre son contact et le coéquipier suivant, par ballon disputé : "
     "fait-il avancer le jeu quand il remet ou conduit ?"),
    ("pct_pivot_danger", "pivot_xg10", "Danger créé (xG en 10 s)", "{:.3f}",
     "xG des tirs de son équipe dans les 10 secondes qui suivent, tant qu'elle a le ballon, par ballon "
     "disputé (modèle xG maison sur tous les tirs collectés, penalties exclus)."),
    ("pct_pivot_volume", "pivot_par90", "Ballons aériens par 90", "{:.1f}",
     "Combien de ces ballons il dispute : est-il une cible ?"),
]


@st.cache_data(show_spinner=False)
def pivot_fiabilites() -> pd.DataFrame:
    try:
        return requete("SELECT * FROM fiabilite_pivot")
    except duckdb.Error:
        return pd.DataFrame()


def _refs_pivot(sauf: int) -> pd.DataFrame:
    """Avant-centres du RCSC de la saison, places sur les courbes du pivot aerien."""
    r = _refs_rcsc("NINE")
    if r.empty:
        return r
    return requete("SELECT * FROM fait_pivot WHERE iterationId = ? AND pivot_n >= 15", (int(r["iterationId"].iloc[0]),)) \
        .merge(r[["playerId", "nom"]][r["playerId"] != sauf], on="playerId")


def section_pivot(j) -> None:
    """Bloc « Pivot aérien » des avant-centres : lecture a part, hors score V10."""
    if getattr(j, "archetype_courant", None) != "NINE" or not pivot_dispo():
        return
    try:
        d = requete("SELECT * FROM fait_pivot WHERE playerId = ? AND iterationId = ?",
                    (int(j.playerId), int(j.iterationId)))
    except duckdb.Error:
        return
    st.markdown("#### :material/my_location: Pivot aérien · bêta")
    if d.empty:
        st.caption("Aucun ballon aérien disputé dans la zone cette saison (ballons joués vers l'avant entre "
                   "le milieu de notre moitié et la surface adverse).")
        return
    d = d.iloc[0]
    fi = pivot_fiabilites()
    k = float(fi.loc[fi.mesure == "score", "k"].iloc[0]) if not fi.empty and (fi.mesure == "score").any() else None
    c1, c2, c3, c4 = st.columns(4)
    _pct = d.get("pivot_score_pct")
    c1.metric("Score pivot", n_(d.pivot_score, "{:.0f}") + (f" · P{_pct:.0f}" if _pct is not None and pd.notna(_pct) else ""),
              help="0-100, 50 = avant-centre moyen. Ramené vers 50 quand l'échantillon est petit. P = percentile du score parmi les avant-centres de la saison (au moins 15 ballons).")
    c2.metric("Ballons disputés", f"{int(d.pivot_n)}",
              help=f"Sur {int(d.pivot_matchs)} matchs, soit {d.pivot_par_match:.1f} par match.")
    c3.metric("Par match", n_(d.pivot_par_match, "{:.1f}"))
    c4.metric("Fiabilité", str(d.pivot_fiabilite_classe).capitalize(),
              help=(f"Indice {d.pivot_fiabilite:.2f} = n / (n + {k:.0f}). Il faut environ {k:.0f} ballons "
                    "pour une lecture à moitié fiable (mesuré sur les matchs pairs et impairs)." if k else None))
    lignes = []
    _jeu = JEU_SAISONS.get(str(j.saison), "cours")
    _r9 = _refs_pivot(int(j.playerId)) if fiche_nouvelle() else pd.DataFrame()
    for cle_pct, cle_val, libelle, fmt, aide in PIVOT_LIGNES:
        val = d.get(cle_val)
        if val is None or pd.isna(val):
            continue
        pct = d.get(cle_pct)
        _q = repere("pivot", _jeu, cle_pct.removeprefix("pct_pivot_"))
        lignes.append({"indicateur": libelle, "valeur": fmt.format(val),
                       "percentile": float(pct) if pct is not None and pd.notna(pct) else None, "lecture": aide,
                       "_m": (val, fmt, "pivot", _jeu, cle_pct.removeprefix("pct_pivot_"),
                              [(r_["nom"], float(np.interp(r_[cle_pct], np.arange(101), _q)))
                               for _, r_ in _r9.iterrows() if _q is not None and pd.notna(r_[cle_pct])])})
    afficher_mesures(lignes, "Percentile des avant-centres")
    style = []
    if d.pivot_gagnes:
        style.append(f"remise de la tête sur {d.pivot_remise_tete:.0%} des ballons gagnés")
        if d.pivot_conduites:
            style.append(f"{int(d.pivot_conduites)} conduite(s) vers l'avant")
        if d.pivot_tirs_9:
            style.append(f"{int(d.pivot_tirs_9)} tir(s) directement")
    if d.pivot_buts10:
        style.append(f"{int(d.pivot_buts10)} but(s) de son équipe dans les 10 s")
    st.caption("Style : " + ", ".join(style) + "." if style else "")
    notes_fiche(f"Score brut (sans retour vers la moyenne) : {d.pivot_score_brut:.0f}. Centiles parmi les "
               "avant-centres de la même saison (au moins 15 ballons), toutes ligues confondues : le niveau "
               "du championnat n'est pas corrigé. Lecture à part, elle n'entre pas dans le score.")


# Piliers CPA (CPA_Joueurs, 05/11/2026) : (cle, titre, unite, lignes (mesure, valeur, libelle, format, aide))
CPA_PILIERS = [
    ("centreur", "Centreur", "centres tirés", [
        ("xg", "xg", "xG créé par centre", "{:.3f}", "xG des tirs de son équipe dans les 5 s qui suivent le centre."),
        ("contact", "contact", "1er contact gagné", "{:.0%}", "Part des centres dont un coéquipier gagne le premier contact."),
        ("tir", "tir", "Tir obtenu", "{:.0%}", "Part des centres suivis d'un tir dans les 5 s."),
        ("but", "but_taux", "Buts par centre", "{:.1%}", "Part des centres suivis d'un but dans les 5 s."),
        ("pxt", "pxt", "pxT par centre", "{:.4f}", "Menace gagnée (pxT positif Impect) sur la séquence du centre."),
        ("volume", "par90", "Centres par 90", "{:.2f}", "Combien de centres CPA il tire : est-il le tireur désigné ?"),
    ]),
    ("rec_off", "Receveur offensif", "ballons où il est impliqué", [
        ("xg", "xg", "xG de ses tirs par ballon", "{:.3f}", "xG de ses propres tirs dans les 5 s (tête ou pied)."),
        ("duel", "duel", "Duels aériens gagnés", "{:.0%}", "Sur ces ballons, part des duels aériens gagnés."),
        ("contact", "contact", "1er contact gagné", "{:.0%}", "Part des ballons où il fait lui-même le premier contact."),
        ("but", "but_taux", "Buts par tir", "{:.0%}", "Part de ses tirs (dans les 5 s d'un ballon CPA) qui finissent au fond."),
        ("volume", "par90", "Ballons par 90", "{:.2f}", "Combien de ballons CPA offensifs il dispute : est-il une cible ?"),
    ]),
    ("rec_def", "Receveur défensif", "ballons adverses où il est impliqué", [
        ("duel", "duel", "Duels aériens gagnés", "{:.0%}", "Sur les CPA adverses, part des duels aériens gagnés."),
        ("contact", "contact", "1er contact défensif", "{:.0%}", "Part des ballons où il fait le premier contact pour son équipe."),
        ("volume", "par90", "Ballons par 90", "{:.2f}", "Combien de ballons CPA défensifs il dispute."),
    ]),
    ("cfd", "Coup franc direct", "tirs", [
        ("qualite", "qualite", "xG post-tir − xG", "{:+.3f}", "Qualité de frappe : ce que vaut le tir une fois frappé, moins ce que valait la position. Hors cadre = −xG."),
        ("cadre", "cadre", "Tirs cadrés", "{:.0%}", "Part des coups francs directs cadrés."),
        ("buts_xg", "buts_xg", "Buts − xG par tir", "{:+.3f}", "Réussite au-delà de l'attendu."),
        ("but", "but_taux", "Buts par coup franc direct", "{:.1%}", "Part des coups francs directs marqués."),
        ("xg", "xg", "xG moyen", "{:.3f}", "Difficulté moyenne des positions de frappe."),
    ]),
    # 18/11/2026 (Alex) : penaltys, lecture informative (pas de score : trop peu de tirs par joueur).
    ("pen", "Penaltys", "penaltys tirés", [
        ("but", "but_taux", "Penaltys marqués", "{:.0%}", "Part des penaltys transformés (moyenne des tireurs ≈ 75 %). Percentile corrigé du petit échantillon."),
        ("cadre", "cadre", "Penaltys cadrés", "{:.0%}", "Part des penaltys cadrés, arrêtés compris."),
        ("qualite", "qualite", "xG post-tir − xG", "{:+.3f}", "Placement : ce que vaut la frappe une fois tirée moins l'xG d'un penalty (0,78). Hors cadre = −0,78."),
    ]),
]


@st.cache_data(show_spinner=False)
def cpa_fiabilites() -> pd.DataFrame:
    try:
        return requete("SELECT * FROM fiabilite_cpa")
    except duckdb.Error:
        return pd.DataFrame()


def section_cpa(j) -> None:
    """Bloc « Coups de pied arretes » : 4 piliers indicatifs, hors score V10, sur toute la carriere."""
    if not cpa_dispo():
        return
    try:
        d = requete("SELECT * FROM fait_cpa WHERE playerId = ?", (int(j.playerId),))
    except duckdb.Error:
        return
    if d.empty:
        return
    d = d.iloc[0]
    presents = [p for p in CPA_PILIERS if pd.notna(d.get(f"cpa_{p[0]}_n")) and d.get(f"cpa_{p[0]}_n") > 0]
    if not presents:
        return
    st.markdown("#### :material/flag: Coups de pied arrêtés · bêta")
    notes_fiche("Toute la carrière disponible (saisons récentes plus lourdes : ×0,7 par saison d'écart), toutes "
               "ligues confondues. Score masqué quand la fiabilité du pilier est faible. Lecture à part, elle "
               "n'entre pas dans le score.")
    fi = cpa_fiabilites()
    if fiche_nouvelle():
        presents.sort(key=lambda p: -float(np.nan_to_num(d.get(f"cpa_{p[0]}_fiabilite") or 0)))
    onglets = st.tabs([p[1] for p in presents])
    for (cle, titre, unite, lignes_def), ong in zip(presents, onglets):
        with ong:
            pre = f"cpa_{cle}_"
            ks = fi[(fi.pilier == cle) & (fi.mesure == "score")]["k"] if not fi.empty else pd.Series(dtype=float)
            k = float(ks.iloc[0]) if len(ks) and pd.notna(ks.iloc[0]) and np.isfinite(ks.iloc[0]) else None
            classe = str(d.get(pre + "fiabilite_classe") or "faible")
            c1, c2, c3, c4 = st.columns(4)
            if cle == "pen":   # pas de score affiche : buts / tires
                c1.metric("Buts", f"{int(d.get(pre + 'buts') or 0)} / {int(d[pre + 'n'])}",
                          help="Penaltys marqués / tirés, toute la carrière disponible.")
            else:
                _pct = d.get(pre + "score_pct")
                c1.metric("Score", n_(d.get(pre + "score"), "{:.0f}")
                          + (f" · P{_pct:.0f}" if _pct is not None and pd.notna(_pct) else ""),
                          help="0-100, 50 = moyen. Ramené vers 50 quand l'échantillon est petit ; vide si fiabilité faible. P = percentile du score parmi les joueurs au score publié.")
            c2.metric("Actions", f"{int(d[pre + 'n'])}", help=f"Nombre de {unite}.")
            c3.metric("Matchs / saisons", f"{int(d[pre + 'matchs'])} / {int(d[pre + 'saisons'])}")
            c4.metric("Fiabilité", classe.capitalize(),
                      help=(f"Indice {d[pre + 'fiabilite']:.2f} = n / (n + {k:.0f}). Il faut environ {k:.0f} actions "
                            "(pondérées) pour une lecture à moitié fiable, mesuré sur les matchs pairs et impairs."
                            if k else "Fiabilité pas encore mesurable : pas assez de joueurs avec assez d'actions."))
            lignes = []
            for mes, col, libelle, fmt, aide in lignes_def:
                val = d.get(pre + col)
                if val is None or pd.isna(val):
                    continue
                pct = d.get(f"pct_{pre}{mes}")
                lignes.append({"indicateur": libelle, "valeur": fmt.format(val),
                               "percentile": float(pct) if pct is not None and pd.notna(pct) else None, "lecture": aide,
                               "_m": (val, fmt, "cpa", cle, mes, ())})
            if lignes and fiche_nouvelle() and classe == "faible":     # peu d'actions : chiffres sous une fleche
                st.caption("⚠ Trop peu d'actions pour un score fiable.")
                with st.expander("Voir quand même les chiffres"):
                    afficher_mesures(lignes, "Percentile")
            elif lignes:
                afficher_mesures(lignes, "Percentile")
            extra = []
            if cle == "centreur" and pd.notna(d.get(pre + "n_corners")):
                extra.append(f"{int(d[pre + 'n_corners'])} corners, {int(d[pre + 'n'] - d[pre + 'n_corners'])} coups francs")
            if cle == "centreur" and pd.notna(d.get(pre + "buts")):
                extra.append(f"{int(d[pre + 'buts'])} centre(s) suivi(s) d'un but")
            if cle == "rec_off" and pd.notna(d.get(pre + "buts")) and pd.notna(d.get(pre + "tirs")):
                extra.append(f"{int(d[pre + 'buts'])} but(s) sur {int(d[pre + 'tirs'])} tir(s)")
            if cle in ("rec_off", "rec_def") and pd.notna(d.get(pre + "duels")):
                extra.append(f"{d[pre + 'duels']:.0f} duels aériens (pondérés)")
            if cle == "pen":
                extra.append("Penaltys obtenus : non disponibles dans cette source")
            if cle == "cfd" and pd.notna(d.get(pre + "buts")):
                extra.append(f"{int(d[pre + 'buts'])} but(s)")
            if cle != "pen" and pd.notna(d.get(pre + "score_brut")):
                extra.append(f"score brut {d[pre + 'score_brut']:.0f}" + (" (indicatif : fiabilité faible)" if classe == "faible" else ""))
            if extra:
                st.caption(" · ".join(extra) + ".")
            if classe == "faible" and not (lignes and fiche_nouvelle()):
                st.caption("⚠ Trop peu d'actions pour un score fiable : percentiles à titre indicatif.")


# Detail sol / aerien (Etude_Pression_Passes/10_hauteur.py, 17/11/2026, Alex) : option de la fiche, sous le
# bloc « Sous pression ». Passe au sol = LOW_PASS/LOW_CROSS ; aerienne = piquee, diagonale, courte aerienne,
# centre haut ; reception selon la hauteur du ballon recu. Fidelite saison (matchs pairs/impairs, A POSTE
# EGAL, 103 championnats 25/26, cf. hauteur_fiabilite.parquet) : passe sol 0,76, passe air 0,59, reception
# sol 0,75, reception air 0,61, reussite au sol sous pression 0,57, part aerienne sous pression 0,50.
# Non montrees : reussite AERIENNE sous pression (0,19 en JPL = bruit) et ecart aerien presse - libre (0,39).
PRESSION_HAUTEUR_LIGNES = [
    ("pct_pression_passe_sol", "pression_passe_sol", "Pression subie à la passe — au sol", "{:.1f}",
     "Pression adverse moyenne (0-100) sur ses passes au sol. À partir de 80 passes."),
    ("pct_pression_passe_air", "pression_passe_air", "Pression subie à la passe — aérienne", "{:.1f}",
     "Même mesure sur ses passes aériennes (piquées, diagonales, centres hauts). À partir de 30 passes."),
    ("pct_part_air_fp", "part_air_fp", "Passes aériennes quand il est pressé", "{:.0f} %",
     "Sous forte pression (≥ 50), part de ses passes jouées en l'air. Haut = il dégage ou allonge ; "
     "bas = il garde le ballon au sol. Fidélité 0,50 : une tendance."),
    ("pct_reussite_fp_sol_pct", "reussite_fp_sol_pct", "Réussite au sol sous pression", "{:.0f} %",
     "Réussite brute de ses passes au sol sous forte pression. Indicatif : fidélité 0,57, et "
     "non corrigée de la zone ni de la distance."),
    # V2 (17/11/2026) : reussite comparee a l'attendu de la cellule hauteur x tiers x poste x pression x distance,
    # pour 100 passes, retrecie vers 0 (petits volumes). Fidelite a poste egal (25/26) : sol 0,68, sol sous FP 0,52,
    # air 0,60, reception aerienne conservee 0,50. Air sous forte pression (0,38) non montree.
    ("pct_rva_sol_100", "rva_sol_100", "Passes au sol réussies vs attendu", "{:+.1f} /100",
     "Passes au sol réussies au-dessus de ce qu'on attend vu la zone, le poste, la pression et la distance, "
     "pour 100 passes. Ramené vers 0 pour les petits volumes. Fidélité 0,68."),
    ("pct_rva_sol_fp_100", "rva_sol_fp_100", "Passes au sol sous pression vs attendu", "{:+.1f} /100",
     "Même mesure, passes au sol sous forte pression (≥ 50). Fidélité 0,52 : une tendance."),
    ("pct_rva_air_100", "rva_air_100", "Passes aériennes réussies vs attendu", "{:+.1f} /100",
     "Passes aériennes réussies au-dessus de l'attendu (zone, poste, pression, distance), pour 100 passes. "
     "Fidélité 0,60."),
    # Piste 1 (17/11/2026, 11_traduction.py) : seul l'aerien depend du championnat (sol neutre, sous FP non mesurable)
    ("pct_rva_air_jpl_100", "rva_air_jpl_100", "Passes aériennes vs attendu, traduit JPL", "{:+.1f} /100",
     "Même mesure ramenée au niveau de la JPL : on retire l'écart propre à son championnat, mesuré sur "
     "les joueurs ayant changé de ligue (Premier League −2,0, Bundesliga −1,5, MLS Next Pro +3,9 pour 100). "
     "Fidélité 0,60 ; écart de ligue connu à ±0,9 près."),
    ("pct_conserv_air_pct", "conserv_air_pct", "Ballon aérien reçu puis passe réussie", "{:.0f} %",
     "Part de ses réceptions de ballons aériens suivies d'une passe réussie de sa part. Un tir ou une perte "
     "comptent comme non conservés. À partir de 20 réceptions. Fidélité 0,50 : une tendance."),
    ("pct_pression_reception_sol", "pression_reception_sol", "Pression subie à la réception — au sol", "{:.1f}",
     "Pression adverse moyenne quand il reçoit un ballon au sol."),
    ("pct_pression_reception_air", "pression_reception_air", "Pression subie à la réception — aérienne", "{:.1f}",
     "Pression adverse moyenne quand il reçoit un ballon aérien. À partir de 20 réceptions."),
]


def section_pression_hauteur(d, reduit: bool) -> None:
    """Option « Détail sol / aérien » du bloc Sous pression : descriptif, hors score."""
    if "pression_passe_sol" not in d.index:
        return
    lignes = []
    for cle_pct, cle_val, libelle, fmt, aide in PRESSION_HAUTEUR_LIGNES:
        val = d.get(cle_val)
        if val is None or pd.isna(val):
            continue
        if cle_val == "rva_air_jpl_100" and abs(val - (d.get("rva_air_100") or 0)) < 0.05:
            continue   # joueur de JPL (ou ligue sans decalage) : meme valeur que la ligne au-dessus
        pct = d.get(cle_pct)
        lignes.append({"indicateur": libelle, "valeur": fmt.format(val),
                       "percentile": float(pct) if pct is not None and pd.notna(pct) and pct >= 0 else None,
                       "lecture": aide,
                       "_m": (val, fmt, "pression", f"{d['pos']}|{d['jeu_saisons']}", cle_val, ())})
    if not lignes:
        return
    if not st.toggle("Détail sol / aérien", key=f"pression_hauteur_{d['playerId']}_{d['iterationId']}",
                     help="Sépare la pression selon la hauteur du ballon : passes et réceptions au sol "
                          "ou aériennes. Percentiles par poste parmi les joueurs mesurés."):
        return
    afficher_mesures(lignes, "Percentile du poste")
    st.caption("Pas de réussite des passes aériennes sous pression : mesure trop instable d'une moitié de "
               "saison à l'autre (fidélité 0,38, même comparée à l'attendu)."
               + (" Moins de 900 minutes : à lire comme une tendance." if reduit else ""))


def section_pression(j) -> None:
    """Bloc « Sous pression » : descriptif, hors score.

    Diagnostic du 30/09/2026 (5 056 joueurs suivis d'une saison a l'autre) : ces
    metriques ne sont pas redondantes avec le score (|rho| <= 0,27 a championnat
    et archetype fixes) mais n'ont presque aucune valeur predictive une fois le
    score connu (+0,4 point de R2 la ou le score en explique 15,5). Elles sont
    donc affichees comme contexte et comme style, et n'entrent dans aucun calcul.
    """
    if not pression_dispo():
        return
    try:
        pz = requete("""SELECT p.* FROM fait_pression p
            JOIN dim_poste_pression m USING (pos)
            WHERE p.playerId = ? AND p.iterationId = ? AND m.position = ?""",
                     (int(j.playerId), int(j.iterationId), j.position))
    except duckdb.Error:
        return
    if pz.empty:
        st.markdown("#### :material/compress: Sous pression")
        st.caption("Pas de mesure à ce poste : le jeu sous pression est affiché à partir de 80 passes "
                   "jouées à ce poste, et sa partie progression à partir de 400 minutes et de 20 passes "
                   "sous forte pression. Certains championnats ne sont pas couverts par l'étude.")
        return
    d = pz.iloc[0]

    st.markdown("#### :material/compress: Sous pression")
    # Echantillon reduit : une mesure dont la fidelite, mesuree entre 400 et 900
    # minutes, est quasi nulle n'est pas affichee. C'est le cas du volume de
    # passes progressives par 90 (-0,09) : aucun signal, et un percentile en
    # plus tire vers le bas par le retrecissement des volumes (prior de 3 x 90
    # minutes, qui pese d'autant plus que le joueur a peu joue).
    reduit = echantillon_reduit(j.minutes)
    court = pression_fiabilite_reduite() if reduit else {}
    masquees = []
    lignes = []
    for cle_pct, cle_val, libelle, fmt, aide in PRESSION_LIGNES:
        val = d.get(cle_val)
        if val is None or pd.isna(val):
            continue
        if court.get(cle_val, 1.0) < FIDELITE_MIN_REDUIT:
            masquees.append(libelle.lower())
            continue
        pct = d.get(cle_pct) if cle_pct else None
        lignes.append({"indicateur": libelle, "valeur": fmt.format(val),
                       "percentile": float(pct) if pct is not None and pd.notna(pct) and pct >= 0 else None,
                       "lecture": aide,
                       "_m": (val, fmt, "pression", f"{d['pos']}|{d['jeu_saisons']}", cle_val, ())})
    if not lignes:
        return
    afficher_mesures(lignes, "Percentile du poste")

    section_pression_hauteur(d, reduit)

    # Contexte de traduction : pression subie a ce poste ici vs en JPL, meme jeu de saisons.
    try:
        ctx = requete("""SELECT c.pression_passe AS ici, c.pression_reception AS ici_r,
                   r.pression_passe AS jpl, r.pression_reception AS jpl_r
            FROM dim_pression_championnat c
            JOIN dim_pression_championnat r
              ON r.pos = c.pos AND r.jeu_saisons = c.jeu_saisons
            JOIN dim_saison s ON s.iterationId = r.iterationId
            WHERE c.iterationId = ? AND c.pos = ? AND s.competition = 'Jupiler Pro League'""",
                      (int(j.iterationId), d["pos"]))
    except duckdb.Error:
        ctx = pd.DataFrame()

    notes = []
    if reduit:
        notes.append(f":material/warning: **Moins de {MINUTES_FIABLES} minutes** : ces mesures reposent sur peu de passes, "
                     "à lire comme une tendance et non comme un trait établi du joueur. Ses percentiles "
                     "le situent parmi les joueurs de l'échantillon de référence, dont il ne fait pas partie."
                     + (f" Non affiché sur cet échantillon : {', '.join(masquees)} (fidélité mesurée "
                        "quasi nulle à ce volume de jeu)." if masquees else ""))
    if not ctx.empty and pd.notna(ctx.iloc[0]["jpl"]) and j.competition != "Jupiler Pro League":
        r = ctx.iloc[0]
        dp, dr = r["jpl"] - r["ici"], r["jpl_r"] - r["ici_r"]
        sens = "plus" if dp > 0 else "moins"
        sens_r = "plus" if dr > 0 else "moins"
        notes.append(f"**Traduction vers la JPL** : à ce poste, la JPL presse **{abs(dp):.1f} point"
                     f"{'s' if abs(dp) >= 2 else ''} {sens}** à la passe et **{abs(dr):.1f} "
                     f"{sens_r}** à la réception qu'en {j.competition}. Mesuré sur 5 308 transferts, "
                     "cet écart n'explique pas la perte de performance (rho 0,007) : c'est un "
                     "contexte de lecture, pas une prédiction.")
    notes.append("Ces indicateurs sont **descriptifs : ils n'entrent dans aucun score**. Mesurés sur "
                 "5 056 joueurs suivis d'une saison à l'autre, ils n'ajoutent que 0,4 point de R² "
                 "pour prédire la saison suivante, quand le score en explique 15,5.")
    fia = pression_fiabilite()
    if fia:
        # Echantillon reduit : la fidelite mesuree entre 400 et 900 minutes est
        # donnee a cote de celle de la reference -- c'est elle qui vaut pour lui.
        fiab_txt = " · ".join(f"{k.replace('_', ' ')} {v:.2f}"
                              + (f" → {court[k]:.2f}" if k in court else "")
                              for k, v in sorted(fia.items(), key=lambda x: -x[1]))
        notes.append(f"Fidélité mesurée (matchs pairs vs impairs) : {fiab_txt}. "
                     + (f"La seconde valeur est celle des joueurs entre {MINUTES_PROFILS} et "
                        f"{MINUTES_FIABLES} minutes, donc la sienne. " if court else "")
                     + "Au-dessus de 0,60 la mesure décrit le joueur ; en dessous elle décrit surtout "
                       "son équipe et son volume de jeu.")
    notes_fiche("  \n".join(notes))


# ================================================================= heatmap
# Carte des touches de balle (Etude_Pression_Passes/09_heatmap.py). Les actions
# sont placees a leurs COORDONNEES reelles (evenements Impect), sur une grille
# de 2,5 m : rien a voir avec les zones des KPI de saison. Deux fichiers parquet
# a cote de l'app (saisons terminees / saison en cours), lus directement -- ils
# ne passent pas par la base, qui est deja pres de la limite de taille.
_CARTES = sorted({*_ICI.glob("heatmap_*.parquet"), *(_ICI / "data").glob("heatmap_*.parquet")})
# Cartes de saison (une ligne par fiche) et cartes par match, pour le monitoring
# (une ligne par joueur x match des ~3 derniers mois, un fichier par semaine).
HEATMAP_FICHIERS = [f for f in _CARTES if not f.name.startswith("heatmap_matchs_")]
HEATMAP_MATCHS = [f for f in _CARTES if f.name.startswith("heatmap_matchs_")]
# Sous ce temps de jeu, une carte reflete surtout le deroulement de quelques matchs.
HEATMAP_MINUTES_PRUDENCE = 400
TERRAIN_L, TERRAIN_l = 105.0, 68.0
# mode -> couches additionnees (cf. 09_heatmap.py). off = chaque contact du joueur
# avec le ballon quand son equipe l'a : passes, receptions, tirs, conduites de
# balle ; def = interceptions, degagements, contres, duels, ballons recuperes,
# arrets ; cpa = coups de pied arretes qu'il tire, ajoutes sur demande seulement.
HEATMAP_MODES = {"Toutes les actions": ("off", "def"), "Offensives": ("off",), "Défensives": ("def",)}
HEATMAP_DEFAUT = "Toutes les actions"
# Une seule teinte, du papier de la page au sarcelle fonce : c'est une intensite.
HEATMAP_GAMMA = 0.75     # < 1 : releve les intensites moyennes (0,2 -> 0,30 ; 0,5 -> 0,59)
HEATMAP_ECHELLE = [[0.0, "#FBFBF9"], [0.12, "#E3EEEC"], [0.35, "#A3C9C4"], [0.6, "#5A9E98"],
                   [0.8, "#1F6F6B"], [1.0, "#0D3F3C"]]
# Limites des zones Impect, en metres depuis le centre du terrain.
TIERS = [("Tiers défensif", -52.5, -17.5), ("Tiers médian", -17.5, 17.5), ("Tiers offensif", 17.5, 52.5)]
COULOIRS = [("Aile gauche", 20.2, 34.0), ("Demi-espace gauche", 9.2, 20.2), ("Axe", -9.2, 9.2),
            ("Demi-espace droit", -20.2, -9.2), ("Aile droite", -34.0, -20.2)]


# 15/12/2026 -- postes Impect dont la heatmap compose celle d'une fiche. Fiche
# « postes voisins regroupes » (V10 POSTES_VOISINS) : somme des deux postes. Fiche
# 10 copiee d'un 8 (db_build, fiches_10_rangees) : carte du milieu central, en
# repli seulement quand le joueur n'a aucune carte de meneur.
HEATMAP_POSTES_FICHE = {
    "LEFT_RIGHT_WINGER": ("LEFT_WINGER", "RIGHT_WINGER"),
    "LEFT_RIGHT_WINGBACK_DEFENDER": ("LEFT_WINGBACK_DEFENDER", "RIGHT_WINGBACK_DEFENDER"),
    "ATTACKING_MIDFIELD_CENTER_FORWARD": ("ATTACKING_MIDFIELD", "CENTER_FORWARD"),
    "WINGER_ATTACKING_MIDFIELD": ("LEFT_WINGER", "RIGHT_WINGER", "ATTACKING_MIDFIELD"),
    "ATTACKING_MIDFIELD_AS_WG": ("ATTACKING_MIDFIELD",),          # 23/12/2026 : 10 note comme ailier
    "LEFT_WINGER_AS_TEN": ("LEFT_WINGER",), "RIGHT_WINGER_AS_TEN": ("RIGHT_WINGER",),   # ailier note comme 10
    "SPECIALE_WG": ("LEFT_WINGER", "RIGHT_WINGER", "ATTACKING_MIDFIELD", "CENTER_FORWARD"),   # 24/12/2026 (Ikanga)
}
HEATMAP_REPLI_POSTE = {"ATTACKING_MIDFIELD": "DEFENSE_CENTRAL_MIDFIELD"}


@st.cache_data(ttl=DUREE_CACHE, max_entries=300, show_spinner=False)
def heatmap_joueur(player_id: int, squad_id: int, iteration_id: int, position: str) -> dict | None:
    """Les couches d'une fiche (offensive, defensive, coups de pied arretes), ou None."""
    if not HEATMAP_FICHIERS:
        return None
    liste = ", ".join("'" + str(f).replace("'", "''") + "'" for f in HEATMAP_FICHIERS)
    try:
        d = connexion().execute(
            f"""SELECT * FROM read_parquet([{liste}], union_by_name = true)
                WHERE playerId = ? AND iterationId = ? AND squadId = ?""",
            (player_id, iteration_id, squad_id)).df()
    except duckdb.Error:
        return None
    if d.empty:
        return None
    postes = HEATMAP_POSTES_FICHE.get(position, (position,))
    sel = d[d["position"].isin(postes)]
    if sel.empty and position in HEATMAP_REPLI_POSTE:
        sel = d[d["position"] == HEATMAP_REPLI_POSTE[position]]
    if sel.empty:
        return None
    # Une ligne par poste (la plus fournie si un poste figure dans les deux fichiers).
    lignes = [g.sort_values("n_off", ascending=False).iloc[0] for _, g in sel.groupby("position")]
    nx, ny = int(lignes[0]["nx"]), int(lignes[0]["ny"])

    def grille(nom: str) -> np.ndarray:
        # Couche absente d'un fichier ecrit avant son ajout (cpa, 07/10/2026) : vide.
        tot = np.zeros((nx, ny))
        for r in lignes:
            b = r.get(nom)
            if b is None or (not isinstance(b, (bytes, bytearray, memoryview)) and pd.isna(b)):
                continue
            tot += np.frombuffer(bytes(b), dtype="<u2").reshape(nx, ny).astype(float)
        return tot

    entier = lambda nom: sum(int(r[nom]) for r in lignes if nom in r.index and pd.notna(r[nom]))  # noqa: E731
    return {"off": grille("off"), "def": grille("def"), "cpa": grille("cpa"),
            "complet": all(bool(r["complet"]) for r in lignes), "n_tirs": entier("n_tirs"),
            "n_conduites": entier("n_conduites"), "n_matchs": entier("n_matchs")}


@st.cache_data(ttl=DUREE_CACHE, max_entries=300, show_spinner=False)
def heatmap_periode(player_id: int, squad_id: int, iteration_id: int, position: str,
                    debut, fin) -> dict | None:
    """Carte d'un joueur sur une periode du monitoring : somme de ses matchs joues
    a ce poste entre `debut` (exclu) et `fin` (inclus). None si aucun match."""
    if not HEATMAP_MATCHS:
        return None
    liste = ", ".join("'" + str(f).replace("'", "''") + "'" for f in HEATMAP_MATCHS)
    try:
        d = connexion().execute(
            f"""SELECT * FROM read_parquet([{liste}], union_by_name = true)
                WHERE playerId = ? AND squadId = ? AND iterationId = ?
                  AND list_contains(?, position) AND date > ? AND date <= ?""",
            (player_id, squad_id, iteration_id,
             list(HEATMAP_POSTES_FICHE.get(position, (position,))), debut, fin)).df()
    except duckdb.Error:
        return None
    if d.empty:
        return None
    nx, ny = int(d["nx"].iloc[0]), int(d["ny"].iloc[0])

    def grille(nom: str) -> np.ndarray:
        # Chaque match porte la liste des cases touchees, une par action.
        cases = np.concatenate([np.frombuffer(bytes(b), dtype="<u2") for b in d[nom]] or [np.array([], dtype="<u2")])
        return np.bincount(cases, minlength=nx * ny).reshape(nx, ny).astype(float)

    return {"off": grille("off"), "def": grille("def"), "cpa": grille("cpa"), "complet": True,
            "n_tirs": int(d["n_tirs"].sum()), "n_conduites": int(d["n_conduites"].sum()),
            "n_matchs": int(d["matchId"].nunique())}


def _lisser(g: np.ndarray, sigma: float) -> np.ndarray:
    """Flou gaussien separable, bords en miroir : une touche le long de la ligne
    ne « fuit » pas hors du terrain, ce qui effacerait les joueurs de couloir."""
    r = max(1, int(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    g = np.pad(g, r, mode="reflect")
    g = np.apply_along_axis(np.convolve, 0, g, k, "valid")
    return np.apply_along_axis(np.convolve, 1, g, k, "valid")


def _lissage_cases(n: int) -> float:
    """Ecart-type du flou, en cases : plus le joueur a de touches, plus la carte
    peut etre fine sans devenir un nuage de points."""
    return 1.2 if n >= 1500 else 1.6 if n >= 500 else 2.2


def graphe_heatmap(g: np.ndarray) -> go.Figure:
    """Carte d'une grille (nx, ny) de touches : attaque vers la droite, cote
    gauche du joueur en haut."""
    nx, ny = g.shape
    z = _lisser(g, _lissage_cases(int(g.sum())))
    z = z / z.max() if z.max() > 0 else z
    # 18/11/2026 (Alex) : un peu moins de poids aux concentrations. Une zone moins dense mais
    # reguliere (ex. demi-espace d'un lateral inverse) ressort davantage ; le pic reste le plus fonce.
    z = z ** HEATMAP_GAMMA
    xs = (np.arange(nx) + 0.5) * TERRAIN_L / nx - TERRAIN_L / 2
    ys = (np.arange(ny) + 0.5) * TERRAIN_l / ny - TERRAIN_l / 2
    fig = go.Figure(go.Heatmap(
        z=z.T, x=xs, y=ys, customdata=g.T, zsmooth="best", zmin=0, zmax=1,
        colorscale=HEATMAP_ECHELLE, showscale=False,
        hovertemplate="%{customdata:.0f} action(s) dans cette case de 2,5 m<extra></extra>"))
    L, l = TERRAIN_L / 2, TERRAIN_l / 2
    trait = dict(color="#3A3C40", width=1)
    lignes = [dict(type="rect", x0=-L, x1=L, y0=-l, y1=l),
              dict(type="line", x0=0, x1=0, y0=-l, y1=l),
              dict(type="circle", x0=-9.15, x1=9.15, y0=-9.15, y1=9.15)]
    for sens in (-1, 1):       # surfaces, 6 metres, but, de chaque cote
        lignes += [dict(type="rect", x0=sens * L, x1=sens * (L - 16.5), y0=-20.16, y1=20.16),
                   dict(type="rect", x0=sens * L, x1=sens * (L - 5.5), y0=-9.16, y1=9.16),
                   dict(type="rect", x0=sens * L, x1=sens * (L + 1.8), y0=-3.66, y1=3.66),
                   dict(type="circle", x0=sens * (L - 11) - 0.3, x1=sens * (L - 11) + 0.3, y0=-0.3, y1=0.3)]
    fig.update_layout(
        shapes=[dict(line=trait, opacity=0.55, layer="above", **f) for f in lignes],
        height=390, margin=dict(l=4, r=4, t=6, b=26),
        xaxis=dict(visible=False, range=[-L - 2.5, L + 2.5], fixedrange=True),
        yaxis=dict(visible=False, range=[-l - 1.5, l + 1.5], scaleanchor="x", fixedrange=True),
        # Pas de barre de couleur : l'echelle est relative au joueur (sa case la
        # plus frequentee = le plus fonce), une graduation chiffree n'aurait pas de sens.
        annotations=[dict(x=0.5, y=-0.07, xref="paper", yref="paper", showarrow=False,
                          text="sens de l'attaque  ⟶   ·   plus foncé = plus d'actions",
                          font=dict(size=11, color=_GRIS))])
    return fig


def repartition_zones(g: np.ndarray) -> pd.DataFrame:
    """Part des touches par couloir et par tiers Impect (cases rattachees a la
    zone de leur centre : a 1 m pres sur les limites de couloir)."""
    nx, ny = g.shape
    xs = (np.arange(nx) + 0.5) * TERRAIN_L / nx - TERRAIN_L / 2
    ys = (np.arange(ny) + 0.5) * TERRAIN_l / ny - TERRAIN_l / 2
    total = g.sum() or 1.0
    lignes = []
    for nom, y0, y1 in COULOIRS:
        dans_y = (ys >= y0) & (ys < y1)
        ligne = {"Couloir": nom}
        for tiers, x0, x1 in TIERS:
            ligne[tiers] = round(100 * g[np.ix_((xs >= x0) & (xs < x1), dans_y)].sum() / total, 1)
        ligne["Total"] = round(sum(ligne[t] for t, _, _ in TIERS), 1)
        lignes.append(ligne)
    return pd.DataFrame(lignes)


def section_heatmap(j) -> None:
    """Bloc « Zones d'action » de la fiche : descriptif, hors score."""
    if not HEATMAP_FICHIERS:
        return                       # base publiee sans les cartes : le bloc n'existe pas
    # La saison est dans le titre : dans une fiche ouverte depuis le Monitoring,
    # cette carte suit celle de la periode, et la fiche de saison affichee peut
    # etre celle d'une autre saison ou d'un autre club que la periode monitoree.
    st.markdown(f"#### :material/map: Zones d'action · saison {j.saison}")
    h = heatmap_joueur(int(j.playerId), int(j.squadId), int(j.iterationId), j.position)
    if h is None:
        st.caption("Pas de carte pour cette fiche : championnat hors de la collecte d'événements "
                   "(championnats de jeunes, saisons d'avant 2025) ou moins de 80 actions à ce poste.")
        return
    _bloc_heatmap(h, f"{int(j.playerId)}_{int(j.squadId)}_{int(j.iterationId)}_{j.position}",
                  libelle=f"Saison {j.saison} entière · {j.club} · {j.competition}")


def section_heatmap_periode(m) -> None:
    """Carte de la periode monitoree : memes boutons que la carte de saison, sur
    les seuls matchs de la periode. Forcement plus approximative -- d'ou l'alerte
    sous HEATMAP_MINUTES_PRUDENCE minutes."""
    if not HEATMAP_MATCHS:
        return
    debut, fin = bornes_periode()
    st.markdown(f"##### :material/map: Zones d'action · {periode} derniers jours, du {debut:%d/%m} au {fin:%d/%m/%Y}")
    h = heatmap_periode(int(m.playerId), int(m.squadId), int(m.iterationId), m.position,
                        debut.to_pydatetime(), fin.to_pydatetime())
    if h is None:
        st.caption("Pas de carte sur cette période : les événements de ses matchs ne sont pas encore "
                   "collectés, ou son championnat est hors de la collecte.")
        return
    alertes = []
    if pd.notna(m.minutes) and m.minutes < HEATMAP_MINUTES_PRUDENCE:
        alertes.append(f":material/warning: **{m.minutes:.0f} minutes sur la période, moins de {HEATMAP_MINUTES_PRUDENCE}** : "
                       "carte à prendre avec précaution. Sur si peu de temps de jeu elle reflète surtout le "
                       "déroulement de quelques matchs (adversaire, score, consigne du jour), pas la zone "
                       "d'activité habituelle du joueur.")
    if pd.notna(m.matchs) and h["n_matchs"] < int(m.matchs):
        alertes.append(f"Carte sur **{h['n_matchs']} des {int(m.matchs)} matchs** de la période : les "
                       "événements des autres ne sont pas encore collectés.")
    _bloc_heatmap(h, f"mon_{periode}_{int(m.playerId)}_{int(m.squadId)}_{int(m.iterationId)}_{m.position}",
                  alertes,
                  libelle=f"Période monitorée : {periode} derniers jours, du {debut:%d/%m/%Y} au "
                          f"{fin:%d/%m/%Y} · {m.club} · {m.competition} ({m.saison})")


def _bloc_heatmap(h: dict, cle: str, alertes: list[str] | None = None, libelle: str = "") -> None:
    """Boutons, carte, repartition par zone et notes : commun a la carte de saison
    et a celle d'une periode du monitoring. alertes : notes placees en tete.
    libelle : ce que la carte couvre (saison ou periode), ecrit juste au-dessus
    d'elle -- deux cartes se suivent dans une fiche du Monitoring."""
    # Les trois boutons sont TOUJOURS la, meme quand le championnat n'a encore que
    # ses passes et receptions : un mode absent se lirait comme une fonction qui
    # n'existe pas. Le message dit alors ce qui manque et pourquoi.
    b1, b2 = st.columns([3, 2])
    mode = b1.segmented_control("Actions affichées", list(HEATMAP_MODES), default=HEATMAP_DEFAUT,
                                key=f"hm_mode_{cle}", label_visibility="collapsed") or HEATMAP_DEFAUT
    arretes = b2.toggle("Avec les coups de pied arrêtés", key=f"hm_cpa_{cle}",
                        disabled=not h["complet"] or mode == "Défensives",
                        help="Ajoute les touches, corners, coups francs et six mètres qu'il tire. "
                             "Décoché par défaut : ils dessinent le poteau de corner et la ligne de "
                             "touche du tireur plus que son jeu.")
    partiel = not h["complet"]
    if partiel:
        st.info("**Championnat en cours de téléchargement.** Seules ses passes et ses réceptions sont "
                "disponibles pour l'instant : la carte ci-dessous ne montre qu'elles, quel que soit le "
                "bouton. Tirs, conduites de balle, coups de pied arrêtés et interventions défensives "
                "arriveront d'un bloc quand tous les matchs du championnat seront récupérés.", icon=":material/hourglass_empty:")
        couches = ("off",)
    else:
        couches = HEATMAP_MODES[mode] + (("cpa",) if arretes and mode != "Défensives" else ())
    g = sum(h[c] for c in couches)
    n = int(g.sum())
    if n == 0:
        st.caption("Aucune action de ce type enregistrée à ce poste.")
        return
    c1, c2 = st.columns([3, 2])
    with c1:
        if libelle:
            st.markdown(f"**{libelle}**")
        st.plotly_chart(graphe_heatmap(g), width="stretch", key=f"hm_fig_{cle}_{'_'.join(couches)}",
                        config={"displayModeBar": False})
    with c2:
        m1, m2 = st.columns(2)
        m1.metric("Actions sur la carte", f"{n:,}".replace(",", " "))
        m2.metric("Matchs", f"{h['n_matchs']}")
        zones = repartition_zones(g)
        pct = st.column_config.NumberColumn(format="%.0f %%")
        st.dataframe(zones, hide_index=True, width="stretch",
                     column_config={t: pct for t in zones.columns if t != "Couloir"})
    notes = list(alertes or [])
    if n < 300:
        notes.append(f":material/warning: **{n} actions seulement** : la carte donne une tendance, pas une zone d'activité "
                     "établie. Elle est d'autant plus lissée que le joueur a peu d'actions.")
    if partiel:
        notes.append("Affiché : **passes** (à leur point de départ) et **réceptions**.")
    else:
        notes.append("**Offensives** = chaque contact avec le ballon quand son équipe l'a : passes (à leur "
                     "point de départ), réceptions, tirs, et conduites de balle — un point tous les 5 m "
                     "de course balle au pied, plus l'endroit où il perd le ballon quand la conduite "
                     f"n'aboutit ni à une passe ni à un tir ({h['n_conduites']} conduites, "
                     f"{h['n_tirs']} tirs). **Défensives** = interceptions, dégagements, contres, duels "
                     "au sol, ballons récupérés, arrêts du gardien.")
    notes.append("Chaque action est placée à ses coordonnées réelles (événements Impect, cases de 2,5 m), "
                 "pour ce poste seulement. Le haut de la carte est le côté gauche du joueur. Le tableau "
                 "donne la part des actions par couloir et par tiers Impect. Descriptif : hors score.")
    notes_fiche("  \n".join(notes), False)


# ======================================================== profils similaires
# « Trouver des profils similaires » (09/10/2026, Alex ; V2 le 08/12/2026) : les
# joueurs du meme poste qui ressemblent le plus a celui de la fiche, d'abord sur
# SES QUALITES, en tenant compte du niveau du club. Cinq blocs, chacun mesure
# par une distance, puis ponderes :
#   piliers         percentiles des piliers du poste, trois modes (V3, 08/12/2026,
#                   etude Etude_Similarite_Joueurs/) -- pX = joueur de la fiche,
#                   pY = joueur compare, en percentile / 100 :
#                   « Ses qualités » (defaut) : w = pX^4 + lam * pY^4, avec
#                     lam = 1 - moyenne des piliers de X. Un pilier compte s'il est
#                     fort chez X (P90 pese ~80 fois un P30), un peu s'il n'est fort
#                     que chez Y (sinon les joueurs complets envahissent les voisins
#                     d'un specialiste), presque pas sinon. lam s'adapte : ~0,55
#                     pour un specialiste, ~0,2 pour un complet. Mesure sur 2 350
#                     cibles : bat l'ancienne ponderation (0,2 + pX) sur les 8 postes
#                     (ecart sur ses qualites, voisins du meme type) ; pas de gain
#                     hors echantillon.
#                   « Qualités strictes » : w = pX^3, ses qualites seules (voisins
#                     les plus proches sur ses qualites, mais un specialiste attire
#                     des joueurs complets : 14 % d'intrus).
#                   « Profil complet » : tous les piliers a egalite.
#   profils         correspondances aux profils RCSC (expliquees a 51-97 % par
#                   les piliers : poids faible)
#   club            niveau du club (club_rating_transformed, celui de la V10) :
#                   dans la similarite, en filtre ou ignore, au choix dans la fiche
#   pression        son jeu sous pression (etude de pression), en percentiles
#   pression_ligue  pression subie a ce poste dans son championnat
# Diagnostic du 08/12/2026 (auto-retrouvaille : ou se classe la vraie autre
# saison d'un joueur, 250 joueurs par poste) : V1 = 2 a 11 % du poste devant
# elle, V2 = 1 a 6 %. Retires : le bloc « niveau du joueur » (la moyenne des
# piliers suit deja le Score, r = 0,73-0,86 : le niveau comptait deux fois) et
# la ponderation des piliers par leur poids dans le Score (elle mesure la
# valeur, pas la ressemblance ; a egalite, meilleur sur 6 postes sur 8).
#
# Chaque distance est rapportee a la distance mediane entre deux joueurs du
# poste pris AU HASARD (mesuree sur la base, par poste). D'ou une echelle
# lisible : similarite = 100 x 0,5^distance -- 100 = identique, 50 = aussi
# proches que deux joueurs quelconques du poste, sous 50 = plus eloignes.
SIM_POIDS = {"piliers": 0.55, "profils": 0.05, "club": 0.20, "pression": 0.12, "pression_ligue": 0.08}
SIM_LIBELLES = {"piliers": "Piliers", "profils": "Profils RCSC", "club": "Niveau club",
                "pression": "Sous pression", "pression_ligue": "Pression du championnat"}
# Fiabilite d'une comparaison : pleine a partir de ce volume de jeu pour les DEUX
# joueurs. En dessous, la similarite est ramenee vers 50 (le niveau du hasard) :
# sur peu de matchs, deux joueurs se ressemblent ou different surtout par bruit.
SIM_MINUTES_PLEINES, SIM_MATCHS_PLEINS = 900, 10
SIM_CLE = ["playerId", "squadId", "iterationId", "position"]
SIM_PRESSION = ["pct_part_prog_fp", "pct_reussite_fp_vs_attendu_100", "pct_bypassed_vs_attendu_p90",
                "pct_pression_passe", "ambition"]
SIM_MODES = ("Ses qualités", "Qualités strictes", "Profil complet")
SIM_SOURCE_PILIERS = {"Ses qualités": "piliers_o", "Qualités strictes": "piliers_s", "Profil complet": "piliers"}
SIM_CLUB = ("Dans la similarité", "En filtre", "Ignoré")
SIM_PAGE = 50   # 09/12/2026 (Alex) : joueurs ajoutes a chaque clic sur « Afficher plus »
# 18/12/2026 (Alex) : zone de jeu (heatmap) dans la similarite, SUR DEMANDE (case decochee par
# defaut). Etude Etude_Similarite_Joueurs/V2_pivot_heatmap : la carte entiere (distance de
# Hellinger entre cartes miroir 21 x 14 lissees) retrouve mieux un joueur que centre de gravite +
# dispersions. Poids par poste : 6/8/10 15 %, lateraux et ailiers 10 %, centraux et 9 5 % (leur
# carte dit surtout la hauteur du bloc de l'equipe). Les autres blocs gardent leurs proportions.
SIM_POIDS_ZONE = {"CB": 0.05, "FB": 0.10, "WG": 0.10, "SIX": 0.15, "EIGHT": 0.15, "TEN": 0.15, "NINE": 0.05}
SIM_LIBELLES["zone"] = "Zone de jeu"
# Blocs dont l'absence chez le candidat compte comme un ecart moyen (similarite 50 du bloc) quand
# la reference est mesuree : sinon un joueur sans carte (saisons avant 25/26) passe devant.
SIM_NEUTRES = ("zone",)
SIM_PIVOT = "Pivot aérien"          # 18/12/2026 : 14e pilier des 9 dans la similarite (hors score V10)
_ZONE_YC = -34 + (68 / 28) * (np.arange(28) + 0.5)


def _cartes_zone(j: pd.DataFrame) -> np.ndarray:
    """Racine de la carte de saison miroir (off + def, sans CPA), regroupee en 21 x 14 cases de 5 m,
    lissee et normalisee (somme 1), pour chaque ligne de j ; NaN sans carte. Meme composition que la
    heatmap de la fiche (HEATMAP_POSTES_FICHE, HEATMAP_REPLI_POSTE). Miroir : le cote du poste
    (LEFT/RIGHT) toujours du meme cote ; axiaux : selon leur centre de gravite (un central gauche et
    un central droit se comparent)."""
    out = np.full((len(j), 21 * 14), np.nan, dtype=np.float32)
    if not HEATMAP_FICHIERS or j.empty:
        return out
    postes = sorted({p for pos in j["position"].unique()
                     for p in HEATMAP_POSTES_FICHE.get(pos, (pos,)) + tuple(
                         [HEATMAP_REPLI_POSTE[pos]] if pos in HEATMAP_REPLI_POSTE else [])})
    liste = ", ".join("'" + str(f).replace("'", "''") + "'" for f in HEATMAP_FICHIERS)
    in_p = ", ".join("'" + p.replace("'", "''") + "'" for p in postes)
    in_i = ", ".join(str(int(x)) for x in j["iterationId"].dropna().unique())
    try:
        h = connexion().execute(
            f"""SELECT playerId, squadId, iterationId, position, nx, ny, "off", "def", n_off
                FROM read_parquet([{liste}], union_by_name = true)
                WHERE position IN ({in_p}) AND iterationId IN ({in_i})""").df()
    except duckdb.Error:
        return out
    h = h[(h["nx"] == 42) & (h["ny"] == 28)].sort_values("n_off", ascending=False).drop_duplicates(SIM_CLE)
    grilles = {}
    for pid, sid, it, pos, o, df_ in zip(h["playerId"], h["squadId"], h["iterationId"], h["position"],
                                         h["off"], h["def"]):
        g = np.zeros((42, 28))
        for b in (o, df_):
            if isinstance(b, (bytes, bytearray, memoryview)):
                g += np.frombuffer(bytes(b), dtype="<u2").reshape(42, 28)
        if g.sum() <= 0:
            continue
        cote = 1.0 if pos.startswith("LEFT") else -1.0 if pos.startswith("RIGHT") else \
            (1.0 if g.sum(axis=0) @ _ZONE_YC >= 0 else -1.0)
        grilles[(int(pid), int(sid), int(it), pos)] = g if cote > 0 else g[:, ::-1]
    idx, cartes = [], []
    for k, (pid, sid, it, pos) in enumerate(zip(j["playerId"], j["squadId"], j["iterationId"], j["position"])):
        base = (int(pid), int(sid), int(it))
        gs = [grilles[(*base, p)] for p in HEATMAP_POSTES_FICHE.get(pos, (pos,)) if (*base, p) in grilles]
        if not gs and (*base, HEATMAP_REPLI_POSTE.get(pos)) in grilles:
            gs = [grilles[(*base, HEATMAP_REPLI_POSTE[pos])]]
        if gs:
            idx.append(k)
            cartes.append(sum(gs))
    if not idx:
        return out
    c = np.stack(cartes).reshape(-1, 21, 2, 14, 2).sum(axis=(2, 4))
    # Lissage (0,25 ; 0,5 ; 0,25) dans la longueur puis dans la largeur, bords repetes.
    p = np.pad(c, ((0, 0), (1, 1), (0, 0)), mode="edge")
    c = 0.25 * p[:, :-2] + 0.5 * p[:, 1:-1] + 0.25 * p[:, 2:]
    p = np.pad(c, ((0, 0), (0, 0), (1, 1)), mode="edge")
    c = 0.25 * p[:, :, :-2] + 0.5 * p[:, :, 1:-1] + 0.25 * p[:, :, 2:]
    c = c / c.sum(axis=(1, 2), keepdims=True)
    out[np.array(idx)] = np.sqrt(c).reshape(len(idx), -1)
    return out


def _sim_distances(d: dict, i: int) -> dict[str, np.ndarray]:
    """Distance de chaque joueur du poste au joueur d'indice i, bloc par bloc
    (NaN quand le bloc n'est pas mesure pour l'un des deux). Deux versions des
    piliers (cf. SIM_SOURCE_PILIERS) : « piliers » a egalite, « piliers_o »
    modele O (pX^4 + lam pY^4), « piliers_s » qualites strictes (pX^3).
    w : poids par pilier (vecteur) ou par joueur et par pilier (matrice)."""
    def rms(m: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
        e = (m - m[i]) ** 2
        w = np.ones(m.shape[1]) if w is None else w
        ok = ~np.isnan(e)
        w = np.where(ok, w, 0.0)
        den = w.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.sqrt((np.where(ok, e, 0.0) * w).sum(axis=1) / np.where(den > 0, den, np.nan))
    P = d.get("piliers_calcul", d["piliers"])              # 18/12 : 9 = pivot absent mis a 50
    px = np.nan_to_num(P[i], nan=0.0) / 100                  # pilier non mesure chez X : poids nul
    py = np.nan_to_num(P, nan=0.0) / 100
    lam = 1 - (np.nanmean(P[i]) / 100 if np.isfinite(P[i]).any() else 0.5)
    out = {"piliers": rms(P), "piliers_o": rms(P, px ** 4 + lam * py ** 4), "piliers_s": rms(P, px ** 3),
           "profils": rms(d["profils"]), "club": np.abs(d["club"] - d["club"][i]),
           "pression": rms(d["pression"]), "pression_ligue": rms(d["pression_ligue"])}
    if "zone" in d:      # 18/12/2026 : distance de Hellinger entre cartes (racines stockees), 0 a 1
        Z = d["zone"]
        out["zone"] = np.sqrt(0.5 * ((Z - Z[i]) ** 2).sum(axis=1))
    return out


# 18/12/2026 : cache_resource (objet partage : la version cache_data recopiait tous les tableaux a
# chaque appel) et 6 h au lieu de 10 min (tous les caches sont vides quand la base change). Le
# resultat n'est jamais modifie par les appelants (profils_similaires travaille sur des copies).
@st.cache_resource(ttl=6 * 3600, max_entries=24, show_spinner=False)
def _donnees_similarite_sans_zone(arch: str, poids: tuple = POIDS_DEFAUT) -> dict:
    """Tout ce qu'il faut pour comparer les joueurs d'un poste, en tableaux
    alignes sur la meme liste de joueurs. poids : cle de cache seulement.
    25/12/2026 : sans les cartes de zone, ajoutees par donnees_similarite."""
    avec_pression = pression_dispo()
    avec_pivot = arch == "NINE" and pivot_dispo()
    champs_p = (""", v.pct_part_prog_fp, v.pct_reussite_fp_vs_attendu_100, v.pct_bypassed_vs_attendu_p90,
               v.pct_pression_passe, v.maintien_ambition""" if avec_pression else "")
    j = requete(f"""SELECT v.playerId, v.squadId, v.iterationId, v.position, v.nom, v.club, v.competition,
               v.saison, v.pays, v.top5_europe, round(v.age_years, 1) AS age, v.minutes_jouees AS minutes,
               v.n_matches_oppw AS matchs, v.club_rating_transformed AS niveau_club,
               v.profil_principal{champs_p}{", v.contrat_fin" if contrat_dispo() else ""}
               {", v.pivot_score_pct" if avec_pivot else ""}
        FROM v_joueurs v WHERE v.archetype = ?""", (arch,), memoire=False) \
        .drop_duplicates(SIM_CLE).reset_index(drop=True)
    idx = pd.MultiIndex.from_frame(j[SIM_CLE])
    pil = requete("""SELECT playerId, squadId, iterationId, position, pilier, percentile
        FROM fait_pilier WHERE archetype = ?""", (arch,), memoire=False)
    P = pil.pivot_table(index=SIM_CLE, columns="pilier", values="percentile").reindex(idx)
    try:
        pro = requete("""SELECT playerId, squadId, iterationId, position, profil_id, correspondance
            FROM fait_profil WHERE archetype = ?""", (arch,), memoire=False)
        R = pro.pivot_table(index=SIM_CLE, columns="profil_id", values="correspondance").reindex(idx)
    except duckdb.Error:
        R = pd.DataFrame(index=idx)
    X = np.full((len(j), len(SIM_PRESSION)), np.nan)
    L = np.full((len(j), 2), np.nan)
    if avec_pression:
        x = j[SIM_PRESSION[:-1]].apply(pd.to_numeric, errors="coerce")
        x = x.where(x >= 0)                                    # -1 = percentile non mesure
        # Maintien de l'ambition : un rapport (mediane ~0,7), mis sur 0-100 comme les percentiles.
        x["ambition"] = (pd.to_numeric(j["maintien_ambition"], errors="coerce") * 70).clip(0, 100)
        X = x.to_numpy(dtype=float)
        try:
            # 08/12/2026 : les milieux fusionnes (DEFENSE_CENTRAL_MIDFIELD -> DMCM) n'ont
            # pas de ligne DMCM dans dim_pression_championnat (DM et CM seulement) :
            # le bloc manquait pour 100 % des SIX/EIGHT. DMCM = moyenne de DM et CM.
            lig = requete("""WITH m AS (SELECT position,
                           unnest(CASE WHEN pos = 'DMCM' THEN ['DM', 'CM'] ELSE [pos] END) AS pos
                           FROM dim_poste_pression)
                SELECT c.iterationId, m.position, avg(c.pression_passe) AS lp,
                       avg(c.pression_reception) AS lr
                FROM dim_pression_championnat c JOIN m USING (pos) GROUP BY ALL""")
            L = j[["iterationId", "position"]].merge(lig, on=["iterationId", "position"], how="left")[["lp", "lr"]] \
                .to_numpy(dtype=float)
        except duckdb.Error:
            pass
    d = {"joueurs": j, "piliers": P.to_numpy(dtype=float), "noms_piliers": list(P.columns),
         "profils": R.to_numpy(dtype=float) if R.shape[1] else np.full((len(j), 1), np.nan),
         "club": pd.to_numeric(j["niveau_club"], errors="coerce").to_numpy(dtype=float),
         "pression": X, "pression_ligue": L}
    if avec_pivot:
        # 18/12/2026 (Alex) : le pivot aerien (percentile au poste) compte comme un pilier de plus,
        # au meme poids. Affichage : NaN quand il n'est pas mesure (avant 25/26) ; calcul : 50
        # (neutre), sinon une saison sans pivot ressemble a tout le monde sur ce point et remonte.
        pv = pd.to_numeric(j["pivot_score_pct"], errors="coerce").to_numpy(dtype=float)
        d["piliers"] = np.column_stack([d["piliers"], pv])
        d["noms_piliers"] = d["noms_piliers"] + [SIM_PIVOT]
        calc = d["piliers"].copy()
        a_piliers = np.isfinite(calc[:, :-1]).any(axis=1)  # sans aucun pilier : reste non comparable
        calc[:, -1] = np.where(np.isnan(pv) & a_piliers, 50.0, pv)
        d["piliers_calcul"] = calc
    # Echelle de chaque bloc : distance mediane a 40 joueurs de reference tires au
    # hasard (graine fixe : memes echelles d'un affichage a l'autre).
    tirage = np.random.default_rng(7).choice(len(j), size=min(40, len(j)), replace=False)
    morceaux: dict[str, list] = {}
    for i in tirage:
        for b, v in _sim_distances(d, int(i)).items():
            morceaux.setdefault(b, []).append(v)
    d["echelles"] = {}
    for b, v in morceaux.items():
        v = np.concatenate(v)
        v = v[~np.isnan(v) & (v > 0)]
        d["echelles"][b] = float(np.median(v)) if len(v) else np.nan
    return d


@st.cache_resource(ttl=6 * 3600, max_entries=24, show_spinner=False)
def donnees_similarite(arch: str, poids: tuple = POIDS_DEFAUT) -> dict:
    """Donnees de similarite completes : les precedentes + cartes de zone et leur echelle (memes 40 joueurs)."""
    d = _donnees_similarite_sans_zone(arch, poids)
    if arch not in SIM_POIDS_ZONE:
        return d
    n = len(d["joueurs"])
    Z = _cartes_zone(d["joueurs"])
    tirage = np.random.default_rng(7).choice(n, size=min(40, n), replace=False)
    v = [np.sqrt(0.5 * ((Z - Z[int(i)]) ** 2).sum(axis=1)) for i in tirage]
    ech = np.nan
    if v:
        v = np.concatenate(v)
        v = v[~np.isnan(v) & (v > 0)]
        ech = float(np.median(v)) if len(v) else np.nan
    return {**d, "zone": Z, "echelles": {**d["echelles"], "zone": ech}}


def _pct_similarite(sim: pd.Series, minutes: pd.Series) -> np.ndarray:
    """09/12/2026 (Alex) : percentile de chaque similarite dans le pool du poste. Pool = les lignes
    d'au moins SIM_MINUTES_PLEINES minutes, toutes saisons (sous ce volume la similarite est ramenee
    vers 50 : ces lignes tasseraient le pool). Applique a toutes les lignes ; rang moyen des ex aequo."""
    v = pd.to_numeric(sim, errors="coerce").to_numpy(dtype=float)
    pool = np.sort(v[(pd.to_numeric(minutes, errors="coerce").fillna(0).to_numpy() >= SIM_MINUTES_PLEINES)
                     & ~np.isnan(v)])
    if not len(pool):
        return np.full(len(v), np.nan)
    bas, haut = np.searchsorted(pool, v, "left"), np.searchsorted(pool, v, "right")
    return np.where(np.isnan(v), np.nan, np.round(100 * (bas + haut) / 2 / len(pool), 1))   # 1 decimale : le haut du pool se tasse vers 100


def profils_similaires(cle: tuple, poids: tuple = POIDS_DEFAUT, mode_piliers: str = SIM_MODES[0],
                       club_dans_sim: bool = True, zone: bool = False,
                       cartes: bool = True) -> tuple[pd.DataFrame, dict]:
    """Toutes les saisons des joueurs du meme poste (sans dedoublonner : les
    filtres de la fiche passent d'abord), avec leur similarite au joueur de la
    fiche. cle : (playerId, squadId, iterationId, position, archetype).
    Renvoie aussi {'qualites': [(pilier, percentile)] x 3, 'niveau_club': ...}."""
    # cartes=False (sim_reference) : meme similarite, sans charger les cartes de zone
    d = (donnees_similarite if cartes or zone else _donnees_similarite_sans_zone)(cle[4], poids)
    j = d["joueurs"]
    moi = np.flatnonzero((j["playerId"] == cle[0]) & (j["squadId"] == cle[1])
                         & (j["iterationId"] == cle[2]) & (j["position"] == cle[3]))
    if not len(moi):
        return pd.DataFrame(), {}
    i = int(moi[0])
    out = j.copy()
    dist = _sim_distances(d, i)
    poids_blocs = dict(SIM_POIDS)
    w_zone = SIM_POIDS_ZONE.get(cle[4], 0.0) if zone and "zone" in d else 0.0
    if w_zone:     # 18/12/2026 : la zone prend sa part, les autres blocs gardent leurs proportions
        poids_blocs = {b: w * (1 - w_zone) for b, w in poids_blocs.items()} | {"zone": w_zone}
    if not club_dans_sim:
        poids_blocs["club"] = 0.0
    somme, poids_dispo = np.zeros(len(j)), np.zeros(len(j))
    for bloc, w in poids_blocs.items():
        source = SIM_SOURCE_PILIERS.get(mode_piliers, "piliers_o") if bloc == "piliers" else bloc
        ech = d["echelles"].get(source)
        if not ech or np.isnan(ech) or source not in dist:
            continue
        rel = dist[source] / ech                           # 1 = ecart de deux joueurs au hasard
        if w > 0:
            out[f"sim_{bloc}"] = np.round(100 * 0.5 ** rel, 0)   # affichage : vide si non mesure
        if bloc in SIM_NEUTRES and np.isfinite(rel[i]):
            rel = np.where(np.isnan(rel), 1.0, rel)        # candidat sans donnee : ecart moyen
        ok = ~np.isnan(rel)
        somme += np.where(ok, rel, 0.0) * w
        poids_dispo += ok * w
    with np.errstate(invalid="ignore", divide="ignore"):
        brute = 100 * 0.5 ** (somme / np.where(poids_dispo > 0, poids_dispo, np.nan))
    # Les piliers sont le coeur de la comparaison : sans eux, pas de similarite.
    brute = np.where(np.isnan(dist["piliers"]), np.nan, brute)
    volume = np.minimum(out["minutes"].fillna(0) / SIM_MINUTES_PLEINES,
                        out["matchs"].fillna(0) / SIM_MATCHS_PLEINS).clip(0, 1).to_numpy(dtype=float)
    fiab = np.sqrt(volume * volume[i])                      # les deux joueurs comptent
    out["similarite_brute"] = np.round(brute, 1)
    out["fiabilite"] = np.round(100 * fiab, 0)
    out["similarite"] = np.round(50 + (brute - 50) * (0.5 + 0.5 * fiab), 1)
    out["blocs_mesures"] = np.round(100 * poids_dispo / sum(poids_blocs.values()), 0)
    out["niv_club"] = np.round(100 * d["club"], 0)
    # Ses 3 meilleures qualites (piliers mesures, plus hauts percentiles) : le
    # percentile de chaque joueur propose sur chacune.
    P, noms, moi_p = d["piliers"], d["noms_piliers"], d["piliers"][i]
    ordre = [k for k in np.argsort(-np.nan_to_num(moi_p, nan=-1.0)) if not np.isnan(moi_p[k])][:3]
    for r, k in enumerate(ordre, 1):
        out[f"qualite_{r}"] = np.round(P[:, k], 0)
    # Les deux piliers ou il differe le plus (+ = plus haut que le joueur de la fiche).
    ecart = P - moi_p
    absd = np.where(np.isnan(ecart), -1.0, np.abs(ecart))
    top2 = np.argsort(-absd, axis=1)[:, :2]
    noms_aff = [tr(nom_pilier(p, cle[4])) for p in noms]
    out["ecarts"] = [" · ".join(f"{noms_aff[k]} {ecart[r, k]:+.0f}" for k in top2[r] if absd[r, k] >= 0)
                     for r in range(len(out))]
    out = out[out["playerId"] != cle[0]].dropna(subset=["similarite"])
    meta = {"qualites": [(noms[k], float(moi_p[k])) for k in ordre], "niveau_club": d["club"][i],
            "poids": poids_blocs, "zone_ref": bool("zone" in d and np.isfinite(d["zone"][i]).any())}
    return out.sort_values("similarite", ascending=False).reset_index(drop=True), meta


def _resume_similaire(c, arch: str, cle_fiche: tuple) -> None:
    """09/12/2026 (Alex) : joueur coche dans les profils similaires -> comme dans Tri & listes :
    fiche resume (la saison proposee), feux, envoi dans une liste du poste, fiche complete."""
    k = (int(c.playerId), int(c.squadId), int(c.iterationId), c.position)
    r = requete(f"""SELECT {CHAMPS} FROM v_joueurs WHERE playerId=? AND squadId=? AND iterationId=?
        AND position=? AND archetype=? LIMIT 1""", (*k, arch))
    if r.empty:
        if st.button(f"Ouvrir la fiche de {c.nom} ({c.saison}, {c.club})", key=f"sim_open_{cle_fiche}",
                     type="primary"):
            ouvrir_fiche(*k, arch)
        return
    jr = r.iloc[0]
    pid, ctx = int(jr.playerId), f"sim{cle_fiche[0]}"
    fiche_resume(jr, ctx)
    bloc_feux(pid, f"{ctx}_{pid}", hors_liste=True)
    cols = st.columns([1.25, 0.9, 1, 1.15, 0.85, 1])
    for col, (code, (nom, picto, court)) in zip(cols, TRI_CATEGORIES.items()):
        if col.button(f"{picto} {tr(court)}", key=f"sim_tri_{ctx}_{code}_{pid}", width="stretch",
                      type="secondary",
                      help=f"Envoyer dans « {tr(nom)} » ({arch})"):
            tri_classer(arch, pid, code, jr.nom, jr.club)
            st.session_state["_message_listes"] = f"{jr.nom} → {arch} · {tr(nom)}"
            st.rerun()
    if cols[-1].button(":material/description: Fiche", key=f"sim_fiche_{ctx}_{pid}", width="stretch",
                       help="Ouvrir la fiche complète"):
        _tri_ouvrir(jr)


def section_similaires(j, cle: tuple) -> None:
    """Resultat du bouton « Trouver des profils similaires »."""
    arch = cle[4]
    st.markdown(f"#### :material/search: Profils similaires à {j.nom}")
    g1, g2, g3 = st.columns([2.2, 1.8, 1.5])
    mode = g1.radio("Ressemblance", SIM_MODES, key=f"sim_mode_{cle}", horizontal=True,
                    help="Ses qualités : chaque pilier compte d'autant plus qu'il y est fort (un P90 pèse "
                         "environ 80 fois un P30) ; un pilier où seul l'autre joueur est fort compte un peu, "
                         "pour qu'un spécialiste trouve des spécialistes et un joueur complet des joueurs "
                         "complets. Qualités strictes : seules ses qualités comptent, au plus près, même si "
                         "l'autre joueur est fort ailleurs. Profil complet : tous les piliers comptent autant.")
    mode_club = g2.radio("Niveau du club", SIM_CLUB, key=f"sim_club_{cle}", horizontal=True,
                         help="Dans la similarité : un club de niveau proche rapproche les deux joueurs "
                              "(20 % du total). En filtre : seuls les clubs de la fourchette choisie restent. "
                              "Ignoré : le niveau du club ne compte pas.")
    avec_zone = False
    if arch in SIM_POIDS_ZONE and HEATMAP_FICHIERS:
        avec_zone = g3.checkbox(
            "Tenir compte de la zone de jeu (heatmap)", value=False, key=f"sim_zone_{cle}",
            help=f"Ajoute la heatmap à la comparaison ({SIM_POIDS_ZONE[arch] * 100:.0f} % du total à ce poste). "
                 "Cartes comparées en miroir : gauche et droite ramenées du même côté. Heatmaps "
                 "disponibles depuis 25/26 ; un joueur sans heatmap compte comme un écart moyen. "
                 "Sous ~600 minutes, une carte reflète surtout quelques matchs.")
    sim, meta = profils_similaires(cle, cle_donnees(), mode, mode_club == SIM_CLUB[0], zone=avec_zone)
    if avec_zone and not meta.get("zone_ref", True):
        g3.caption(f"Pas de heatmap pour {j.nom} sur cette fiche : la zone de jeu ne compte pas.")
    if sim.empty:
        st.caption("Comparaison impossible : les piliers de ce joueur ne sont pas mesurés.")
        return
    # 09/12/2026 (Alex) : percentile de la similarite dans le poste, AVANT les filtres (sinon il
    # changerait avec eux) ; suit le mode de ressemblance et le choix du niveau du club.
    sim = sim.assign(pct_similarite=_pct_similarite(sim["similarite"], sim["minutes"]))
    nc = meta.get("niveau_club")
    base = int(round(100 * nc)) if nc is not None and not np.isnan(nc) else 50
    bornes = None
    if mode_club == SIM_CLUB[1]:
        bornes = g3.slider("Niveau du club (0-100)", 0, 100, (max(0, base - 15), min(100, base + 15)),
                           key=f"sim_bornes_{cle}",
                           help=f"Niveau du club de {j.nom} : {base}. Même échelle que le niveau de club de la V10 "
                                "(rating de club transformé, × 100).")
    f1, f2, f3, f4 = st.columns([2, 1, 1, 1])
    toutes = sorted(sim["saison"].dropna().unique(), key=fin_saison, reverse=True)
    saisons_sim = f1.multiselect("Saisons", toutes, default=[x for x in toutes if x in (saison or [])],
                                 key=f"sim_saisons_{cle}", placeholder="Toutes les saisons")
    age_sim = f2.slider("Âge maximum", 16, 40, 40, key=f"sim_age_{cle}")
    min_sim = f3.slider("Minutes minimum", 400, 3000, 400, step=100, key=f"sim_min_{cle}")
    sans_top5 = f4.checkbox("Sans les 5 grands championnats", key=f"sim_top5_{cle}")
    # 09/12/2026 (Alex) : memes filtres que la barre laterale et l'onglet Pression -- la MLS seule
    # (MLS Next Pro et USL restent), championnats de jeunes (LIGUES_JEUNES), fin de contrat.
    sans_mls = f4.checkbox("Exclure la MLS", key=f"sim_mls_{cle}")
    sans_non_appr = f4.checkbox("Exclure les championnats non appréciés", key=f"sim_nonappr_{cle}",
                                help=_aide_non_appr())
    sans_jeunes = f4.checkbox("Exclure les championnats de jeunes", key=f"sim_jeunes_{cle}",
                              help="Retire les championnats réservés aux équipes de jeunes (U17 à U23, "
                                   "Primavera, Premier League 2…).")
    plage_sim, sans_date_sim, sans_dep_sim = (), False, False
    if "contrat_fin" in sim:
        h1, h2, h3 = st.columns([2, 2, 2])
        _auj = pd.Timestamp.now().date()
        plage_sim = h1.date_input(
            "Fin de contrat entre", value=(), min_value=_auj.replace(year=_auj.year - 5),
            max_value=_auj.replace(year=_auj.year + 10), format="DD/MM/YYYY", key=f"sim_contrat_{cle}",
            help="Clique une première date puis une seconde : seuls restent les joueurs dont le contrat "
                 "se termine entre les deux. Vide = pas de filtre.")
        plage_sim = tuple(plage_sim) if isinstance(plage_sim, (tuple, list)) else (plage_sim,)
        sans_date_sim = h2.checkbox("Garder aussi les joueurs sans date", key=f"sim_contrat_sans_{cle}",
                                    disabled=len(plage_sim) != 2)
        sans_dep_sim = h3.checkbox("Exclure les fins de contrat dépassées", key=f"sim_contrat_dep_{cle}")
        if len(plage_sim) == 1:
            h1.caption("Choisis la seconde date pour activer le filtre.")
    # 17/12/2026 (Alex) : continent du club, memes pastilles que Tri & listes (pays du championnat)
    conts_sim = _choix_continents(f"sim_{cle}") if "pays" in sim else list(CONTINENTS_TOUS)
    # 08/12/2026 : filtres AVANT de garder une saison par joueur (sinon un joueur
    # dont la saison la plus ressemblante est filtree disparaissait, meme si une
    # autre de ses saisons passait les filtres).
    vue = sim[(sim["minutes"] >= min_sim) & ((sim["age"] <= age_sim) | sim["age"].isna() if age_sim == 40
                                             else sim["age"] <= age_sim)]
    if saisons_sim:
        vue = vue[vue["saison"].isin(saisons_sim)]
    if sans_top5:
        vue = vue[~vue["top5_europe"].fillna(False).astype(bool)]
    if sans_mls:
        vue = vue[vue["competition"] != "Major League Soccer"]
    if sans_non_appr:
        vue = vue[~vue["competition"].isin(ligues_non_appreciees())]
    if sans_jeunes:
        vue = vue[~vue["competition"].isin(LIGUES_JEUNES)]
    if set(conts_sim) != set(CONTINENTS_TOUS):
        vue = vue[vue["pays"].map(continent_de).isin(conts_sim)]
    if "contrat_fin" in vue:
        _fin = pd.to_datetime(vue["contrat_fin"], errors="coerce")
        if len(plage_sim) == 2:
            _d1, _d2 = (pd.Timestamp(x) for x in sorted(plage_sim))
            vue = vue[_fin.between(_d1, _d2) | (_fin.isna() & sans_date_sim)]
            _fin = _fin.loc[vue.index]
        if sans_dep_sim:
            vue = vue[_fin.isna() | (_fin >= pd.Timestamp.now().normalize())]
    if bornes is not None:
        vue = vue[vue["niv_club"].between(*bornes)]
    vue = vue.sort_values("similarite", ascending=False).drop_duplicates("playerId").reset_index(drop=True)
    # 09/12/2026 (Alex) : plus de plafond a 50 ; « Afficher plus » ajoute SIM_PAGE joueurs en bas.
    # Le compteur repart a SIM_PAGE des qu'un reglage change (signature des reglages).
    k_n, k_sig = f"sim_n_{cle}", f"sim_sig_{cle}"
    sig = repr((mode, mode_club, bornes, saisons_sim, age_sim, min_sim, sans_top5, sans_mls, sans_jeunes,
                sans_non_appr and tuple(ligues_non_appreciees()), plage_sim, sans_date_sim, sans_dep_sim,
                tuple(sorted(conts_sim))))
    if st.session_state.get(k_sig) != sig or k_n not in st.session_state:
        st.session_state[k_sig], st.session_state[k_n] = sig, SIM_PAGE
    n_tot = len(vue)
    vue = vue.head(st.session_state[k_n])
    if vue.empty:
        st.caption("Aucun joueur ne passe ces filtres.")
        return
    poids_eff = meta.get("poids", SIM_POIDS)
    total_eff = sum(poids_eff.values()) or 1.0
    blocs = [b for b in poids_eff if f"sim_{b}" in vue]
    qualites = meta.get("qualites", [])
    pct = lambda nom, aide: st.column_config.NumberColumn(nom, format="%.0f", help=aide)    # noqa: E731
    cfg_qualites = {
        f"qualite_{r}": pct(f"{tr(nom_pilier(p, arch))} · P{v:.0f}",
                            f"Percentile du joueur proposé sur l'une des 3 meilleures qualités de {j.nom} "
                            f"(P{v:.0f} chez lui).")
        for r, (p, v) in enumerate(qualites, 1)}
    ev = st.dataframe(
        vue, hide_index=True, width="stretch", height=min(640, 80 + 36 * len(vue)),
        key=f"sim_tbl_{cle}", on_select="rerun", selection_mode="single-row",
        column_order=["nom", "club", "competition", "saison", "age"]
                     + (["contrat_fin"] if "contrat_fin" in vue else []) + ["minutes", "niv_club", "similarite",
                      "pct_similarite", "fiabilite"] + list(cfg_qualites) + ["ecarts"] + [f"sim_{b}" for b in blocs]
                     + ["blocs_mesures", "profil_principal"],
        column_config={
            "similarite": st.column_config.ProgressColumn(
                "Similarité", min_value=0, max_value=100, format="%.0f",
                help="100 = identique. 50 = aussi proches que deux joueurs du poste pris au hasard. "
                     "Déjà ramenée vers 50 quand la comparaison est peu fiable."),
            "pct_similarite": st.column_config.NumberColumn(
                "Percentile", format="%.1f",
                help="Percentile de la similarité parmi tous les joueurs du poste (900 minutes et plus, toutes saisons, avant les filtres) : P95 = plus proche de lui que 95 % des joueurs du poste. Suit le mode de ressemblance et le choix du niveau du club."),
            "fiabilite": st.column_config.NumberColumn(
                "Fiabilité", format="%.0f %%",
                help=f"Volume de jeu des DEUX joueurs : 100 % à partir de {SIM_MINUTES_PLEINES} minutes "
                     f"et {SIM_MATCHS_PLEINS} matchs chacun. En dessous, la similarité est ramenée vers 50 "
                     "(à 0 % elle ne s'écarte de 50 que de moitié) : peu de minutes = comparaison moins sûre."),
            "contrat_fin": st.column_config.DateColumn("Fin contrat", format="MM/YYYY"),
            "niv_club": st.column_config.NumberColumn(
                "Niv. club", format="%.0f",
                help=f"Niveau du club (0-100, échelle de la V10). Club de {j.nom} : {base}."),
            **cfg_qualites,
            "ecarts": st.column_config.TextColumn(
                "Plus gros écarts",
                help=f"Les deux piliers où il diffère le plus de {j.nom}, en points de percentile : "
                     "+ = plus haut que lui, − = plus bas."),
            **{f"sim_{b}": pct(SIM_LIBELLES[b], f"Similarité sur ce seul bloc (poids "
                                                 f"{poids_eff[b] / total_eff * 100:.0f} % dans le total).") for b in blocs},
            "blocs_mesures": st.column_config.NumberColumn(
                "Blocs mesurés", format="%.0f %%",
                help="Part du poids total réellement mesurée pour ce joueur : sans données de pression, "
                     "la comparaison repose sur les autres blocs."),
            "minutes": st.column_config.NumberColumn("Min", format="%d"),
            "profil_principal": st.column_config.TextColumn("Profil RCSC"),
        })
    if n_tot > len(vue):
        p1, p2 = st.columns([1, 3], vertical_alignment="center")
        if p1.button(f":material/expand_more: Afficher {min(SIM_PAGE, n_tot - len(vue))} de plus", key=f"sim_plus_{cle}",
                     width="stretch", help="Ajoute les joueurs suivants en bas du tableau."):
            st.session_state[k_n] += SIM_PAGE
            st.rerun()
        p2.caption(f"{len(vue)} joueurs affichés sur {n_tot} qui passent les filtres.")
    else:
        st.caption(f"Les {n_tot} joueurs qui passent les filtres sont affichés.")
    choix = ev.selection["rows"] if ev and "rows" in ev.selection else []
    if choix and choix[0] < len(vue):
        _resume_similaire(vue.iloc[choix[0]], arch, cle)
    actifs = [b for b, w in poids_eff.items() if w > 0]
    poids_txt = " · ".join(f"{SIM_LIBELLES[b].lower()} {poids_eff[b] / total_eff * 100:.0f} %" for b in actifs)
    _nb = lambda v: float(v) if pd.notna(v) else 0.0                                      # noqa: E731
    moi_fiab = min(1.0, _nb(j.minutes) / SIM_MINUTES_PLEINES, _nb(j.matchs) / SIM_MATCHS_PLEINS)
    notes = [f"Comparaison dans le pool **{arch}**, toutes saisons ; un joueur n'apparaît qu'une fois, avec sa "
             f"saison la plus ressemblante parmi celles qui passent les filtres. Poids : {poids_txt}.",
             "**Similarité** : 100 = identique, 50 = aussi proches que deux joueurs du poste pris au hasard. "
             "Elle dit que deux joueurs se ressemblent, pas que l'un vaut l'autre. "
             ":material/touch_app: Coche une ligne pour voir sa fiche résumé, poser ses feux et l'envoyer dans une "
             "liste ; « Afficher plus » sous le tableau pour descendre plus loin."]
    if arch == "NINE" and SIM_PIVOT in _donnees_similarite_sans_zone(arch, cle_donnees())["noms_piliers"]:
        notes.append("**Pivot aérien** : compté comme un pilier de plus. Non mesuré avant 25/26 : "
                     "il compte alors comme moyen (percentile 50).")
    if moi_fiab < 1:
        notes.insert(0, f":material/warning: **{j.nom} n'a que {j.minutes:.0f} minutes** sur cette fiche : toutes les "
                        "comparaisons sont moins fiables, et les similarités sont resserrées vers 50.")
    st.caption("  \n".join(notes))


# ---------------------------------------------- similarite a un joueur de reference
# 09/12/2026 (Alex) : chaque joueur du poste est compare au(x) joueur(s) de reference de
# Charleroi (fiche, fiche resume, colonnes des listes et de la recherche). Meme calcul que le
# bouton « Trouver des profils similaires » en mode « Ses qualités » (modele O), mais SANS le
# niveau du club : ici on veut savoir si le joueur a le profil, pas le niveau ; les autres
# blocs sont renormalises sur le poids restant. Reference = la saison la plus recente du
# joueur a ce poste avec au moins SIM_MINUTES_PLEINES minutes (a defaut, sa saison la plus
# jouee) : elle avance seule avec la saison.
# 09/12/2026 (Alex, tous les postes) : une ou deux references par poste,
# (playerId, nom affiche, suffixe des colonnes sim_<suffixe> / pct_sim_<suffixe>, libelle court).
# SIX et EIGHT : les deux memes milieux (fusion DM/CM). WG : Mbemba, pas Pflucke.
_REF_MILIEUX = [(159887, "Boukamir", "boukamir", "Boukamir"), (214758, "Khalifi", "khalifi", "Khalifi")]
SIM_REF = {
    "GK": [(103168, "Koné", "kone", "Koné")],
    "CB": [(119423, "Keita", "keita", "Keita"), (51323, "Ousou", "ousou", "Ousou")],
    "FB": [(13360, "Nzita", "nzita", "Nzita"), (43428, "Van den Kerkhof", "vdk", "VdK")],
    "WG": [(131351, "Mbemba", "mbemba", "Mbemba")],
    "SIX": _REF_MILIEUX,
    "EIGHT": _REF_MILIEUX,
    "TEN": [(127942, "Romsaas", "romsaas", "Romsaas")],
    "NINE": [(49073, "Scheidler", "scheidler", "Scheidler")],
}
# Role du joueur de reference, pour les aides des colonnes (« Similarité avec X (le 10 de Charleroi) »).
SIM_REF_ROLE = {"GK": "le gardien", "CB": "défenseur central", "FB": "latéral", "WG": "ailier",
                "SIX": "milieu", "EIGHT": "milieu", "TEN": "le 10", "NINE": "le 9"}
# Toutes les colonnes de reference, dans l'ordre des postes (une colonne absente du tableau est ignoree).
SIM_REF_COLONNES = list(dict.fromkeys(c for refs in SIM_REF.values() for _, _, s, _ in refs
                                      for c in (f"sim_{s}", f"pct_sim_{s}")))


def refs_poste(arch: str) -> list[tuple]:
    """Joueurs de reference du poste : [(playerId, nom, suffixe, libelle court)]."""
    return SIM_REF.get(arch, [])


def _cfg_sim_ref() -> dict:
    """Configuration des colonnes Sim. <ref> / P. <ref> (une paire par reference)."""
    par_suffixe = {}
    for arch, refs in SIM_REF.items():
        for _, nom, s, court in refs:
            par_suffixe.setdefault(s, (nom, court, []))[2].append(arch)
    cfg = {}
    for s, (nom, court, archs) in par_suffixe.items():
        postes = " ou ".join(archs)
        cfg[f"sim_{s}"] = st.column_config.NumberColumn(
            f"Sim. {court}", format="%.0f", width=70,
            help=f"Similarité avec {nom} ({SIM_REF_ROLE[archs[0]]} de Charleroi), même calcul que « Trouver des "
                 "profils similaires » : ses qualités d'abord, sans le niveau du club (le profil seul). "
                 "100 = identique, 50 = aussi proches que deux joueurs du poste pris au hasard. Les scores "
                 "au-dessus de 70 sont rares : lire aussi le percentile (colonne voisine).")
        cfg[f"pct_sim_{s}"] = st.column_config.NumberColumn(
            f"P. {court}", format="%.0f", width=62,
            help=f"Percentile de la similarité avec {nom} parmi les {postes} (900 minutes et plus, toutes "
                 f"saisons). P90 = plus proche de {nom} que 90 % des {postes}.")
    return cfg


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def sim_reference(arch: str, pid_ref: int, poids: tuple = POIDS_DEFAUT) -> tuple[pd.DataFrame, str | None]:
    """Similarite de chaque ligne du poste au joueur de reference pid_ref (colonnes
    SIM_CLE + saison + sim_ref + pct_ref) et la saison de reference."""
    r = requete("""SELECT playerId, squadId, iterationId, position, saison, minutes_jouees AS minutes
        FROM v_joueurs WHERE archetype = ? AND playerId = ?""", (arch, int(pid_ref)))
    if r.empty:
        return pd.DataFrame(), None
    r["fin"] = r["saison"].map(fin_saison)
    assez = r[r["minutes"] >= SIM_MINUTES_PLEINES]
    ref = (assez.sort_values(["fin", "minutes"], ascending=False) if not assez.empty
           else r.sort_values("minutes", ascending=False)).iloc[0]
    sim, _ = profils_similaires((int(ref.playerId), int(ref.squadId), int(ref.iterationId), ref.position, arch),
                                poids, SIM_MODES[0], club_dans_sim=False, cartes=False)
    if sim.empty:
        return pd.DataFrame(), str(ref.saison)
    out = sim[SIM_CLE + ["saison", "minutes", "similarite"]].rename(columns={"similarite": "sim_ref"})
    # 09/12/2026 (Alex) : percentile de la similarite dans le pool du poste. Pool = les lignes
    # d'au moins SIM_MINUTES_PLEINES minutes, toutes saisons (sous ce volume la similarite est
    # ramenee vers 50 : ces lignes tasseraient le pool). Applique a toutes les lignes.
    out["pct_ref"] = _pct_similarite(out["sim_ref"], out["minutes"])
    return out.drop(columns="minutes"), str(ref.saison)


def sim_ref_valeur(arch: str, cle: tuple, pid_ref: int) -> tuple[float | None, float | None, str | None]:
    """(similarite au joueur de reference pid_ref, son percentile dans le poste, saison de reference)."""
    t, s_ref = sim_reference(arch, pid_ref, cle_donnees())
    if t.empty:
        return None, None, s_ref
    m = t[(t["playerId"] == cle[0]) & (t["squadId"] == cle[1]) & (t["iterationId"] == cle[2])
          & (t["position"] == cle[3])]
    if not len(m) or pd.isna(m["sim_ref"].iloc[0]):
        return None, None, s_ref
    p = m["pct_ref"].iloc[0]
    return float(m["sim_ref"].iloc[0]), (float(p) if pd.notna(p) else None), s_ref


def _cle_sim_txt(d: pd.DataFrame) -> pd.Series:
    """Cle texte joueur|club|saison|poste, insensible au type des colonnes (int, float, Int64)."""
    n = [pd.to_numeric(d[c], errors="coerce").astype("Int64").astype(str) for c in SIM_CLE[:3]]
    return n[0] + "|" + n[1] + "|" + n[2] + "|" + d[SIM_CLE[3]].astype(str)


@st.cache_resource(ttl=6 * 3600, max_entries=48, show_spinner=False)
def _sim_ref_index(arch: str, pid_ref: int, poids: tuple) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """19/12/2026 : sim_reference preparee pour ajouter_sim_ref (lecture seule) : derniere saison de chaque joueur,
    indexee par playerId, et toutes les lignes indexees par joueur|club|saison|poste."""
    t, _ = sim_reference(arch, pid_ref, poids)
    if t.empty:
        return None
    recente = (t.assign(_fin=t["saison"].map(fin_saison)).sort_values("_fin", ascending=False)
               .drop_duplicates("playerId").set_index("playerId"))
    return recente[["sim_ref", "pct_ref"]], t.set_index(pd.Index(_cle_sim_txt(t), dtype=object))[["sim_ref", "pct_ref"]]


def ajouter_sim_ref(df: pd.DataFrame, arch: str) -> pd.DataFrame:
    """Ajoute sim_<ref> et pct_sim_<ref> pour chaque reference du poste a un tableau de
    joueurs : la ligne exacte (joueur, club, saison, poste) quand le tableau la porte,
    sinon la saison la plus recente du joueur a ce poste.
    09/12/2026 : vectorise (onglet Graphiques, jusqu'a GRAPH_MAX lignes)."""
    if not refs_poste(arch) or df.empty or "playerId" not in df:
        return df
    df = df.copy()
    cle = _cle_sim_txt(df) if all(c in df for c in SIM_CLE) else None
    pid = pd.to_numeric(df["playerId"], errors="coerce")
    for pid_ref, _, suffixe, _ in refs_poste(arch):
        prets = _sim_ref_index(arch, pid_ref, cle_donnees())
        if prets is None:
            continue
        recente, exacte = prets
        # get_indexer garde sa table de hachage sur l'index en memoire (isin la refaisait a chaque appel)
        pos = exacte.index.get_indexer(pd.Index(cle, dtype=object)) if cle is not None else None
        for src, dst in (("sim_ref", f"sim_{suffixe}"), ("pct_ref", f"pct_sim_{suffixe}")):
            v = pid.map(recente[src]).astype(float)
            if pos is not None:
                v = pd.Series(np.where(pos >= 0, exacte[src].to_numpy(dtype=float)[pos], v), index=df.index)
            df[dst] = v
    return df


# ----------------------------------------------------------------- TransferRoom
# Donnees TransferRoom (04/11/2026, acces temporaire, Superliga danoise) :
# valeur estimee, contrat, salaire estime, agence, transferts. Produites par
# TransferRoom/01_collecte.py puis 02_liaison.py (liaison au playerId Impect par
# date de naissance + nom). Fichiers lus a cote de la base : sans eux, pas de bloc.
_TR_DOSSIERS = (_ICI / "data", _ICI)


@st.cache_data(ttl=3600)
def transferroom(nom: str) -> pd.DataFrame | None:
    for d in _TR_DOSSIERS:
        f = d / f"transferroom_{nom}.parquet"
        if f.exists():
            return pd.read_parquet(f)
    return None


def _eur(v) -> str:
    if v is None or pd.isna(v):
        return "—"
    v = float(v)
    if abs(v) >= 1e6:
        return f"{v / 1e6:.2f} M€".replace(".", ",")
    return f"{v / 1e3:.0f} k€" if abs(v) >= 1e3 else f"{v:.0f} €"


# ----------------------------------------------------------------- SkillCorner (02/12/2026)
_SCK_DOSSIERS = (_ICI / "data", _ICI)


@st.cache_data(show_spinner=False)
def _skillcorner_lu(chemin: str, _mtime: float) -> pd.DataFrame:
    return pd.read_parquet(chemin)


def skillcorner(nom: str) -> pd.DataFrame | None:
    """data/skillcorner_<nom>.parquet (joueurs, matchs, meta), relu si le fichier change."""
    for d in _SCK_DOSSIERS:
        f = d / f"skillcorner_{nom}.parquet"
        if f.exists():
            return _skillcorner_lu(str(f), f.stat().st_mtime)
    return None


# 20/12/2026 (Alex) : noms explicites, et intensité séparée par palier de vitesse dans la fiche. Distance et nombre d'un
# même palier sont redondants (corrélation 0,90-0,94 en JPL), pas les deux paliers entre eux (0,67).
# Le score global et les filtres gardent le score « intensite » d'origine (> 20 km/h, les deux paliers).
SCK_NOMS = {"volume": "Volume (mètres / 90 min)", "intensite": "Intensité (> 20 km/h)", "hsr": "Courses rapides (20-25 km/h)",
            "spr": "Sprints (> 25 km/h)", "avec": "Courses équipe avec ballon", "sans": "Courses équipe sans ballon"}
SCK_PALIERS = {"hsr": ["hsr90", "n_hsr90"], "spr": ["spr90", "n_spr90"]}
SCK_POPULATION = "des joueurs de champ suivis par SkillCorner"


@st.cache_data(show_spinner=False)
def _sck_fiche(chemin: str, mtime: float) -> tuple[pd.DataFrame, dict]:
    """(joueurs + s_hsr et s_spr, période -> métrique -> 101 quantiles). Un palier se calcule comme les autres scores
    (03_joueurs_plateforme.centiles_pool) : moyenne des centiles, puis centile de cette moyenne dans la période."""
    J, quantiles = _skillcorner_lu(chemin, mtime).copy(), {}
    for k in SCK_PALIERS:
        J[f"s_{k}"] = np.nan
    for per, G in J.groupby("periode", sort=False):
        ref = G["ref"].astype(bool)
        for k, ms in SCK_PALIERS.items():
            moy = G[[f"p_{m}" for m in ms]].mean(axis=1)
            r = np.sort(moy[ref].dropna().to_numpy(float))
            if len(r) >= 3:
                rang = (np.searchsorted(r, moy, "left") + np.searchsorted(r, moy, "right")) / 2
                J.loc[G.index, f"s_{k}"] = np.where(moy.notna(), 100.0 * rang / len(r), np.nan)
        quantiles[per] = {c[2:]: np.nanpercentile(G.loc[ref, c].astype(float), np.arange(101))
                          for c in G.columns if c.startswith("v_") and G.loc[ref, c].notna().sum() >= 30}
    return J, quantiles


def sck_camembert(r, M: pd.DataFrame, SCx: pd.DataFrame, ordre: list[str], quantiles: dict, cle_w: str) -> None:
    """Camembert physique : une part = un score ; au clic, ses métriques situées parmi les joueurs SkillCorner."""
    Mi, en = M.set_index("cle"), anglais()
    parts = [k for k in ordre if k != "global"]

    def mesure(c: str) -> dict:
        m, v, p = Mi.loc[c], r.get(f"v_{c}"), r.get(f"p_{c}")
        return dict(libelle=(m["en"] or m["lib"]) if en else m["lib"], valeur=float(v), pct=None if pd.isna(p) else round(p),
                    q=quantiles.get(r.periode, {}).get(c), inverse=m["sens"] < 0, population=SCK_POPULATION,
                    fmt=lambda x, d=m["dec"], u=m["unite"]: _sck_val(x, d, u),
                    aide=tr("Plus bas = mieux : l'échelle est retournée, la droite reste le bon côté.") if m["sens"] < 0
                    else tr("Plus haut = mieux."))

    pil = pd.DataFrame({"pilier": parts, "percentile": [r.get(f"s_{k}") for k in parts], "poids": 1.0})
    FV.camembert(f"{cle_w}{'_en' if en else ''}", pil, "SKC", {k: tr(SCx.loc[k, "lib"]) for k in parts},
                 {k: [mesure(c) for c in SCx.loc[k, "composantes"].split(",") if c in Mi.index and pd.notna(r.get(f"v_{c}"))]
                  for k in parts}, tr, centre=r.get("s_global"), population=SCK_POPULATION, poids_visible=False,
                 aide=tr("Chaque part est un score (centile de 2 à 4 métriques), pas une mesure brute : clique dessus pour voir les "
                         "mètres, le nombre de courses ou les vitesses. Au centre : score physique global. "
                         "Équipe avec / sans ballon : quand son équipe a ou n'a pas le ballon, pas le joueur lui-même."))


def _sck_couleur(p) -> str:
    """Rouge (0) -> ambre (50) -> vert (100), comme _couleur_percentile."""
    if p is None or pd.isna(p):
        return "#BBBBBB"
    p = max(0.0, min(100.0, float(p))) / 100
    a, b, c = (192, 57, 43), (226, 163, 54), (30, 132, 73)
    x, y, k = (a, b, p / 0.5) if p < 0.5 else (b, c, (p - 0.5) / 0.5)
    return "#%02X%02X%02X" % tuple(round(x[i] + (y[i] - x[i]) * k) for i in range(3))


def _sck_val(v, dec, unite) -> str:
    if v is None or pd.isna(v):
        return "—"
    t = f"{v:,.{int(dec)}f}".replace(",", " ").replace(".", ",")
    return f"{t} {unite}".strip() if unite else t


def sck_detail_score(r, M, SCx, ordre, noms, choix, lib) -> None:
    """04/12/2026 : métriques derrière un score SkillCorner cliqué (valeur brute saison, centile, sens)."""
    if not choix or choix not in noms:
        st.caption(tr("Clique sur une barre de score pour voir les métriques qui le composent (valeur brute et centile)."))
        return
    k = ordre[noms.index(choix)]
    comp = [c for c in str(SCx.loc[k, "composantes"]).split(",") if c]
    Mi = M.set_index("cle")
    if k == "global":
        vue = pd.DataFrame({
            "score": [tr(SCx.loc[c, "lib"]) for c in comp if c in SCx.index],
            "centile": [None if pd.isna(r.get(f"s_{c}")) else round(r.get(f"s_{c}")) for c in comp if c in SCx.index]})
        st.markdown(f"**{choix}** — " + tr("les 5 scores athlétiques"))
        st.dataframe(vue, hide_index=True, width="stretch", column_config={
            "centile": st.column_config.ProgressColumn("centile", min_value=0, max_value=100, format="%d")})
        st.caption(tr("Score global = centile tous championnats confondus de la moyenne de ces 5 scores."))
        return
    comp = [c for c in comp if c in Mi.index]
    vue = pd.DataFrame({
        "métrique": [lib(Mi.loc[[c]].reset_index().iloc[0]) for c in comp],
        "valeur brute": [_sck_val(r.get(f"v_{c}"), Mi.loc[c, "dec"], Mi.loc[c, "unite"]) for c in comp],
        "centile": [None if pd.isna(r.get(f"p_{c}")) else round(r.get(f"p_{c}")) for c in comp],
        "sens": [tr("↓ plus bas = mieux") if Mi.loc[c, "sens"] < 0 else tr("↑ plus haut = mieux") for c in comp],
        "SkillCorner": [Mi.loc[c, "en"] for c in comp]})
    st.markdown(f"**{choix}** — " + tr("métriques du score"))
    st.dataframe(vue, hide_index=True, width="stretch", column_config={
        "centile": st.column_config.ProgressColumn("centile", min_value=0, max_value=100, format="%d")})
    st.caption(tr("Score = centile tous championnats confondus de la moyenne des centiles de ces métriques. Valeur brute : "
                  "saison, par 90 min (ou par 30 min de possession pour avec / sans ballon) ; vitesses et temps : "
                  "moyenne des matchs, « top » = moyenne de ses meilleurs matchs."))


def bloc_skillcorner(j) -> None:
    """Fiche : physique SkillCorner du joueur (scores, avec / sans ballon, toutes les métriques, match par match).
    Centile = rang (tous championnats SkillCorner de la saison) parmi les joueurs de champ avec 3 matchs et 270 min et plus (100 = meilleur ;
    temps d'accélération : plus court = meilleur)."""
    J, meta = skillcorner("joueurs"), skillcorner("meta")
    if J is None or meta is None or "playerId" not in j.index or pd.isna(j.playerId):
        return
    if not (J["playerId"] == int(j.playerId)).any():
        return
    _f = next(d / "skillcorner_joueurs.parquet" for d in _SCK_DOSSIERS if (d / "skillcorner_joueurs.parquet").exists())
    J, quantiles = _sck_fiche(str(_f), _f.stat().st_mtime)
    lj = J[J["playerId"] == int(j.playerId)]
    en = anglais()
    lj = lj.assign(_meme=(lj["saison"] == j.get("saison"))).sort_values(["_meme", "saison", "minutes"], ascending=False)
    M = meta[meta["type"] == "metrique"].reset_index(drop=True)
    SCx = meta[meta["type"] == "score"].set_index("cle")
    SCx = pd.concat([SCx, pd.DataFrame({"composantes": {k: ",".join(v) for k, v in SCK_PALIERS.items()}})])
    SCx["lib"] = [SCK_NOMS.get(k, v) for k, v in SCx["lib"].items()]
    lib = lambda m: (m.en or m.lib) if en else m.lib  # noqa: E731
    st.markdown("#### :material/directions_run: " + tr("Physique SkillCorner"))
    choix = list(lj.index)
    if len(choix) > 1:
        i = st.selectbox("Saison et championnat SkillCorner", choix, key=f"sck_ed_{int(j.playerId)}",
                         format_func=lambda k: f"{lj.loc[k, 'saison']} · {lj.loc[k, 'competition']} · {lj.loc[k, 'club']}")
    else:
        i = choix[0]
    r = lj.loc[i]
    st.caption(f"{r.competition} ({r.pays}) {r.saison} · {r.club} · {int(r.matchs)} {tr('matchs')} · "
               f"{r.minutes:.0f} min · {tr('poste SkillCorner')} : {tr(r.poste_sc)}. "
               + tr("Centile tous championnats confondus : rang parmi tous les joueurs de champ des championnats "
                    "SkillCorner de la saison avec 3 matchs et 270 minutes "
                    "et plus (100 = meilleur)."))
    if not bool(r.ref):
        st.warning("Moins de 3 matchs ou 270 minutes : centiles à lire avec prudence.", icon=":material/warning:")

    # scores (piliers)
    ordre = ["global", "volume", "hsr", "spr", "vitesse", "explosivite", "cod", "avec", "sans"]
    ordre = [k for k in ordre if k in SCx.index and f"s_{k}" in r.index]
    noms = [tr(SCx.loc[k, "lib"]) for k in ordre]
    vals = [r[f"s_{k}"] for k in ordre]
    fig = go.Figure(go.Bar(x=[0 if pd.isna(v) else v for v in vals], y=noms, orientation="h",
                           marker_color=[_sck_couleur(v) for v in vals],
                           text=["—" if pd.isna(v) else f"{v:.0f}" for v in vals], textposition="outside",
                           hovertext=[", ".join(tr(M.set_index("cle").loc[c, "lib"]) for c in SCx.loc[k, "composantes"].split(",")
                                                if c in set(M["cle"])) if k != "global" else tr("Moyenne des 5 scores athlétiques")
                                      for k in ordre], hoverinfo="text"))
    fig.add_vline(x=50, line_dash="dot", line_color="#888888")
    fig.update_layout(height=300, margin=dict(l=10, r=30, t=30, b=20), xaxis=dict(range=[0, 108], title=None),
                      yaxis=dict(autorange="reversed"), showlegend=False, title=dict(text=tr("Scores physiques (0-100, 50 = médiane du championnat)"), font=dict(size=13)))
    lignes_cliquables(fig, noms)   # 04/12/2026 : clic sur un score -> ses métriques
    cam = choix_vue_piliers("sck", fiche_nouvelle())   # 20/12/2026 : même bascule que les piliers
    if cam:
        sck_camembert(r, M, SCx, ordre, quantiles, f"sck{int(j.playerId)}x{i}")
        c2, ev_sck = st.container(), None
    else:
        c1, c2 = st.columns(2)
        ev_sck = c1.plotly_chart(fig, width="stretch", key=f"sck_scores_{int(j.playerId)}_{i}",
                                 on_select="rerun", selection_mode="points")

    # avec / sans ballon : centiles TIP et OTIP cote a cote
    paires = [("Mètres / min", "mpm_tip", "mpm_otip"), ("Distance > 20 km/h", "tip_hi30", "otip_hi30"),
              ("Efforts > 20 km/h", "tip_n_hi30", "otip_n_hi30"), ("Sprints > 25 km/h", "tip_n_spr30", "otip_n_spr30"),
              ("Accél. explosives", "tip_expl30", "otip_expl30")]
    Mi = M.set_index("cle")
    fig2 = go.Figure()
    for nom_c, idx, coul in ((tr("Équipe avec ballon (TIP)"), 1, "#111111"), (tr("Équipe sans ballon (OTIP)"), 2, "#9F8F47")):
        ys = [r.get(f"p_{p[idx]}") for p in paires]
        txt = [_sck_val(r.get(f"v_{p[idx]}"), Mi.loc[p[idx], "dec"], Mi.loc[p[idx], "unite"]) for p in paires]
        fig2.add_trace(go.Bar(name=nom_c, x=[tr(p[0]) for p in paires], y=[0 if pd.isna(v) else v for v in ys],
                              marker_color=coul, text=txt, textposition="outside", textfont=dict(size=10)))
    fig2.add_hline(y=50, line_dash="dot", line_color="#888888")
    fig2.update_layout(barmode="group", height=300, margin=dict(l=10, r=10, t=30, b=20), yaxis=dict(range=[0, 112], title=tr("centile")),
                       legend=dict(orientation="h", y=1.12, x=1 if cam else 0, xanchor="right" if cam else "left", font=dict(size=11)),
                       title=dict(text=tr("Avec et sans ballon, par 30 min de possession"), font=dict(size=13)))
    c2.plotly_chart(fig2, width="stretch", key=f"sck_tip_{int(j.playerId)}_{i}")
    notes_fiche(tr("Avec ballon (TIP) / sans ballon (OTIP) : minutes où son équipe a / n'a pas le ballon (pas le joueur "
                  "lui-même), ballon en jeu seulement. Barres = centile, étiquette = valeur par 30 min de TIP ou d'OTIP."), False)

    # 04/12/2026 (Alex) : détail du score cliqué (valeur brute, centile, sens)
    try:
        pts_sck = ev_sck.selection.points if ev_sck else []
    except AttributeError:
        pts_sck = []
    if not cam:
        sck_detail_score(r, M, SCx, ordre, noms, pts_sck[0].get("y") if pts_sck else None, lib)

    # toutes les metriques
    with st.expander(tr("Toutes les métriques physiques SkillCorner (valeur saison et centile)")):
        vue = pd.DataFrame({
            "famille": [tr(f) for f in M["famille"]],
            "métrique": [lib(m) for m in M.itertuples()],
            "valeur": [_sck_val(r.get(f"v_{k}"), d, u) for k, d, u in zip(M["cle"], M["dec"], M["unite"])],
            "centile": [None if pd.isna(r.get(f"p_{k}")) else round(r.get(f"p_{k}")) for k in M["cle"]],
            "SkillCorner": M["en"].to_numpy()})
        st.dataframe(vue, hide_index=True, width="stretch", height=560, column_config={
            "centile": st.column_config.ProgressColumn("centile", min_value=0, max_value=100, format="%d")})
        st.caption(tr("Valeurs par 90 min sur ses matchs de 60 min et plus (sinon tous ses matchs) ; vitesses et temps : "
                      "moyenne des matchs. Seuils SkillCorner : course 15-20 km/h, HSR 20-25 km/h, sprint > 25 km/h "
                      "(différents de SportsDynamics, 21 et 24 km/h). 2e mi-temps vs 1re : variation de la distance par minute."))

    # match par match
    Mm = skillcorner("matchs")
    if Mm is not None:
        mm = Mm[(Mm["playerId"] == int(j.playerId)) & (Mm["edition_id"] == r.edition_id)].sort_values("date")
        if len(mm):
            with st.expander(tr("Match par match (SkillCorner)")):
                fig3 = go.Figure()
                fig3.add_trace(go.Scatter(x=mm["date"], y=mm["hi90"], mode="lines+markers", name=tr("Distance > 20 km/h / 90"),
                                          line=dict(color="#111111"), marker=dict(size=(mm["minutes"].clip(10, 95) / 8))))
                fig3.add_trace(go.Scatter(x=mm["date"], y=mm["psv99"], mode="lines+markers", name="PSV-99 (km/h)",
                                          yaxis="y2", line=dict(color="#9F8F47", dash="dot")))
                fig3.update_layout(height=280, margin=dict(l=10, r=10, t=20, b=20),
                                   yaxis=dict(title="m / 90"), yaxis2=dict(title="km/h", overlaying="y", side="right"),
                                   legend=dict(orientation="h", y=1.15, x=0))
                st.plotly_chart(fig3, width="stretch", key=f"sck_mm_{int(j.playerId)}_{i}")
                cols = ["date", "adversaire", "minutes", "dist90", "hi90", "n_hi90", "n_spr90", "psv99", "mpm_tip",
                        "mpm_otip", "tip_hi30", "otip_hi30"]
                st.dataframe(mm[cols].round(1), hide_index=True, width="stretch", column_config={
                    "minutes": st.column_config.NumberColumn("min", format="%.0f"),
                    "dist90": st.column_config.NumberColumn("Distance / 90", format="%.0f"),
                    "hi90": st.column_config.NumberColumn("> 20 km/h / 90", format="%.0f"),
                    "n_hi90": st.column_config.NumberColumn("Efforts > 20 / 90", format="%.1f"),
                    "n_spr90": st.column_config.NumberColumn("Sprints / 90", format="%.1f"),
                    "psv99": st.column_config.NumberColumn("PSV-99", format="%.1f"),
                    "mpm_tip": st.column_config.NumberColumn("m/min avec ballon", format="%.0f"),
                    "mpm_otip": st.column_config.NumberColumn("m/min sans ballon", format="%.0f"),
                    "tip_hi30": st.column_config.NumberColumn("> 20 km/h / 30 TIP", format="%.0f"),
                    "otip_hi30": st.column_config.NumberColumn("> 20 km/h / 30 OTIP", format="%.0f")})
                st.caption(tr("Un match isolé est bruité (entrée en jeu : valeurs par 90 gonflées) : lire la tendance. "
                              "Taille des points = minutes jouées."))


def bloc_transferroom(j) -> None:
    fiche = transferroom("fiche")
    if fiche is None:
        return
    t = fiche[fiche["playerId"] == int(j.playerId)]
    if t.empty:
        return
    # Champs texte vides = NaN dans le parquet : ramenes a None (sinon « nan » a l'ecran).
    t = t.iloc[0].map(lambda v: None if isinstance(v, float) and pd.isna(v) else v)
    _maj =pd.to_datetime(t.get("collecte"), errors="coerce")
    st.markdown("##### TransferRoom")
    st.caption("Données TransferRoom (valeurs et salaires = estimations TransferRoom)"
               + (f" · collecte du {_maj:%d/%m/%Y}" if pd.notna(_maj) else ""))

    def _pct(v):
        return f"{v:+.0f} % sur 12 mois" if pd.notna(v) else None

    _fin = pd.to_datetime(t.get("ContractExpiration"), errors="coerce")
    _fin_imp = pd.to_datetime(j.get("contrat_fin"), errors="coerce")
    _ecart = (pd.notna(_fin) and pd.notna(_fin_imp) and _fin.year != _fin_imp.year)
    _agence = t.get("Agency") or "—"
    if t.get("Agency") and t.get("AgencyVerified") == "Yes":
        _agence += " ✓"
    _mets = [
        ("Valeur estimée (xTV)", _eur(t.get("xTV")), _pct(t.get("xTVChange12mPerc")),
         "Valeur de transfert attendue selon TransferRoom, en euros. Variation sur 12 mois en dessous."),
        ("Valeur de base", _eur(t.get("BaseValue")), None,
         "xTV sans l'effet d'un contrat qui expire ni d'un montant de transfert récent."),
        ("Note TR", n_(t.get("rating"), "{:.1f}"),
         (f"potentiel {t.get('Potential'):.1f}" if pd.notna(t.get("Potential")) else None),
         "Note TransferRoom du joueur et note potentielle."),
        ("Salaire brut estimé", t.get("EstimatedSalary") or "—",
         (f"net {t.get('EstimatedNetSalary')}" if t.get("EstimatedNetSalary") else None),
         "Fourchette annuelle estimée par TransferRoom, en euros. Ce n'est pas un salaire connu."),
        ("Fin de contrat (TR)", f"{_fin:%m/%Y}" if pd.notna(_fin) else "—",
         ("≠ Impect" if _ecart else None),
         "Date de fin de contrat selon TransferRoom. « ≠ Impect » : l'année diffère de celle d'Impect, à vérifier."),
        ("Agence", _agence, None, "Agence qui représente le joueur. ✓ = lien vérifié par l'agence sur TransferRoom."),
        ("Style TR", t.get("position_role") or "—",
         " / ".join(p for p in (t.get("FirstPosition"), t.get("SecondPosition")) if p) or None,
         "Style de jeu TransferRoom au poste principal, puis postes principal / secondaire."),
        ("Minutes récentes", n_(t.get("CurrentClubRecentMinsPerc"), "{:.0f} %"), None,
         "Part des minutes disponibles jouées récemment avec le club actuel."),
        ("Points ajoutés /90", n_(t.get("PointsAdded_90_12M"), "{:.2f}"), "12 derniers mois",
         "Mesure TransferRoom de la contribution du joueur au-dessus d'une référence, par 90 minutes."),
        ("Prêt", f"de {t.get('parent_squad_name')}"
         if t.get("parent_squad_name") and t.get("ParentSquadId") != t.get("CurrentSquadId") else "non", None,
         "Club propriétaire du joueur s'il est prêté."),
    ]
    for _debut in range(0, len(_mets), 5):
        _cols = st.columns(5)
        for _col, (_lab, _val, _delta, _aide) in zip(_cols, _mets[_debut:_debut + 5]):
            _col.metric(_lab, _val, _delta, delta_color="off", help=_aide)

    val = transferroom("valeurs")
    trs = transferroom("transferts")
    g, d = st.columns([3, 2])
    if val is not None:
        v = val[(val["playerId"] == int(j.playerId)) & val["type"].isin(["xTV", "BaseValue"])].copy()
        v = v[pd.to_datetime(v["mois"]) >= pd.Timestamp.today() - pd.DateOffset(years=5)]
        if not v.empty:
            v["type"] = v["type"].map({"xTV": "Valeur estimée (xTV)", "BaseValue": "Valeur de base"})
            fig = px.line(v, x="mois", y="valeur_eur", color="type",
                          labels={"mois": "", "valeur_eur": "€", "type": ""})
            fig.update_layout(height=260, margin=dict(l=0, r=0, t=30, b=0),
                              title="Évolution de la valeur (5 ans)", legend=dict(orientation="h", y=-0.2))
            g.plotly_chart(fig, width="stretch", key=f"tr_val_{j.playerId}_{j.iterationId}_{j.position}")
    if trs is not None:
        x = trs[trs["playerId"] == int(j.playerId)]
        if not x.empty:
            x = x.assign(montant=x["montant_eur"].map(lambda m: _eur(m) if m else "—"),
                         date=pd.to_datetime(x["date"]).dt.strftime("%m/%Y"))
            d.markdown("**Transferts et prêts**")
            d.dataframe(x[["date", "type", "de", "vers", "montant"]]
                        .rename(columns={"date": "Date", "type": "Type", "de": "De", "vers": "Vers",
                                         "montant": "Montant"}),
                        hide_index=True, width="stretch", height=230)


def _lire_piliers(cle: tuple):
    """Piliers ajustes au niveau du club et contexte du pilier positionnement."""
    piliers = requete("""SELECT pilier, percentile, poids, progression FROM fait_pilier
        WHERE playerId=? AND squadId=? AND iterationId=? AND position=? AND archetype=?
        ORDER BY poids DESC""", cle)
    piliers = ajuster_piliers(piliers, tuple(cle))      # 06/12/2026 : ajustes au niveau du club
    ctx_pos = contexte_positionnement(cle) if (piliers["pilier"] == "positionnement").any() else None
    return piliers, ctx_pos


def _fiche_piliers_barres(cle: tuple, arch: str, piliers: pd.DataFrame, ctx_pos) -> None:
    piliers["pilier"] = noms_piliers_feu(piliers["pilier"], arch, ctx_pos)
    fig = px.bar(piliers, x="percentile", y="pilier", orientation="h",
                 range_x=[0, 100], text="percentile",
                 labels={"percentile": "Percentile du poste", "pilier": "",
                         "percentile_brut": "Percentile brut"},
                 hover_data={"poids": ":.1%", "percentile_brut": ":.0f"})
    # 26/11/2026 (Alex) : meme degrade rouge -> vert que la fiche resume
    fig.update_traces(texttemplate="%{text:.0f}", textposition="outside",
                      marker_color=[_couleur_percentile(v) for v in piliers["percentile"]], cliponaxis=False)
    fig.update_layout(height=360, margin=dict(l=0, r=20, t=30, b=0),
                      yaxis=dict(autorange="reversed"),
                      title="Piliers — survol : poids dans le score")
    fig.add_vline(x=50, line_dash="dot", line_color="#999")
    lignes_cliquables(fig, piliers["pilier"])
    # 23/10/2026 : clic sur une barre -> les metriques du pilier (valeur brute et centile)
    ev = st.plotly_chart(fig, width="stretch", key=f"fig_{cle}", on_select="rerun", selection_mode="points")
    try:
        pts = ev.selection.points if ev else []
    except AttributeError:
        pts = []
    if k_piliers() != 0 and COEFS_PILIERS_NIVEAU:
        st.caption(tr(f"Percentiles ajustés au niveau du club (poids {poids_courants()[1] * 100:.0f} %), "
                      "pilier par pilier ; métriques brutes."))
    detail_pilier(cle, arch, pts[0].get("y") if pts else None, ctx_pos)


def _fiche_contexte(j, arch: str) -> None:
    st.markdown("**Contexte de match**")
    st.dataframe(pd.DataFrame({
        "indicateur": ["Coefficient adversaire", "Coef att/def (attaque)",
                       "Coef att/def (défense)", "Rating du club",
                       "Rating moyen du championnat"],
        "valeur": [n_(j.coef_adv, "{:.3f}"), n_(j.coef_att, "{:.3f}"),
                   n_(j.coef_def, "{:.3f}"), n_(j.rating_club, "{:.3f}")
                   + (tr(" (estimé)") if bool(j.get("niveau_estime", False) or False) else ""),
                   n_(j.rating_ligue, "{:.3f}")]}),
        hide_index=True, width="stretch")
    st.markdown(f"**Points marquants**\n- Pilier le plus fort : **{nom_pilier(str(j.pilier_fort), arch)}**\n"
                f"- Pilier le plus faible : **{nom_pilier(str(j.pilier_faible), arch)}**")


def _fiche_fin(cle: tuple, arch: str, hist: pd.DataFrame) -> None:
    """Points forts / faibles, autres archetypes, historique."""
    met = requete("""SELECT metrique, pilier, valeur_brute, z FROM fait_metrique
        WHERE playerId=? AND squadId=? AND iterationId=? AND position=? AND archetype=?
        ORDER BY z DESC""", cle)
    met["pilier"] = noms_piliers(met["pilier"], arch)
    if not met.empty and fiche_nouvelle():      # noms en clair et place parmi les joueurs du poste
        ms = [m for lot in mesures_piliers(cle, arch).values() for m in lot if m["pct"] is not None]
        ms = sorted({m["libelle"]: m for m in ms}.values(), key=lambda m: -m["pct"])
        n_pf = min(6, len(ms) // 2)
        for col, titre, lot in zip(st.columns(2, gap="large"), ("Points forts", "Points faibles"),
                                   (ms[:n_pf], ms[-n_pf:][::-1] if n_pf else [])):
            with col:
                st.markdown(f"**{titre}**")
                FV.bandes(lot, tr, resume=False, cle=titre, legende=titre == "Points forts", etroit=True)
    elif not met.empty:
        f1, f2 = st.columns(2)
        f1.markdown("**Points forts**")
        # Au plus la moitie des metriques de chaque cote : avec les 10 metriques
        # du gardien, 7 + 7 ferait apparaitre les memes lignes dans les deux listes.
        n_pf = min(7, len(met) // 2)
        f1.dataframe(met.head(n_pf)[["metrique", "pilier", "z", "valeur_brute"]].round(2),
                     hide_index=True, width="stretch")
        f2.markdown("**Points faibles**")
        f2.dataframe(met.tail(n_pf)[["metrique", "pilier", "z", "valeur_brute"]].round(2).iloc[::-1],
                     hide_index=True, width="stretch")

    a1, a2 = st.columns(2)
    autres_arch = requete(f"""SELECT archetype, round(score,1) AS score,
            round(qualite_actuelle,1) AS qualite, {RG} AS rang
        FROM fait_joueur_saison
        WHERE playerId=? AND squadId=? AND iterationId=? AND position=? AND archetype<>?
        ORDER BY {SC} DESC""", cle)
    with a1:
        st.markdown("**Autres archétypes de ce poste**")
        if not autres_arch.empty:
            st.dataframe(autres_arch, hide_index=True, width="stretch")
        else:
            st.caption("Ce poste ne correspond qu'à un seul archétype.")
    with a2:
        st.markdown("**Historique du joueur**")
        if len(hist) > 1:
            vue = hist.assign(fiche=["▶ affichée" if c else ("✓ dans les 2 graphes" if k else
                                                              ("↗ courbe Évolution" if b else ""))
                                     for c, k, b in zip(hist["courante"], hist["continuite"],
                                                        hist["courbe"])])
            st.dataframe(vue, hide_index=True, width="stretch",
                         column_order=["saison", "club", "competition", "poste", "score",
                                       "minutes", "fiche"])
            st.caption("Saisons où il a assez joué pour être évalué à cet archétype. Boutons "
                       "« Ses autres saisons » en haut de la fiche pour les ouvrir. "
                       "« ✓ dans les 2 graphes » = même poste, club et division ; "
                       "« ↗ courbe Évolution » = même poste, autre club et/ou championnat.")
        else:
            st.caption("Une seule saison évaluée à ce poste pour ce joueur.")


def _fiche_onglets(j, cle: tuple, arch: str, hist: pd.DataFrame) -> None:
    """Nouvelle fiche (20/12/2026, Alex) : cinq onglets au lieu d'une longue page. Seul l'onglet ouvert est calcule."""
    o1, o2, o3, o4, o5 = st.tabs([":material/donut_large: " + tr("Piliers et profils"), ":material/show_chart: " + tr("Évolution et matchs"),
                                  ":material/target: " + tr("Pression, pivot, CPA") if arch == "NINE" else ":material/target: " + tr("Pression et CPA"),
                                  ":material/map: " + tr("Terrain et physique"), ":material/list_alt: " + tr("Détails")],
                                 key="fiche_onglet", on_change="rerun")
    if o1.open:
        with o1:
            piliers, ctx_pos = _lire_piliers(cle)
            resume_en_clair(j, cle, arch, piliers)
            if not (choix_vue_piliers("fiche", True) and piliers_en_camembert(cle, arch, ctx_pos, "fiche", j.percentile)):
                _fiche_piliers_barres(cle, arch, piliers, ctx_pos)
            bloc_volume_qualite(cle, arch)
            section_profils(cle, j.minutes)
    if o2.open:
        with o2:
            d = lignes_joueur("fait_joueur_saison", cle, "archetype").iloc[0]
            piliers, ctx_pos = _lire_piliers(cle)
            piliers["pilier"] = noms_piliers(piliers["pilier"], arch)
            section_forme(cle, d, piliers, j.saison, j.competition)
            section_adversaire(cle, d, j.saison)
    if o3.open:
        with o3:
            section_pivot(j)
            section_pression(j)
            section_cpa(j)
    if o4.open:
        with o4:
            section_heatmap(j)
            bloc_skillcorner(j)
    if o5.open:
        with o5:
            _fiche_fin(cle, arch, hist)
            with st.expander("Contexte de match (coefficients du score)"):
                _fiche_contexte(j, arch)


def carte_joueur(j, extra=None) -> None:
    """Fiche complete d'un joueur. j doit porter une colonne archetype_courant.
    extra : fonction affichant un bloc supplementaire sous les boutons (la
    fiche ouverte depuis le Monitoring y ajoute la periode monitoree)."""
    arch = j.archetype_courant
    cle = (int(j.playerId), int(j.squadId), int(j.iterationId), j.position, arch)

    # En-tete de fiche : identifiant du poste en micro-titre, nom en grand,
    # rayures, puis la ligne de contexte -- meme grammaire que les classements.
    st.markdown(f"#### Fiche joueur · {arch}" + (" · " + tr("FICHE SPÉCIALE") if est_speciale(j.position) else ""))
    with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
        st.markdown(f"## {j.nom}", width="content")
        if (_drap := html_drapeaux(j.playerId, grand=True)):        # 13/12/2026 : nationalites
            st.markdown(_drap, unsafe_allow_html=True, width="content")
        bouton_comparer(*cle, j.nom, key=f"fiche_{_cle_texte(cle)}", libelle=":material/compare_arrows: Comparer")
        choix_presentation("fiche")
    if est_speciale(j.position):                            # 24/12/2026 (Alex, cas Ikanga)
        st.markdown(":material/star: **" + tr("Fiche spéciale") + f" ({tr(FICHES_SPECIALES_LIB.get(j.position, ''))})"
                    + " : " + tr("toutes ses minutes à ces postes additionnées, notées avec la grille du poste et "
                                 "comparées en percentile aux joueurs de ce poste, sans faire partie de leur pool.")
                    + "**")
    elif j.position in ("LEFT_WINGER_AS_TEN", "RIGHT_WINGER_AS_TEN"):   # 23/12/2026 (Alex) : ailier note comme 10
        st.caption(":material/swap_horiz: Fiche d'ailier notée avec la grille des meneurs (10) : mêmes minutes et "
                   "mêmes données que sa fiche d'ailier. Classée parmi les 10 sans faire partie de leur pool.")
    elif j.position == "ATTACKING_MIDFIELD_AS_WG":         # 23/12/2026 (Alex) : 10 note comme ailier
        st.caption(":material/swap_horiz: Fiche du meneur (10) notée avec la grille des ailiers : mêmes minutes et "
                   "mêmes données que sa fiche 10. Classée parmi les ailiers sans faire partie de leur pool.")
    elif j.position in POSTES_REGROUPES:
        st.caption(f":material/add: Fiche regroupée : {POSTES_REGROUPES[j.position]} additionnés (aucun des deux "
                   "n'atteint 400 minutes seul). Classée parmi les fiches du poste sans en faire partie ; "
                   "pas de jeu sous pression ni de carte des touches pour ce regroupement.")
    lieu = f"{j.club} · {j.competition}"
    if pd.notna(j.pays):
        lieu += f" ({j.pays}" + (f", D{int(j.niveau)})" if pd.notna(j.niveau) else ")")
    role = (f" · rôle Impect {j.role_milieu}" if arch in ("SIX", "EIGHT") and pd.notna(j.role_milieu) else "")
    ligne_lieu(j, f"{lieu} · {j.saison} · {j.poste}" + (f" ({j.side})" if pd.notna(j.side) else "")
               + f" · archétype {arch}{role}", grand=True)          # 13/12/2026 : blason du club
    rayures(fine=True)

    # Acces direct aux fiches des autres saisons (seules existent celles ou il
    # a assez joue a ce poste pour etre evalue par la pipeline).
    hist = historique(j, arch)
    autres = hist[~hist["courante"]].head(5)
    if not autres.empty:
        c_ = st.columns([1.1] + [1] * len(autres) + [max(0.1, 5 - len(autres))])
        c_[0].markdown("**Ses autres saisons**")
        for col, h in zip(c_[1:], autres.itertuples()):
            aide = f"{h.competition} · {h.poste} · {h.minutes:.0f} min"
            if h.continuite:
                aide += " — même club, division et poste : intégrée aux deux graphes de cette fiche"
            elif h.courbe:
                aide += " — même poste, autre club et/ou championnat : intégrée à la courbe Évolution"
            marque = " ✓" if h.continuite else (" ↗" if h.courbe else "")
            if col.button(f"{h.saison} · {h.club} · {h.score:.0f}{marque}",
                          key=f"saison_{cle}_{h.squadId}_{h.iterationId}_{h.position}",
                          width="stretch", help=aide):
                ouvrir_fiche(h.playerId, h.squadId, h.iterationId, h.position, arch)
        aides = []
        if fiche_nouvelle():
            pass        # la courbe « Évolution » montre deja toutes ses saisons
        elif autres["continuite"].any():
            aides.append("✓ = même club, même division, même poste : ajoutée en gris aux graphes "
                         "Évolution et Adversaires")
        if autres["courbe"].any() and not fiche_nouvelle():
            aides.append("↗ = même poste mais autre club et/ou championnat : ajoutée en orange à la "
                         "courbe Évolution seulement")
        if aides:
            st.caption(" · ".join(aides) + ".")

    # Buts et passes decisives : A TITRE INDICATIF, ils n'entrent dans aucun
    # score. Un ailier a 4 buts dans une ligue faible n'est pas meilleur qu'un
    # ailier a 2 buts en Premier League -- c'est ce que dit deja le score. Les
    # penalties sont detailles en petit : 15 buts dont 8 penalties, ce n'est pas
    # 15 buts, et un total brut induirait en erreur.
    _avec_buts = buts_dispo() and "buts" in j.index
    # Les trois lectures cote a cote : meme performance terrain, lue de trois
    # manieres. Les voir ensemble evite de changer de lecture dans la barre
    # laterale juste pour comparer.
    _avec_sans_age = SANS_AGE and "score_sans_age" in j.index and pd.notna(j.score_sans_age)
    # Le rang mondial s'affiche sous la lecture active, quelle qu'elle soit.
    _rang = f"rang mondial {int(j.rang_mondial)}" if pd.notna(j.rang_mondial) else None
    _pen = j.buts_penalty if _avec_buts and pd.notna(j.buts_penalty) else 0
    _mets = [
        ("Score", n_(j.score_v8), _rang if SC == "score" else None,
         LECTURES["Score (performance + niveau + âge)"]["aide"]),
        ("Qualité actuelle", n_(j.qualite), _rang if SC == "qualite_actuelle" else None,
         LECTURES["Qualité actuelle (niveau JPL)"]["aide"]),
    ]
    # 07/12/2026 (Alex) : la case « Score hors âge » est remplacée par le percentile
    # au poste (archétype, toutes ligues) de la lecture active ; le Score sans l'âge
    # reste détaillé dans l'explication sous les cases.
    if "percentile" in j.index and pd.notna(j.percentile):
        _mets.append(("Percentile du poste", n_(j.percentile, "{:.0f}"),
                      _rang if SC == "score_sans_age" else None,
                      "Percentile du joueur à ce poste, toutes ligues."))
    # 22/12/2026 (Alex) : titularisations / entrees en jeu dans la case Minutes
    # (feuilles de match : T = titulaire, E = entre en jeu ; club et saison de la fiche)
    _delta_min, _aide_min = f"{n_(j.matchs, '{:.0f}')} matchs", None
    try:
        _nt = titularisations_poste(int(j.playerId), int(j.squadId), int(j.iterationId), str(j.position))
        if _nt:
                # 23/12/2026 : texte court (la case tronquait « 14 matchs · 14 tit. · 0 e… ») ; matchs dans l'aide
                _delta_min = f"{_nt.get('T', 0)} tit. · {_nt.get('E', 0)} ent."
                _aide_min = (f"{n_(j.matchs, '{:.0f}')} matchs. Titulaire {_nt.get('T', 0)} fois, entré en jeu "
                             f"{_nt.get('E', 0)} fois (matchs joués à ce poste cette saison).")
    except Exception:
        pass
    _mets += [("Âge", n_(j.age), None, None),
              ("Minutes", n_(j.minutes, "{:.0f}"), _delta_min, _aide_min)]
    # 15/12/2026 (Alex) : gardien = buts encaisses et clean sheets, pas buts / passes dec.
    if j.get("archetype") == "GK" and "clean_sheets" in j.index:
        _mets += [
            ("Buts encaissés", f"{int(j.buts_encaisses)}" if pd.notna(j.buts_encaisses) else "—", None,
             "Buts encaissés pendant que le gardien était en jeu, buts contre son camp compris. "
             "Indicatif : hors score."),
            ("Clean sheets", f"{int(j.clean_sheets)}" if pd.notna(j.clean_sheets) else "—", None,
             "Matchs sans but encaissé (contre son camp compris), gardien en jeu au moins 60 min. "
             "« — » : événements de match indisponibles pour ce championnat. Indicatif : hors score."),
        ]
    elif _avec_buts:
        _mets += [
            ("Buts", f"{int(j.buts)}" if pd.notna(j.buts) else "—",
             # « pén. » et non « pénaltys » : le libelle d'un delta est tronque
             # des que la colonne descend sous ~200 px, et c'est justement le
             # chiffre qu'Alex veut voir.
             (f"dont {int(_pen)} pén." if _pen else None),
             "Buts marqués sur la saison, toutes compétitions de ce championnat. "
             "Donnée indicative : elle n'entre dans aucun score."),
            ("Passes déc.", f"{int(j.passes_d)}" if pd.notna(j.passes_d) else "—", None,
             "Passes décisives sur la saison. Indicatif : hors score. "
             "La création est mesurée par le pilier Création (xA, actions créées)."),
        ]
    if "contrat_fin" in j.index:
        # Fin de contrat (API de la plateforme Impect). Trois cas : date a venir,
        # date depassee (fiche Impect pas a jour, ou joueur libre), date absente.
        _fin = pd.to_datetime(j.contrat_fin, errors="coerce")
        if pd.isna(_fin):
            _mets.append(("Fin de contrat", "—", "non renseignée",
                          "Impect ne donne pas de date de fin pour ce joueur. Il sort du filtre « Fin de "
                          "contrat entre », sauf si la case « Garder aussi les joueurs sans date » est cochée."))
        else:
            _reste = float(j.contrat_annees) if pd.notna(j.contrat_annees) else 0.0
            _ct_man = contrat_manuel_info(j.playerId)
            _mets.append(("Fin de contrat", f"{_fin:%m/%Y}",
                          ("corrigée à la main" if _ct_man else
                           f"{_reste:.1f} an{'s' if _reste >= 2 else ''} restant{'s' if _reste >= 2 else ''}"
                           .replace(".", ",") if _reste > 0 else "date dépassée"),
                          (f"Date corrigée à la main (Impect : {_ct_man['impect']:%m/%Y}). " if _ct_man and _ct_man["impect"]
                           else "Date corrigée à la main (Impect : non renseignée). " if _ct_man else
                           "Date de fin de contrat selon Impect. ")
                          + "Une date dépassée veut dire que la fiche n'est pas à jour ou que le joueur est "
                            "libre : à vérifier. Double-clic sur la case pour la corriger."))
    _mets += [("Pied", pied_texte(j.pied_fort),
               "corrigé à la main" if (_pd_man := pied_manuel_info(j.playerId)) else None,
               (f"Pied corrigé à la main (Impect : {_pd_man['impect']}). " if _pd_man and _pd_man["impect"]
                else "Pied corrigé à la main. " if _pd_man else "Pied fort selon Impect. ")
               + "Double-clic sur la case pour le corriger."),
              ("Taille", n_(j.taille_cm, "{:.0f} cm"),
               "corrigée à la main" if (_tl_man := taille_manuelle_info(j.playerId)) else None,
               (f"Taille corrigée à la main (Impect : {_tl_man['impect']} cm). " if _tl_man and _tl_man["impect"]
                else "Taille corrigée à la main. " if _tl_man else "Taille selon Impect. ")
               + "Double-clic sur la case pour la corriger.")]
    # 09/12/2026 (Alex) : similarite au(x) joueur(s) de reference du poste (SIM_REF : une ou deux
    # references par poste), meme calcul que « Trouver des profils similaires ».
    for _pid_ref, _ref_nom, _, _ in refs_poste(arch):
        if int(j.playerId) == _pid_ref:
            _mets.append((f"Similarité {_ref_nom}", "réf.", None,
                          f"{j.nom} est le joueur de référence des {arch}."))
        else:
            _v, _p, _s_ref = sim_ref_valeur(arch, cle, _pid_ref)
            _mets.append((f"Similarité {_ref_nom}",
                          (f"{_v:.0f} · P{_p:.0f}" if _p is not None else f"{_v:.0f}") if _v is not None else "—",
                          f"réf. {_s_ref}" if _s_ref else None,
                          f"Similarité avec {_ref_nom} ({_s_ref}), même calcul que « Trouver des profils "
                          "similaires » : ses qualités d'abord, sans le niveau du club (le profil seul). 100 = identique, "
                          "50 = aussi proches que deux joueurs du poste pris au hasard. P = percentile "
                          "de cette similarité parmi les joueurs du poste (900 minutes et plus, toutes saisons) : "
                          "les scores au-dessus de 70 sont rares."))
    # AU PLUS 5 PAR LIGNE. Avec les trois lectures, les buts et les passes on
    # monte a 9 metriques : sur une seule ligne, Streamlit tronque les libelles
    # ET les valeurs (« S… », « 72… », « MINU… ») des 1 400 px -- illisible.
    # st.columns(5) a chaque ligne garde aussi les colonnes alignees entre elles.
    with st.container(key=cle_edition(j, "fiche")):     # 13/12/2026 : contrat et taille au double-clic
        for _debut in range(0, len(_mets), 5):
            _lot = _mets[_debut:_debut + 5]
            _dernier = _debut + 5 >= len(_mets)
            # 14/12/2026 (Alex) : case Niveau club · ligue sur la derniere ligne.
            # 23/12/2026 (Alex) : plus de trou -- Niveau club et Système · style cote a cote, ils prennent
            # toute la place laissee par les dernieres metriques (1-2 metriques) ou une ligne a eux (3 et plus).
            _st = _case_style(j)
            _k = len(_lot)
            if _dernier and _k <= 2:
                _reste = (5 - _k) / (2 if _st else 1)
                _cols = st.columns([1] * _k + [_reste] * (2 if _st else 1))
            else:
                _cols = st.columns(5)
            for _col, (_lab, _val, _delta, _aide) in zip(_cols, _lot):
                _col.metric(_lab, _val, _delta, delta_color="off", help=_aide)
            if _dernier:
                if _k > 2:
                    _cols = st.columns(2 if _st else [3, 2])
                    _k = 0
                _cols[_k].markdown(_case_niveau(j), unsafe_allow_html=True)
                if _st:                           # 22/12/2026 (Alex) : systeme, style equipe, contexte championnat
                    _cols[_k + 1].markdown(_st, unsafe_allow_html=True)

    _detail = (
        f"**Score {n_(j.score_v8)}** = performance {n_(j.performance)} "
        f"({n_(j.base)} de base {j.excellence:+.1f} excellence {-j.fragilite:+.1f} fragilité) "
        f"{j.aj_niveau:+.1f} niveau du club {j.aj_age:+.1f} âge  \n"
        f"**Qualité actuelle {n_(j.qualite)}** = performance {n_(j.performance)} "
        f"{j.aj_traduction:+.1f} traduction au niveau JPL"
        + (f"  \n**Score sans l'âge {n_(j.score_sans_age)}** = le Score ci-dessus "
           f"{-j.aj_age:+.1f}, c'est-à-dire sans son ajustement d'âge"
           if SANS_AGE and pd.notna(j.get("score_sans_age")) else ""))
    if pd.notna(_pe := j.get("part_entrees")) and _pe >= .15:      # 29/12/2026 (Alex) : entrees en jeu
        st.caption(tr(f"Entrées en jeu : {_pe * 100:.0f} % de son temps de jeu en sortie de banc. Malus appliqué match par match, "
                      f"environ {j.effet_entrees:+.1f} points de score, déjà comptés."),
                   help="Un joueur qui entre affronte des adversaires fatigués et des matchs ouverts : il fait plus d'actions par 90 minutes "
                        "sans être meilleur. Dans chaque match où il entre, ses chiffres sont réduits de 13 % au maximum selon le pilier, avant la "
                        "moyenne. Les matchs où il débute ne changent pas.")
    if fiche_nouvelle():
        bloc_pourquoi(j)          # 26/12/2026 (Alex)
        st.write("")
        bloc_cote(j)
        with st.expander("Détail du calcul du score", icon=":material/calculate:"):
            st.markdown(_detail)
    else:
        st.markdown(_detail)
    if bool(j.get("niveau_estime", False) or False):
        st.caption(tr("Niveau du club estimé : Impect ne note pas les équipes de ce championnat de jeunes. "
                      "Rating calé sous le pire club de Serie B pour la Primavera 1 (championnats de jeunes "
                      "allemands et anglais calés sur la Regionalliga et la Premier League 2), puis ajusté "
                      "selon la différence de buts du club. Ajustement de niveau et traduction JPL à lire avec prudence."))

    bloc_transferroom(j)
    bloc_feux(j.playerId, f"fiche_{cle}")
    bloc_envoi_liste(j, cle)   # 03/12/2026

    b2, b3, b4 = st.columns([1, 1, 2])          # 13/12/2026 : plus d'ajout aux anciennes shortlists
    if b2.button(":material/block: Exclure ce joueur", width="stretch", key=f"exc_{cle}",
                 help="Il ne sera plus proposé dans les recherches par poste."):
        ajouter("exclus", j); st.toast(f"{j.nom} exclu"); st.rerun()
    if b3.button(f":material/stadium: Effectif de {j.club}", width="stretch", key=f"clu_{cle}"):
        if "fiche" in st.query_params:
            del st.query_params["fiche"]
        st.query_params["club"] = f"{int(j.squadId)}-{int(j.iterationId)}"
        st.rerun()
    # Bascule : un premier clic affiche la liste, un second la referme. L'etat est
    # garde par fiche, pour qu'elle reste ouverte quand on regle ses filtres.
    _sim_ouvert = f"sim_ouvert_{cle}"
    if b4.button(":material/person_search: Trouver des profils similaires", width="stretch", key=f"sim_btn_{cle}",
                 help="Les joueurs du même poste qui lui ressemblent le plus, d'abord sur ses qualités "
                      "(ses meilleurs piliers), en tenant compte du niveau du club."):
        st.session_state[_sim_ouvert] = not st.session_state.get(_sim_ouvert, False)
    if st.session_state.get(_sim_ouvert):
        section_similaires(j, cle)

    if extra is not None:
        extra()

    # Alerte d'echantillon : profils et jeu sous pression sont calcules des
    # MINUTES_PROFILS, mais sous MINUTES_FIABLES ils ne valent pas ceux d'une
    # saison pleine. Placee juste au-dessus des deux blocs qu'elle concerne.
    if echantillon_reduit(j.minutes):
        st.warning(
            f"**Échantillon réduit : {j.minutes:.0f} minutes à ce poste**, moins de {MINUTES_FIABLES}. "
            "Les profils RCSC et le jeu sous pression ci-dessous sont à prendre avec précaution : "
            "quelques matchs suffisent encore à les déplacer. Le score, lui, est calculé comme pour "
            f"tous les joueurs à partir de {MINUTES_PROFILS} minutes.", icon=":material/warning:")
    if fiche_nouvelle():
        _fiche_onglets(j, cle, arch, hist)
        return
    section_profils(cle, j.minutes)
    section_pression(j)
    section_pivot(j)
    section_cpa(j)
    section_heatmap(j)

    piliers, ctx_pos = _lire_piliers(cle)
    if choix_vue_piliers("fiche") and piliers_en_camembert(cle, arch, ctx_pos, "fiche", j.percentile):
        piliers["pilier"] = noms_piliers_feu(piliers["pilier"], arch, ctx_pos)
        _fiche_contexte(j, arch)
    else:
        g1, g2 = st.columns([3, 2])
        with g1:
            _fiche_piliers_barres(cle, arch, piliers, ctx_pos)
        with g2:
            _fiche_contexte(j, arch)
    bloc_volume_qualite(cle, arch)

    # 04/12/2026 (Alex) : fiche physique SkillCorner juste sous les piliers du score
    bloc_skillcorner(j)

    st.markdown("#### Forme et adversaires")
    d = lignes_joueur("fait_joueur_saison", cle, "archetype").iloc[0]
    if FV is not None and MATCHS_F and not BASE_JEUNES:     # 20/12/2026 : graphique cliquable, pleine largeur
        section_forme(cle, d, piliers, j.saison, j.competition)
        section_adversaire(cle, d, j.saison)
    else:
        h1, h2 = st.columns(2)
        with h1:
            section_forme(cle, d, piliers, j.saison, j.competition)
        with h2:
            section_adversaire(cle, d, j.saison)

    _fiche_fin(cle, arch, hist)


# ================================================================= monitoring
# Forme des N derniers jours, precalculee par Charleroi_MultiPoste_MonitoringV10
# (appele par db_build.py) : la plateforme ne fait que lire. Meme formule que le
# Score de saison, meme reference figee (un niveau 60 sur la periode vaut un 60
# de saison), plus deux garde-fous plus stricts a petit volume : confiance
# reduite du z metrique et metriques aberrantes ramenees dans une plage de
# confiance. "Perf. brute" = la meme periode sans ces deux garde-fous.
TRI_MONITORING = {"Score": "score", "Performance": "score_performance"}
MON_CHAMPS = """m.nom, m.club, m.competition, m.pays, m.niveau, m.saison,
    round(m.score,1) AS score, round(m.score_performance,1) AS performance,
    round(m.perf_brute,1) AS perf_brute, round(m.ajust_niveau,1) AS aj_niveau,
    round(m.ajust_age,1) AS aj_age, round(m.age_years,1) AS age, m.minutes,
    m.n_matchs AS matchs, round(m.matchs_eq,1) AS matchs_eq,
    round(m.confiance * 100, 0) AS confiance, m.nb_metriques_corrigees AS corrigees,
    m.metriques_corrigees, m.pied_fort, m.taille_cm, m.rang, m.position AS poste,
    m.premier_match, m.dernier_match, round(m.base,1) AS base,
    round(m.excellence,1) AS excellence, round(m.fragilite,1) AS fragilite,
    m.pilier_fort, m.pilier_faible, round(m.opp_coef_avg,3) AS coef_adv,
    round(m.club_rating,3) AS rating_club,
    round(f.score,1) AS score_saison, round(f.score_performance,1) AS perf_saison,
    m.playerId, m.squadId, m.iterationId, m.position, m.archetype AS archetype_courant,
    m.fiche_squadId, m.fiche_iterationId, m.fiche_position, m.fiche_archetype,
    m.fiche_meme_saison"""
# Fiche de saison correspondante (meme joueur, club, saison et archetype ; a
# defaut sa saison evaluee la plus recente, cf. db_build._lien_fiche).
MON_JOINTURE = """LEFT JOIN fait_joueur_saison f
    ON f.playerId = m.playerId AND f.squadId = m.fiche_squadId
   AND f.iterationId = m.fiche_iterationId AND f.position = m.fiche_position
   AND f.archetype = m.archetype"""
LIBELLE_PALIER = {"bas": "Bas de tableau", "milieu": "Milieu de tableau", "haut": "Top du championnat"}


def bornes_periode() -> tuple[pd.Timestamp, pd.Timestamp]:
    fin = pd.Timestamp(MON["date_reference"])
    return fin - pd.Timedelta(days=periode), fin


def graphe_matchs(matchs: pd.DataFrame, m) -> go.Figure:
    """Niveau de chaque match de la periode (barres colorees par palier
    d'adversaire), avec la performance de la periode brute et retenue."""
    fig = go.Figure()
    x = [f"{pd.Timestamp(d):%d/%m}<br>{(a if isinstance(a, str) else '?')[:16]}"
         for d, a in zip(matchs["date"], matchs["adversaire"])]
    fig.add_trace(go.Bar(
        x=x, y=matchs["niveau"], showlegend=False,
        marker_color=[COULEUR_PALIER.get(p, GRIS) for p in matchs["palier"]],
        text=matchs["niveau"].round(0).astype("Int64").astype(str), textposition="outside",
        cliponaxis=False,
        customdata=[(pd.Timestamp(d).strftime("%d/%m/%Y"), a, LIBELLE_PALIER.get(p, "?"), r, mi, po)
                    for d, a, p, r, mi, po in zip(matchs["date"], matchs["adversaire"], matchs["palier"],
                                                  matchs["opp_rating"], matchs["minutes"],
                                                  matchs["position"])],
        hovertemplate="%{customdata[0]} contre %{customdata[1]}<br>%{customdata[2]} "
                      "(rating %{customdata[3]:.2f})<br>%{customdata[4]:.0f} min · %{customdata[5]}"
                      "<br>Niveau du match <b>%{y:.0f}</b><extra></extra>"))
    for palier, libelle in LIBELLE_PALIER.items():
        if (matchs["palier"] == palier).any():
            fig.add_trace(go.Bar(x=[None], y=[None], name=f"Adversaire : {libelle.lower()}",
                                 marker_color=COULEUR_PALIER[palier]))
    for valeur, nom, style, couleur in ((m.perf_brute, "Performance brute de la période", "dash", TEAL),
                                         (m.performance, "Performance retenue (classement)", "solid",
                                          COULEUR_AUTRE_CONTEXTE)):
        if pd.notna(valeur):
            fig.add_hline(y=valeur, line_dash=style, line_color=couleur, line_width=1.5)
            _legende_ligne(fig, f"{nom} : {valeur:.0f}", style, couleur)
    _mediane(fig)
    haut = max([50] + matchs["niveau"].dropna().tolist())
    fig.update_layout(**MISE_EN_PAGE, bargap=0.35,
                      yaxis=dict(title="Niveau", range=[0, haut + 18]),
                      xaxis=dict(tickfont=dict(size=10 if len(matchs) > 8 else 12)))
    return fig


def graphe_piliers_periode(pm: pd.DataFrame, ps: pd.DataFrame, arch: str | None = None) -> go.Figure:
    """Percentile de chaque pilier sur la periode, a cote de celui de la saison."""
    ordre = (ps if not ps.empty else pm).sort_values("poids", ascending=False)["pilier"].tolist()
    ordre += [p for p in pm["pilier"] if p not in ordre]
    fig = go.Figure()
    for df, nom, couleur in ((ps, "Saison (fiche)", GRIS), (pm, "Période monitorée", TEAL)):
        if df.empty:
            continue
        d = df.set_index("pilier").reindex(ordre)
        fig.add_trace(go.Bar(y=[nom_pilier(p, arch) for p in ordre], x=d["percentile"], name=nom,
                             orientation="h", marker_color=couleur,
                             text=d["percentile"].round(0).astype("Int64").astype(str),
                             textposition="outside", cliponaxis=False))
    fig.add_vline(x=50, line_dash="dot", line_color="#999")
    fig.update_layout(height=60 + 34 * len(ordre), margin=dict(l=0, r=20, t=30, b=0),
                      barmode="group", xaxis=dict(range=[0, 105], title="Percentile du poste"),
                      yaxis=dict(autorange="reversed"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
    return fig


def section_monitoring(m, fiche) -> None:
    """Bloc 'periode monitoree' de la fiche : chiffres de la periode, niveau
    de chaque match (et niveau des adversaires), piliers periode vs saison."""
    debut, fin = bornes_periode()
    arch = m.archetype_courant
    st.markdown(f"#### :material/update: Sur les {periode} derniers jours — du {debut:%d/%m} au {fin:%d/%m/%Y}")
    autre_poste = fiche is not None and fiche.archetype_courant != arch
    if autre_poste:
        st.caption(f"ℹ️ Fiche de saison affichée : **{fiche.saison} à {fiche.club}, archétype "
                   f"{fiche.archetype_courant}** — il n'a jamais été évalué en {arch} sur une saison "
                   "(400 minutes à ce poste). Le Score de saison n'est donc pas comparable à celui de la période.")
    elif fiche is not None and not _vrai(m.fiche_meme_saison):
        st.caption(f"ℹ️ Fiche de saison affichée : **{fiche.saison} à {fiche.club}** — sa saison en cours "
                   f"({m.competition}, {m.club}) ne compte pas encore 400 minutes évaluées à ce poste.")
    k = st.columns(6)
    k[0].metric("Score période", n_(m.score), f"rang {int(m.rang)} du poste" if pd.notna(m.rang) else None,
                delta_color="off", help="Même formule que le Score de saison : performance sur la période "
                                        "+ niveau du club + âge. Rang parmi tous les joueurs du poste actifs "
                                        "sur la période.")
    ecart = (m.performance - m.perf_saison) if pd.notna(m.perf_saison) else None
    k[1].metric("Performance", n_(m.performance),
                f"{ecart:+.0f} vs saison" if ecart is not None else None,
                help="Performance retenue pour le classement, après les garde-fous petits échantillons. "
                     "Comparée à sa performance de saison (fiche).")
    k[2].metric("Perf. brute", n_(m.perf_brute),
                help="La même période sans les garde-fous du monitoring (confiance de saison, aucune "
                     "métrique corrigée) : ce que le joueur a montré, bruit compris.")
    k[3].metric("Matchs", f"{int(m.matchs)}", f"{m.minutes:.0f} min · {m.matchs_eq:.1f} pleins",
                delta_color="off")
    k[4].metric("Fiabilité", f"{m.confiance:.0f} %",
                help="Part du signal conservée pour chaque métrique : 30 % sous un match plein, 60 % à "
                     "400 minutes (le minimum d'une saison), 100 % à 15 matchs. Plus il a joué, moins sa "
                     "performance est ramenée vers 50.")
    k[5].metric("Métriques corrigées", f"{int(m.corrigees)}",
                help="Métriques hors de la plage de confiance, ramenées à sa borne (jamais exclues). "
                     "Plage d'autant plus étroite qu'il a peu joué.")
    st.markdown(f"**Score période {n_(m.score)}** = performance {n_(m.performance)} "
                f"({n_(m.base)} de base {m.excellence:+.1f} excellence {-m.fragilite:+.1f} fragilité) "
                f"{m.aj_niveau:+.1f} niveau du club {m.aj_age:+.1f} âge"
                + (f" · Score de saison **{n_(m.score_saison)}**" if pd.notna(m.score_saison) else ""))

    matchs = requete("""SELECT * FROM mon.mon_match
        WHERE playerId=? AND squadId=? AND archetype=? AND date > ? AND date <= ?
        ORDER BY date""", (int(m.playerId), int(m.squadId), arch,
                           debut.to_pydatetime(), fin.to_pydatetime()))
    tous = requete("""SELECT count(DISTINCT matchId) AS n FROM mon.mon_match
        WHERE playerId=? AND squadId=? AND date > ? AND date <= ?""",
                   (int(m.playerId), int(m.squadId), debut.to_pydatetime(), fin.to_pydatetime()))["n"].iloc[0]
    g1, g2 = st.columns([3, 2])
    with g1:
        st.markdown("##### :material/calendar_month: Niveau de chaque match")
        if matchs.empty:
            st.caption("Aucun match détaillé à ce poste sur la période.")
        else:
            st.plotly_chart(graphe_matchs(matchs, m), width="stretch", key=f"mon_matchs_{m.playerId}_{arch}")
            n_pal = matchs["palier"].value_counts()
            adv = ", ".join(f"**{n_pal[p]}** contre le {LIBELLE_PALIER[p].lower()}"
                            for p in ("haut", "milieu", "bas") if p in n_pal)
            autres = int(tous) - matchs["matchId"].nunique()
            texte = (f"{NIVEAU_AIDE} Chaque barre = un match, scoré seul contre la référence de saison "
                     f"(couleur = niveau de l'adversaire : tiers de son championnat selon le rating Impect à "
                     f"la date du match). Adversaires sur la période : {adv}. Un match isolé est très bruité "
                     "(±15 à 20 points sans que rien ne change) : c'est la série qui compte. La ligne en "
                     "tirets est la performance de toute la période, la ligne pleine celle retenue pour le "
                     "classement (ramenée vers 50 à proportion du peu de temps joué).")
            if autres > 0:
                texte += f" {autres} autre(s) match(s) joué(s) à un autre poste, hors de ce classement."
            st.caption(texte)
            with st.expander(f"Détail des {len(matchs)} matchs"):
                vue = matchs.assign(
                    date=pd.to_datetime(matchs["date"]).dt.strftime("%d/%m/%Y"),
                    palier=matchs["palier"].map(LIBELLE_PALIER),
                    niveau=matchs["niveau"].round(0), opp_rating=matchs["opp_rating"].round(3))
                st.dataframe(vue, hide_index=True, width="stretch",
                             column_order=["date", "adversaire", "palier", "opp_rating", "minutes",
                                           "position", "niveau"],
                             column_config={"opp_rating": st.column_config.NumberColumn("Rating adverse"),
                                            "palier": st.column_config.TextColumn("Niveau de l'adversaire"),
                                            "niveau": st.column_config.NumberColumn("Niveau du match")})
    with g2:
        st.markdown("##### :material/bar_chart: Piliers : période vs saison")
        pm = requete("""SELECT p.pilier, p.percentile, w.poids FROM mon.mon_pilier p
            JOIN mon.mon_pilier_poids w USING (archetype, pilier)
            WHERE p.periode_jours=? AND p.playerId=? AND p.squadId=? AND p.archetype=?""",
                     (periode, int(m.playerId), int(m.squadId), arch))
        ps = (requete("""SELECT pilier, percentile, poids FROM fait_pilier
            WHERE playerId=? AND squadId=? AND iterationId=? AND position=? AND archetype=?""",
                      (int(fiche.playerId), int(fiche.squadId), int(fiche.iterationId), fiche.position, arch))
              if fiche is not None and not autre_poste
              else pd.DataFrame(columns=["pilier", "percentile", "poids"]))
        if not pm.empty:
            st.plotly_chart(graphe_piliers_periode(pm, ps, arch), width="stretch", key=f"mon_piliers_{m.playerId}_{arch}")
            absents = [nom_pilier(p, arch) for p in ps["pilier"] if p not in set(pm["pilier"])]
            if absents:
                st.caption(f"Non mesurés sur une période ({', '.join(absents)}) : ils reposent sur des "
                           "statistiques de saison, sans équivalent match par match.")
        if m.corrigees and isinstance(m.metriques_corrigees, str) and m.metriques_corrigees:
            st.caption("Métriques ramenées dans la plage de confiance : "
                       + ", ".join(m.metriques_corrigees.split(";")) + ".")
    section_heatmap_periode(m)


def carte_monitoring(m) -> None:
    """Fiche d'un joueur du monitoring : sa fiche de saison habituelle, avec
    la periode monitoree en plus. Sans fiche de saison (moins de 400 minutes
    evaluees a ce poste, toutes saisons), en-tete minimal + la periode."""
    fiche = pd.DataFrame()
    if pd.notna(m.fiche_iterationId):
        fiche = requete(f"""SELECT {CHAMPS} FROM v_joueurs
            WHERE playerId=? AND squadId=? AND iterationId=? AND position=? AND archetype=?""",
                        (int(m.playerId), int(m.fiche_squadId), int(m.fiche_iterationId),
                         m.fiche_position, m.fiche_archetype))
    if not fiche.empty:
        f = fiche.iloc[0]
        carte_joueur(f, extra=lambda: section_monitoring(m, f))
        return
    st.subheader(m.nom)
    lieu = f"{m.club} · {m.competition}"
    if pd.notna(m.pays):
        lieu += f" ({m.pays}" + (f", D{int(m.niveau)})" if pd.notna(m.niveau) else ")")
    st.caption(f"{lieu} · {m.saison} · {m.poste} · archétype {m.archetype_courant}")
    j = m.copy()
    b2, _ = st.columns([1, 4])                 # 13/12/2026 : plus d'ajout aux anciennes shortlists
    if b2.button(":material/block: Exclure ce joueur", width="stretch", key=f"mon_exc_{m.playerId}"):
        ajouter("exclus", j); st.toast(f"{m.nom} exclu"); st.rerun()
    bloc_feux(m.playerId, f"mon_{m.playerId}")
    section_monitoring(m, None)
    st.info("Pas encore de fiche de saison : il faut 400 minutes jouées à ce poste sur une saison "
            "pour être évalué par le scoring de saison.")


def vue_monitoring() -> None:
    if MON is None:
        st.warning("Base du monitoring absente : relance `python impect-scouting/db_build.py`, "
                   "puis `publier.py` pour la mettre en ligne.")
        return
    debut, fin = bornes_periode()
    st.markdown(f"#### Monitoring {archetype}")
    st.title(ARCHETYPES[archetype])
    rayures(fine=True)
    filtre = " AND ".join(where)
    stats_m = requete(f"""SELECT count(*) AS n, median(score) AS med, max(score) AS max_,
                                 median(n_matchs) AS matchs_med
                          FROM mon.mon_joueur WHERE {filtre}""", tuple(params)).iloc[0]
    total_m = int(stats_m["n"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Joueurs actifs", f"{total_m}")
    c2.metric("Score médian", n_(stats_m["med"]))
    c3.metric("Meilleur score", n_(stats_m["max_"]))
    c4.metric("Matchs médians", n_(stats_m["matchs_med"], "{:.0f}"))
    if total_m == 0:
        st.warning("Aucun joueur ne correspond à ces filtres sur la période.")
        return
    page_m = page_courante(f"mon|{filtre}|{params}|{tri_monitoring}")
    n_pages_m = max(1, -(-total_m // PAR_PAGE))
    page_m = min(page_m, n_pages_m - 1)
    tri = TRI_MONITORING[tri_monitoring]
    res_m = requete(f"""SELECT {MON_CHAMPS}
        FROM (SELECT * FROM mon.mon_joueur WHERE {filtre}) m {MON_JOINTURE}
        ORDER BY m.{tri} DESC, m.score DESC
        LIMIT {PAR_PAGE} OFFSET {page_m * PAR_PAGE}""", tuple(params))
    premier, dernier = page_m * PAR_PAGE + 1, page_m * PAR_PAGE + len(res_m)
    st.caption(f"Joueurs ayant joué au moins {minutes_min} min à ce poste entre le {debut:%d/%m/%Y} et le "
               f"{fin:%d/%m/%Y} (données de matchs publiées le {fin:%d/%m/%Y}) : **{premier} à {dernier}** "
               f"sur {total_m}, classés par {tri_monitoring.lower()}. :material/touch_app: Clique sur une ligne pour ouvrir la "
               "fiche : sa fiche de saison, plus le niveau de chacun de ses matchs de la période.")
    event = st.dataframe(
        res_m, hide_index=True, width="stretch", height=430, key=f"tableau_mon_{page_m}",
        on_select="rerun", selection_mode="single-row",
        column_order=["rang", "nom", "age", "club", "competition", "pays", "niveau", "matchs", "minutes", "score",
                      "performance", "perf_brute", "score_saison", "aj_niveau", "aj_age", "confiance",
                      "corrigees", "pied_fort"],
        column_config={
            "rang": st.column_config.NumberColumn("Rang", format="%d",
                                                  help="Rang au Score parmi tous les joueurs du poste actifs "
                                                       "sur la période, avant tes filtres."),
            "matchs": st.column_config.NumberColumn("Matchs", help="Matchs joués à ce poste sur la période."),
            "minutes": st.column_config.NumberColumn("Min", format="%d"),
            "score": st.column_config.ProgressColumn(
                "Score période", min_value=0, max_value=120, format="%.1f",
                help="Performance sur la période + niveau du club + âge : même formule et même échelle que "
                     "le Score de saison."),
            "performance": st.column_config.NumberColumn(
                "Performance", format="%.1f",
                help="Performance terrain sur la période, après les garde-fous petits échantillons (c'est "
                     "elle qui entre dans le Score). 50 = joueur médian du poste."),
            "perf_brute": st.column_config.NumberColumn(
                "Perf. brute", format="%.1f",
                help="La même période sans les garde-fous du monitoring : ce qu'il a montré, bruit compris. "
                     "Très au-dessus de la performance retenue = gros match(s) sur peu de temps de jeu."),
            "score_saison": st.column_config.NumberColumn("Score saison", format="%.1f",
                                                          help="Score de sa fiche de saison."),
            "aj_niveau": st.column_config.NumberColumn("Aj. niveau", format="%+.1f"),
            "aj_age": st.column_config.NumberColumn("Aj. âge", format="%+.1f"),
            "confiance": st.column_config.ProgressColumn(
                "Fiabilité", min_value=0, max_value=100, format="%.0f %%",
                help="Part du signal conservée : 30 % sous un match plein, 60 % à 400 min, 100 % à 15 "
                     "matchs."),
            "corrigees": st.column_config.NumberColumn(
                "Métr. corrigées", help="Métriques ramenées dans la plage de confiance (plus étroite à "
                                        "petit volume)."),
        })
    if n_pages_m > 1:
        p1, p2, p3 = st.columns([1, 2, 1])
        if p1.button("◀ 500 précédents", disabled=page_m == 0, width="stretch", key="mon_prec"):
            st.session_state["page"] = page_m - 1
            st.rerun()
        p2.markdown(f"<div style='text-align:center;padding-top:6px'>Page {page_m + 1} / {n_pages_m}</div>",
                    unsafe_allow_html=True)
        if p3.button("500 suivants ▶", disabled=page_m >= n_pages_m - 1, width="stretch", key="mon_suiv"):
            st.session_state["page"] = page_m + 1
            st.rerun()
    st.download_button("Télécharger la page affichée (CSV)", en_csv(res_m),
                       f"monitoring_{archetype}_{periode}j.csv", "text/csv")
    st.divider()
    lignes = event.selection["rows"] if event and "rows" in event.selection else []
    carte_monitoring(res_m.iloc[lignes[0] if lignes else 0])


# ============================================================================
# TRI & LISTES PAR POSTE (25/11/2026) -- nouveau systeme de shortlists
# ============================================================================
# Pour chaque poste, 5 listes ; un joueur est dans au plus UNE liste d'un poste
# (table tri_listes de la base des listes, a cote des shortlists actuelles, qui
# ne changent pas). Trois sous-onglets :
#   Trier   : les joueurs du classement de saison (filtres de la barre laterale)
#             qui ne sont encore dans aucune liste, un par un : fiche resume
#             tenant sur un ecran + 5 boutons ; le joueur classe disparait.
#   Alertes : meme principe, joueurs ayant atteint 400 minutes (reglable) a ce
#             poste sur la periode du monitoring (30 derniers jours par defaut).
#   Listes  : les 5 listes du poste, deplacements, notes, fiche complete, et
#             les noms du fichier de screening a trancher.
# Le fichier Excel de screening alimente les listes par importer_screening.py
# (chaque nuit par maj_auto.py) : ligne sans couleur -> Suivi, verte -> Suivi
# tres interessant. Un clic sur le nom de la fiche resume ouvre la fiche complete.
TRI_CATEGORIES = {   # code en base -> (nom de la liste, pictogramme, libelle court du bouton)
    "tres_interessant": ("Suivi très intéressant", ":material/star:", "Très intéressant"),
    "suivi": ("Suivi", ":material/visibility:", "Suivi"),
    "trop_cher": ("Probablement trop cher", ":material/euro:", "Trop cher"),
    "pas_assez_fort": ("Probablement pas assez fort", ":material/trending_down:", "Pas assez fort"),
    "neutre": ("Neutre", ":material/radio_button_unchecked:", "Neutre"),
}
TRI_A_TRIER = "__a_trier"          # cible « remettre a trier » d'un deplacement
# 18/12/2026 (Alex) : les deux listes de suivi sont divisees en 3 sous-listes, montrees l'une
# sous l'autre dans l'onglet de la liste. Colonne sous_liste de tri_listes ; vide = « a repartir »
# (joueurs classes avant les sous-listes, ou envoyes depuis Trier / Alertes / la fiche).
TRI_AVEC_SOUS_LISTES = ("tres_interessant", "suivi")
TRI_SOUS_LISTES = {   # code -> (nom, pictogramme Material, emoji des menus, description)
    "experience": ("Profil d'expérience", ":material/military_tech:", "🏅",
                   "Performance assurée : joueur expérimenté, à l'âge déjà avancé, qui apporte tout de suite."),
    "avenir": ("Profil d'avenir", ":material/trending_up:", "📈",
               "Joueur souvent jeune, avec encore un cap à franchir dans sa carrière : il le franchira à "
               "Charleroi."),
    "union": ("Profil Union", ":material/diamond:", "💎",
              "Profil atypique sur le CV : de prime abord, pas un joueur que Charleroi recruterait, mais "
              "ses datas en font une piste intéressante."),
}
TRI_SOUS_A_REPARTIR = "__a_repartir"   # section des joueurs sans sous-liste
TRI_GARDER = "__garder"                # tri_classer : sous-liste gardee entre listes de suivi
# Fin de saison, pour garder la saison la plus recente d'un joueur :
# « 26/27 » -> 2027, « 2026 » -> 2026.
FIN_SAISON_SQL = ("(CASE WHEN saison LIKE '%/%' THEN 2000 + TRY_CAST(split_part(saison, '/', 2) AS INT) "
                  "ELSE TRY_CAST(saison AS INT) END)")
_TRI_COLS = ["archetype", "playerId", "categorie", "nom", "club", "source", "note",
             "ajoute_le", "modifie_le", "modifie_par", "sous_liste"]


# ------------------------------------------------------------ base des listes
def tri_places(arch: str | None = None) -> pd.DataFrame:
    """Joueurs classes (tous postes, ou un poste)."""
    lignes = sql_listes(f"SELECT {', '.join(_TRI_COLS)} FROM tri_listes"
                        + (" WHERE archetype=?" if arch else ""), [arch] if arch else [])
    return pd.DataFrame(lignes, columns=_TRI_COLS)


def tri_ids_classes(arch: str, tous_postes: bool) -> list[int]:
    """Joueurs a ne plus proposer au tri : classes a ce poste, ou a n'importe quel poste."""
    sql = "SELECT DISTINCT playerId FROM tri_listes" + ("" if tous_postes else " WHERE archetype=?")
    return [int(r[0]) for r in sql_listes(sql, [] if tous_postes else [arch])]


def tri_classer(arch: str, player_id, categorie: str | None, nom=None, club=None,
                memoriser: bool = True, sous_liste: str | None = TRI_GARDER,
                fiche: str | None = TRI_GARDER) -> None:
    """Range un joueur dans une liste du poste (categorie None : le remet a trier).

    Une seule ligne par (poste, joueur) : le classer ailleurs le deplace. Chaque
    mouvement est journalise (tri_historique) ; le dernier peut etre annule.
    sous_liste (18/12/2026) : TRI_GARDER garde la sous-liste d'une liste de suivi a
    l'autre (Tres interessant <-> Suivi) et la vide ailleurs ; sinon code ou None.
    """
    pid = int(player_id)
    avant = sql_listes("SELECT categorie, nom, club, source, note, ajoute_le, sous_liste, fiche_position, "
                       "fiche_archetype FROM tri_listes WHERE archetype=? AND playerId=?", [arch, pid])
    cat0, nom0, club0, src0, note0, ajoute0, sous0, fiche0, fiche_a0 = avant[0] if avant else (None,) * 9
    if fiche == TRI_GARDER:          # 23/12/2026 : la fiche choisie suit le joueur d'une liste a l'autre
        fiche = (fiche0, fiche_a0)
    fiche_pos, fiche_arch = fiche if isinstance(fiche, tuple) else (fiche, None)
    nom, club = _txt(nom) if nom is not None else nom0, _txt(club) if club is not None else club0
    if sous_liste == TRI_GARDER:
        sous_liste = sous0 if categorie in TRI_AVEC_SOUS_LISTES and cat0 in TRI_AVEC_SOUS_LISTES else None
    if categorie not in TRI_AVEC_SOUS_LISTES:
        sous_liste = None
    par = st.session_state.get("connecte", "?")
    if memoriser:
        st.session_state["_tri_annuler"] = dict(arch=arch, pid=pid, nom=nom, apres=categorie, avant=cat0,
                                                nom0=nom0, club0=club0, source0=src0, note0=note0,
                                                ajoute0=ajoute0, sous0=sous0)
    sql_listes("DELETE FROM tri_listes WHERE archetype=? AND playerId=?", [arch, pid])
    if categorie:
        # source 'app' : un joueur deplace a la main n'est plus jamais touche par le fichier Excel.
        sql_listes("INSERT INTO tri_listes (archetype, playerId, categorie, nom, club, source, note, ajoute_le, "
                   "modifie_le, modifie_par, sous_liste, fiche_position, fiche_archetype) VALUES (?,?,?,?,?,'app',?,"
                   "COALESCE(CAST(? AS TIMESTAMP), now()),now(),?,?,?,?)",
                   [arch, pid, categorie, nom, club, note0, ajoute0, par, sous_liste, fiche_pos, fiche_arch])
    if categorie != cat0:   # simple changement de sous-liste : pas un mouvement entre listes
        sql_listes("INSERT INTO tri_historique (archetype, playerId, nom, de, vers, quand, par) "
                   "VALUES (?,?,?,?,?,now(),?)", [arch, pid, nom, cat0, categorie, par])


def tri_annuler() -> str | None:
    """Annule le dernier classement fait depuis Trier ou Alertes. Renvoie le nom du joueur."""
    a = st.session_state.pop("_tri_annuler", None)
    if not a:
        return None
    par = st.session_state.get("connecte", "?")
    sql_listes("DELETE FROM tri_listes WHERE archetype=? AND playerId=?", [a["arch"], a["pid"]])
    if a["avant"]:
        sql_listes("INSERT INTO tri_listes (archetype, playerId, categorie, nom, club, source, note, ajoute_le, "
                   "modifie_le, modifie_par, sous_liste) VALUES (?,?,?,?,?,?,?,"
                   "COALESCE(CAST(? AS TIMESTAMP), now()),now(),?,?)",
                   [a["arch"], a["pid"], a["avant"], a["nom0"], a["club0"], a["source0"],
                    a["note0"], a["ajoute0"], par, a.get("sous0")])
    sql_listes("INSERT INTO tri_historique (archetype, playerId, nom, de, vers, quand, par) "
               "VALUES (?,?,?,?,?,now(),?)", [a["arch"], a["pid"], a["nom"], a["apres"], a["avant"],
                                              f"{par} (annulation)"])
    return a["nom"]


def tri_noter(arch: str, player_id, note: str) -> None:
    sql_listes("UPDATE tri_listes SET note=?, modifie_le=now(), modifie_par=? WHERE archetype=? AND playerId=?",
               [note.strip() or None, st.session_state.get("connecte", "?"), arch, int(player_id)])


# ------------------------------------------------------------ feux de decision
# 25/11/2026 (Alex) : trois feux vert / orange / rouge par joueur des listes,
# modifiables dans l'onglet Listes et sur la fiche complete (scouting, recherche,
# monitoring). Un avis par joueur, pas par poste : il le suit d'une liste a l'autre.
TRI_FEUX = {   # code en base -> (en-tete de colonne, aide)
    "faisabilite": ("Faisabilité", "Faisabilité du transfert : prix, contrat, concurrence, volonté du club "
                                   "et du joueur."),
    "profil_data": ("Profil data", "Pertinence du profil data : ses chiffres correspondent-ils à ce que l'on "
                                   "cherche à ce poste ?"),
    # 26/11/2026 (Alex) : « Step JPL » -> « Step Charleroi » (code en base inchange : step_jpl).
    "step_jpl": ("Step Charleroi", "Apprécié pour Charleroi : niveau d'adaptation du joueur à "
                                   "l'environnement de Charleroi. Le passage chez nous est-il logique pour "
                                   "lui maintenant : niveau du championnat d'où il vient et moment de sa "
                                   "carrière (step trop grand, adapté ou recul), et capacité à s'adapter "
                                   "à Charleroi (parcours, nationalité, langue)."),
}
FEUX = {"vert": "🟢", "orange": "🟠", "rouge": "🔴"}
FEU_DE_PICTO = {v: k for k, v in FEUX.items()}
FEU_VALEUR = {"rouge": 0, "orange": 1, "vert": 2}   # total des 3 feux : 0 a 6
# 18/12/2026 (Alex) : un pictogramme par critere, colore vert / orange / rouge, a la place des pastilles.
# Fiche et filtres : icone Material coloree. Tableaux : Streamlit ne colore pas le texte d'une case
# modifiable -> etiquette coloree (MultiselectColumn) portant le picto en texte ; la case contient le code.
FEU_PICTOS = {   # critere -> (icone Material, picto texte des tableaux)
    "faisabilite": (":material/euro:", "€"),
    "profil_data": (":material/bar_chart:", "%"),
    "step_jpl": (":material/upgrade:", "⬆"),    # V2 : palier a franchir (escalier illisible)
}
FEU_COULEUR = {"vert": "green", "orange": "orange", "rouge": "red"}   # libelles Markdown (teinte exacte : CSS)
FEU_HEX = {"vert": "#16A34A", "orange": "#F59E0B", "rouge": "#DC2626"}   # V2 : vives, orange != rouge


def feu_md(critere: str, code: str) -> str:
    """Picto du critere colore selon le feu (Markdown Streamlit : boutons, pastilles)."""
    return f":{FEU_COULEUR[code]}[{FEU_PICTOS[critere][0]}]"


# 19/12/2026 (Alex) : V3 des tableaux. Une case de tableau ne sait afficher ni icone Material ni couleur
# dans un menu : la case est donc une IMAGE (memes icones que la fiche : contours extraits de la police
# Material Symbols Rounded livree avec Streamlit, grille 960), coloree selon le feu, grise si vide.
# La saisie se fait par un clic sur la case -> barre sous le tableau (feu_saisie_tableau).
FEU_SVG = {   # critere -> chemin SVG (viewBox 0 0 960 960)
    "faisabilite": "M600 840Q482 840 390.0 773.0Q298 706 260 600H160Q143 600 131.5 588.5Q120 577 120.0 560.0Q120 543 131.5 531.5Q143 520 160 520H242Q239 496 239.5 475.5Q240 455 242 440H160Q143 440 131.5 428.5Q120 417 120.0 400.0Q120 383 131.5 371.5Q143 360 160 360H260Q298 254 390.0 187.0Q482 120 600 120Q658 120 710.5 137.0Q763 154 808 186Q822 196 823.0 212.5Q824 229 812 240Q800 252 783.0 252.5Q766 253 752 244Q719 223 680.5 211.5Q642 200 600 200Q515 200 448.0 244.5Q381 289 347 360H560Q577 360 588.5 371.5Q600 383 600.0 400.0Q600 417 588.5 428.5Q577 440 560 440H323Q319 467 320.0 487.5Q321 508 323 520H560Q577 520 588.5 531.5Q600 543 600.0 560.0Q600 577 588.5 588.5Q577 600 560 600H347Q381 671 448.0 715.5Q515 760 600 760Q642 760 680.5 748.0Q719 736 752 715Q766 706 783.0 707.0Q800 708 812 720Q824 731 823.0 747.5Q822 764 808 774Q763 806 710.5 823.0Q658 840 600 840Z",
    "profil_data": "M680 800Q663 800 651.5 788.5Q640 777 640 760V560Q640 543 651.5 531.5Q663 520 680 520H760Q777 520 788.5 531.5Q800 543 800 560V760Q800 777 788.5 788.5Q777 800 760 800ZM440 800Q423 800 411.5 788.5Q400 777 400 760V200Q400 183 411.5 171.5Q423 160 440 160H520Q537 160 548.5 171.5Q560 183 560 200V760Q560 777 548.5 788.5Q537 800 520 800ZM200 800Q183 800 171.5 788.5Q160 777 160 760V400Q160 383 171.5 371.5Q183 360 200 360H280Q297 360 308.5 371.5Q320 383 320 400V760Q320 777 308.5 788.5Q297 800 280 800Z",
    "step_jpl": "M320 800Q303 800 291.5 788.5Q280 777 280.0 760.0Q280 743 291.5 731.5Q303 720 320 720H640Q657 720 668.5 731.5Q680 743 680.0 760.0Q680 777 668.5 788.5Q657 800 640 800ZM440 600V313L364 388Q353 399 336.5 399.5Q320 400 308 388Q297 377 297.0 360.0Q297 343 308 332L452 188Q458 182 465.0 179.5Q472 177 480.0 177.0Q488 177 495.0 179.5Q502 182 508 188L652 332Q663 343 663.5 359.5Q664 376 652 388Q641 399 624.0 399.0Q607 399 596 388L520 313V600Q520 617 508.5 628.5Q497 640 480.0 640.0Q463 640 451.5 628.5Q440 617 440 600Z",
}
FEU_GRIS = "#CBD5E1"   # case sans feu : icone en gris clair (invite a cliquer)


@functools.lru_cache(maxsize=16)
def feu_image(critere: str, code) -> str:
    """Case de tableau d'un feu : image SVG (data URI) de l'icone du critere, coloree selon le feu."""
    import base64
    coul = FEU_HEX.get(code, FEU_GRIS) if isinstance(code, str) else FEU_GRIS
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 960" width="24" height="24">'
           f'<path fill="{coul}" d="{FEU_SVG[critere]}"/></svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def feux_en_images(df: pd.DataFrame) -> pd.DataFrame:
    """Colonnes feu_<critere> (codes) -> images ; rend les codes (copie) pour la saisie et l'export."""
    codes = df[[f"feu_{c}" for c in TRI_FEUX]].copy()
    for c in TRI_FEUX:
        df[f"feu_{c}"] = codes[f"feu_{c}"].map(lambda v, c_=c: feu_image(c_, v if v in FEUX else None))
    return codes


def _feu_saisie_change(pid: int, critere: str, cle_w: str) -> None:
    tri_feu_poser(pid, critere, st.session_state.get(cle_w))
    # Nouvelle cle de tableau : la case cliquee se deselectionne, la barre se referme.
    st.session_state["_tri_version"] = st.session_state.get("_tri_version", 0) + 1


def feu_saisie_tableau(df: pd.DataFrame, codes: pd.DataFrame, ev, cle: str) -> None:
    """Barre de saisie d'un feu sous un tableau : affichee quand la case cliquee est une case de feu."""
    cases = list(getattr(getattr(ev, "selection", None), "cells", None) or [])
    if not cases:
        return
    i, col = cases[0]
    if not str(col).startswith("feu_") or col[4:] not in TRI_FEUX or not 0 <= int(i) < len(df):
        return
    crit, r = col[4:], df.iloc[int(i)]
    pid, actuel = int(r["playerId"]), codes.iloc[int(i)][col]
    cle_w = f"feu_saisie_{cle}_{pid}_{crit}"
    st.session_state[cle_w] = actuel if isinstance(actuel, str) and actuel in FEUX else None
    with st.container(border=True):
        c1, c2 = st.columns([1.6, 1], vertical_alignment="center")
        c1.markdown(f"**{r['nom']}** · {tr(TRI_FEUX[crit][0])} — "
                    + tr("choisis la couleur (re-clic sur la couleur choisie = effacer)."))
        c2.segmented_control(tr(TRI_FEUX[crit][0]), list(FEUX), format_func=lambda k, c=crit: feu_md(c, k),
                             key=cle_w, label_visibility="collapsed",
                             on_change=_feu_saisie_change, args=(pid, crit, cle_w))


def tri_feux(player_ids) -> pd.DataFrame:
    """Feux des joueurs : une ligne par joueur, une colonne feu_<critere> (code ou None)."""
    cols = ["playerId"] + [f"feu_{c}" for c in TRI_FEUX]
    ids = sorted({int(p) for p in player_ids if pd.notna(p)})
    if not ids:
        return pd.DataFrame(columns=cols)
    lignes = sql_listes(f"SELECT playerId, critere, feu FROM tri_feux WHERE playerId IN "
                        f"({','.join('?' * len(ids))})", ids)
    d = pd.DataFrame(lignes, columns=["playerId", "critere", "feu"])
    d = d[d["critere"].isin(list(TRI_FEUX))]
    if d.empty:
        return pd.DataFrame(columns=cols)
    d = d.drop_duplicates(["playerId", "critere"], keep="last").pivot(index="playerId", columns="critere",
                                                                       values="feu")
    d = d.reindex(columns=list(TRI_FEUX)).add_prefix("feu_").reset_index()
    d["playerId"] = d["playerId"].astype("int64")
    return d[cols]


def tri_feu_poser(player_id, critere: str, feu: str | None) -> None:
    """Pose (ou retire, feu None) le feu d'un joueur pour un critere."""
    pid = int(player_id)
    sql_listes("DELETE FROM tri_feux WHERE playerId=? AND critere=?", [pid, critere])
    if feu:
        sql_listes("INSERT INTO tri_feux (playerId, critere, feu, modifie_le, modifie_par) "
                   "VALUES (?,?,?,now(),?)", [pid, critere, feu, st.session_state.get("connecte", "?")])


def _feu_change(pid: int, critere: str, cle_w: str) -> None:
    tri_feu_poser(pid, critere, st.session_state.get(cle_w))


def bloc_feux(player_id, cle: str, hors_liste: bool = False) -> None:
    """Les 3 feux d'un joueur classe dans une liste de Tri & listes (rien sinon).

    hors_liste (Trier, Alertes) : affiches meme pour un joueur pas encore classe ;
    les feux poses le suivent ensuite dans la liste ou on l'envoie (cle = playerId).
    """
    if pd.isna(player_id):
        return
    pid = int(player_id)
    places = sql_listes("SELECT archetype, categorie FROM tri_listes WHERE playerId=?", [pid])
    if not places and not hors_liste:
        return
    f = tri_feux([pid])
    actuel = f.iloc[0] if not f.empty else pd.Series(dtype=object)
    cols = st.columns([1.3, 1, 1, 1], vertical_alignment="bottom")
    cols[0].markdown("**:material/traffic: Feux de la liste**")
    if places:
        cols[0].caption(" · ".join(f"{str(a).split(' ')[0]} : {TRI_CATEGORIES.get(c, (c, ''))[1]} "
                                   f"{tr(TRI_CATEGORIES.get(c, (c,))[0])}" for a, c in places))
    else:
        cols[0].caption("À poser avant de le classer : ils le suivront dans sa liste.")
    for col, (crit, (entete, aide)) in zip(cols[1:], TRI_FEUX.items()):
        cle_w = f"feu_{crit}_{cle}"
        v = actuel.get(f"feu_{crit}")
        # La base fait foi : un feu pose ailleurs (Listes, autre compte) s'affiche ici.
        st.session_state[cle_w] = v if isinstance(v, str) and v in FEUX else None
        col.segmented_control(entete, list(FEUX), format_func=lambda k, c=crit: feu_md(c, k), key=cle_w,
                              help=aide,
                              on_change=_feu_change, args=(pid, crit, cle_w))


def bloc_envoi_liste(j, cle) -> None:
    """03/12/2026 (Alex) : depuis la fiche complete, envoyer le joueur dans une liste de Tri & listes (poste de
    la fiche par defaut). Deja classe a ce poste : il y est deplace."""
    if pd.isna(j.playerId):
        return
    pid = int(j.playerId)
    postes = list(ARCHETYPES)
    arch_def = j.archetype_courant if j.archetype_courant in ARCHETYPES else postes[0]
    places = {a: (c, s) for a, c, s in
              sql_listes("SELECT archetype, categorie, sous_liste FROM tri_listes WHERE playerId=?", [pid])}
    c0, c1, c2, c3 = st.columns([1.3, 1, 1.6, 1], vertical_alignment="bottom")
    c0.markdown("**:material/checklist: Tri & listes**")
    if places:
        c0.caption(f"Classé : " + " · ".join(
            f"{a} {TRI_CATEGORIES.get(c, (c, ''))[1]}{TRI_SOUS_LISTES[s][2] if s in TRI_SOUS_LISTES else ''}"
            for a, (c, s) in places.items()))
    else:
        c0.caption("Pas encore dans une liste.")
    poste = c1.selectbox("Poste", postes, index=postes.index(arch_def), key=f"fl_poste_{cle}",
                         format_func=lambda a: f"{a} — {tr(ARCHETYPES[a])}")
    # 18/12/2026 (Alex) : envoi direct dans une sous-liste (expérience / avenir / Union) des deux listes
    # de suivi, « liste|sous » ; « liste|__a_repartir » = sans sous-liste. Place actuelle exclue.
    actuel = places.get(poste, (None, None))
    cibles = []
    for c_ in TRI_CATEGORIES:
        if c_ in TRI_AVEC_SOUS_LISTES:
            cibles += [f"{c_}|{s_}" for s_ in [*TRI_SOUS_LISTES, TRI_SOUS_A_REPARTIR]
                       if (c_, s_) != (actuel[0], actuel[1] or TRI_SOUS_A_REPARTIR)]
        elif c_ != actuel[0]:
            cibles.append(c_)

    def _nom_cible(cible: str) -> str:
        cat, _, sous = cible.partition("|")
        nom = tr(TRI_CATEGORIES[cat][0])
        if sous in TRI_SOUS_LISTES:
            return f"{nom} › {TRI_SOUS_LISTES[sous][2]} {tr(TRI_SOUS_LISTES[sous][0])}"
        return f"{nom} › {tr('à répartir')}" if sous else nom

    dest = c2.selectbox("Liste", cibles, key=f"fl_dest_{cle}", format_func=_nom_cible)
    if c3.button("Envoyer", key=f"fl_ok_{cle}", width="stretch", type="primary",
                 help="Range le joueur dans cette liste du poste choisi (il y est déplacé s'il est déjà classé "
                      "à ce poste). La fiche affichée ici devient celle que la liste montre."):
        cat, _, sous = dest.partition("|")
        tri_classer(poste, pid, cat, j.nom, j.club,
                    sous_liste=sous if sous in TRI_SOUS_LISTES else None,
                    fiche=(j.position, j.archetype_courant))
        st.session_state["_message_listes"] = f"{j.nom} → {poste} · {_nom_cible(dest)}"
        st.rerun()


_SCR_COLS = ["cle", "nom_excel", "archetype", "couleur", "tm_id", "origine", "commentaire", "statut",
             "decision", "playerId", "candidats", "maj_le"]


def tri_screening() -> pd.DataFrame:
    """Etat de la liaison du fichier de screening (importer_screening.py)."""
    return pd.DataFrame(sql_listes(f"SELECT {', '.join(_SCR_COLS)} FROM tri_screening"), columns=_SCR_COLS)


def tri_trancher(r, player_id: int | None) -> None:
    """Decision d'Alex sur un nom du fichier : le bon joueur Impect, ou aucun.
    Gardee en base (decision 'manuel') : le reimport ne la recalcule jamais."""
    par = st.session_state.get("connecte", "?")
    if player_id:
        cat = "tres_interessant" if r.couleur == "vert" else "suivi"
        sql_listes("UPDATE tri_screening SET statut='lie', decision='manuel', playerId=?, categorie_importee=?, "
                   "maj_le=now() WHERE cle=?", [int(player_id), cat, r.cle])
        if not sql_listes("SELECT 1 FROM tri_listes WHERE archetype=? AND playerId=?",
                          [r.archetype, int(player_id)]):
            sql_listes("INSERT INTO tri_listes (archetype, playerId, categorie, nom, club, source, note, ajoute_le, "
                       "modifie_le, modifie_par) VALUES (?,?,?,?,NULL,'excel',?,now(),now(),?)",
                       [r.archetype, int(player_id), cat, r.nom_excel, _txt(r.commentaire), par])
            sql_listes("INSERT INTO tri_historique (archetype, playerId, nom, de, vers, quand, par) "
                       "VALUES (?,?,?,NULL,?,now(),?)", [r.archetype, int(player_id), r.nom_excel, cat, par])
    else:
        sql_listes("UPDATE tri_screening SET statut='ignore', decision='manuel', playerId=NULL, maj_le=now() "
                   "WHERE cle=?", [r.cle])


# ------------------------------------------------ amorce du screening (25/11/2026)
# L'Excel de screening vit sur le PC d'Alex, et la base des listes en ligne (Neon)
# n'est pas joignable depuis ce PC. importer_screening.py exporte donc l'etat de la
# liaison (table tri_screening) dans screening_tri.parquet, publie avec l'app (accord
# d'Alex le 25/11 : le depot est public, c'est accepte), et l'app le verse ici dans la
# base des listes -- commune a TOUS les comptes. Rien de ce qui a ete fait dans l'app
# n'est defait :
#   - decision prise dans l'app (« manuel ») : l'amorce ne la remplace pas ;
#   - joueur deplace ou renvoye dans « Trier » : intouche. Seule une ligne jamais
#     bougee depuis son import suit l'Excel (changement de couleur, arbitrage).
# Une seule passe par fichier publie (cache par signature), par lots : quelques
# secondes au premier affichage apres une publication, rien ensuite.
AMORCE_TRI = next((d / "screening_tri.parquet" for d in (_ICI / "data", _ICI)
                   if (d / "screening_tri.parquet").exists()), None)
_AMORCE_COLS = ["cle", "nom_excel", "archetype", "couleur", "tm_id", "origine", "commentaire", "statut",
                "decision", "playerId", "candidats", "categorie_importee"]


def sql_listes_lot(sql: str, lignes: list) -> None:
    """Meme requete pour beaucoup de lignes, en un aller-retour (executemany)."""
    if not lignes:
        return
    if not LISTES_URL:
        con_listes().executemany(sql, lignes)
        return
    with con_listes().cursor() as cur:
        cur.executemany(sql.replace("?", "%s"), lignes)


@st.cache_resource(show_spinner="Mise à jour des listes depuis le screening…")
def tri_amorcer(_signature: str) -> int:
    """Verse l'amorce du screening dans la base des listes. Renvoie le nombre de mouvements."""
    a = pd.read_parquet(AMORCE_TRI)
    a = a.astype(object).where(a.notna(), None)
    en_base = {r[0]: r[1:] for r in sql_listes(
        "SELECT cle, statut, decision, playerId, categorie_importee, candidats FROM tri_screening")}
    places = {(r[0], int(r[1])): (r[2], r[3]) for r in
              sql_listes("SELECT archetype, playerId, categorie, source FROM tri_listes")}
    retraits, maj, ajouts, hist, scr = [], [], [], [], []
    for e in a.itertuples():
        av = en_base.get(e.cle)
        if av and av[1] == "manuel" and e.decision != "manuel":
            continue                                   # tranche dans l'app : l'app a raison
        pid = int(e.playerId) if e.statut == "lie" and e.playerId is not None else None
        cat = e.categorie_importee
        ancien = int(av[2]) if av and av[2] is not None else None
        cat_avant = av[3] if av else None
        if ancien is not None and ancien != pid:
            # Ancien lien (homonyme corrige par un arbitrage) : retire s'il n'a jamais bouge.
            pl = places.pop((e.archetype, ancien), None)
            if pl and pl[1] == "excel" and pl[0] == cat_avant:
                retraits.append([e.archetype, ancien])
                hist.append([e.archetype, ancien, e.nom_excel, pl[0], None, "screening"])
        if pid is not None and cat:
            pl = places.get((e.archetype, pid))
            if pl is None and ancien != pid:
                ajouts.append([e.archetype, pid, cat, e.nom_excel, e.commentaire])
                hist.append([e.archetype, pid, e.nom_excel, None, cat, "screening"])
                places[(e.archetype, pid)] = (cat, "excel")
            elif (pl and pl[1] == "excel" and ancien == pid and pl[0] == cat_avant and cat != pl[0]):
                maj.append([cat, e.archetype, pid])     # couleur changee dans l'Excel, jamais deplace
                hist.append([e.archetype, pid, e.nom_excel, pl[0], cat, "screening"])
        if av is None or tuple(av) != (e.statut, e.decision, pid, cat, e.candidats):
            scr.append([getattr(e, c) if c != "playerId" else pid for c in _AMORCE_COLS])
    sql_listes_lot("DELETE FROM tri_listes WHERE archetype=? AND playerId=? AND source='excel'", retraits)
    sql_listes_lot("UPDATE tri_listes SET categorie=?, modifie_le=now(), modifie_par='screening' "
                   "WHERE archetype=? AND playerId=?", maj)
    sql_listes_lot("INSERT INTO tri_listes (archetype, playerId, categorie, nom, club, source, note, ajoute_le, "
                   "modifie_le, modifie_par) VALUES (?,?,?,?,NULL,'excel',?,now(),now(),'screening')", ajouts)
    sql_listes_lot("INSERT INTO tri_historique (archetype, playerId, nom, de, vers, quand, par) "
                   "VALUES (?,?,?,?,?,now(),?)", hist)
    sql_listes_lot("DELETE FROM tri_screening WHERE cle=?", [[r[0]] for r in scr])
    sql_listes_lot(f"INSERT INTO tri_screening ({', '.join(_AMORCE_COLS)}, maj_le) "
                   f"VALUES ({', '.join('?' * len(_AMORCE_COLS))}, now())",
                   [[None if isinstance(v, float) and pd.isna(v) else v for v in r] for r in scr])
    return len(retraits) + len(maj) + len(ajouts)


if AMORCE_TRI is not None:
    _st_amorce = AMORCE_TRI.stat()
    tri_amorcer(f"{AMORCE_TRI.name}:{_st_amorce.st_size}:{_st_amorce.st_mtime_ns}")


# ------------------------------------------------------------ files d'attente
# 26/11/2026 (Alex) : filtre continent de Trier et Listes, d'apres le pays du championnat
# (colonne pays de v_joueurs = pays du club). Pays absent des listes = Europe.
# Oceanie (Australie) rangee en Asie (confederation AFC).
CONTINENTS = {
    "Amérique": ["Argentina", "Bolivia", "Brazil", "Canada", "Chile", "Colombia", "Costa Rica", "Ecuador",
                 "Guatemala", "Honduras", "Mexico", "Panama", "Paraguay", "Peru", "United States", "Uruguay",
                 "Venezuela", "El Salvador", "Jamaica"],
    "Afrique": ["Morocco", "South Africa", "Egypt", "Tunisia", "Algeria", "Nigeria", "Ghana", "Senegal",
                "Ivory Coast", "Côte d'Ivoire", "Cameroon", "Mali", "Kenya", "Tanzania", "Zambia"],
    "Asie": ["Australia", "China PR", "Japan", "Korea Republic", "Qatar", "Saudi Arabia", "Thailand",
             "United Arab Emirates", "India", "Indonesia", "Iran", "Iraq", "Kuwait", "Bahrain", "Oman",
             "Malaysia", "Vietnam", "Uzbekistan", "Jordan"],
}
CONTINENTS_TOUS = ["Europe", "Amérique", "Afrique", "Asie"]
_PAYS_CONTINENT = {p: c for c, ps in CONTINENTS.items() for p in ps}


def continent_de(pays) -> str:
    return _PAYS_CONTINENT.get(pays, "Europe")


def continent_sql() -> str:
    """Meme correspondance que continent_de, en SQL (colonne pays)."""
    q = lambda p: "'" + p.replace("'", "''") + "'"  # noqa: E731
    return "CASE " + " ".join(f"WHEN pays IN ({','.join(q(p) for p in ps)}) THEN '{c}'"
                              for c, ps in CONTINENTS.items()) + " ELSE 'Europe' END"


def _choix_continents(ctx: str) -> list[str]:
    """Pastilles des 4 continents, toutes cochees par defaut."""
    choix = st.pills("Continent du club", CONTINENTS_TOUS, selection_mode="multi", default=CONTINENTS_TOUS,
                     key=f"tri_cont_{ctx}", format_func=tr,
                     help="Continent du championnat où joue le joueur (saison affichée). Décocher un continent "
                          "retire ses joueurs. Océanie comptée en Asie.")
    return list(choix or [])


# 27/11/2026 (Alex) : retires des filtres -- performance, score V8 (doublon de Score), progression,
# gros matchs, rang.
FILTRES_NUM = {"age": "Âge", "score": "Score", "cote3": "Cote 3 saisons", "qualite": "Qualité",
               "minutes": "Minutes", "contrat_an": "Fin de contrat (année)"}
FILTRES_TXT = {"club": "Club", "competition": "Compétition", "pays": "Pays", "niveau": "Niveau",
               "saison": "Saison", "profil_principal": "Profil RCSC", "pied_fort": "Pied fort",
               "archetype_courant": "Poste évalué"}


def _filtres_colonnes(v: pd.DataFrame):
    """Filtres par colonne des Listes, dans un volet replie. Renvoie les playerId gardes,
    ou None si aucun filtre n'est actif. Une valeur manquante passe un filtre de plage
    resté a ses bornes, et est retiree des qu'on le resserre."""
    v = v.copy()
    if "contrat_fin" in v:
        v["contrat_an"] = pd.to_datetime(v["contrat_fin"], errors="coerce").dt.year
    masque, actif = pd.Series(True, index=v.index), False
    with st.expander(":material/filter_list: Filtrer par colonne", expanded=True):   # ouvert par défaut (Alex, 27/11)
        cols = st.columns(4)
        i = 0
        for c_, lib in FILTRES_NUM.items():
            if c_ not in v or (c_ == "score" and SC_COTE):      # lecture cote : score = cote3, un seul curseur
                continue
            s = pd.to_numeric(v[c_], errors="coerce")
            if s.notna().sum() < 2 or s.min() == s.max():
                continue
            entier = c_ in ("minutes", "contrat_an", "rang_mondial", "cote3")
            lo, hi = (int(s.min()), int(s.max())) if entier else (float(np.floor(s.min())), float(np.ceil(s.max())))
            val = cols[i % 4].slider(lib, lo, hi, (lo, hi), key=f"tri_fcol_{c_}")
            i += 1
            if tuple(val) != (lo, hi):
                masque &= s.between(*val)
                actif = True
        cols = st.columns(4)
        for j, (c_, lib) in enumerate((k, l) for k, l in FILTRES_TXT.items() if k in v):
            opts = sorted(v[c_].dropna().astype(str).unique())
            choix = cols[j % 4].multiselect(lib, opts, key=f"tri_fcol_{c_}", placeholder=tr("Tous"))
            if choix:
                masque &= v[c_].astype(str).isin(choix)
                actif = True
    return v.loc[masque, "playerId"] if actif else None


def tri_file_saison(exclus: list[int], ordre: str, limite: int, decalage: int,
                    continents: list[str] | None = None) -> tuple[int, pd.DataFrame]:
    """Joueurs a trier : le classement de saison avec les filtres de la barre
    laterale, sans les joueurs deja classes, UNE ligne par joueur (sa saison la
    plus recente parmi les lignes filtrees, puis la plus jouee). continents :
    garde les joueurs dont cette ligne-la est dans un de ces continents."""
    filtre, pa = " AND ".join(where), list(_extra_params) + list(params)
    if exclus:
        filtre += f" AND playerId NOT IN ({','.join('?' * len(exclus))})"
        pa += exclus
    base = f"""SELECT {CHAMPS}{_extra_select} FROM v_joueurs WHERE {filtre}
        QUALIFY row_number() OVER (PARTITION BY playerId ORDER BY {FIN_SAISON_SQL} DESC, minutes_jouees DESC) = 1"""
    if continents is not None and set(continents) != set(CONTINENTS_TOUS):
        lst = ",".join(f"'{c}'" for c in continents) or "''"
        base = f"SELECT * FROM ({base}) b WHERE ({continent_sql()}) IN ({lst})"
    n = int(requete(f"SELECT count(*) AS n FROM ({base}) t", tuple(pa)).iloc[0]["n"])
    res = requete(f"SELECT * FROM ({base}) t ORDER BY {ordre}, score DESC NULLS LAST, playerId "
                  f"LIMIT {int(limite)} OFFSET {int(decalage)}", tuple(pa))
    return n, res


def tri_file_alerte(exclus: list[int], ordre: str, limite: int, decalage: int) -> tuple[int, pd.DataFrame]:
    """Joueurs a trier ayant joue au moins minutes_min a ce poste sur la periode.

    Le seuil porte sur le TOTAL du poste (ailier gauche + ailier droit...), pas
    sur chaque position : la ligne de filtre « minutes >= ? » du monitoring
    (where[2]) est donc neutralisee, et la somme testee apres. seuil_le = date
    du match ou le cumul de la periode a franchi le seuil.
    """
    debut, fin = bornes_periode()
    pa = list(params)
    pa[2] = 0
    filtre = " AND ".join(where)
    if exclus:
        filtre += f" AND playerId NOT IN ({','.join('?' * len(exclus))})"
        pa += exclus
    sql = f"""WITH s AS (
            SELECT playerId, min(date) FILTER (WHERE cumul >= ?) AS seuil_le,
                   count(DISTINCT matchId) AS matchs_poste
            FROM (SELECT playerId, matchId, date,
                         sum(minutes) OVER (PARTITION BY playerId ORDER BY date, matchId
                                            ROWS UNBOUNDED PRECEDING) AS cumul
                  FROM mon.mon_match WHERE archetype = ? AND date >= ? AND date <= ?) c
            GROUP BY playerId),
        m0 AS (SELECT {MON_CHAMPS}, sum(m.minutes) OVER (PARTITION BY m.playerId) AS minutes_poste,
                      row_number() OVER (PARTITION BY m.playerId ORDER BY m.minutes DESC) AS _rn
               FROM (SELECT * FROM mon.mon_joueur WHERE {filtre}) m {MON_JOINTURE})
        SELECT m0.*, s.seuil_le, s.matchs_poste FROM m0 LEFT JOIN s USING (playerId)
        WHERE _rn = 1 AND minutes_poste >= ?"""
    pa = [minutes_min, archetype, debut, fin] + pa + [minutes_min]
    n = int(requete(f"SELECT count(*) AS n FROM ({sql}) t", tuple(pa)).iloc[0]["n"])
    res = requete(f"SELECT * FROM ({sql}) t ORDER BY {ordre}, score DESC NULLS LAST, playerId "
                  f"LIMIT {int(limite)} OFFSET {int(decalage)}", tuple(pa))
    return n, res


# 25/11/2026 (Alex) : repere ❗ dans le classement « Scouting saison » pour les joueurs de
# l'onglet Alertes. UNIQUEMENT l'alerte d'entree : franchir 400 minutes a ce poste sur la
# periode par defaut du monitoring (30 jours), sans etre deja classe. Une autre alerte
# (progression...) ajoutee plus tard aura son propre repere.
MINUTES_ALERTE = 400


@st.cache_data(ttl=DUREE_CACHE, max_entries=300, show_spinner=False)
def _alerte_400_mon(arch: str, periode_j: int, seuil: int) -> frozenset:
    # 27/11/2026 (Alex) : sens corrige. Ce n'est PAS « 400 min joues dans les 30 jours » mais
    # « le TOTAL de la saison a ce poste a franchi 400 min au cours des 30 derniers jours » :
    # total saison >= 400 ET total avant la periode (total - minutes de la periode) < 400.
    # Total saison = minutes_jouees de sa ligne la plus recente a ce poste (v_joueurs) ; minutes
    # de la periode = mon_match du meme club-saison (iterationId) depuis la derniere date - N jours.
    r = requete(f"""WITH sai AS (
            SELECT playerId, iterationId, minutes_jouees AS total FROM v_joueurs WHERE archetype = ?
            QUALIFY row_number() OVER (PARTITION BY playerId ORDER BY {FIN_SAISON_SQL} DESC,
                                       minutes_jouees DESC) = 1),
        per AS (
            SELECT playerId, iterationId, sum(minutes) AS recentes FROM mon.mon_match
            WHERE archetype = ? AND date > (SELECT max(date) FROM mon.mon_match) - to_days(?)
            GROUP BY playerId, iterationId)
        SELECT sai.playerId FROM sai JOIN per USING (playerId, iterationId)
        WHERE sai.total >= ? AND sai.total - per.recentes < ?""",
                (arch, arch, int(periode_j), seuil, seuil))
    return frozenset(int(x) for x in r["playerId"])


def ids_alerte_400(arch: str) -> set:
    """Joueurs de l'onglet Alertes a reglages par defaut (meme somme des positions du poste)."""
    if MON is None:
        return set()
    ids = _alerte_400_mon(arch, int(MON["periode_defaut"]), MINUTES_ALERTE)
    if not ids:
        return set()
    return set(ids) - set(tri_ids_classes(arch, st.session_state.get("tri_tous_alerte", True)))


def ligne_alerte(player_id: int):
    """Ligne du monitoring d'un joueur sur la periode (fiche complete ouverte depuis les Alertes)."""
    if MON is None:
        return None
    r = requete(f"""SELECT {MON_CHAMPS} FROM mon.mon_joueur m {MON_JOINTURE}
        WHERE m.playerId=? AND m.archetype=? AND m.periode_jours=? ORDER BY m.minutes DESC LIMIT 1""",
                (player_id, archetype, periode))
    return None if r.empty else r.iloc[0]


def tri_enrichir(player_ids: tuple, arch: str) -> pd.DataFrame:
    """Valeurs actuelles des joueurs d'une liste : leur ligne a ce poste (la plus
    recente, puis la fiche choisie, puis la meilleure), a defaut leur ligne la plus recente ailleurs."""
    if not player_ids:
        return pd.DataFrame()
    # 26/11/2026 (Alex, cas Filip Jørgensen) : la saison la plus recente prime sur le poste.
    # Avant, une vieille ligne au poste (TEN 2024, 535 min) battait la saison en cours a un
    # autre poste (EIGHT 2026). A saison egale, la ligne au poste reste preferee ; sinon la
    # colonne « Poste évalué » indique le poste ou Impect l'evalue.
    # 26/11/2026 (cas Brage Tobiassen, SIX = EIGHT a minutes egales) : sans ligne au poste,
    # on prend le poste le plus proche de la liste (TEN -> EIGHT avant SIX, etc.).
    proches = POSTES_PROCHES.get(arch, [arch])
    rang = "CASE archetype " + " ".join(f"WHEN '{a}' THEN {i}" for i, a in enumerate(proches)) + " ELSE 99 END"
    # 23/12/2026 (Alex, cas Odefalk : « 10 seul » 702 min 39,6 choisie au lieu de « 10 + 9 » 481 min 80,0) :
    # a saison et poste egaux, la fiche memorisee a l'envoi depuis la fiche complete, sinon le MEILLEUR
    # score (et non plus le plus de minutes). Toutes les fiches ont deja passe le seuil de minutes.
    # Fiche memorisee : position + poste evalue (vide = celui de la liste) ; elle passe avant l'ordre des
    # postes proches (Slimani : fiche 10 + 9 notee TEN, montree dans la liste WG a la demande d'Alex).
    fiches = {int(p): (f, a or arch) for p, f, a in sql_listes(
        f"SELECT playerId, fiche_position, fiche_archetype FROM tri_listes WHERE archetype=? "
        f"AND fiche_position IS NOT NULL AND playerId IN ({','.join('?' * len(player_ids))})",
        [arch, *[int(p) for p in player_ids]])
        if f and re.fullmatch(r"[A-Z_]+", f) and re.fullmatch(r"[A-Z]+", a or arch)}
    choisie = ("CASE WHEN " + " OR ".join(
        f"(playerId = {p} AND position = '{f}' AND archetype = '{a}')" for p, (f, a) in fiches.items())
        + " THEN 0 ELSE 1 END, " if fiches else "")
    # 24/12/2026 (Alex, cas Ikanga) : la fiche speciale du poste de la liste passe avant toutes les autres.
    speciale = f"CASE WHEN starts_with(position, 'SPECIALE_') AND archetype = '{arch}' THEN 0 ELSE 1 END, "
    return requete(f"""SELECT {CHAMPS} FROM v_joueurs WHERE playerId IN ({','.join('?' * len(player_ids))})
        QUALIFY row_number() OVER (PARTITION BY playerId ORDER BY {FIN_SAISON_SQL} DESC,
                                   {speciale}{choisie}{rang}, score DESC NULLS LAST, minutes_jouees DESC) = 1""",
                   tuple(int(p) for p in player_ids))


# Ordre de proximite des postes, pour choisir le profil d'un joueur sans ligne au poste de la liste.
POSTES_PROCHES = {"GK": ["GK"], "CB": ["CB", "FB", "SIX"], "FB": ["FB", "WG", "CB"],
                  "WG": ["WG", "TEN", "FB", "NINE"], "SIX": ["SIX", "EIGHT", "CB"],
                  "EIGHT": ["EIGHT", "SIX", "TEN"], "TEN": ["TEN", "EIGHT", "WG", "NINE", "SIX"],
                  "NINE": ["NINE", "TEN", "WG"]}


# ------------------------------------------------------------ fiche resume
def _couleur_percentile(p) -> str:
    """Rouge (0) -> ambre (50) -> vert (100)."""
    if p is None or pd.isna(p):
        return "#BBBBBB"
    p = max(0.0, min(100.0, float(p))) / 100
    a, b, c = (192, 57, 43), (226, 163, 54), (30, 132, 73)
    x, y, k = (a, b, p / 0.5) if p < 0.5 else (b, c, (p - 0.5) / 0.5)
    return "#%02X%02X%02X" % tuple(round(x[i] + (y[i] - x[i]) * k) for i in range(3))


def _graphe_piliers_compact(cle: tuple, arch: str, ctx=None) -> go.Figure | None:
    piliers = requete("""SELECT pilier, percentile, poids FROM fait_pilier
        WHERE playerId=? AND squadId=? AND iterationId=? AND position=? AND archetype=?
        ORDER BY poids DESC""", cle)
    if piliers.empty:
        return None
    piliers = ajuster_piliers(piliers, tuple(cle))          # 06/12/2026 : ajustes au niveau du club
    noms = noms_piliers_feu(piliers["pilier"], arch, ctx)
    fig = go.Figure(go.Bar(
        x=piliers["percentile"], y=noms, orientation="h",
        marker_color=[_couleur_percentile(v) for v in piliers["percentile"]],
        text=[n_(v, "{:.0f}") for v in piliers["percentile"]], textposition="outside", cliponaxis=False,
        customdata=piliers["poids"] * 100,
        hovertemplate="%{y} : percentile %{x:.0f} · poids %{customdata:.0f} %<extra></extra>"))
    fig.add_vline(x=50, line_dash="dot", line_color="#999")
    fig.update_layout(height=max(210, 24 * len(piliers) + 44), margin=dict(l=0, r=26, t=28, b=0),
                      xaxis=dict(range=[0, 108], showgrid=False, title=None, tickvals=[0, 25, 50, 75, 100]),
                      yaxis=dict(autorange="reversed", title=None), showlegend=False,
                      title=dict(text="Piliers · percentile du poste", font=dict(size=13)))
    if ctx is not None:
        lignes_cliquables(fig, noms)
    return fig


def _profils_top(cle: tuple) -> str:
    """Les deux profils RCSC les plus proches, avec leur correspondance (0-100)."""
    try:
        p = requete("""SELECT d.nom, p.correspondance AS c FROM fait_profil p JOIN dim_profil d USING (profil_id)
            WHERE p.playerId=? AND p.squadId=? AND p.iterationId=? AND p.position=? AND p.archetype=?
              AND p.correspondance IS NOT NULL
            ORDER BY p.correspondance DESC LIMIT 2""", cle)
    except duckdb.Error:
        return ""
    return " · ".join(f"{tr(r.nom)} ({r.c:.0f})" for r in p.itertuples())


def _ligne_transferroom(player_id) -> str | None:
    fiche = transferroom("fiche")
    if fiche is None:
        return None
    t = fiche[fiche["playerId"] == int(player_id)]
    if t.empty:
        return None
    t = t.iloc[0]
    morceaux = [f"valeur estimée {_eur(t.get('xTV'))}"]
    if pd.notna(t.get("EstimatedSalary_max")):
        morceaux.append(f"salaire estimé jusqu'à {_eur(t.get('EstimatedSalary_max'))} par an")
    return "**TransferRoom** : " + " · ".join(morceaux)


def _forme_recente(player_id: int, arch: str) -> str | None:
    """Forme sur la periode par defaut du monitoring (30 jours), si le joueur y est."""
    if MON is None:
        return None
    p = int(MON["periode_defaut"])
    r = requete("""SELECT score, minutes, n_matchs FROM mon.mon_joueur
        WHERE playerId=? AND archetype=? AND periode_jours=? ORDER BY minutes DESC LIMIT 1""",
                (int(player_id), arch, p))
    if r.empty:
        return None
    r = r.iloc[0]
    return (f"**Forme sur {p} jours** : score {n_(r.score)} en {int(r.n_matchs)} match"
            f"{'s' if r.n_matchs > 1 else ''} ({int(r.minutes)} min)")


def _ligne_periode(m) -> str:
    seuil = pd.to_datetime(m.get("seuil_le"), errors="coerce")
    return (f"**{periode} derniers jours** : {int(m.minutes_poste)} min à ce poste en "
            f"{int(m.matchs_poste) if pd.notna(m.matchs_poste) else int(m.matchs)} matchs · "
            f"score période **{n_(m.score)}** (performance {n_(m.performance)})"
            + (f" · seuil de {minutes_min} min franchi le {seuil:%d/%m}" if pd.notna(seuil) else ""))


def _tri_ouvrir(j) -> None:
    """Fiche complete : meme lien ?fiche= que partout ; le bouton retour ramene au tri."""
    ouvrir_fiche(j.playerId, j.squadId, j.iterationId, j.position, j.archetype_courant)


def _bouton_copier(texte: str) -> None:
    """Petit bouton 📋 qui copie `texte` dans le presse-papiers (iframe de composant :
    st.button ne peut pas ecrire dans le presse-papiers du navigateur). API Clipboard,
    repli execCommand('copy') si le navigateur la refuse dans l'iframe."""
    import html as _html
    import streamlit.components.v1 as components
    t = json.dumps(texte)
    aide = _html.escape(tr("Copier le nom"), quote=True)
    components.html(f"""
<button id="b" title="{aide}" style="border:1px solid #d0d0d0;background:#fff;border-radius:6px;
 cursor:pointer;font-size:15px;line-height:1;padding:5px 7px;margin:0;">📋</button>
<script>
const b = document.getElementById('b'), t = {t};
function ok() {{ b.textContent = '✓'; setTimeout(() => b.textContent = '📋', 1200); }}
function repli() {{
  const z = document.createElement('textarea'); z.value = t; document.body.appendChild(z);
  z.select(); try {{ document.execCommand('copy'); ok(); }} catch (e) {{}} z.remove();
}}
b.onclick = () => (navigator.clipboard ? navigator.clipboard.writeText(t).then(ok, repli) : repli());
</script>""", height=36, width=40)


def _pc(v) -> str:
    """Percentile ou score 0-100 colore : vert >= 70, rouge <= 30, « – » si absent."""
    # Les percentiles de pression valent -1 quand le joueur n'est pas dans l'etude (pas de donnee).
    if v is None or pd.isna(v) or float(v) < 0:
        return "–"
    t = f"{float(v):.0f}"
    return f":green[**{t}**]" if v >= 70 else (f":red[**{t}**]" if v <= 30 else f"**{t}**")


def _lignes_compactes(j, cle: tuple) -> list[str]:
    """Une ligne chacun : jeu sous pression, CPA, pivot aerien (9), gros matchs.
    Lectures de la fiche complete, resumees ; chiffres = percentiles ou scores 0-100."""
    arch = cle[4]
    try:
        x = requete("""SELECT pct_part_prog_fp, pct_reussite_fp_vs_attendu_100, pct_bypassed_vs_attendu_p90,
                adv_ecart_haut
            FROM v_joueurs WHERE playerId=? AND squadId=? AND iterationId=? AND position=? AND archetype=?""", cle)
    except duckdb.Error:
        x = pd.DataFrame()
    x = x.iloc[0] if not x.empty else None
    lignes = []
    # Jeu sous pression (Etude_Pression_Passes) : percentiles du poste, une centaine de championnats.
    if x is not None and arch != "GK" and any(pd.notna(x[c]) and x[c] >= 0 for c in
                                              ("pct_part_prog_fp", "pct_reussite_fp_vs_attendu_100",
                                               "pct_bypassed_vs_attendu_p90")):
        lignes.append(f"**Sous pression** : progresse {_pc(x.pct_part_prog_fp)} · résiste "
                      f"{_pc(x.pct_reussite_fp_vs_attendu_100)} · élimine {_pc(x.pct_bypassed_vs_attendu_p90)}")
    # Piliers CPA (indicatifs, hors score) : score vide quand la fiabilite du pilier est faible.
    if arch != "GK" and "cpa_centreur_score" in j.index:
        cpa = [(lab, j.get(c + "_pct")) for lab, c in (("centreur", "cpa_centreur_score"),
                                              ("receveur aérien", "cpa_receveur_score"),
                                              ("coup franc direct", "cpa_cfd_score"))]
        if any(pd.notna(v) for _, v in cpa):
            lignes.append(f"**CPA** : centreur {_pc(cpa[0][1])} · receveur aérien {_pc(cpa[1][1])} · "
                          f"coup franc direct {_pc(cpa[2][1])}")
        else:
            lignes.append("**CPA** : trop peu d'actions pour une lecture fiable")
    # Pivot aerien (avant-centres seulement), score en beta.
    if arch == "NINE" and "pivot_score" in j.index and pd.notna(j.get("pivot_score")):
        lignes.append(f"**Pivot aérien** : {_pc(j.get('pivot_score_pct'))} · fiabilité "
                      f"{tr(str(j.get('pivot_fiabilite_classe') or '–'))}")
    # Gros matchs : meme regle que verdict_adversaire (neutre sauf ecart net, 28/12/2026).
    if x is not None:
        e = x.adv_ecart_haut
        if pd.isna(e):
            lignes.append("**Gros matchs** : :gray[pas assez de matchs contre le top pour comparer]")
        else:
            sens = sens_gros_matchs(cle, e, lignes_joueur("fait_adversaire", cle, "ordre"))
            if sens == "neutre":
                lignes.append("**Gros matchs** : **= neutre**")
            else:
                v = tr(":green[**⬆ meilleur**]" if sens == "eleve" else ":orange[**⬇ moins bon**]")
                lignes.append(f"**Gros matchs** : {v} contre le top du championnat, cette saison ({e:+.0f} pts)")
    if _reg := texte_regularite(cle):       # 26/12/2026 (Alex)
        lignes.append(f"**{tr('Régularité')}** : {_reg}")
    return lignes


def _heatmap_compacte(j, cle_widget: str) -> None:
    """Carte des zones d'action de la saison, en petit (actions par defaut, sans CPA)."""
    if not HEATMAP_FICHIERS:
        return
    h = heatmap_joueur(int(j.playerId), int(j.squadId), int(j.iterationId), j.position)
    if h is None:
        st.caption("Pas de carte des zones d'action pour cette saison.")
        return
    g = sum(h[c] for c in (HEATMAP_MODES[HEATMAP_DEFAUT] if h["complet"] else ("off",)))
    if int(g.sum()) == 0:
        st.caption("Pas de carte des zones d'action pour cette saison.")
        return
    fig = graphe_heatmap(g)
    fig.layout.annotations = ()          # la legende « sens de l'attaque » est dans le titre
    fig.update_layout(height=210, margin=dict(l=0, r=0, t=26, b=0),
                      title=dict(text="Zones d'action · saison  ⟶", font=dict(size=13)))
    st.plotly_chart(fig, width="stretch", key=f"tri_hm_{cle_widget}", config={"displayModeBar": False})


def _case_progression(j) -> str:
    """12/12/2026 (Alex) : case « Progression » de l'en-tete de la fiche resume, pour tous les postes.
    Memes paliers que verdict_forme : nette hausse = fleche verte, plutot en hausse (P80+) = vert clair,
    plutot en baisse (P20-) = orange, nette baisse = fleche rouge, stable = chiffre gris sans fleche."""
    import html
    c, p = j.get("progression"), j.get("progression_pct")
    nette = _vrai(j.get("progression_nette"))
    if pd.isna(c):
        fleche, coul, val = "", "#9E9E9E", "—"
        aide = tr("Évolution non mesurable : pas assez de minutes récentes et antérieures.")
    else:
        val = f"{c:+.1f}"
        if nette:
            fleche, coul, verdict = ("▲", "#1B7F3B", "En nette hausse") if c > 0 else ("▼", "#C62828", "En nette baisse")
        elif pd.notna(p) and p >= 80 and c > 0:
            fleche, coul, verdict = "▲", "#7CB342", "Plutôt en hausse"
        elif pd.notna(p) and p <= 20 and c < 0:
            fleche, coul, verdict = "▼", "#EF8A17", "Plutôt en baisse"
        else:
            fleche, coul, verdict = "", "#757575", "Stable"
        aide = (f"{tr(verdict)} : " + tr("progression estimée sur les derniers matchs, en points de performance.")
                + (f" P{p:.0f}" if pd.notna(p) else ""))
    # 26/12/2026 (Alex) : fiabilite selon les minutes, et ecart avec la saison passee au meme poste
    sous = ""
    if pd.notna(c) and (_fb := fiabilite_progression(j.get("prog_fiab"))):
        sous += f'<div class="tri-prog-sub">{_fb}</div>'
    if pd.notna(j.get("prog_saison")):
        v = float(j.prog_saison)
        coul_s = "#1B7F3B" if v >= 5 else "#C62828" if v <= -5 else "#757575"
        sous += (f'<div class="tri-prog-sub">vs {html.escape(str(j.saison_passee))} '
                 f'<b style="color:{coul_s}">{v:+.1f}</b></div>')
        aide += " " + tr("vs saison passée : performance au même poste, niveau du club et âge pris en compte.")
    fl = f'<span class="tri-prog-fl">{fleche}</span>' if fleche else ""
    return (f'<div class="tri-prog" title="{html.escape(aide)}"><div class="tri-prog-val" style="color:{coul}">'
            f'{fl}{val}</div><div class="tri-prog-lab">{tr("Progression")}</div>{sous}</div>')


@st.cache_data(ttl=3600, show_spinner=False)
def _refs_niveau() -> tuple[float, float, tuple]:
    """Ratings de reference : club du RSC Charleroi (squadId 374), moyenne de la JPL et rating de chaque club JPL
    (13/12/2026 : plage reelle de la JPL sur la regle), saison RCSC la plus recente."""
    r = requete(f"""SELECT avg(club_rating) AS c, avg(competition_avg_rating) AS l FROM v_joueurs
        WHERE squadId=374 AND {FIN_SAISON_SQL} = (SELECT max({FIN_SAISON_SQL}) FROM v_joueurs WHERE squadId=374)""")
    t = requete(f"""SELECT squadId, avg(club_rating) AS r FROM v_joueurs
        WHERE competition ILIKE 'Jupiler Pro League%' AND club_rating IS NOT NULL
          AND {FIN_SAISON_SQL} = (SELECT max({FIN_SAISON_SQL}) FROM v_joueurs WHERE squadId=374)
        GROUP BY squadId""")
    return float(r["c"].iloc[0]), float(r["l"].iloc[0]), tuple(sorted(t["r"].astype(float)))


def _case_niveau(j) -> str:
    """12/12/2026 (Alex) : case « Niveau club · ligue » de la fiche resume. Regle a echelle FIXE (rating Impect
    x100, de 30 a 100) pour que l'oeil compare d'une fiche a l'autre : trait noir = Charleroi, bande grise = plage
    de la JPL (du dernier au 1er club, un tiret par club ; 13/12/2026, avant : Charleroi ±5, lu a tort comme la
    plage JPL) + rang JPL equivalent. Point plein = club du joueur, couleur selon l'ecart a Charleroi ;
    anneau = son championnat, couleur selon l'ecart a la moyenne JPL. Vert = plus haut, gris = proche (±5),
    orange = un peu plus bas (5 a 15), rouge = nettement plus bas. Le niveau n'est pas la qualite du joueur :
    il dit si ses chiffres ont ete obtenus plus haut ou plus bas que chez nous (le Score l'integre deja)."""
    import html
    rc, rl, jpl = _refs_niveau()
    c, l = j.get("rating_club"), j.get("rating_ligue")
    LO, HI, W, H = 0.30, 1.0, 200, 40

    def x(v):
        return 7 + (min(max(v, LO), HI) - LO) / (HI - LO) * (W - 14)

    def ton(v, ref):
        if pd.isna(v):
            return "#9E9E9E", ""
        d = 100 * (v - ref)
        if abs(d) <= 5:
            return "#424242", "≈"
        if d > 0:
            return "#1B7F3B", f"▲{d:.0f}"
        return ("#EF8A17" if d >= -15 else "#C62828"), f"▼{-d:.0f}"   # memes couleurs que la case Progression

    cc, tc = ton(c, rc)
    cl, tl = ton(l, rl)
    svg = [f'<svg viewBox="0 0 {W} {H}" width="100%">']
    if jpl:
        a, b = x(jpl[0]), x(jpl[-1])
        svg.append(f'<rect x="{a:.1f}" y="14" width="{b - a:.1f}" height="12" fill="#E6E6E6"/>')
    svg.append(f'<line x1="7" y1="20" x2="{W - 7}" y2="20" stroke="#BDBDBD" stroke-width="1.5"/>')
    for v in jpl:   # un tiret par club JPL
        svg.append(f'<line x1="{x(v):.1f}" y1="15" x2="{x(v):.1f}" y2="25" stroke="#A8A8A8" stroke-width="1"/>')
    if jpl:
        svg.append(f'<text x="{(a + b) / 2:.1f}" y="38" font-size="8" fill="#8A8A8A" text-anchor="middle">'
                   f'{html.escape(tr("JPL : du dernier au 1er"))}</text>')
    svg += [f'<line x1="{x(rc):.1f}" y1="11" x2="{x(rc):.1f}" y2="29" stroke="#111" stroke-width="2"/>',
           f'<text x="{x(rc):.1f}" y="8.5" font-size="8.5" font-weight="700" fill="#111" text-anchor="middle">RCSC</text>']
    if pd.notna(l):
        svg.append(f'<circle cx="{x(l):.1f}" cy="20" r="5.5" fill="#fff" stroke="{cl}" stroke-width="2.2"/>')
    if pd.notna(c):
        svg.append(f'<circle cx="{x(c):.1f}" cy="20" r="4.6" fill="{cc}" stroke="#fff" stroke-width="1"/>')
    svg.append("</svg>")
    vc = f"{100 * c:.0f}" if pd.notna(c) else "—"
    vl = f"{100 * l:.0f}" if pd.notna(l) else "—"
    rang = ""
    if pd.notna(c) and jpl:   # rang qu'aurait le club en JPL (au rating Impect)
        n = 1 + sum(v > c + 1e-9 for v in jpl)
        rang = f" · {tr('sous la JPL')}" if c < jpl[0] - 1e-9 else f" · {tr('≈ rang JPL')} {n}"
    aide = (f"{tr('Rating Impect du club et rating moyen de son championnat (sur 100).')} "
            f"● {tr('club comparé à Charleroi')} ({100 * rc:.0f}) · ○ {tr('championnat comparé à la moyenne JPL')} "
            f"({100 * rl:.0f}). {tr('Bande grise = plage de la JPL, du dernier au 1er club (un tiret par club) ; rang JPL = place qu’aurait le club en JPL au rating Impect. Vert = plus haut que Charleroi, gris = proche (±5), orange = un peu plus bas (5 à 15), rouge = nettement plus bas.')}")
    return (f'<div class="tri-niv" title="{html.escape(aide)}"><div class="tri-niv-lab">{tr("Niveau club · ligue")}</div>'
            + "".join(svg)
            + f'<div class="tri-niv-val"><span style="color:{cc}">● {tr("Club")} {vc} {tc}{rang}</span>'
              f'<span style="color:{cl}">○ {tr("Ligue")} {vl} {tl}</span></div></div>')


@st.cache_resource(show_spinner=False)
def _styles() -> tuple[dict, dict]:
    """22/12/2026 (Style_Equipes/) : {iterationId: ligne championnat}, {(iterationId, squadId): ligne equipe}."""
    fl, fe = _DATA / "style_championnats.parquet", _DATA / "style_equipes.parquet"
    if not (fl.exists() and fe.exists()):
        return {}, {}
    L = pd.read_parquet(fl)
    E = pd.read_parquet(fe)
    return ({int(r.iterationId): r for r in L.itertuples()},
            {(int(r.iterationId), int(r.squadId)): r for r in E.itertuples()})


@st.cache_resource(show_spinner=False)
def _similarite() -> dict:
    """23/12/2026 (Style_Equipes/07) : {(iterationId, squadId): ligne} similarite de style a Charleroi."""
    f = _DATA / "style_similarite.parquet"
    if not f.exists():
        return {}
    return {(int(r.iterationId), int(r.squadId)): r for r in pd.read_parquet(f).itertuples()}


# 23/12/2026 (Alex) : definition de chaque etiquette de style d'equipe, au survol de l'etiquette
DEF_STYLE_EQUIPE = {
    "Domination : possession + pressing haut": "garde le ballon et le reprend haut, juste après la perte",
    "Possession, repli à la perte": "garde le ballon mais se replie plutôt que de presser à la perte",
    "Possession": "plus de ballon et de passes que la moyenne de sa ligue",
    "Pressing haut et transitions": "laisse le ballon, presse haut et attaque vite après la récupération",
    "Bloc bas, laisse le ballon": "laisse le ballon et attend bas, presse peu",
    "Laisse le ballon": "moins de ballon que la moyenne de sa ligue",
    "Pressing haut": "presse la relance adverse plus haut et plus souvent que sa ligue",
    "Bloc médian-bas": "presse peu la relance, défend plutôt en bloc",
    "Jeu direct, duels et seconds ballons": "ballons longs, beaucoup de duels aériens et de seconds ballons",
    "Jeu direct": "plus de ballons longs, gardien qui relance long",
    "Construction courte": "relance courte depuis le gardien et la défense, peu de ballons longs",
    "Vertical": "joue vers l'avant plus que ne le laisserait attendre sa possession",
    "Circulation patiente": "plus de passes en retrait et latérales que ne le laisserait attendre sa possession",
    "Transitions rapides": "une grosse part de sa progression et de ses occasions juste après la récupération",
    "Côtés et centres": "progresse par les couloirs, beaucoup de centres",
    "Jeu intérieur": "progresse par l'axe et les demi-espaces",
    "Porteurs / 1c1": "progresse beaucoup par le dribble",
    "Contre-pressing": "presse fort et vite juste après la perte",
    "Jeu aérien": "beaucoup de duels aériens et de seconds ballons"
}


def _case_style(j) -> str:
    """22/12/2026 (Alex) : systeme le plus utilise + style de l'equipe (vs sa ligue, ajuste adversaire)
    + contexte du championnat (vs tous les championnats), en quelques mots. Detail au survol."""
    try:
        L, E = _styles()
        lg = L.get(int(j.iterationId))
        eq = E.get((int(j.iterationId), int(j.squadId)))
    except Exception:
        return ""
    if lg is None and eq is None:
        return ""
    esc = html.escape
    h, aide = [], []
    if eq is not None:
        sys_ = ""
        if isinstance(eq.systeme, str):
            sys_ = f'<b>{esc(eq.systeme)}</b> <span class="tri-style-m">{eq.systeme_part:.0%}</span>'
            if isinstance(eq.systeme_2, str) and (eq.systeme_2_part or 0) >= 0.2:
                sys_ += f' <span class="tri-style-m">· {esc(eq.systeme_2)} {eq.systeme_2_part:.0%}</span>'
            if isinstance(eq.systeme_recent, str):
                sys_ += f' <span class="tri-style-m">· {tr("récemment")} {esc(eq.systeme_recent)}</span>'
        tags = [t for t in str(eq.style or "").split(" · ") if t]
        chips = "".join(f'<span class="tri-style-tag" title="{esc(tr(DEF_STYLE_EQUIPE.get(t, t)))}">{esc(tr(t))}</span>'
                        for t in tags) or \
            f'<span class="tri-style-m">{tr("Style proche de la moyenne de la ligue")}</span>'
        # 23/12/2026 (Alex) : similarite de style a Charleroi, centile parmi tous les clubs couverts
        sim = ""
        try:
            sr = _similarite().get((int(j.iterationId), int(j.squadId)))
        except Exception:
            sr = None
        if sr is not None:
            if pd.isna(sr.sim_charleroi):
                sim = (f'<span class="tri-style-sim"><span class="tri-style-m">{tr("Similarité Charleroi")}</span> '
                       f'<b>{tr("référence")}</b></span>')
            else:
                p = float(sr.sim_charleroi)
                titre = (tr("Style de jeu de l'équipe comparé à Charleroi (35 indicateurs Impect, niveau à 15 %) : "
                            "plus proche que {p} % des clubs couverts.").replace("{p}", f"{p:.0f}")
                         + (f"\n{tr('Proche sur')} : {sr.proche_charleroi}" if sr.proche_charleroi else "")
                         + (f"\n{tr('Différent sur')} : {sr.differe_charleroi}" if sr.differe_charleroi else "")
                         + (f"\n{tr('Quasi indiscernable de Charleroi avec ce nombre de matchs.')}"
                            if sr.bruit_relatif <= 1.2 else ""))
                sim = (f'<span class="tri-style-sim" title="{esc(titre)}"><span class="tri-style-m">'
                       f'{tr("Similarité Charleroi")}</span> <b style="color:{_couleur_percentile(p)}">P{p:.0f}</b></span>')
        # 23/12/2026 (Alex) : similarite a droite de la formation, sur la meme ligne
        h.append(f'<div class="tri-niv-lab">{tr("Système · style")}</div><div class="tri-style-sys"><span>{sys_}</span>{sim}</div>'
                 f'<div>{chips}</div>')
        if eq.base_style == "entraineur actuel":
            aide.append(tr("Style de l'équipe calculé sous l'entraîneur actuel") +
                        (f" ({eq.entraineur})" if isinstance(eq.entraineur, str) else ""))
    if lg is not None:
        lect = json.loads(lg.lectures)
        # 23/12/2026 (Alex) : chaque lecture du championnat expliquee (survol de l'etiquette + depliant visible)
        txt = "".join(f'<span class="tri-style-tag tri-style-tagl" title="{esc(tr(d["lecture"]))}">'
                      f'{esc(tr(d["etiquette"]))}</span>' for d in lect) or \
            f'<span class="tri-style-m">{esc(tr("Championnat proche de la moyenne"))}</span>'
        det = "".join(f'<li><b>{esc(tr(d["etiquette"]))}</b> : {esc(tr(d["lecture"]))}.'
                      f'<br><i>{tr("Scouting")} : {esc(tr(d["scouting"]))}.</i></li>' for d in lect)
        h.append(f'<div class="tri-niv-lab tri-style-lab2">{tr("Contexte championnat")}</div>'
                 f'<div class="tri-style-lig">{txt}</div>'
                 + (f'<details class="tri-style-det"><summary>{tr("Que signifient ces lectures ?")}</summary>'
                    f'<ul>{det}</ul></details>' if det else ""))
    aide.append(tr("Équipe comparée à sa ligue, ajustée à la force des adversaires ; championnat comparé à tous les "
                   "championnats couverts."))
    return f'<div class="tri-style" title="{esc(chr(10).join(aide))}">{"".join(h)}</div>'


# ============================================================================
# POURQUOI CE SCORE · COTE SUR 3 SAISONS · APERCU A COTE (26/12/2026, Alex)
# ============================================================================
_CSS_POURQUOI = """<style>
.pq{border:1px solid var(--trait);border-radius:6px;background:#fff;padding:.9rem 1.1rem 1rem;}
.pq-t{font-weight:650;font-size:.98rem;margin:0 0 .15rem;}
.pq-s{color:var(--encre-3);font-size:.78rem;margin:0 0 .7rem;}
.pq-ch{display:flex;flex-wrap:wrap;align-items:stretch;gap:.4rem;margin:.1rem 0 .85rem;}
.pq-e{flex:1 1 auto;min-width:86px;border:1px solid var(--trait);border-radius:5px;padding:.35rem .55rem;}
.pq-e b{display:block;font-family:var(--mono);font-size:1.08rem;line-height:1.25;}
.pq-e span{font-size:.7rem;color:var(--encre-3);}
.pq-e.fin{background:var(--encre);border-color:var(--encre);} .pq-e.fin b,.pq-e.fin span{color:#fff;}
.pq-l{display:grid;grid-template-columns:minmax(168px,1fr) 2.6fr 46px;align-items:center;gap:.55rem;font-size:.8rem;padding:.13rem 0;}
.pq-n{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;} .pq-n i{font-style:normal;color:var(--encre-3);font-size:.7rem;margin-left:.3rem;}
.pq-b{position:relative;height:11px;background:linear-gradient(90deg,transparent calc(50% - .5px),#b9b9b3 0,#b9b9b3 calc(50% + .5px),transparent 0);}
.pq-b div{position:absolute;top:1px;height:9px;border-radius:2px;animation:pq-g .5s cubic-bezier(.2,.7,.2,1) both;}
@keyframes pq-g{from{transform:scaleX(0);}to{transform:scaleX(1);}}
.pq-v{font-family:var(--mono);font-size:.76rem;text-align:right;}
.ct{display:grid;grid-template-columns:auto 1fr;gap:.2rem 1.3rem;align-items:center;border:1px solid var(--trait);border-radius:6px;background:#fff;padding:.8rem 1.1rem;margin:.1rem 0 .7rem;}
.ct-g b{font-family:var(--mono);font-size:1.55rem;line-height:1.1;display:block;} .ct-g span{font-size:.74rem;color:var(--encre-3);}
.ct-s{display:flex;flex-wrap:wrap;gap:.45rem;} .ct-c{border-left:2px solid var(--encre);padding:.05rem .6rem;font-size:.74rem;color:var(--encre-2);} .ct-c b{font-family:var(--mono);font-size:.98rem;color:var(--encre);display:block;}
.st-key-apercu_cote .ct{grid-template-columns:1fr;gap:.6rem;} .st-key-apercu_cote .pq{border:0;padding:0;}
.ct-c.vide{border-color:var(--trait-fort);opacity:.6;}
</style>"""
_ACCENTS_PILIERS = {"recuperation": "récupération", "aerien": "aérien", "defensif": "défensif", "securite": "sécurité",
                    "creation": "création", "arrets": "arrêts", "balle": "de balle", "relances": "relances",
                    "passe": "par la passe", "dribble": "par le dribble"}


def _nom_pilier_lisible(p, arch) -> str:
    if FV is not None and p in FV.NOMS and (p, arch) not in _PILIER_AFFICHE:
        return tr(FV.NOMS[p])
    n_p = " ".join(_ACCENTS_PILIERS.get(m, m) for m in str(tr(nom_pilier(p, arch))).split())
    return n_p[:1].upper() + n_p[1:]


def bloc_pourquoi(j, compact: bool = False) -> None:
    """Le Score decompose : 50 + piliers + excellence/fragilite + niveau + age (somme exacte), et ce que chaque
    pilier ajoute ou enleve par rapport a un joueur moyen du poste."""
    import html as _h
    arch = j.archetype_courant
    p = requete("""SELECT pilier, poids, percentile FROM fait_pilier WHERE playerId=? AND squadId=? AND iterationId=?
        AND position=? AND archetype=? AND percentile IS NOT NULL""",
                (int(j.playerId), int(j.squadId), int(j.iterationId), j.position, arch))
    if p.empty or pd.isna(j.performance) or pd.isna(j.score_v8):
        return
    p["c"] = p.poids / p.poids.sum() * (p.percentile - 50)
    p = p.sort_values("c", ascending=False)
    maxi = max(4.0, float(p.c.abs().max()))
    signe = lambda v: f"{v:+.1f}".replace(".", ",")   # noqa: E731

    def barre(v: float) -> str:
        cote_ = "left:50%;transform-origin:left" if v >= 0 else "right:50%;transform-origin:right"
        return (f"<div class='pq-b'><div style='{cote_};width:{50 * min(abs(v) / maxi, 1):.1f}%;"
                f"background:{'#1a9850' if v >= 0 else '#d73027'}'></div></div>")

    etapes = [("50", "joueur moyen du poste", ""), (signe(float(p.c.sum())), "ses qualités", ""),
              (signe(float(j.excellence) - float(j.fragilite)), "excellence / points faibles", ""),
              (signe(float(j.aj_niveau)), "niveau du club", ""), (signe(float(j.aj_age)), "âge", ""),
              (f"{float(j.score_v8):.1f}".replace(".", ","), "Score", " fin")]
    chaine = "".join(f"<div class='pq-e{c}'><b>{v}</b><span>{_h.escape(tr(lab))}</span></div>" for v, lab, c in etapes)
    lignes = "".join(f"<div class='pq-l'><div class='pq-n'>{_h.escape(_nom_pilier_lisible(r.pilier, arch))}"
                     f"<i>{100 * r.poids / p.poids.sum():.0f} %</i></div>{barre(r.c)}<div class='pq-v'>{signe(r.c)}</div></div>"
                     for r in p.itertuples())
    haut = ", ".join(_nom_pilier_lisible(x, arch) for x in p[p.c > .5].pilier.head(3)) or tr("rien de net")
    bas = ", ".join(_nom_pilier_lisible(x, arch) for x in p[p.c < -.5].pilier.tail(2)[::-1]) or tr("rien de net")
    pied = "" if compact else ("<div class='pq-s' style='margin:.6rem 0 0'>" + tr(
        "Points gagnés ou perdus par rapport à un joueur moyen du poste. Le % est le poids du pilier dans la grille.")
        + "</div>")
    corps = (f"<div class='pq-s'>{tr('Porté par :')} {_h.escape(haut)}. {tr('Freiné par :')} {_h.escape(bas)}.</div>"
             f"<div class='pq-ch'>{chaine}</div>{lignes}{pied}</div>")
    if compact:   # apercu a cote de la liste : toujours visible
        st.markdown(_CSS_POURQUOI + f"<div class='pq'><div class='pq-t'>{tr('Pourquoi ce score ?')}</div>" + corps,
                    unsafe_allow_html=True)
        return
    with st.expander(tr("Pourquoi ce score ?"), icon=":material/help:", expanded=False):   # replie par defaut (Alex, 29/12)
        st.markdown(_CSS_POURQUOI + "<div class='pq' style='border:0;padding:0'>" + corps, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def cotes_saisons(signature: float) -> pd.DataFrame:
    """Cote sur 3 saisons de chaque joueur (cote_saisons.py, chaque nuit). Lecture seule."""
    return pd.read_parquet(COTE_FICHIER).set_index("playerId", drop=False)


def _cotes() -> pd.DataFrame | None:
    return None if COTE_FICHIER is None else cotes_saisons(COTE_FICHIER.stat().st_mtime)


def ajouter_cote(df: pd.DataFrame) -> pd.DataFrame:
    """Colonne cote3 (points de la cote sur 3 saisons) d'un tableau de joueurs."""
    c = _cotes()
    if c is not None and "playerId" in df and "cote3" not in df:
        df["cote3"] = pd.to_numeric(df["playerId"], errors="coerce").map(c["points"])
    return df


def detail_cote(r) -> str:
    """D'ou vient la cote : une ligne par saison, points gagnes ou perdus par rapport a un joueur moyen (1 500).
    points = 1000 + 10 x cote + 1000 x (niveau - 0,5) ; cote = 50,03 + gain x somme(poids x (performance - 50,03))."""
    import html as _h
    if "gain" not in r.index or pd.isna(r.get("gain")):          # fichier d'avant le 26/12 au soir
        return ""
    mu, ref = 50.0254, _refs_niveau()[0]                          # cote_saisons.MU, niveau de Charleroi
    signe = lambda v: f"{v:+,.0f}".replace(",", " ")              # noqa: E731
    ton = lambda v, s: "#1B7F3B" if v > s else "#C62828" if v < -s else "#757575"      # noqa: E731
    lignes, vues, qual, niveau = "", [], 0.0, 0.0
    for i in range(3):
        nom = r[f"saison_{i}"]
        if pd.isna(r[f"perf_{i}"]):
            lignes += f"<tr class='v'><td>{nom}<br><i>{tr('pas évalué')}</i></td><td>—</td><td>—</td><td>—</td><td>—</td></tr>"
            continue
        p_, n_v = r[f"part_{i}"], r[f"niv_{i}"]
        q, n = 10 * r.gain * p_ * (r[f"perf_{i}"] - mu), 1000 * p_ * (n_v - .5)
        qual, niveau = qual + q, niveau + n
        vues.append((q + n, nom))
        club = _h.escape(str(r[f"club_{i}"])) + (f" +{int(r[f'autres_{i}'])}" if r[f"autres_{i}"] > 0 else "")
        minutes = f"{r[f'min_{i}']:,.0f}".replace(",", " ")
        lignes += (f"<tr><td>{nom} · {minutes} min<br>{html_blason(r[f'sq_{i}'])}{club}</td><td>{r[f'perf_{i}']:.0f}</td>"
                   f"<td style='color:{ton(100 * (n_v - ref), 5)}'>{100 * n_v:.0f}</td><td>{100 * p_:.0f} %</td>"
                   f"<td><b style='color:{ton(q + n, 0)}'>{signe(q + n)}</b></td></tr>")
    if len(vues) > 1:
        v, s = max(vues)
        phrase = (tr("Portée surtout par") if v > 0 else tr("La moins pénalisante :")) + f" <b>{s}</b> ({signe(v)} pts). "
    else:
        phrase = tr("Une seule saison cotée.") + " "
    pts = f"{int(r.points):,}".replace(",", " ")
    return (f"<div class='cd-p'>{phrase}</div><table class='cd'><tr><th>{tr('Saison')}</th><th>{tr('Perf.')}</th>"
            f"<th>{tr('Niv. club')}</th><th>{tr('Poids')}</th><th>{tr('Points')}</th></tr>{lignes}</table>"
            f"<div class='cd-p'>1 500 ({tr('joueur moyen')}) {signe(qual)} {tr('ses performances')} {signe(niveau)} "
            f"{tr('niveau de ses clubs')} = <b>{pts}</b></div>"
            f"<div class='cd-n'>{tr('Poids : plus la saison est récente et jouée, plus elle compte. Peu de minutes en tout : performances ramenées vers la moyenne. Niveau de Charleroi :')} {100 * ref:.0f}.</div>")


_CSS_DETAIL_COTE = """<style>
.cd-d summary{cursor:pointer;font-size:.88rem;line-height:1.35;} .cd-d summary:hover{text-decoration:underline;}
.cd-d[open]{border-left:2px solid var(--encre);padding:0 0 .3rem .55rem;margin:.1rem 0 .35rem;}
table.cd{width:100%;border-collapse:collapse;font-size:.74rem;margin:.2rem 0;} table.cd td,table.cd th{border:0;border-bottom:1px solid var(--trait);padding:.2rem .25rem;text-align:right;vertical-align:middle;line-height:1.3;}
table.cd th{font-weight:500;color:var(--encre-3);font-size:.68rem;} table.cd td:first-child,table.cd th:first-child{text-align:left;}
table.cd td{font-family:var(--mono);} table.cd td:first-child{font-family:inherit;} table.cd .rcsc-blason{height:.9rem;width:.9rem;margin-right:.25rem;}
table.cd .v{opacity:.55;} .cd-p{font-size:.78rem;line-height:1.35;} .cd-n{font-size:.68rem;color:var(--encre-3);line-height:1.3;margin-top:.15rem;}
</style>"""


def _ligne_cote(j) -> str:
    """Fiche resume : la cote en une ligne, a deplier (HTML) ; le score de saison en plus quand la lecture est la cote."""
    tete = f"<div style='font-size:.88rem'><b>{tr('Score saison')}</b> : {n_(j.get('score_v8'))}</div>" if SC_COTE else ""
    c = _cotes()
    if c is None or int(j.playerId) not in c.index:
        return tete
    r = c.loc[int(j.playerId)]
    pts = f"{int(r.points):,}".replace(",", " ")
    ligne = f"<b>{tr('Cote 3 saisons')}</b> : {pts} pts · {tr('rang mondial')} {int(r.rang_poste)} ({r.archetype})"
    det = detail_cote(r)
    if not det:
        return tete + f"<div style='font-size:.88rem'>{ligne}</div>"
    return _CSS_DETAIL_COTE + tete + f"<details class='cd-d'><summary>{ligne}</summary>{det}</details>"


def bloc_cote(j) -> None:
    c = _cotes()
    if c is None or int(j.playerId) not in c.index:
        return
    r = c.loc[int(j.playerId)]
    cases = ""
    for i in range(3):
        nom = r[f"saison_{i}"]
        if pd.isna(r[f"perf_{i}"]):
            cases += f"<div class='ct-c vide'><b>—</b>{nom}<br>{tr('pas évalué')}</div>"
        else:
            _cl = (f"{html_blason(r[f'sq_{i}'])}{r[f'club_{i}']} · {tr('niveau')} {100 * r[f'niv_{i}']:.0f}<br>"
                   if f"niv_{i}" in r.index and pd.notna(r[f"niv_{i}"]) else "")
            cases += (f"<div class='ct-c'><b>{r[f'perf_{i}']:.0f}</b>{nom} · {r[f'min_{i}']:.0f} min<br>{_cl}"
                      f"{tr('compte pour')} {100 * r[f'part_{i}']:.0f} %</div>")
    pts = f"{int(r.points):,}".replace(",", " ")
    st.markdown(_CSS_POURQUOI + f"<div class='ct'><div class='ct-g'><b>{pts} pts</b><span>{tr('Cote 3 saisons')} · "
                f"{tr('rang mondial')} {int(r.rang_poste)} ({r.archetype})<br>{int(r.rang)} {tr('tous postes')}</span></div>"
                f"<div class='ct-s'>{cases}</div></div>", unsafe_allow_html=True,
                help="Classement mondial façon FIFA : performance et niveau du club sur 3 saisons. À minutes égales, la "
                     "saison en cours compte pour 53 %, la précédente 29 %, celle d'avant 18 % ; une saison courte pèse "
                     "moins. Information à part : n'entre pas dans le Score.")


def vue_cote() -> None:
    """Scouting, « Sur 3 saisons » : classement du poste par la cote, y compris les joueurs qui jouent peu cette saison."""
    c = _cotes()
    s0, s1, s2 = (c[f"saison_{i}"].iloc[0] for i in range(3))
    c1, c2, c3 = st.columns([1.3, 1.3, 1.2], vertical_alignment="bottom")
    absents = c1.toggle("Moins de 400 min cette saison", key="cote_abs")
    mieux = c2.toggle("Meilleurs avant que cette saison", key="cote_mieux",
                      help="Performance des saisons précédentes au moins 8 points au-dessus de cette saison.")
    d = c[c["archetype"] == archetype].reset_index(drop=True)
    n0 = len(d)
    d = d[d["age"].fillna(99) <= age_max]
    if absents:
        d = d[d["perf_0"].isna()]
    if mieux:
        poids = d["part_1"].fillna(0) + d["part_2"].fillna(0)
        avant = (d["perf_1"].fillna(0) * d["part_1"].fillna(0) + d["perf_2"].fillna(0) * d["part_2"].fillna(0)) / poids
        d = d[(avant - d["perf_0"]) >= 8]
    if exclure_top5:
        d = d[~d["top5"].fillna(False).astype(bool)]
    if exclure_mls:
        d = d[d["competition"] != "Major League Soccer"]
    if exclure_non_appr and ligues_non_appreciees():
        d = d[~d["competition"].isin(ligues_non_appreciees())]
    if masquer_exclus and _exclus:
        d = d[~d["playerId"].isin(_exclus)]
    n1 = len(d)
    d = d.sort_values(["points", "playerId"], ascending=[False, True]).head(500).reset_index(drop=True)
    st.caption(tr("{n} joueurs sur {t} cotés au poste. Une saison récente pèse plus qu'une ancienne, une saison pleine plus "
                  "qu'une saison courte. Sans effet sur le Score. Filtres appliqués : âge, top 5, MLS, championnats non "
                  "appréciés, joueurs exclus.").format(n=n1, t=n0))
    tour = st.session_state.get("_cote_tour", 0)
    ev = st.dataframe(
        d, hide_index=True, width="stretch", height=600, key=f"cote_t_{tour}", placeholder="—",
        on_select="rerun", selection_mode="single-row",
        column_order=["rang_poste", "nom", "age", "club", "competition", "points", "perf_0", "perf_1", "perf_2", "min_0", "rang"],
        column_config={
            "rang_poste": st.column_config.NumberColumn("Rang", format="%d", width=56),
            "nom": st.column_config.TextColumn("Nom", width=170),
            "age": st.column_config.NumberColumn("Âge", format="%.0f", width=50),
            "club": st.column_config.TextColumn("Dernier club", width=160),
            "competition": st.column_config.TextColumn("Championnat", width=170),
            "points": st.column_config.ProgressColumn("Points", min_value=900, max_value=2250, format="%d"),
            **{f"perf_{i}": st.column_config.NumberColumn(s, format="%.0f", width=62, help="Performance de la saison (50 = moyenne du poste).")
               for i, s in enumerate((s0, s1, s2))},
            "min_0": st.column_config.NumberColumn(f"Min. {s0}", format="%.0f", width=84),
            "rang": st.column_config.NumberColumn("Tous postes", format="%d", width=90)})
    lignes = ev.selection["rows"] if ev and "rows" in ev.selection else []
    if lignes:      # cle tournante : au retour de la fiche, l'ancienne selection ne la rouvre pas
        r = d.iloc[lignes[0]]
        st.session_state["_cote_tour"] = tour + 1
        ouvrir_fiche(r.playerId, r.squadId, r.iterationId, r.position, r.archetype)


def apercu_a_cote(j) -> None:
    """Volet de droite du Scouting : l'essentiel d'un joueur, et son classement, sans quitter la liste."""
    pid, arch = int(j.playerId), j.archetype_courant
    with st.container(border=True, key="apercu_cote"):
        c1, c2 = st.columns([2.1, 1], vertical_alignment="center")
        c1.markdown(f"### {j.nom}")
        if c2.button("Fiche complète", key=f"apc_f_{pid}", width="stretch", type="primary"):
            _tri_ouvrir(j)
        ligne_lieu(j, f"{j.club} · {j.competition}")
        fin_c = pd.to_datetime(j.get("contrat_fin"), errors="coerce")
        contrat = f"{fin_c:%m/%Y}" if pd.notna(fin_c) else "—"
        st.markdown(f"**{n_(j.age)}** {tr('ans')} · **{n_(j.minutes, '{:.0f}')}** min · {tr('contrat')} **{contrat}** · "
                    f"{tr('percentile')} **{n_(j.percentile, '{:.0f}')}**")
        bloc_pourquoi(j, compact=True)
        bloc_cote(j)
        dans = tri_places(arch)
        dans = dans[pd.to_numeric(dans["playerId"]) == pid] if not dans.empty else dans
        if not dans.empty and dans["categorie"].iloc[0] in TRI_CATEGORIES:
            st.caption(tr("Déjà dans la liste :") + " " + tr(TRI_CATEGORIES[dans["categorie"].iloc[0]][0]))
        codes = list(TRI_CATEGORIES)
        cols = st.columns(3) + st.columns(3)
        for col, code in zip(cols, codes):
            nom, picto, court = TRI_CATEGORIES[code]
            if code in TRI_AVEC_SOUS_LISTES:
                _bouton_sous_listes(col, j, "apc", code, arch)
            elif col.button(f"{picto} {tr(court)}", key=f"apc_b_{code}_{pid}", width="stretch",
                            help=f"Envoyer dans « {tr(nom)} »"):
                tri_classer(arch, pid, code, j.nom, j.club)
                st.session_state["_message_listes"] = f"{j.nom} → {tr(nom)}"
                st.rerun()


def fiche_resume(j, ctx: str, m=None) -> None:
    """Fiche resume d'un joueur, tenant sur un ecran : identite, score, chiffres
    cles, profils, piliers. Un clic sur le nom ouvre la fiche complete.
    m : ligne de la periode du monitoring (Alertes)."""
    # 25/11/2026 (retour d'Alex) : trois cases en tete (score, percentile, performance),
    # cases plus petites, plus de ligne point fort / point faible (les piliers le disent),
    # et en plus, en une ligne chacun : jeu sous pression, CPA, pivot aerien (9), gros
    # matchs ; carte des zones d'action en petit a droite.
    arch = j.archetype_courant
    cle = (int(j.playerId), int(j.squadId), int(j.iterationId), j.position, arch)
    with st.container(border=True, key=f"tri_carte_{ctx}_{cle[0]}"):
        # 12/12/2026 (Alex) : case Progression entre le nom et les trois cases de tete, pour tous les postes.
        # 12/12/2026 (Alex) : cases de tete reduites + 5e case « Niveau club · ligue » (regle vs RCSC et JPL).
        t1, t0, t2, t3, t4, t5 = st.columns([1.75, 0.6, 0.85, 0.85, 0.85, 1.5])
        with t0:
            st.markdown(_case_progression(j), unsafe_allow_html=True)
        with t5:
            st.markdown(_case_niveau(j), unsafe_allow_html=True)
        with t1:
            # 25/11/2026 (Alex) : bouton 📋 colle au nom pour copier « Prenom Nom » d'un clic.
            with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                if st.button(str(j.nom), type="tertiary", key=f"tri_nom_{ctx}_{cle[0]}",
                             help="Ouvrir la fiche complète"):
                    _tri_ouvrir(j)
                _bouton_copier(str(j.nom))
                if (_drap := html_drapeaux(j.playerId, grand=True)):    # 13/12/2026 : nationalites
                    st.markdown(_drap, unsafe_allow_html=True, width="content")
                if not ctx.startswith("cmp"):
                    bouton_comparer(*cle, j.nom, key=f"{ctx}_{_cle_texte(cle)}")
            lieu = f"{j.club} · {j.competition}"
            if pd.notna(j.pays):
                lieu += f" ({j.pays}" + (f", D{int(j.niveau)})" if pd.notna(j.niveau) else ")")
            ligne_lieu(j, f"{lieu} · {j.saison} · {j.poste} · archétype {arch}")   # 13/12/2026 : blason
            if est_speciale(j.position):                       # 24/12/2026 (Alex, cas Ikanga)
                st.markdown(f":material/star: **{lib_speciale(j.position).upper()}**")
        # Les trois cases de tete, un cran plus grandes que les autres (CSS st-key-tri_tete_).
        tete = [(t2, SC_LIB, n_(j.score, SC_PY),
                 f"rang {int(j.rang_mondial)}" if pd.notna(j.rang_mondial) else None, LECTURES[lecture]["aide"]),
                (t3, "Percentile" if SC_COTE else "Percentile saison", n_(j.percentile, "{:.0f}"), "du poste",
                 "Percentile du joueur à ce poste, toutes ligues."),
                (t4, "Performance", n_(j.performance), None,
                 "Performance terrain seule, sans l'ajustement du niveau du club ni de l'âge.")]
        for k, (col, lab, val, dl, aide) in enumerate(tete):
            with col, st.container(key=f"tri_tete_{ctx}_{cle[0]}_{k}"):
                st.metric(lab, val, dl, delta_color="off", help=aide)
        g, mil, d = st.columns([1.2, 1, 0.9], gap="medium")
        with g:
            _fin = pd.to_datetime(j.get("contrat_fin"), errors="coerce")
            # 23/12/2026 (Alex) : titularisations + entrees en jeu aussi sur la fiche resume. Place comptee :
            # « 12 tit. + 2 ent. » remplace « 14 matchs » (la somme = les matchs joues, rappeles dans l'aide).
            _dl_min, _aide_min = f"{n_(j.matchs, '{:.0f}')} matchs", None
            try:
                if (_nt := titularisations_poste(int(j.playerId), int(j.squadId), int(j.iterationId), str(j.position))):
                    _dl_min = f"{_nt.get('T', 0)} tit. + {_nt.get('E', 0)} ent."
                    _aide_min = (f"{n_(j.matchs, '{:.0f}')} matchs. Titulaire {_nt.get('T', 0)} fois, entré en jeu "
                                 f"{_nt.get('E', 0)} fois (matchs joués à ce poste cette saison).")
            except Exception:
                pass
            l1 = [("Âge", n_(j.age), None), ("Minutes", n_(j.minutes, "{:.0f}"), _dl_min, _aide_min),
                  ("Fin de contrat", (f"{_fin:%m/%Y}" if pd.notna(_fin) else "—")
                   + (" ✎" if contrat_manuel_info(j.playerId) else ""), None)]   # ✎ = corrigee a la main
            l2 = [("Pied", pied_texte(j.pied_fort) + (" ✎" if pied_manuel_info(j.playerId) else ""), None),
                  ("Taille", n_(j.taille_cm, "{:.0f} cm") + (" ✎" if taille_manuelle_info(j.playerId) else ""), None)]
            # 12/12/2026 (Alex) : buts · passes dec. pour tous les postes (la progression est montee en tete).
            if "buts" in j.index and pd.notna(j.buts):
                _bp = f"{int(j.buts)} · {int(j.passes_d) if pd.notna(j.passes_d) else 0}"
            else:
                _bp = "—"
            if j.get("archetype") == "GK" and "clean_sheets" in j.index:
                # 15/12/2026 (Alex) : gardien = buts encaisses · clean sheets.
                _ge = lambda v: f"{int(v)}" if pd.notna(v) else "—"      # noqa: E731
                l2.append(("Encaissés · clean sheets", f"{_ge(j.buts_encaisses)} · {_ge(j.clean_sheets)}", None))
            else:
                l2.append(("Buts · passes déc.", _bp, None))
            with st.container(key=cle_edition(j, ctx)):     # 13/12/2026 : contrat et taille au double-clic
                for ligne in (l1, l2):
                    for col, (lab, val, dl, *_ai) in zip(st.columns(3), ligne):
                        col.metric(lab, val, dl, delta_color="off", help=_ai[0] if _ai else None)
            with st.container(key=f"tri_infos_{ctx}_{cle[0]}"):
                if _lc := _ligne_cote(j):              # 26/12/2026 (Alex) : cote 3 saisons, en petit
                    st.markdown(_lc, unsafe_allow_html=True)
                if prof := _profils_top(cle):
                    st.markdown(f"**Profils RCSC** : {prof}")
                for _pid_ref, _ref_nom, _, _ in refs_poste(arch):   # 09/12/2026 : 1-2 references
                    if int(j.playerId) == _pid_ref:
                        continue
                    _v, _p, _s_ref = sim_ref_valeur(arch, cle, _pid_ref)
                    if _v is not None:
                        _pt = f" · P{_p:.0f} du poste" if _p is not None else ""
                        st.markdown(f"**Similarité {_ref_nom}** : {_v:.0f}/100{_pt} (réf. {_s_ref})")
                for ligne in _lignes_compactes(j, cle):
                    st.markdown(ligne)
                if t_ := _ligne_transferroom(j.playerId):
                    st.markdown(t_)
                if m is not None:
                    st.markdown(_ligne_periode(m))
                elif f_ := _forme_recente(cle[0], arch):
                    st.markdown(f_)
        legende_feux = False   # 02/12/2026 : legende des feux sous la carte (colonne droite), pas sous les piliers
        with mil:
            ctx_pos = contexte_positionnement(cle)
            _camembert = choix_vue_piliers(f"res_{ctx}_{cle[0]}")
            if _camembert and piliers_en_camembert(cle, arch, ctx_pos, f"res{ctx}", j.percentile, compact=True):
                pass
            elif (fig := _graphe_piliers_compact(cle, arch, ctx_pos)) is not None:
                if ctx_pos is None:
                    st.plotly_chart(fig, width="stretch", key=f"tri_fig_{ctx}_{cle}",
                                    config={"displayModeBar": False})
                else:   # 01/12/2026 : clic sur le pilier positionnement -> sa fiche de contexte
                    ev_p = st.plotly_chart(fig, width="stretch", key=f"tri_fig_{ctx}_{cle}", on_select="rerun",
                                           selection_mode="points", config={"displayModeBar": False})
                    try:
                        pts_p = ev_p.selection.points if ev_p else []
                    except AttributeError:
                        pts_p = []
                    if pts_p and est_positionnement(pts_p[0].get("y"), arch):
                        fiche_contexte_positionnement(ctx_pos)
                    else:
                        legende_feux = True
        with d:
            if (_st := _case_style(j)):          # 22/12/2026 (Alex) : systeme, style equipe, contexte championnat
                st.markdown(_st, unsafe_allow_html=True)
            _heatmap_compacte(j, f"{ctx}_{cle[0]}")
            if legende_feux:
                st.caption("🟢 🟠 🔴 Défense de l'équipe : clique sur positionnement défensif pour sa fiche.")


CMP_COUL = ("#1B7F3B", "#6A9F2A", "#E07B00", "#C62828")   # vert, vert clair, orange, rouge (texte)


def _cmp_tableau(js: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tableau cote a cote (2 a 5 joueurs) ; ▲ marque le meilleur quand la comparaison a un sens.
    12/12/2026 : V2, de 2 a CMP_MAX joueurs (avant : X et Y seulement)."""
    n = len(js)

    def contrat(j):
        f = pd.to_datetime(j.get("contrat_fin"), errors="coerce")
        return f"{f:%m/%Y}" if pd.notna(f) else "—"

    lignes, couleurs = [], []

    def ajouter(lab, vals, sens=None, fmt="{:.0f}", ech=None, f=None):
        """sens : +1 plus haut = mieux, -1 plus bas = mieux, None = pas de meilleur.
        ech = (t1, t2) : 12/12/2026 (Alex), couleur du texte selon l'ecart a la MOYENNE des joueurs compares,
        dans l'unite de la ligne (f la transforme avant : log2 pour le rang). Ecart < t1 : noir (pas pertinent) ;
        t1 a t2 : vert clair / orange ; >= t2 : vert / rouge."""
        def txt(v):
            if fmt:
                return n_(v, fmt) if pd.notna(v) else "—"
            return v if isinstance(v, str) and v.strip() else "—"
        txts = [txt(v) for v in vals]
        nums = [v for v in vals if pd.notna(v)] if sens else []
        if len(nums) >= 2 and len(set(nums)) > 1:
            best = max(nums) if sens > 0 else min(nums)
            txts = [t + " ▲" if pd.notna(v) and v == best else t for t, v in zip(txts, vals)]
        cols = [""] * len(vals)
        if ech and len(nums) >= 2:
            xs = [(f(v) if f else v) if pd.notna(v) else None for v in vals]
            ok = [x_ for x_ in xs if x_ is not None]
            moy = sum(ok) / len(ok)
            t1, t2 = ech
            for i, x_ in enumerate(xs):
                if x_ is not None:
                    dv = (x_ - moy) * sens
                    cols[i] = (CMP_COUL[0] if dv >= t2 else CMP_COUL[1] if dv >= t1 else
                               CMP_COUL[3] if dv <= -t2 else CMP_COUL[2] if dv <= -t1 else "")
        lignes.append((lab, *txts))
        couleurs.append(["", *cols])

    ajouter("Club", [j.club for j in js], fmt=None)
    ajouter("Championnat", [j.competition for j in js], fmt=None)
    ajouter("Saison", [j.saison for j in js], fmt=None)
    ajouter("Poste", [f"{j.poste} · {j.archetype_courant}" for j in js], fmt=None)
    # Score, percentile, performance, rang et piliers sont calcules dans le poste : ▲ seulement a poste egal.
    meme_poste = len({j.archetype_courant for j in js}) == 1
    sens = +1 if meme_poste else None
    ajouter(SC_LIB, [j.score for j in js], sens, SC_PY, ech=(20, 60) if SC_COTE else (2, 6))
    ajouter("Percentile saison", [j.percentile for j in js], sens, ech=(5, 15))
    ajouter("Performance", [j.performance for j in js], sens, "{:.1f}", ech=(2, 6))
    ajouter("Qualité actuelle", [j.get("qualite") for j in js], sens, "{:.1f}", ech=(2, 6))
    # rang : ecart en log2 (0,5 = rang 1,4 fois meilleur que la moyenne, 1,5 = 2,8 fois)
    ajouter("Rang mondial", [j.rang_mondial for j in js], -1 if meme_poste else None, ech=(0.5, 1.5),
            f=lambda r: float(np.log2(max(float(r), 1.0))))
    ajouter("Progression", [j.get("progression") for j in js], +1, "{:+.1f}", ech=(1.5, 4))
    ajouter("vs saison passée", [j.get("prog_saison") for j in js], +1, "{:+.1f}", ech=(4, 10))
    ajouter("Âge", [j.age for j in js], fmt="{:.1f}")
    ajouter("Minutes", [j.minutes for j in js])
    ajouter("Matchs", [j.matchs for j in js])
    ajouter("Buts", [j.get("buts") for j in js], +1)
    ajouter("Passes déc.", [j.get("passes_d") for j in js], +1)
    ajouter("Fin de contrat", [contrat(j) for j in js], fmt=None)
    ajouter("Taille", [j.taille_cm for j in js], fmt="{:.0f} cm")
    ajouter("Pied", [j.pied_fort for j in js], fmt=None)
    cles = [(int(j.playerId), int(j.squadId), int(j.iterationId), j.position, j.archetype_courant) for j in js]
    ajouter("Profils RCSC", [_profils_top(c) for c in cles], fmt=None)
    for col, lab in (("pivot_score_pct", "Pivot aérien (percentile)"), ("cpa_centreur_score_pct", "CPA centreur (percentile)"),
                     ("cpa_receveur_score_pct", "CPA receveur (percentile)"),
                     ("cpa_cfd_score_pct", "CPA coup franc (percentile)")):
        vals = [j.get(col) for j in js]
        if any(pd.notna(v) for v in vals):
            ajouter(lab, vals, +1, ech=(5, 15))
    # Piliers ajustes au niveau du club, comme dans la fiche (percentile du poste)
    pil = {}
    for k, c in enumerate(cles):
        p = requete("""SELECT pilier, percentile, poids FROM fait_pilier
            WHERE playerId=? AND squadId=? AND iterationId=? AND position=? AND archetype=?
            ORDER BY poids DESC""", c)
        if not p.empty:
            p = ajuster_piliers(p, tuple(c))
            for nom, v in zip(noms_piliers(p["pilier"], c[4]), p["percentile"]):   # memes noms que le graphe
                pil.setdefault(nom, [None] * n)[k] = v
    if pil:
        lignes.append(("Piliers (percentile du poste)", *[""] * n))
        couleurs.append([""] * (n + 1))
        for nom, vals in pil.items():
            ajouter(f"   {nom}", vals, +1 if meme_poste else None, ech=(5, 15))
    colonnes = ["Critère", *[f"J{k}" for k in range(n)]]
    return pd.DataFrame(lignes, columns=colonnes), pd.DataFrame(couleurs, columns=colonnes)


def vue_comparaison(param: str) -> None:
    """11/12/2026 (Alex) : fiches resume face a face (?comparer=cle1|cle2|...).
    12/12/2026 : V2, de 2 a CMP_MAX joueurs ; ajouter / retirer un joueur depuis la vue."""
    cles = []
    for morceau in param.split("|")[:CMP_MAX]:
        try:
            p_, s_, i_, pos_, a_ = morceau.split("~")
            cles.append((int(p_), int(s_), int(i_), pos_, a_))
        except ValueError:
            pass
    lignes = [requete(f"""SELECT {CHAMPS} FROM v_joueurs WHERE playerId=? AND squadId=? AND iterationId=?
        AND position=? AND archetype=? LIMIT 1""", c) for c in cles]
    b1, b2, b3, _ = st.columns([1.2, 1.2, 1.6, 4.4])
    if b1.button("← Retour", key="cmp_retour", width="stretch"):
        del st.query_params["comparer"]
        st.rerun()
    if len(cles) < 2 or any(l_.empty for l_ in lignes):
        st.error("Comparaison introuvable : le lien vient peut-être d'avant une mise à jour des données.")
        return
    js = [l_.iloc[0] for l_ in lignes]
    noms = [str(j.nom) for j in js]

    def maj(nouvelles: list) -> None:
        st.query_params["comparer"] = "|".join(_cle_texte(c) for c in nouvelles)
        st.session_state["cmp_panier"] = [(c, noms[cles.index(c)]) for c in nouvelles]
        st.rerun()

    if len(cles) == 2 and b2.button("⇄ Inverser", key="cmp_inverser", width="stretch"):
        maj(cles[::-1])
    if len(cles) < CMP_MAX and b3.button("＋ Ajouter un joueur", key="cmp_plus", width="stretch",
                                         help=f"Jusqu'à {CMP_MAX} joueurs comparés"):
        cmp_dialogue(cles[0], noms[0], preset={_cle_texte(c): (c, noms[k], _cmp_lib(
            js[k].club, js[k].saison, c[4], js[k].score, js[k].minutes)) for k, c in enumerate(cles) if k})
    st.markdown("#### Comparaison")
    st.markdown("## " + " · ".join(noms))
    if len(cles) > 2:   # retirer un joueur (il en reste au moins 2)
        with st.container(horizontal=True, gap="small"):
            for k, c in enumerate(cles):
                if st.button(f"✕ {noms[k]}", key=f"cmp_moins_{k}", type="tertiary",
                             help="Retirer de la comparaison"):
                    maj([c_ for c_ in cles if c_ != c])
    if len({j.archetype_courant for j in js}) > 1:
        st.caption(":material/warning: Postes différents : score, percentile et piliers sont calculés chacun dans son poste ; "
                   "les piliers ne se comparent pas ligne à ligne.")
    tab, coul = _cmp_tableau(js)
    # Un meme joueur sur deux saisons : la saison et le club distinguent les colonnes.
    entetes = [f"{k + 1} · {nm}" + (f" ({j.saison}, {j.club})" if noms.count(nm) > 1 else "")
               for k, (nm, j) in enumerate(zip(noms, js))]
    # 12/12/2026 : texte colore (Styler) ; libelles traduits ici, la traduction auto ne lit pas un Styler.
    tab["Critère"] = tab["Critère"].map(lambda s: s[:3] + tr(s[3:]) if s.startswith("   ") else tr(s))
    noms_col = {"Critère": tr("Critère"), **{f"J{k}": e for k, e in enumerate(entetes)}}
    tab, coul = tab.rename(columns=noms_col), coul.rename(columns=noms_col)
    sty = tab.style.apply(lambda _: coul.map(lambda c: f"color:{c};font-weight:600" if c else ""), axis=None)
    st.dataframe(sty, hide_index=True, width="stretch", height=min(36 * (len(tab) + 1) + 4, 1000))
    st.caption("▲ = meilleur des joueurs comparés (score, percentiles, piliers : seulement à poste égal). "
               "Piliers ajustés au niveau du club, comme dans la fiche.")
    st.caption("Couleur = écart à la moyenne des joueurs comparés : vert / vert clair au-dessus, orange / rouge "
               "en dessous, noir si l'écart n'est pas significatif (moins de 5 pts de percentile, 2 pts de score).")
    # 12/12/2026 (Alex) : fiches l'une sous l'autre quel que soit le nombre (2 a 5). Les onglets essayes
    # pour 3+ joueurs genaient la lecture et dessinaient la heatmap des onglets caches en tout petit.
    for k, j in enumerate(js):
        st.markdown(f"**{entetes[k]}**")
        fiche_resume(j, f"cmp{k}")


def _carte_minimale(m) -> None:
    """Alerte sans fiche de saison a ce poste : en-tete et periode seulement."""
    with st.container(border=True):
        st.markdown(f"### {m.nom}")
        lieu = f"{m.club} · {m.competition}"
        if pd.notna(m.pays):
            lieu += f" ({m.pays}" + (f", D{int(m.niveau)})" if pd.notna(m.niveau) else ")")
        st.caption(f"{lieu} · {m.saison} · {m.poste} · âge {n_(m.age)}")
        st.markdown(_ligne_periode(m))
        st.info("Pas encore de fiche de saison à ce poste : il faut 400 minutes sur une saison à une même "
                "position pour être évalué par le scoring de saison.")


def _bouton_sous_listes(col, j, ctx: str, code: str, arch: str | None = None) -> None:
    """20/12/2026 (Alex) : bouton d'une liste de suivi -> choix de la sous-liste, puis envoi.

    Menu ouvert par le navigateur, sans relancer la page. « À répartir » = sans sous-liste.
    """
    nom, picto, court = TRI_CATEGORIES[code]
    pid = int(j.playerId)
    with col.popover(f"{picto} {tr(court)}", key=f"tri_btn_{ctx}_{code}_{pid}", width="stretch",
                     help=f"Envoyer dans « {tr(nom)} »"):
        choix = [(s, p, n, d) for s, (n, p, _e, d) in TRI_SOUS_LISTES.items()]
        choix.append((TRI_SOUS_A_REPARTIR, ":material/inbox:", "À répartir", "Choisir le profil plus tard."))
        for s, p, n, d in choix:
            if st.button(f"{p} {tr(n)}", key=f"tri_sous_{ctx}_{code}_{s}_{pid}", width="stretch", help=d):
                tri_classer(arch or archetype, pid, code, j.nom, j.club,
                            sous_liste=s if s in TRI_SOUS_LISTES else None)
                st.session_state["_message_listes"] = f"{j.nom} → {_tri_cible_nom(f'{code}|{s}')}"
                st.rerun()


def _boutons_tri(j, ctx: str, fiche: bool = True) -> None:
    """Les feux, puis les 5 listes, Passer, Annuler et Fiche complete."""
    bloc_feux(j.playerId, f"tri_{ctx}_{int(j.playerId)}", hors_liste=True)
    cols = st.columns([1.25, 0.9, 1, 1.15, 0.85, 0.85, 0.9, 1])
    for col, (code, (nom, picto, court)) in zip(cols, TRI_CATEGORIES.items()):
        if code in TRI_AVEC_SOUS_LISTES:
            _bouton_sous_listes(col, j, ctx, code)
            continue
        if col.button(f"{picto} {tr(court)}", key=f"tri_btn_{ctx}_{code}_{int(j.playerId)}", width="stretch",
                      type="secondary",
                      help=f"Envoyer dans « {tr(nom)} »"):
            tri_classer(archetype, j.playerId, code, j.nom, j.club)
            st.session_state["_message_listes"] = f"{j.nom} → {tr(nom)}"
            st.rerun()
    if cols[5].button(":material/skip_next: Passer", key=f"tri_passer_{ctx}", width="stretch",
                      help="Le laisser à trier et voir le joueur suivant"):
        st.session_state[f"tri_saut_{ctx}"] = st.session_state.get(f"tri_saut_{ctx}", 0) + 1
        st.rerun()
    a = st.session_state.get("_tri_annuler")
    if cols[6].button("↩ Annuler", key=f"tri_annuler_{ctx}", width="stretch", disabled=not a,
                      help=f"Annuler le dernier classement : {a['nom']}" if a else "Rien à annuler"):
        st.session_state["_message_listes"] = f"Classement annulé : {tri_annuler()}"
        st.rerun()
    if fiche and cols[7].button(":material/description: Fiche", key=f"tri_fiche_{ctx}", width="stretch",
                                help="Ouvrir la fiche complète"):
        _tri_ouvrir(j)


def _decalage(ctx: str, signature: str) -> int:
    """Joueurs passes : remis a zero des qu'un filtre, le poste ou le tri change."""
    if st.session_state.get(f"tri_sig_{ctx}") != signature:
        st.session_state[f"tri_sig_{ctx}"] = signature
        st.session_state[f"tri_saut_{ctx}"] = 0
    return st.session_state.get(f"tri_saut_{ctx}", 0)


def _file_suite(res: pd.DataFrame, ctx: str, saut: int, col_score: str = "score") -> None:
    suivants = res.iloc[1:]
    if suivants.empty and not saut:
        return
    c1, c2 = st.columns([5, 1], vertical_alignment="center")
    if not suivants.empty:
        c1.caption("Ensuite : " + " · ".join(f"{r.nom} ({n_(getattr(r, col_score))})"
                                             for r in suivants.itertuples()))
    if saut:
        c1.caption(f"{saut} joueur passé" if saut == 1 else f"{saut} joueurs passés")
        if c2.button("↺ Revoir les passés", key=f"tri_reprendre_{ctx}", width="stretch"):
            st.session_state[f"tri_saut_{ctx}"] = 0
            st.rerun()


def _options_tri_saison() -> dict:
    o = {lecture: "score DESC NULLS LAST"}
    if SC != "qualite_actuelle":
        o["Qualité actuelle (niveau JPL)"] = "qualite DESC NULLS LAST"
    if COTE_FICHIER is not None and not SC_COTE:           # 26/12/2026 (Alex)
        o["Cote 3 saisons"] = f"{sql_cote('c3_pts', 'archetype_courant')} DESC NULLS LAST"
    if progression_dispo():
        o["Écart avec la saison passée"] = "prog_saison DESC NULLS LAST"
    o.update({"Performance": "performance DESC NULLS LAST", "Progression": "progression DESC NULLS LAST",
              "Minutes jouées": "minutes DESC NULLS LAST", "Âge (plus jeune d'abord)": "age ASC NULLS LAST"})
    if contrat_dispo():
        o["Fin de contrat (la plus proche d'abord)"] = "contrat_fin ASC NULLS LAST"
    if profil_id:
        o["Correspondance au profil"] = "corr_profil DESC NULLS LAST"
    return o


OPTIONS_TRI_ALERTE = {
    "Score sur la période": "score DESC NULLS LAST",
    "Seuil franchi le plus récemment": "seuil_le DESC NULLS LAST",
    "Performance sur la période": "performance DESC NULLS LAST",
    "Minutes sur la période": "minutes_poste DESC",
    "Score de saison": "score_saison DESC NULLS LAST",
    "Âge (plus jeune d'abord)": "age ASC NULLS LAST",
}


def _barre_tri(ctx: str, options: dict) -> tuple[str, bool]:
    c1, c2 = st.columns([1.3, 1], vertical_alignment="center")
    choix = c1.selectbox("Classer par", list(options), key=f"tri_ordre_{ctx}",
                         format_func=lambda o: f"Classer par : {tr(o)}", label_visibility="collapsed")
    tous = c2.toggle("Masquer aussi les joueurs classés à un autre poste", value=True, key=f"tri_tous_{ctx}",
                     help="Activé : un joueur déjà rangé dans une liste d'un autre poste n'est plus proposé. "
                          "Désactivé : seuls les joueurs classés à ce poste-ci sont retirés.")
    return options[choix], tous


# ------------------------------------------------------------ les trois vues
def vue_trier() -> None:
    st.markdown(f"#### Trier · {archetype} — {ARCHETYPES[archetype]}")
    en_liste = _mode_trier()   # 03/12/2026
    ordre, tous = _barre_tri("trier", _options_tri_saison())
    conts = _choix_continents("trier")
    exclus = tri_ids_classes(archetype, tous)
    if en_liste:
        _trier_en_liste(exclus, ordre, conts)
        return
    saut = _decalage("trier", f"{archetype}|{where}|{params}|{ordre}|{tous}|{conts}|{cle_donnees()}")
    n, res = tri_file_saison(exclus, ordre, 6, saut, conts)
    if res.empty and saut:
        st.session_state["tri_saut_trier"] = 0
        st.rerun()
    st.caption(f"**{n}** joueur{'s' if n > 1 else ''} à trier avec les filtres de la barre latérale · "
               f"{len(tri_ids_classes(archetype, False))} déjà classé(s) à ce poste. "
               "Un clic sur le nom ouvre la fiche complète.")
    if res.empty:
        st.success("Plus aucun joueur à trier avec ces filtres.")
        return
    j = res.iloc[0]
    fiche_resume(j, "trier")
    _boutons_tri(j, "trier")
    _file_suite(res, "trier", saut)


def vue_alerte() -> None:
    if MON is None:
        st.warning("Base du monitoring absente : relance `python impect-scouting/db_build.py`, "
                   "puis `publier.py` pour la mettre en ligne.")
        return
    debut, fin = bornes_periode()
    st.markdown(f"#### Alertes · {archetype} — {ARCHETYPES[archetype]}")
    ordre, tous = _barre_tri("alerte", OPTIONS_TRI_ALERTE)
    exclus = tri_ids_classes(archetype, tous)
    saut = _decalage("alerte", f"{archetype}|{where}|{params}|{ordre}|{tous}|{cle_donnees()}")
    n, res = tri_file_alerte(exclus, ordre, 6, saut)
    if res.empty and saut:
        st.session_state["tri_saut_alerte"] = 0
        st.rerun()
    st.caption(f"**{n}** joueur{'s' if n > 1 else ''} pas encore classé{'s' if n > 1 else ''} avec au moins "
               f"**{minutes_min} min** à ce poste entre le {debut:%d/%m/%Y} et le {fin:%d/%m/%Y} (période et seuil "
               "dans la barre latérale). Un clic sur le nom ouvre la fiche complète.")
    if res.empty:
        st.success("Aucune alerte : aucun joueur non classé n'atteint le seuil sur la période.")
        return
    m = res.iloc[0]
    f = pd.DataFrame()
    if pd.notna(m.fiche_iterationId):
        f = requete(f"""SELECT {CHAMPS} FROM v_joueurs
            WHERE playerId=? AND squadId=? AND iterationId=? AND position=? AND archetype=?""",
                    (int(m.playerId), int(m.fiche_squadId), int(m.fiche_iterationId),
                     m.fiche_position, m.fiche_archetype))
    if f.empty:
        _carte_minimale(m)
        _boutons_tri(m, "alerte", fiche=False)
    else:
        fiche_resume(f.iloc[0], "alerte", m=m)
        _boutons_tri(f.iloc[0], "alerte")
    _file_suite(res, "alerte", saut)


def _bloc_screening() -> None:
    """Fichier de screening : resume du dernier import et noms a trancher."""
    try:
        scr = tri_screening()
    except Exception:          # noqa: BLE001 -- table absente d'une vieille base : pas de bloc
        return
    if scr.empty:
        st.caption("Fichier de screening pas encore importé : `python impect-scouting/importer_screening.py`.")
        return
    a_trancher = scr[scr["statut"].isin(["conflit", "a_verifier"])].sort_values(["archetype", "nom_excel"])
    nb = scr["statut"].value_counts()
    maj = pd.to_datetime(scr["maj_le"]).max()
    with st.expander(f":material/upload_file: Fichier de screening · {len(a_trancher)} nom{'s' if len(a_trancher) > 1 else ''} "
                     "à trancher", expanded=False):
        st.caption(f"Dernier import le {maj:%d/%m/%Y} à {maj:%H:%M} : {int(nb.get('lie', 0))} joueurs reliés à Impect, "
                   f"{int(nb.get('introuvable', 0))} absents d'Impect (ignorés), {int(nb.get('ignore', 0))} "
                   "écartés à la main. Sans couleur → Suivi, vert → Suivi très intéressant.")
        if a_trancher.empty:
            st.success("Aucun nom à trancher.")
        for r in a_trancher.itertuples():
            cands = json.loads(r.candidats or "[]")
            lab = {int(c["playerId"]): (f"{c['nom']} · {c['club']} ({c['competition']}) · {c['saison']} · "
                                        f"postes {c['archetypes']} · né le {c.get('naissance') or '?'}")
                   for c in cands}
            lab[0] = "Aucun : ce joueur n'est pas dans Impect"
            pourquoi = ("plusieurs joueurs Impect portent ce nom" if r.statut == "conflit"
                        else "nom proche, ou poste Impect différent du fichier")
            lien = (f" · [Transfermarkt](https://www.transfermarkt.fr/joueur/profil/spieler/{int(r.tm_id)})"
                    if pd.notna(r.tm_id) else "")
            st.markdown(f"**{r.nom_excel}** · {r.archetype} · {tr('vert' if r.couleur == 'vert' else 'sans couleur')}"
                        f" · {r.origine or ''}{lien} — {tr(pourquoi)}")
            c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
            choix = c1.radio(f"Joueur Impect pour {r.nom_excel}", list(lab), index=None,
                             format_func=lambda k, lab=lab: tr(lab[k]), key=f"trancher_{r.cle}",
                             label_visibility="collapsed")
            if c2.button("Valider", key=f"trancher_ok_{r.cle}", disabled=choix is None, width="stretch"):
                tri_trancher(r, choix or None)
                st.session_state["_message_listes"] = (f"{r.nom_excel} : relié et ajouté à la liste" if choix
                                                       else f"{r.nom_excel} : écarté")
                st.rerun()


def _colonnes_liste(df: pd.DataFrame, liste: bool = True) -> list[str]:
    """Ordre des colonnes de l'onglet Listes, repris par Trier en liste (03/12/2026). liste=False : sans les
    colonnes propres a un joueur deja classe (poste evalue, note, origine, date de classement)."""
    feux_cols = [f"feu_{c_}" for c_ in TRI_FEUX]
    # 13/12/2026 : blason du club (image Impect) juste avant son nom. Ajoute ici au tableau lui-meme :
    # cette fonction est appelee sur le DataFrame affiche, juste avant st.dataframe.
    if "squadId" in df and "blason" not in df and _identite()[1]:      # base sans blasons : pas de colonne
        try:
            # club sans image : pixel transparent (une cellule vide affichait « None »)
            df["blason"] = pd.to_numeric(df["squadId"], errors="coerce").map(
                lambda s: url_blason(s) if pd.notna(s) else None).fillna(
                "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7")
        except Exception:                   # noqa: BLE001 -- vue en lecture seule : pas de blason
            pass
    ajouter_cote(df)                       # 26/12/2026 (Alex) : apres le percentile ; lecture cote -> le Score a sa place
    cols = ["choisir", "nom", *feux_cols, "age", "blason", "club", "competition", "saison", "score", "percentile",
            "score_v8" if SC_COTE else "cote3", "profil_principal",
            ("score_v8" if SC == "qualite_actuelle" else "qualite"), "contrat_fin", "minutes", "pied_fort",
            # 27/12/2026 (Alex) : juste apres « Pied fort », le(s) percentile(s) de similarite a nos joueurs du poste
            # (P. <ref>), visibles sans defiler ; puis la progression et les scores de similarite (Sim. <ref>).
            # « vs saison passée », moins utile, passe en fin de tableau.
            *[c_ for c_ in SIM_REF_COLONNES if c_.startswith("pct_sim_")], "progression",
            *[c_ for c_ in SIM_REF_COLONNES if c_.startswith("sim_")],
            "performance", "rang_mondial", "pays", "niveau", "prog_saison"]
    if liste:
        cols += ["evalue", "note", "origine", "classe_le"]
    return [c_ for c_ in cols if c_ in df]


# Largeurs (px) des colonnes jusqu'a « Pied fort ». SERREES : onglet Scouting saison (05/12/2026), qui ajoute
# Alerte (48) et ⚠ (30) ; somme 1008 px + case de selection de Streamlit, comme les 1048 px des Listes.
LARG_LISTE = dict(choisir=40, feu=44, nom=116, age=42, club=82, competition=76, saison=50, score=72, percentile=56, cote=54,
                  profil=90, qualite=54, contrat=66, minutes=54, pied=60)
LARG_SERREES = dict(choisir=40, feu=42, nom=104, age=42, club=76, competition=72, saison=48, score=68, percentile=52, cote=54,
                    profil=82, qualite=54, contrat=62, minutes=52, pied=58)


def _config_colonnes_liste(serre: bool = False) -> dict:
    """Configuration des colonnes de l'onglet Listes, reprise telle quelle par Trier en liste (03/12/2026) et par
    le tableau du Scouting saison (05/12/2026, serre=True : largeurs LARG_SERREES)."""
    w = LARG_SERREES if serre else LARG_LISTE
    return {
        "choisir": st.column_config.CheckboxColumn(
            "✓", width=w["choisir"], help="Cocher pour déplacer, ouvrir la fiche ou noter."),
        **{f"feu_{c_}": st.column_config.ImageColumn(ent, width=w["feu"], help=aide)   # 19/12 : icones V3
           for c_, (ent, aide) in TRI_FEUX.items()},
        # Largeurs reduites (px) pour voir minutes et pied fort sans defiler.
        "nom": st.column_config.TextColumn("Nom", width=w["nom"]),
        "age": st.column_config.NumberColumn("Âge", width=w["age"]),
        "blason": st.column_config.ImageColumn("", width=30),   # 13/12/2026
        "club": st.column_config.TextColumn("Club", width=w["club"]),
        "competition": st.column_config.TextColumn("Compétition", width=w["competition"]),
        "feux_total": st.column_config.NumberColumn(
            "Σ feux", format="%d", width=80,
            help="Total des 3 feux : rouge = 0, orange = 1, vert = 2 (6 = trois verts). Vide : aucun feu posé. "
                 "Clique l'en-tête pour trier."),
        "cote3": st.column_config.NumberColumn("3 saisons", format="%d", width=w["cote"],
                                               help="Cote 3 saisons, en points (1 500 = joueur moyen). Clique l'en-tête pour trier."),
        "score": st.column_config.ProgressColumn(SC_COL, min_value=SC_MIN, max_value=SC_MAX, format=SC_FMT,
                                                 width=w["score"],
                                                 help=f"{tr(lecture)} — {tr(LECTURES[lecture]['aide'])}"),
        # REGLE (Alex, 26/11) : tout jusqu'a « Pied fort » visible SANS defiler sur ~1350 px, quel que soit le poste.
        # Somme des largeurs ci-dessus jusqu'a pied_fort ≈ 1050 px : ne pas l'augmenter.
        # 26/11/2026 (Alex) : largeurs fixes jusqu'a « pied fort » pour tout voir en
        # une image, quel que soit le poste (sinon la largeur suit le contenu).
        "saison": st.column_config.TextColumn("Saison", width=w["saison"]),
        "qualite": st.column_config.NumberColumn("Qualité", format="%.1f", width=w["qualite"]),
        "score_v8": st.column_config.NumberColumn("Score", format="%.1f", width=w["qualite"]),
        "contrat_fin": st.column_config.DateColumn("Fin contrat", format="MM/YYYY", width=w["contrat"]),
        "minutes": st.column_config.NumberColumn("Minutes", format="%d", width=w["minutes"]),
        "pied_fort": st.column_config.TextColumn("Pied fort", width=w["pied"]),
        # 09/12/2026 (Alex) : similarite au(x) joueur(s) de reference du poste (SIM_REF, tous les postes).
        **_cfg_sim_ref(),
        # 04/12/2026 (Alex) : percentile du score parmi tous les joueurs du poste ; suit les poids âge / niveau.
        # Somme jusqu'a « Pied fort » : 40 + 120 + 3 x 46 + 42 + 88 + 88 + 52 + 76 + 64 + 98 + 56 + 68 + 56 + 62 = 1048 px.
        "percentile": st.column_config.NumberColumn("Percentile", format="%.0f", width=w["percentile"],
                                                    help="Percentile du score parmi tous les joueurs du poste (100 = "
                                                         "meilleur). Recalculé quand on change les poids de l'âge ou "
                                                         "du niveau du club."),
        "profil_principal": st.column_config.TextColumn("Profil RCSC", width=w["profil"]),
        "progression": st.column_config.NumberColumn("Progression", format="%+.1f"),
        "prog_saison": st.column_config.NumberColumn("vs saison passée", format="%+.1f",
            help="Performance de cette saison moins celle de la saison passée au même poste, niveau du club et âge pris en "
                 "compte, ramenée vers zéro s'il a peu joué. Information, pas un critère."),
        "rang_mondial": st.column_config.NumberColumn("Rang", format="%d"),
        "evalue": st.column_config.TextColumn(
            "Poste évalué", help="Vide : évalué à ce poste. Sinon, le poste où Impect l'évalue "
                                 "(ses chiffres affichés sont ceux de ce poste)."),
        "note": st.column_config.TextColumn("Note"),
        "origine": st.column_config.TextColumn(
            "Origine", help="Screening : venu du fichier Excel. Plateforme : classé dans l'app."),
        "classe_le": st.column_config.DatetimeColumn("Classé le", format="DD/MM/YYYY"),
}


# 03/12/2026 (Alex) : Trier en liste. Le mode un par un (« Tinder ») reste celui par defaut ; la liste montre les
# joueurs qui restent a trier (memes filtres, meme ordre « Classer par ») avec les colonnes de l'onglet Listes,
# feux compris, et permet un tri groupe.
TRI_MODES = {"carte": ":material/style: Un par un", "liste": ":material/view_list: En liste"}
TRI_LISTE_TAILLES = [50, 100, 200, 500]


def _mode_trier() -> bool:
    """True : Trier en liste ; False (defaut) : un joueur a la fois."""
    m = st.segmented_control("Affichage", list(TRI_MODES), default="carte", key="tri_mode_trier",
                             format_func=lambda k: TRI_MODES[k], label_visibility="collapsed",
                             help="Un par un : fiche résumé et boutons (par défaut). En liste : les joueurs qui "
                                  "restent à trier en tableau, mêmes colonnes que l'onglet Listes, pour en classer "
                                  "plusieurs d'un coup.")
    return m == "liste"


def _trier_en_liste(exclus: list[int], ordre: str, conts: list[str]) -> None:
    arch = archetype
    version = st.session_state.setdefault("_tri_version", 0)
    c1, c2 = st.columns([1, 1.4], vertical_alignment="bottom")
    taille = c1.selectbox("Joueurs affichés", TRI_LISTE_TAILLES, key="tri_liste_taille",
                          format_func=lambda k: f"{k} premiers")
    tout = c2.toggle("Cocher toutes les lignes affichées", value=False, key="tri_liste_tout")
    n, df = tri_file_saison(exclus, ordre, taille, 0, conts)
    st.caption(f"**{n}** joueur(s) à trier avec les filtres de la barre latérale ; les {len(df)} premiers "
               "affichés, dans l'ordre « Classer par ».")
    if df.empty:
        st.success("Plus aucun joueur à trier avec ces filtres.")
        return
    df = df.reset_index(drop=True)
    df["playerId"] = df["playerId"].astype("int64")
    f = tri_feux(df["playerId"])
    df = df.merge(f.astype({"playerId": "int64"}), on="playerId", how="left")
    codes = feux_en_images(df)   # 19/12/2026 : icones V3, saisie par clic sur la case
    df = ajouter_sim_ref(df, arch)   # 09/12/2026 : Sim. <reference du poste> (SIM_REF)
    colonnes = [c_ for c_ in _colonnes_liste(df, liste=False) if c_ != "choisir"]
    ev = st.dataframe(
        df, hide_index=True, width="stretch", height=min(560, 38 + 35 * len(df)),
        key=f"tri_aclasser_{arch}_{version}_{int(bool(tout))}", column_order=colonnes,
        column_config=_config_colonnes_liste(), on_select="rerun", selection_mode=["multi-row", "single-cell"],
        selection_default={"selection": {"rows": list(range(len(df)))}} if tout else None)
    # Feux : clic sur une case -> barre de saisie (ils suivront le joueur dans sa liste).
    feu_saisie_tableau(df, codes, ev, f"aclasser_{arch}")
    sel = sorted(int(i) for i in ev.selection.rows)
    a1, a2, a3, a4 = st.columns([2, 1.1, 1.1, 1.3], vertical_alignment="bottom")
    dest = a1.selectbox("Envoyer la sélection vers", _tri_cibles("", None)[:-1], key=f"tri_lot_dest_{arch}",
                        format_func=_tri_cible_nom)   # sous-listes (20/12/2026), sans « remettre à trier »
    if a2.button(f"Envoyer ({len(sel)})", key=f"tri_lot_ok_{arch}", disabled=not sel, width="stretch",
                 type="primary", help="Coche une ou plusieurs lignes du tableau."):
        cat_d, _, sous_d = dest.partition("|")
        for i in sel:
            r = df.iloc[i]
            tri_classer(arch, r["playerId"], cat_d, r["nom"], r["club"], memoriser=False,
                        sous_liste=sous_d if sous_d in TRI_SOUS_LISTES else None)
        st.session_state["_tri_lot"] = dict(arch=arch, ids=[int(df.iloc[i]["playerId"]) for i in sel])
        st.session_state["_tri_version"] = version + 1
        st.session_state["_message_listes"] = f"{len(sel)} joueur(s) → {_tri_cible_nom(dest)}"
        st.rerun()
    lot = st.session_state.get("_tri_lot")
    lot = lot if lot and lot["arch"] == arch else None
    if a3.button("↩ Annuler l'envoi groupé", key=f"tri_lot_annuler_{arch}", width="stretch", disabled=not lot,
                 help="Remet à trier les joueurs du dernier envoi groupé."):
        for pid in lot["ids"]:
            tri_classer(arch, pid, None, memoriser=False)
        st.session_state.pop("_tri_lot", None)
        st.session_state["_tri_version"] = version + 1
        st.session_state["_message_listes"] = f"Envoi groupé annulé : {len(lot['ids'])} joueur(s) remis à trier"
        st.rerun()
    if a4.button(":material/description: Ouvrir la fiche", key=f"tri_lot_fiche_{arch}", width="stretch", disabled=len(sel) != 1):
        _tri_ouvrir(df.iloc[sel[0]])
    if len(sel) == 1:
        fiche_resume(df.iloc[sel[0]], "trier_liste")
    else:
        st.caption("Coche des lignes (case à gauche) pour les envoyer d'un coup dans une liste ; une seule ligne "
                   "pour voir sa fiche résumé. Feux : clique une case de feu, puis choisis la couleur.")


def vue_listes() -> None:
    arch = archetype
    st.markdown(f"#### Listes · {arch} — {ARCHETYPES[arch]}"
                + (f" · {tr(COTES_NOMS[cote]).lower()}" if cote != "tous" else ""))
    _bloc_screening()
    # 10/12/2026 (Alex) : export de tout le tri (tous postes, toutes les listes), pour l'analyse
    # des championnats « non appreciés » (part de Neutre / Pas assez fort par championnat).
    st.download_button("Exporter tout le tri (Excel, tous postes)",
                       functools.partial(en_excel,   # 19/12/2026 : classeur fabrique au clic seulement
                                         tri_places(None).astype({"ajoute_le": str, "modifie_le": str}), "tri"),
                       "tri_tous_postes.xlsx", key="tri_xls_tout",
                       help="Tous les joueurs classés, à tous les postes et dans toutes les listes "
                            "(identifiant Impect, poste, liste, source, dates).")
    places = tri_places(arch).rename(columns={"nom": "nom_liste", "club": "club_liste"})
    # Feux et leur total (🔴 0, 🟠 1, 🟢 2 ; total vide si aucun feu pose), puis filtres.
    places = places.merge(tri_feux(places["playerId"]), on="playerId", how="left")
    _vals = pd.DataFrame({c_: places[f"feu_{c_}"].map(FEU_VALEUR) for c_ in TRI_FEUX})
    places["feux_total"] = _vals.sum(axis=1, min_count=1)
    filtre_feux = False
    f_cols = st.columns([1, 1, 1, 1.5], vertical_alignment="bottom")
    for col, (crit, (ent, aide)) in zip(f_cols, TRI_FEUX.items()):
        choix = col.pills(ent, [*FEUX, "aucun"], selection_mode="multi", key=f"tri_ffeu_{crit}",
                          format_func=lambda k, c=crit: feu_md(c, k) if k in FEUX else "∅",
                          help=f"{tr(aide)} {tr('Vide : tous. ∅ = pas encore de feu.')}")
        if choix:
            places = places[places[f"feu_{crit}"].fillna("aucun").isin(choix)]
            filtre_feux = True
    tot = f_cols[3].slider("Total des 3 feux", 0, 6, (0, 6), key="tri_ftot",
                           help="rouge = 0, orange = 1, vert = 2 : somme des feux posés (6 = trois verts). Dès que le "
                                "curseur est réglé, les joueurs sans aucun feu sont retirés.")
    if tuple(tot) != (0, 6):
        places = places[places["feux_total"].between(*tot)]
        filtre_feux = True
    # 26/11/2026 (Alex) : continent du club, sous les feux ; d'apres la ligne affichee (vivant).
    conts = _choix_continents("listes")
    vivant = tri_enrichir(tuple(places["playerId"].tolist()), arch)
    if set(conts) != set(CONTINENTS_TOUS):
        ok = vivant.loc[vivant["pays"].map(continent_de).isin(conts), "playerId"] if not vivant.empty else []
        places = places[places["playerId"].isin(ok)]
        vivant = vivant[vivant["playerId"].isin(ok)] if not vivant.empty else vivant
        filtre_feux = True
    # 18/12/2026 (Alex) : cote choisi dans la barre laterale (lateraux, ailiers), d'apres la ligne
    # affichee ; un joueur absent du build n'a pas de cote et sort de la vue filtree.
    if cote != "tous":
        _ok_cote, _oppose = cles_du_cote(arch, cote)
        _garde = [] if vivant.empty else [
            int(p_) for p_, s_, i_, pos_ in zip(vivant["playerId"], vivant["squadId"], vivant["iterationId"],
                                                vivant["position"])
            if pd.notna(s_) and pd.notna(i_) and (int(p_), int(s_), int(i_)) in _ok_cote and pos_ != _oppose]
        places = places[places["playerId"].isin(_garde)]
        vivant = vivant[vivant["playerId"].isin(_garde)] if not vivant.empty else vivant
        filtre_feux = True
    # 26/11/2026 (Alex) : presque toutes les colonnes filtrables (plages pour les nombres et
    # l'annee de fin de contrat, choix multiples pour le texte). Sur la ligne affichee (vivant).
    if not vivant.empty:
        vivant = ajouter_cote(vivant.copy())      # 26/12/2026 : cote 3 saisons, filtrable et triable
        garde = _filtres_colonnes(vivant)
        if garde is not None:
            places = places[places["playerId"].isin(garde)]
            vivant = vivant[vivant["playerId"].isin(garde)]
            filtre_feux = True
    st.caption(f"**{len(places)}** joueur{'s' if len(places) > 1 else ''} classé{'s' if len(places) > 1 else ''} à "
               "ce poste. Les listes ne suivent pas les filtres de la barre latérale ; les valeurs sont celles "
               "du dernier build (saison la plus récente du joueur à ce poste).")
    version = st.session_state.setdefault("_tri_version", 0)
    # 19/12/2026 : seule la liste ouverte est calculee. Streamlit retient l'onglet par son libelle, qui contient le
    # nombre de joueurs : apres un deplacement ou un filtre, on lui redonne le nouveau libelle de la liste ouverte,
    # sinon la page reviendrait a la premiere liste.
    _libelles = {code: f"{p} {tr(nom)} ({int((places['categorie'] == code).sum())})"
                 for code, (nom, p, _) in TRI_CATEGORIES.items()}
    if st.session_state.get("tri_cat_onglet") not in _libelles.values():
        st.session_state["tri_cat_onglet"] = _libelles.get(st.session_state.get("_tri_cat_ouverte"),
                                                           next(iter(_libelles.values())))
    onglets = st.tabs(list(_libelles.values()), key="tri_cat_onglet", on_change="rerun")
    for ong, (code, (nom_cat, picto, _)) in zip(onglets, TRI_CATEGORIES.items()):
        if not ong.open:
            continue
        st.session_state["_tri_cat_ouverte"] = code
        with ong:
            df_cat = places[places["categorie"] == code]
            if code not in TRI_AVEC_SOUS_LISTES:
                _tri_bloc_liste(arch, code, nom_cat, None, df_cat, vivant, filtre_feux, version)
                continue
            # 18/12/2026 (Alex) : 3 sous-listes l'une sous l'autre, puis les joueurs a repartir.
            sous = df_cat["sous_liste"].where(df_cat["sous_liste"].isin(list(TRI_SOUS_LISTES)),
                                              TRI_SOUS_A_REPARTIR)
            for i_, (s_code, (s_nom, s_picto, _e, s_desc)) in enumerate(TRI_SOUS_LISTES.items()):
                if i_:
                    st.divider()
                df_s = df_cat[sous == s_code]
                st.markdown(f"##### {s_picto} {tr(s_nom)} ({len(df_s)})")
                st.caption(tr(s_desc))
                _tri_bloc_liste(arch, code, nom_cat, s_code, df_s, vivant, filtre_feux, version)
            df_r = df_cat[sous == TRI_SOUS_A_REPARTIR]
            if not df_r.empty:
                st.divider()
                st.markdown(f"##### :material/inbox: {tr('À répartir')} ({len(df_r)})")
                st.caption(tr("Joueurs pas encore rangés dans un profil (classés avant les sous-listes, ou "
                              "envoyés depuis Trier, Alertes ou la fiche) : coche-les et déplace-les vers un "
                              "profil."))
                _tri_bloc_liste(arch, code, nom_cat, TRI_SOUS_A_REPARTIR, df_r, vivant, filtre_feux, version)


def _tri_cibles(code: str, sous: str | None) -> list[str]:
    """18/12/2026 : destinations d'un deplacement, « liste » ou « liste|sous-liste ».

    Les sous-listes de la liste courante d'abord, puis les autres listes (celles de
    suivi par sous-liste), puis « remettre a trier ».
    """
    ordre = sorted(TRI_CATEGORIES, key=lambda c_: c_ != code)
    cibles = []
    for c_ in ordre:
        if c_ in TRI_AVEC_SOUS_LISTES:
            cibles += [f"{c_}|{s_}" for s_ in [*TRI_SOUS_LISTES, TRI_SOUS_A_REPARTIR]
                       if (c_, s_) != (code, sous)]
        elif c_ != code:
            cibles.append(c_)
    return cibles + [TRI_A_TRIER]


def _tri_cible_nom(cible: str) -> str:
    """Libelle d'une destination (menus : emojis, pas d'icone Material)."""
    if cible == TRI_A_TRIER:
        return tr("↩ Remettre à trier")
    cat, _, sous = cible.partition("|")
    nom = tr(TRI_CATEGORIES[cat][0])
    if sous in TRI_SOUS_LISTES:
        return f"{nom} › {TRI_SOUS_LISTES[sous][2]} {tr(TRI_SOUS_LISTES[sous][0])}"
    return f"{nom} › {tr('à répartir')}" if sous else nom


def _tri_bloc_liste(arch: str, code: str, nom_cat: str, sous: str | None, df: pd.DataFrame,
                    vivant: pd.DataFrame, filtre_feux: bool, version: int) -> None:
    """Tableau d'une liste (ou d'une sous-liste, 18/12/2026) : feux, deplacement, note, poste, fiches."""
    sk = f"_{sous}" if sous else ""   # cles de widgets propres a chaque sous-liste
    if df.empty:
        if sous:
            st.info(tr("Aucun joueur de cette sous-liste ne correspond aux filtres.") if filtre_feux
                    else tr("Sous-liste vide : coche des joueurs plus bas (À répartir) ou dans une autre liste, "
                            "puis déplace-les ici."))
        else:
            st.info("Aucun joueur de cette liste ne correspond aux filtres des feux." if filtre_feux
                    else "Liste vide : classe des joueurs depuis Trier ou Alertes.")
        return
    if not vivant.empty:
        df = df.merge(vivant, on="playerId", how="left")
    for c_ in ("nom", "club", "archetype_courant", "squadId", "score"):
        if c_ not in df:
            df[c_] = np.nan
    df["nom"] = df["nom"].fillna(df["nom_liste"])
    df["club"] = df["club"].fillna(df["club_liste"])
    df["evalue"] = np.where(df["archetype_courant"].isna(), tr("absent du build"),
                            np.where(df["archetype_courant"] == arch, "",
                                     tr("évalué en") + " " + df["archetype_courant"].fillna("").astype(str)))
    _spec = df["position"].map(est_speciale) if "position" in df else pd.Series(False, index=df.index)
    df.loc[_spec, "evalue"] = df.loc[_spec, "position"].map(lib_speciale)   # 24/12/2026 : fiche speciale
    df["origine"] = df["source"].map({"excel": "Screening", "app": tr("Plateforme")}).fillna("")
    df["classe_le"] = pd.to_datetime(df["modifie_le"], errors="coerce")
    df["note"] = df["note"].fillna("")
    df = df.sort_values("score", ascending=False, na_position="last").reset_index(drop=True)
    # 25/11/2026 : 3 feux juste a droite du nom (modifiables ici), pays et niveau
    # passes a droite, case « ✓ » pour choisir les lignes (le tableau est editable).
    codes = feux_en_images(df)   # 19/12/2026 : icones V3 ; codes gardes pour la saisie et l'export
    # Σ feux retire de l'affichage (Alex, 25/11) : il reste dans le filtre et l'export.
    df = ajouter_sim_ref(df, arch)   # 09/12/2026 : Sim. <reference du poste> (SIM_REF)
    colonnes = [c_ for c_ in _colonnes_liste(df) if c_ != "choisir"]   # 03/12/2026 : commune avec Trier en liste
    # 24/12/2026 (Alex, cas Ikanga) : ligne d'une fiche speciale en gras.
    _gras = df["position"].map(est_speciale).fillna(False).astype(bool) if "position" in df else None
    donnees = df
    if _gras is not None and _gras.any():
        # Un Styler impose son propre texte a chaque case (les formats de column_config ne s'appliquent plus) :
        # memes formats que _config_colonnes_liste, 1 decimale pour les autres nombres (age, score...).
        _fmt = {"qualite": "{:.1f}", "minutes": "{:.0f}", "percentile": "{:.0f}", "progression": "{:+.1f}",
                "rang_mondial": "{:.0f}", "cote3": "{:.0f}", "score": SC_PY, "prog_saison": "{:+.1f}"}
        _fmt.update({c_: "{:.1f}" for c_ in df.select_dtypes("float").columns if c_ not in _fmt})
        donnees = (df.style.apply(lambda r: ["font-weight:800" if _gras.loc[r.name] else ""] * len(r), axis=1)
                   .format({c_: f for c_, f in _fmt.items() if c_ in df.columns}, na_rep=""))
    ev = st.dataframe(
        donnees, hide_index=True, width="stretch", height=min(560, 38 + 35 * len(df)),
        key=f"tri_liste_{arch}_{code}{sk}_{version}", column_order=colonnes,
        column_config=_config_colonnes_liste(), on_select="rerun", selection_mode=["multi-row", "single-cell"])
    # Feux : clic sur une case -> barre de saisie ; enregistres tout de suite, pour tous les comptes.
    feu_saisie_tableau(df, codes, ev, f"liste_{arch}_{code}{sk}")
    sel = sorted(int(i) for i in ev.selection.rows)
    ids_sel = [int(df.iloc[i]["playerId"]) for i in sel]
    a1, a2, a3, a4 = st.columns([2, 1.1, 1.1, 1.3], vertical_alignment="bottom")
    cibles = _tri_cibles(code, sous)   # 18/12/2026 : sous-listes de la meme liste en tete
    dest = a1.selectbox("Déplacer la sélection vers", cibles, key=f"tri_dest_{arch}_{code}{sk}",
                        format_func=_tri_cible_nom)   # menu : pas d'icone Material (emojis)
    if a2.button(f"Déplacer ({len(ids_sel)})", key=f"tri_dep_{arch}_{code}{sk}", disabled=not ids_sel,
                 width="stretch", help="Coche une ou plusieurs lignes du tableau."):
        cat_d, _, sous_d = dest.partition("|")
        for pid in ids_sel:
            if cat_d == TRI_A_TRIER:
                tri_classer(arch, pid, None, memoriser=False)
            else:
                tri_classer(arch, pid, cat_d, memoriser=False,
                            sous_liste=sous_d if sous_d in TRI_SOUS_LISTES else None)
        st.session_state["_tri_version"] = version + 1
        st.session_state["_message_listes"] = (
            f"{len(ids_sel)} joueur{'s' if len(ids_sel) > 1 else ''} → " + _tri_cible_nom(dest))
        st.rerun()
    if a3.button(":material/description: Ouvrir la fiche", key=f"tri_ouv_{arch}_{code}{sk}", width="stretch",
                 disabled=len(sel) != 1 or pd.isna(df.iloc[sel[0]]["squadId"]) if sel else True):
        _tri_ouvrir(df.iloc[sel[0]])
    a4.download_button("Exporter la liste (Excel)",
                       functools.partial(en_excel, df[colonnes + ["feux_total"]].assign(
                           **{c_: codes[c_] for c_ in codes}), nom_cat[:31]),
                       f"liste_{arch}_{code}{sk}.xlsx", key=f"tri_xls_{arch}_{code}{sk}", width="stretch")
    if len(sel) == 1:
        r = df.iloc[sel[0]]
        n1, n2 = st.columns([5, 1], vertical_alignment="bottom")
        note = n1.text_input(f"Note sur {r['nom']}", value=r["note"],
                             key=f"tri_note_{arch}_{int(r['playerId'])}")
        if n2.button("Enregistrer", key=f"tri_note_ok_{arch}_{code}{sk}", width="stretch"):
            tri_noter(arch, r["playerId"], note)
            st.session_state["_tri_version"] = version + 1
            st.session_state["_message_listes"] = f"Note enregistrée : {r['nom']}"
            st.rerun()
        # 26/11/2026 (Alex, cas Ibrahim Kanaté) : changer le joueur de poste, meme liste,
        # note conservee. Son profil suit alors le nouveau poste (tri_enrichir).
        p1, p2 = st.columns([5, 1], vertical_alignment="bottom")
        autre = p1.selectbox("Changer de poste (même liste)", [a for a in ARCHETYPES if a != arch],
                             key=f"tri_poste_{arch}_{code}{sk}",
                             format_func=lambda a: f"{a} — {tr(ARCHETYPES[a])}")
        if p2.button("Changer", key=f"tri_poste_ok_{arch}_{code}{sk}", width="stretch"):
            tri_classer(autre, r["playerId"], code, r["nom"], r["club"], memoriser=False,
                    sous_liste=r["sous_liste"] if pd.notna(r["sous_liste"]) else None)
            if r["note"]:
                tri_noter(autre, r["playerId"], r["note"])
            tri_classer(arch, r["playerId"], None, memoriser=False)
            st.session_state["_tri_version"] = version + 1
            st.session_state["_message_listes"] = f"{r['nom']} → {autre}"
            st.rerun()
        # 26/11/2026 (Alex) : une ligne cochee -> sa fiche resume sous le tableau
        # (ligne « vivante » du build, la meme que celle qui alimente le tableau).
        if not vivant.empty:
            _v = vivant[vivant["playerId"] == r["playerId"]]
            if not _v.empty:
                fiche_resume(_v.iloc[0], f"liste_{code}{sk}")
    elif len(sel) > 1 and not vivant.empty:
        # 14/12/2026 (Alex) : plusieurs lignes cochees -> leurs fiches resume l'une sous l'autre.
        _rs = [df.iloc[i] for i in sel]
        _vs = [vivant[vivant["playerId"] == r_["playerId"]] for r_ in _rs]
        _vs = [v_.iloc[0] for v_ in _vs if not v_.empty]
        c_a, c_b = st.columns([3, 1], vertical_alignment="center")
        c_a.markdown(f"##### {len(_vs)} " + tr("fiches côte à côte"))
        _cles = [(int(v_.playerId), int(v_.squadId), int(v_.iterationId), v_.position, v_.archetype_courant)
                 for v_ in _vs if pd.notna(v_.squadId)][:CMP_MAX]
        if c_b.button(":material/compare_arrows: " + tr("Tableau comparatif"), key=f"tri_cmp_{arch}_{code}{sk}",
                      width="stretch", disabled=len(_cles) < 2,
                      help=tr("Vue Comparer : tableau face à face (5 joueurs au plus).")):
            st.query_params["comparer"] = "|".join(_cle_texte(c_) for c_ in _cles)
            st.rerun()
        for v_ in _vs:
            fiche_resume(v_, f"liste_{code}{sk}_multi")
    else:
        st.caption("Coche des lignes (case à gauche) pour les déplacer ; une seule ligne pour ouvrir sa fiche ou "
                   "la noter. Feux : clique une case de feu, puis choisis la couleur ; enregistré pour tous les "
                   "comptes, modifiable aussi depuis la fiche complète du joueur.")


# ============================================================================
# GRAPHIQUES PAR THEMATIQUE (07/12/2026, demande d'Alex)
# ============================================================================
# Nuages de points prefaits (themes_graphiques.py) sur les joueurs retenus par les
# filtres de la barre laterale -- les MEMES lignes que le classement du Scouting
# saison (where/params) -- et les KPI bruts Impect de la table fait_kpi_theme
# (taux par 90 minutes, NON ajustes au niveau du championnat). Purement descriptif :
# rien de cet onglet n'entre dans un score.
try:
    import themes_graphiques as TG
except ImportError:          # module absent du deploiement : l'onglet affiche un message
    TG = None
GRAPH_MAX = 20_000           # au-dela, on garde les joueurs les mieux classes a la lecture choisie
GRAPH_RCSC = 374             # = RCSC_SQUAD_ID (defini plus bas, onglet maison)
GRAPH_ECHELLES = ["Valeurs", "Percentiles"]
GRAPH_COULEURS = {"Score": "percentile", "Âge": "age", "Niveau du club": "rating_club", "Aucune": None}
GRAPH_LIBRE = "Graphique libre"


def kpi_theme_dispo() -> bool:
    if TG is None:
        return False
    try:
        return "minutes_kpi" in _colonnes(TG.TABLE)
    except duckdb.Error:
        return False


def _sql_graphiques(cond: str) -> str:
    """Lignes de v_joueurs (colonnes CHAMPS, comme le classement) + KPI bruts du meme joueur-saison-poste."""
    vcols = _colonnes("v_joueurs")
    # colonnes deja rendues par CHAMPS (alias compris : pivot_score, qualite...) : pas de doublon de nom
    deja = set(requete(f"SELECT {CHAMPS} FROM v_joueurs LIMIT 0").columns)
    extra = "".join(f", {c}" for c in TG.COLONNES_VJ if c in vcols and c not in deja)
    # 07/12/2026 : physique SkillCorner (meme jointure que SCK_SELECT : joueur + saison, meilleur club)
    if SCK_FICHIER is not None and TG.COLONNES_SC:
        sc_dispo = _colonnes_skillcorner(str(SCK_FICHIER))
        extra += "".join(
            f", (SELECT max(s.{c}) FROM read_parquet('{_sck_chemin}') s WHERE s.playerId = v_joueurs.playerId "
            f"AND s.saison = v_joueurs.saison) AS sc_{c}" for c in TG.COLONNES_SC if c in sc_dispo)
    # un KPI ajoute au catalogue n'est dans la table qu'apres le prochain db_build : NULL en attendant
    kdispo = _colonnes(TG.TABLE)
    kcols = ", ".join(f"k.{c}" if c in kdispo else f"CAST(NULL AS DOUBLE) AS {c}"
                      for c in ["minutes_kpi"] + TG.KPI_BRUTS)
    return f"""SELECT j.*, {kcols}
        FROM (SELECT {CHAMPS}{extra} FROM v_joueurs WHERE {cond}
              ORDER BY {SC} DESC NULLS LAST LIMIT {GRAPH_MAX}) j
        LEFT JOIN {TG.TABLE} k ON k.playerId = j.playerId AND k.squadId = j.squadId
             AND k.iterationId = j.iterationId AND k.position = j.position"""


def donnees_graphiques() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(joueurs des filtres, reperes Charleroi). Les reperes ignorent les filtres sauf poste et saison :
    nos joueurs restent visibles meme quand l'age, les minutes ou les championnats les excluraient."""
    d = requete(_sql_graphiques(" AND ".join(where)), tuple(params))
    cond, prm = ["archetype = ?", "squadId = ?", "minutes_jouees >= 300"], [archetype, GRAPH_RCSC]
    if saison:
        cond.append(f"saison IN ({','.join('?' * len(saison))})")
        prm += list(saison)
    r = requete(_sql_graphiques(" AND ".join(cond)), tuple(prm))
    # 09/12/2026 (Alex) : + similarite aux joueurs de reference du poste (sim_<ref>, pct_sim_<ref>)
    return (ajouter_sim_ref(_piliers_graphiques(d), archetype),
            ajouter_sim_ref(_piliers_graphiques(r), archetype))


@st.cache_data(show_spinner=False)
def _colonnes_skillcorner(chemin: str) -> frozenset:
    return frozenset(connexion().execute(f"DESCRIBE SELECT * FROM read_parquet('{chemin.replace(chr(39), chr(39) * 2)}')")
                     .df()["column_name"])


@st.cache_data(show_spinner=False)
def piliers_du_poste(arch: str) -> list[str]:
    """Piliers calcules pour ce poste (table fait_pilier) : seuls ceux-la sont proposes dans le graphique libre."""
    try:
        return requete("SELECT DISTINCT pilier FROM fait_pilier WHERE archetype = ?", (arch,))["pilier"].tolist()
    except duckdb.Error:
        return []


def _piliers_graphiques(d: pd.DataFrame) -> pd.DataFrame:
    """07/12/2026 (Alex) : ajoute pil_<pilier> = percentile du pilier au poste, ajuste au niveau du club comme
    dans la fiche (ajuster_piliers, ici vectorise : meme interpolation sur les quantiles du pool)."""
    if d.empty:
        return d
    ids = sorted({int(i) for i in d["iterationId"].dropna()})
    try:
        p = _requete(f"""SELECT f.playerId, f.squadId, f.iterationId, f.position, f.pilier, f.percentile,
                s.club_rating_transformed AS eff, {_SQL_L.format(a='s')} AS L, {_SQL_R.format(a='s')} AS R
            FROM fait_pilier f JOIN fait_joueur_saison s USING (playerId, squadId, iterationId, position, archetype)
            WHERE f.archetype = ? AND f.iterationId IN ({','.join(map(str, ids))})""",
                     (archetype,), _base_courante())
    except duckdb.Error:
        return d
    kn = k_piliers()
    q = _quantiles_piliers(float(kn), _base_courante()) if kn and COEFS_PILIERS_NIVEAU else {}
    for pil, g in p.groupby("pilier"):
        coef, qq = _coef_pilier(archetype, pil), q.get((str(archetype), pil))
        if not _a_coef(coef) or qq is None:
            continue
        rang = np.interp(g["percentile"] + decalage_niveau(coef, kn, g["eff"], g["L"], g["R"]), qq[0], _GRILLE_Q)
        adj = np.round(np.interp(rang, _GRILLE_Q, qq[1]), 1)
        p.loc[g.index, "percentile"] = np.where(g["percentile"].notna() & g["eff"].notna(), adj, g["percentile"])
    cles = ["playerId", "squadId", "iterationId", "position"]
    w = p.pivot_table(index=cles, columns="pilier", values="percentile", aggfunc="first")
    w.columns = [f"pil_{c}" for c in w.columns]
    return d.merge(w.reset_index(), on=cles, how="left")


def _pct_contre(ref: pd.Series, v: pd.Series, sens: int) -> pd.Series:
    """Percentile de chaque valeur de v parmi ref, oriente (100 = meilleur, rang moyen pour les ex aequo)."""
    r = np.sort((pd.to_numeric(ref, errors="coerce") * sens).dropna().to_numpy())
    w = (pd.to_numeric(v, errors="coerce") * sens).to_numpy(dtype=float)
    if not len(r):
        return pd.Series(np.nan, index=v.index)
    p = (np.searchsorted(r, w, side="left") + np.searchsorted(r, w, side="right")) / 2 / len(r) * 100
    return pd.Series(np.where(np.isnan(w), np.nan, p), index=v.index)


def _preparer_nuage(d: pd.DataFrame, x: str, y: str) -> tuple[pd.DataFrame, int]:
    """Lignes affichables : les deux valeurs connues et, pour un ratio, assez de tentatives sur la saison."""
    f = d.copy()
    f["_x"], f["_y"] = TG.calculer(f, x), TG.calculer(f, y)
    ok = f["_x"].notna() & f["_y"].notna()
    n = int(ok.sum())
    for cle in (x, y):
        vol = TG.volume(f, cle)
        if vol is not None:
            ok &= vol.fillna(0) >= TG.METRIQUES[cle]["vmin"]
    return f[ok], n - int(ok.sum())


def _fmt_metrique(cle: str):
    f = TG.METRIQUES[cle]["fmt"]
    return lambda v: "—" if pd.isna(v) else format(float(v), f)


def _fig_nuage(f: pd.DataFrame, r: pd.DataFrame | None, x: str, y: str, pct: bool, couleur: str,
               n_noms: int, evidence: list[str], taille_minutes: bool, hauteur: int = 640,
               petite: bool = False) -> tuple[go.Figure, list]:
    """Nuage X / Y. En haut a droite = mieux sur les deux axes (axe inverse quand moins est mieux).
    Renvoie la figure et, pour chaque trace, l'index des lignes de f (clic -> fiche)."""
    mx, my = TG.METRIQUES[x], TG.METRIQUES[y]
    f = f.copy()
    f["_px"], f["_py"] = _pct_contre(f["_x"], f["_x"], mx["sens"]), _pct_contre(f["_y"], f["_y"], my["sens"])
    cx, cy = ("_px", "_py") if pct else ("_x", "_y")
    fx, fy = _fmt_metrique(x), _fmt_metrique(y)
    hover = ("<b>%{customdata[0]}</b><br>%{customdata[1]} · %{customdata[2]} %{customdata[3]}<br>"
             + tr("Âge") + " %{customdata[4]} · %{customdata[5]} min<br>"
             + tr(mx["lib"]) + " : %{customdata[6]} (P%{customdata[8]})<br>"
             + tr(my["lib"]) + " : %{customdata[7]} (P%{customdata[9]})<extra></extra>")

    def donnees(t: pd.DataFrame):
        return np.column_stack([t["nom"].astype(str), t["club"].astype(str), t["competition"].astype(str),
                                t["saison"].astype(str), t["age"].map(lambda a: "—" if pd.isna(a) else f"{a:.0f}"),
                                t["minutes"].map(lambda m: "—" if pd.isna(m) else f"{m:.0f}"),
                                t["_x"].map(fx), t["_y"].map(fy),
                                t["_px"].map(lambda p: "—" if pd.isna(p) else f"{p:.0f}"),
                                t["_py"].map(lambda p: "—" if pd.isna(p) else f"{p:.0f}")])

    pop = f[f["squadId"] != GRAPH_RCSC]
    fig, traces = go.Figure(), []
    col = GRAPH_COULEURS.get(couleur)
    if col and col in pop.columns and pd.to_numeric(pop[col], errors="coerce").notna().any():
        cv = pd.to_numeric(pop[col], errors="coerce")
        bornes = (17, 35) if col == "age" else (0, 100) if col == "percentile" else \
            (float(cv.quantile(.05)), float(cv.quantile(.95)))
        teinte = dict(color=cv, colorscale="RdYlGn_r" if col == "age" else "RdYlGn", cmin=bornes[0], cmax=bornes[1],
                      showscale=not petite, colorbar=dict(title=dict(text=tr(couleur), side="right"),
                                                          thickness=10, len=0.55, x=1.01))
    else:
        teinte = dict(color="#8E9195")
    if taille_minutes:
        m = pd.to_numeric(pop["minutes"], errors="coerce")
        etendue = max(float(m.max() - m.min()), 1.0) if m.notna().any() else 1.0
        taille = (4 + 9 * ((m - m.min()) / etendue).clip(0, 1)).fillna(6)
    else:
        taille = pd.Series(7.0, index=pop.index)
    if petite:
        taille = taille * 0.8
    fig.add_trace(go.Scattergl(x=pop[cx], y=pop[cy], mode="markers", customdata=donnees(pop), hovertemplate=hover,
                               marker=dict(size=taille, opacity=0.72, line=dict(width=0), **teinte),
                               showlegend=False, name=""))
    traces.append(pop.index)

    # Noms : les extremes de chaque axe et les meilleurs compromis (somme des percentiles).
    if n_noms and len(pop):
        k = max(1, n_noms // 4)
        choix = pop["_px"].nlargest(k).index.union(pop["_py"].nlargest(k).index)
        reste = n_noms - len(choix)
        if reste > 0:
            choix = choix.union((pop["_px"] + pop["_py"]).drop(choix).nlargest(reste).index)
        e = pop.loc[choix]
        fig.add_trace(go.Scatter(x=e[cx], y=e[cy], mode="markers+text", text=e["nom"], textposition="top center",
                                 textfont=dict(size=9 if petite else 10, color=_ENCRE),
                                 marker=dict(size=taille.loc[choix] + 3, color="rgba(0,0,0,0)",
                                             line=dict(width=1.2, color=_ENCRE)),
                                 customdata=donnees(e), hovertemplate=hover, showlegend=False, name=""))
        traces.append(e.index)
    # Joueurs mis en evidence (noms tapes dans « Mettre en evidence »).
    if evidence:
        noms = pop["nom"].astype(str).map(_plier)
        e = pop[noms.map(lambda n: any(t in n for t in evidence))]
        if len(e):
            fig.add_trace(go.Scatter(x=e[cx], y=e[cy], mode="markers+text", text="<b>" + e["nom"] + "</b>",
                                     textposition="bottom center", textfont=dict(size=11, color=_ENCRE),
                                     marker=dict(symbol="star", size=15, color=_ENCRE, line=dict(width=1, color="#FFF")),
                                     customdata=donnees(e), hovertemplate=hover, name=tr("Mis en évidence")))
            traces.append(e.index)
    # Reperes Charleroi (requete a part : visibles meme hors filtres), percentiles parmi la selection.
    if r is not None and len(r):
        r = r.copy()
        r["_px"], r["_py"] = _pct_contre(f["_x"], r["_x"], mx["sens"]), _pct_contre(f["_y"], r["_y"], my["sens"])
        fig.add_trace(go.Scatter(x=r[cx], y=r[cy], mode="markers+text", text=r["nom"], textposition="bottom center",
                                 textfont=dict(size=10, color=_ENCRE),
                                 marker=dict(symbol="diamond", size=12, color="#FFFFFF", line=dict(width=2, color=_ENCRE)),
                                 customdata=donnees(r), hovertemplate=hover, name="Sporting Charleroi"))
        traces.append(None)            # reperes : pas de fiche par clic (lignes hors selection)

    mvx, mvy = (50.0, 50.0) if pct else (float(f["_x"].median()), float(f["_y"].median()))
    fig.add_vline(x=mvx, line_dash="dot", line_color="#A8ABAF", line_width=1)
    fig.add_hline(y=mvy, line_dash="dot", line_color="#A8ABAF", line_width=1)
    fig.add_annotation(xref="paper", yref="paper", x=1, y=1, xanchor="right", yanchor="top", showarrow=False,
                       text="↗ " + tr("fort sur les deux axes"), font=dict(size=10, color=_GRIS))

    def titre_axe(m: dict) -> str:
        t = tr(m["lib"])
        if pct:
            return t + " — " + tr("percentile")
        return t + (" — " + tr("axe inversé") if m["sens"] < 0 else "")

    for maj, m in ((fig.update_xaxes, mx), (fig.update_yaxes, my)):
        maj(title=dict(text=titre_axe(m)), zeroline=False,
            range=[-3, 103] if pct else None,
            autorange=False if pct else ("reversed" if m["sens"] < 0 else True))
    fig.update_layout(height=hauteur, margin=dict(t=10, b=10, l=10, r=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(size=11)),
                      showlegend=not petite)
    return fig, traces


def _tableau_nuage(f: pd.DataFrame, x: str, y: str) -> pd.DataFrame:
    """Les joueurs du nuage, du meilleur compromis X + Y au moins bon (percentiles orientes)."""
    mx, my = TG.METRIQUES[x], TG.METRIQUES[y]
    px_, py_ = _pct_contre(f["_x"], f["_x"], mx["sens"]), _pct_contre(f["_y"], f["_y"], my["sens"])
    t = pd.DataFrame({"Joueur": f["nom"], "Club": f["club"], "Championnat": f["competition"], "Saison": f["saison"],
                      "Âge": f["age"], "Minutes": f["minutes"], mx["lib"]: f["_x"].astype(float).round(3),
                      "Percentile · " + mx["lib"]: px_.round(0)}, index=f.index)
    if y != x:
        t[my["lib"]] = f["_y"].astype(float).round(3)
        t["Percentile · " + my["lib"]] = py_.round(0)
    t[COURT] = f["score"]
    return t.loc[(px_ + (py_ if y != x else 0)).sort_values(ascending=False).index]


def _axe_avec_recherche(col, label: str, options: list, defaut: str, lib, key: str) -> str:
    """08/12/2026 : champ de recherche au-dessus de la liste d'un axe du graphique libre.
    Recherche sans accents, tous les mots tapes doivent figurer dans le groupe ou le libelle (FR ou EN) ;
    la liste deroulante ne propose plus que les metriques trouvees."""
    q = col.text_input(label, key=f"{key}_q", placeholder="Rechercher une métrique (ex. duel, centre, xG)")
    mots = _plier(q).split()
    filtrees = options
    if mots:
        filtrees = [k for k in options
                    if all(w in _plier(" ".join((TG.METRIQUES[k]["groupe"], TG.METRIQUES[k]["lib"],
                                                 TG.METRIQUES[k]["en"]))) for w in mots)]
        if not filtrees:
            col.caption("Aucune métrique ne correspond : liste complète affichée.")
            filtrees = options
    # Valeur gardee si elle est encore dans la liste filtree, sinon premiere metrique trouvee
    if st.session_state.get(key) not in filtrees:
        st.session_state[key] = defaut if defaut in filtrees else filtrees[0]
    return col.selectbox(label, filtrees, format_func=lib, key=key, label_visibility="collapsed")


def _choix_graphique() -> tuple[str, str, str, str, list]:
    """Thematique, graphique prefait (ou axes libres). Renvoie titre, question, x, y, graphes du theme."""
    noms = [t[0] for t in TG.THEMES] + [GRAPH_LIBRE]
    theme = st.pills("Thématique", noms, default=noms[0], key="gr_theme") or noms[0]
    if theme == GRAPH_LIBRE:
        # 07/12/2026 : seulement les mesures qui existent pour ce poste (piliers du poste, pivot = 9,
        # SkillCorner si le fichier est la ; 09/12/2026 : similarite = references du poste seulement)
        pil = set(piliers_du_poste(archetype))
        sims = {c for _, _, s, _ in refs_poste(archetype) for c in (f"sim_{s}", f"pct_sim_{s}")}
        options = [k for k, m in TG.METRIQUES.items()
                   if not (m["source"] == "pilier" and m["calc"][4:] not in pil)
                   and not (m["source"] == "sim" and m["calc"] not in sims)
                   and not (m["groupe"] == "Pivot aérien (9)" and archetype != "NINE")
                   and not (m["source"] == "sc" and SCK_FICHIER is None)]
        lib = lambda k: f"{tr(TG.METRIQUES[k]['groupe'])} · {tr(TG.METRIQUES[k]['lib'])}"   # noqa: E731
        c1, c2 = st.columns(2)
        x = _axe_avec_recherche(c1, "Axe horizontal", options, "po_passe", lib, "gr_x")
        y = _axe_avec_recherche(c2, "Axe vertical", options, "pd_passe", lib, "gr_y")
        return f"{tr(TG.METRIQUES[x]['lib'])} × {tr(TG.METRIQUES[y]['lib'])}", "", x, y, []
    graphes = next(g for t, _, g in TG.THEMES if t == theme)
    titres = [g[0] for g in graphes]
    titre = st.radio("Graphique", titres, horizontal=True, key=f"gr_g_{theme}") or titres[0]
    g = graphes[titres.index(titre)]
    return g[0], g[2], g[4], g[5], graphes


def vue_graphiques() -> None:
    st.subheader("Graphiques par thématique")
    if not kpi_theme_dispo():
        st.info("Les KPI de cet onglet ne sont pas encore dans la base : ils arrivent avec la prochaine "
                "construction (db_build.py, cycle de nuit).")
        return
    st.caption("Chaque point est un joueur-saison retenu par les filtres de la barre latérale (poste, saison, "
               "championnats, âge, minutes…). Valeurs Impect par 90 minutes, **non ajustées au niveau du "
               "championnat** : pour comparer à périmètre égal, filtre par pays ou par niveau de division, ou "
               "colore les points par niveau du club. Clique un point ou une ligne du tableau pour ouvrir la fiche.")
    titre, question, x, y, graphes = _choix_graphique()
    with st.expander("Réglages du graphique", expanded=False):
        o1, o2, o3 = st.columns(3)
        echelle = o1.segmented_control("Échelle", GRAPH_ECHELLES, default=GRAPH_ECHELLES[0], key="gr_echelle",
                                       help="Valeurs : unités Impect (par 90, %). Percentiles : rang parmi les "
                                            "joueurs affichés, 100 = meilleur, ce qui écarte l'effet des "
                                            "valeurs extrêmes.") or GRAPH_ECHELLES[0]
        couleur = o2.selectbox("Couleur des points", list(GRAPH_COULEURS), key="gr_couleur",
                               help="Score : percentile de la lecture choisie au poste. Âge : vert = jeune. "
                                    "Niveau du club : rating Impect du club, vert = plus fort.")
        n_noms = o3.slider("Noms affichés", 0, 40, 12, key="gr_noms",
                           help="Les meilleurs de chaque axe et les meilleurs compromis des deux.")
        o4, o5, o6 = st.columns(3)
        taille_min = o4.toggle("Taille selon les minutes", value=True, key="gr_taille",
                               help="Un gros point = beaucoup de minutes, donc une valeur plus fiable.")
        reperes = o5.toggle("Repères Charleroi", value=True, key="gr_rcsc",
                            help="Nos joueurs du même poste et des mêmes saisons (300 minutes et plus), même "
                                 "s'ils sortent des autres filtres. Percentiles calculés parmi les joueurs "
                                 "affichés.")
        mosaique = o6.toggle("Vue d'ensemble du thème", value=False, key="gr_mosaique", disabled=not graphes,
                             help="Tous les graphiques de la thématique, en petit.")
        evid = st.text_input("Mettre en évidence", key="gr_evidence",
                             placeholder="noms séparés par des virgules, ex. Lázaro, Granaas")
    evidence = [_plier(t.strip()) for t in evid.split(",") if t.strip()]
    pct = echelle == "Percentiles"

    with st.spinner("Chargement des joueurs…"):
        d, r = donnees_graphiques()
    if d.empty:
        st.info("Aucun joueur avec ces filtres.")
        return
    if len(d) >= GRAPH_MAX:
        st.caption(f"Plus de {GRAPH_MAX:,} joueurs : seuls les {GRAPH_MAX:,} premiers à la lecture choisie sont "
                   "affichés.".replace(",", " "))

    if mosaique and graphes:
        for i in range(0, len(graphes), 2):
            cols = st.columns(2)
            for c, g in zip(cols, graphes[i:i + 2]):
                f, _ = _preparer_nuage(d, g[4], g[5])
                rr = _preparer_nuage(r, g[4], g[5])[0] if reperes and len(r) else None
                with c:
                    st.markdown(f"**{g[0]}**")
                    st.caption(g[2])
                    if f.empty:
                        st.caption("Pas assez de joueurs mesurés.")
                        continue
                    fig, _ = _fig_nuage(f, rr, g[4], g[5], pct, couleur, min(n_noms, 6), evidence, taille_min,
                                        hauteur=380, petite=True)
                    st.plotly_chart(fig, width="stretch", key=f"gr_mini_{g[4]}_{g[5]}")
        return

    f, ecartes = _preparer_nuage(d, x, y)
    rr = _preparer_nuage(r, x, y)[0] if reperes and len(r) else None
    st.markdown(f"**{titre}**")
    if question:
        st.caption(question)
    if f.empty:
        st.info("Aucun joueur n'a les deux mesures avec ces filtres.")
        return
    fig, traces = _fig_nuage(f, rr, x, y, pct, couleur, n_noms, evidence, taille_min)
    ev = st.plotly_chart(fig, width="stretch", key="gr_fig", on_select="rerun", selection_mode="points")
    mx, my = TG.METRIQUES[x], TG.METRIQUES[y]
    aides = [f"**{tr(m['lib'])}** : {tr(m['aide'])}" for m in ((mx, my) if x != y else (mx,)) if m["aide"]]
    note = tr("{0} joueurs affichés").format(len(f)) + (
        " · " + tr("{0} écartés : ratio calculé sur trop peu de tentatives").format(ecartes) if ecartes else "")
    st.caption("  \n".join(aides + [note]))

    # Clic sur un point -> fiche ; sinon ligne cochee du tableau.
    choisi = None
    try:
        pts = ev.selection.points if ev else []
    except AttributeError:
        pts = []
    if pts:
        p0 = pts[0]
        n_trace, i_point = p0.get("curve_number"), p0.get("point_index", p0.get("point_number"))
        if n_trace is not None and i_point is not None and n_trace < len(traces) and traces[n_trace] is not None:
            choisi = traces[n_trace][int(i_point)]
    t = _tableau_nuage(f, x, y)
    cfg = {c: st.column_config.ProgressColumn(c, min_value=0, max_value=100, format="%d")
           for c in t.columns if c.startswith("Percentile · ")}
    cfg["Âge"] = st.column_config.NumberColumn("Âge", format="%.0f")
    ev_t = st.dataframe(t, hide_index=True, width="stretch", height=380, key="gr_tableau", on_select="rerun",
                        selection_mode="single-row", column_config=cfg)
    st.download_button("Télécharger le tableau (CSV)", en_csv(t), file_name=f"graphique_{archetype}_{x}_{y}.csv",
                       mime="text/csv", key="gr_csv")
    sel = ev_t.selection["rows"] if ev_t and "rows" in ev_t.selection else []
    if choisi is None and sel:
        choisi = t.index[sel[0]]
    if choisi is not None and choisi in f.index:
        st.divider()
        carte_joueur(f.loc[choisi])


club_param = st.query_params.get("club")
fiche_param = st.query_params.get("fiche")
cmp_param = st.query_params.get("comparer")   # 11/12/2026

# Chaque vue s'affiche dans l'onglet ouvert. Une fiche ou un effectif ouvert
# depuis le Monitoring y reste : le bouton retour ramene au classement.
with ({"trier": sous_trier, "alerte": sous_alerte, "listes": sous_listes}[TRI_VUE] if VUE_TRI else
      onglet_mon if MONITORING else
      onglet_graph if VUE_GRAPH else
      onglet_rcsc if VUE_RCSC else
      onglet_pression if VUE_PRESSION else
      onglet_accueil if onglet_accueil.open else onglet_saison):
    # Rappel visible sur chaque vue : un Score lu avec des poids modifies ne doit
    # jamais pouvoir etre pris pour le Score d'origine.
    if POIDS_MODIFIES:
        st.info(f"**Poids modifiés** — âge {K_AGE * 100:.0f} %, niveau du club {K_NIVEAU * 100:.0f} %. "
                "Score, Score hors âge, rangs et percentiles sont recalculés avec ces poids ; la Qualité "
                "actuelle est inchangée. Réglage dans la barre latérale, « Poids de l'âge et du niveau ».",
                icon=":material/tune:")
    # ----------------------------------------------------------------- vue fiche
    # Ouverte depuis "Ses autres saisons" : prime sur la vue club et la recherche,
    # le bouton retour ramene la ou l'on etait (effectif du club ou recherche).
    if st.session_state.pop("cmp_dialogue_differe", False):   # 12/12/2026 : ⚖️ clique dans la barre laterale
        dialogue_comparer()
    if cmp_param:
        vue_comparaison(cmp_param)
    elif fiche_param:
        try:
            _p, _s, _i, _pos, _a = fiche_param.split("~")
            cle_fiche = (int(_p), int(_s), int(_i), _pos, _a)
        except ValueError:
            cle_fiche = None
        ligne = (requete(f"""SELECT {CHAMPS} FROM v_joueurs
            WHERE playerId=? AND squadId=? AND iterationId=? AND position=? AND archetype=?""", cle_fiche)
                 if cle_fiche else pd.DataFrame())
        if st.button("← Retour à l'effectif" if club_param else
                     "← Retour au tri" if VUE_TRI else "← Retour à la recherche"):
            del st.query_params["fiche"]
            st.rerun()
        if ligne.empty:
            st.error("Fiche introuvable : le lien vient peut-être d'avant une mise à jour des données.")
        elif ALERTE and (m_alerte := ligne_alerte(int(ligne.iloc[0].playerId))) is not None:
            # Ouverte depuis les Alertes : fiche de saison + matchs de la periode (comme le Monitoring).
            carte_monitoring(m_alerte)
        else:
            carte_joueur(ligne.iloc[0])

    # ----------------------------------------------------------------- vue club
    elif club_param:
        squad_id, iter_id = (int(x) for x in club_param.split("-"))
        entete = requete("""SELECT club, competition, saison, pays, niveau,
                round(club_rating,3) AS rating, count(*) AS lignes
            FROM v_joueurs WHERE squadId=? AND iterationId=? GROUP BY ALL""", (squad_id, iter_id))
        if entete.empty:
            st.error("Club introuvable."); st.stop()
        e = entete.iloc[0]
        if st.button("← Retour à la recherche"):
            st.query_params.clear(); st.rerun()
        st.markdown("#### Effectif")
        st.title(str(e.club))
        st.caption(f"{e.competition} · {e.saison}"
                   + (f" · {e.pays}" if pd.notna(e.pays) else "")
                   + f" · rating club {n_(e.rating, '{:.3f}')}")

        effectif = requete(f"""SELECT {CHAMPS} FROM v_joueurs
            WHERE squadId=? AND iterationId=?
            QUALIFY row_number() OVER (PARTITION BY playerId ORDER BY {SC} DESC) = 1
            ORDER BY position, {SC} DESC""", (squad_id, iter_id))
        m1, m2, m3 = st.columns(3)
        m1.metric("Joueurs", len(effectif))
        m2.metric(f"{COURT} médiane", n_(effectif["score"].median(), SC_PY))
        m3.metric("Âge médian", n_(effectif["age"].median()))
        st.caption(":material/touch_app: Clique sur une ligne pour ouvrir la fiche du joueur.")
        ev = st.dataframe(
            effectif, hide_index=True, width="stretch", height=430, key="effectif",
            on_select="rerun", selection_mode="single-row",
            column_order=["nom", "poste", "archetype_courant", "profil_principal", "score", "age", "minutes",
                          "pied_fort", "performance", "progression"],
            column_config={"score": st.column_config.ProgressColumn(
                lecture, min_value=SC_MIN, max_value=SC_MAX, format=SC_FMT),
                "archetype_courant": st.column_config.TextColumn("Archétype"),
                "profil_principal": st.column_config.TextColumn("Profil RCSC")})
        st.divider()
        sel = ev.selection["rows"] if ev and "rows" in ev.selection else []
        carte_joueur(effectif.iloc[sel[0] if sel else 0])

    elif VUE_TRI:
        # Nouveau systeme de shortlists par poste (25/11/2026)
        {"trier": vue_trier, "alerte": vue_alerte, "listes": vue_listes}[TRI_VUE]()

    elif MONITORING:
        vue_monitoring()

    elif VUE_GRAPH:
        vue_graphiques()

    elif VUE_RCSC or VUE_PRESSION or VUE_JEUNES or VUE_ACCUEIL:
        # L'onglet maison se dessine dans son propre bloc plus bas : ici on ne
        # fait rien, surtout pas le classement (ses donnees ne sont meme pas
        # calculees quand cet onglet est ouvert).
        pass

    else:
        # ------------------------------------------------------------- vue joueurs
        if RECHERCHE:
            st.markdown("#### " + tr("Recherche · tous les postes, toutes les saisons, filtres ignorés"))
            st.title(f"« {recherche.strip()} »")
        else:
            st.markdown(f"#### Classement {archetype}")
            st.title(ARCHETYPES[archetype])
        rayures(fine=True)
        # 26/12/2026 (Alex) : classement de la saison ou cote sur 3 saisons ; apercu du joueur a cote de la liste
        _b1, _b2 = st.columns([3, 1], vertical_alignment="center")
        _vue_c = "Cette saison"
        if COTE_FICHIER is not None and not RECHERCHE:
            _vue_c = _b1.segmented_control("Vue", ["Cette saison", "Sur 3 saisons"], default="Cette saison", key="scouting_vue",
                                           label_visibility="collapsed") or "Cette saison"
        if _vue_c == "Sur 3 saisons":
            vue_cote()
            st.stop()
        _a_cote = _b2.toggle("Aperçu à côté", key="scouting_a_cote",
                             help="Liste à gauche, essentiel du joueur et boutons de classement à droite.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Joueurs trouvés", f"{total}")
        c2.metric(f"{COURT} médiane", n_(stats["med"], SC_PY))
        c3.metric(f"Meilleure {COURT.lower()}", n_(stats["max_"], SC_PY))
        c4.metric("Âge médian", n_(stats["age_med"]))

        if res.empty:
            st.warning("Aucune fiche à ce nom." if RECHERCHE else "Aucun joueur ne correspond à ces filtres.")
            st.stop()

        res = res.copy()
        if not RECHERCHE:
            res["archetype_courant"] = archetype
        # Repere d'echantillon reduit : seulement si le filtre laisse passer des
        # joueurs sous MINUTES_FIABLES (au reglage par defaut, la colonne n'existe pas).
        _reduits = res["minutes"].map(echantillon_reduit)
        _col_prudence = []
        if minutes_min < MINUTES_FIABLES and _reduits.any():
            res["prudence"] = _reduits.map({True: "⚠", False: ""})
            _col_prudence = ["prudence"]
        # ❗ Alerte 400 min (onglet Tri & listes -> Alertes) : seulement si un joueur de la page l'est.
        _col_alerte = []
        if (_al := res["playerId"].isin(ids_alerte_400(archetype))).any():
            res["alerte_400"] = _al.map({True: "❗", False: ""})   # 05/12 : picto seul (colonne serree)
            _col_alerte = ["alerte_400"]
        # 05/12/2026 (Alex) : feux du tri affiches comme dans les Listes (lecture seule ; on les pose dans Tri & listes).
        _feux = tri_feux(res["playerId"]).set_index("playerId")
        for c_ in TRI_FEUX:
            res[f"feu_{c_}"] = res["playerId"].astype("int64").map(_feux[f"feu_{c_}"])
        feux_en_images(res)   # 19/12/2026 : icones V3
        premier, dernier = page * PAR_PAGE + 1, page * PAR_PAGE + len(res)
        if profil_id:
            _tri = "correspondance au profil" if tri_profil == "Correspondance" else lecture.lower()
            st.caption(f"Joueurs **{premier} à {dernier}** sur {total} qui correspondent au profil "
                       f"**{_choix_profil}**, classés par {_tri}. :material/touch_app: Clique sur une ligne pour ouvrir la fiche.")
            _colonnes_profil = ["corr_profil"]
        elif tri_pivot:
            st.caption(f"Joueurs **{premier} à {dernier}** sur {total}, classés par pivot aérien (score en bêta). "
                       ":material/touch_app: Clique sur une ligne pour ouvrir la fiche du joueur.")
            _colonnes_profil = ["profil_principal"]
        else:
            st.caption(("Saison la plus récente d'abord. " if RECHERCHE else
                        f"Joueurs **{premier} à {dernier}** sur {total}, classés par {lecture.lower()}. ")
                       + ":material/touch_app: Clique sur une ligne pour ouvrir la fiche du joueur.")
            _colonnes_profil = ["profil_principal"]
        _colonnes_pivot = (["pivot_score_pct", "pivot_n", "pivot_par90", "pivot_fiabilite_classe"]
                           if archetype == "NINE" and "pivot_score" in res else [])
        # Piliers CPA (indicatifs, hors score) : score vide si la fiabilite du pilier est faible
        _colonnes_cpa = []
        if "cpa_centreur_score" in res:
            _f = lambda c: res[c].map(CPA_FIAB_COURT).fillna("–")  # noqa: E731
            _rec = res.cpa_rec_off_fiabilite_classe.map(CPA_FIAB_COURT).fillna("–") + "/" + \
                res.cpa_rec_def_fiabilite_classe.map(CPA_FIAB_COURT).fillna("–")
            res["fiab_cpa"] = ("Centre " + _f("cpa_centreur_fiabilite_classe") + " · Récep. " + _rec
                               + " · CF " + _f("cpa_cfd_fiabilite_classe"))
            _colonnes_cpa = ["cpa_centreur_score_pct", "cpa_receveur_score_pct", "cpa_cfd_score_pct", "fiab_cpa"]
        _colonnes_sck = [c for c in (f"sc_{k}" for k, _ in SCK_SCORES) if c in res]   # 02/12/2026
        if sck_tri:
            st.caption(f"Tri par score SkillCorner : {dict(SCK_SCORES)[sck_tri]}.")
        # 05/12/2026 (Alex) : memes colonnes, meme ordre et memes largeurs que l'onglet Listes (_colonnes_liste),
        # + Alerte et ⚠ apres le nom ; colonnes propres au poste / au scouting apres « Pied fort ».
        res = ajouter_sim_ref(res, archetype)   # 09/12/2026 : Sim. <reference du poste> (SIM_REF)
        _ordre = []
        for c_ in _colonnes_liste(res, liste=False):
            _ordre += (["nom"] + _col_alerte + _col_prudence if c_ == "nom" else
                       _colonnes_profil if c_ == "profil_principal" else
                       ["pied_fort"] + (["role_milieu"] if archetype in ("SIX", "EIGHT") else [])
                       + _colonnes_pivot + _colonnes_cpa + _colonnes_sck if c_ == "pied_fort" else [c_])
        _ordre += ["aj_niveau", "aj_age", "aj_traduction", "coef_adv"]
        _cfg_liste = {k: v for k, v in _config_colonnes_liste(serre=True).items()
                      if k != "progression"}   # aide du scouting gardee
        _g_liste, _d_liste = st.columns([1.12, 1], gap="medium") if _a_cote else (st.container(), None)
        if _a_cote:
            _ordre = ["nom", *(["archetype_courant", "saison"] if RECHERCHE else []), "club", "age", "minutes", "score",
                      "percentile", "competition", *([] if RECHERCHE else ["saison"])]
            _cfg_liste = {**_cfg_liste, "nom": st.column_config.TextColumn("Nom", width=120),
                          "club": st.column_config.TextColumn("Club", width=100)}
        elif RECHERCHE:
            _ordre.insert(1, "archetype_courant")
        if RECHERCHE:
            _cfg_liste["archetype_courant"] = st.column_config.TextColumn("Poste", width=56)
        event = _g_liste.dataframe(
            res, hide_index=True, width="stretch", height=(min(760 if _a_cote else 430, 35 * (len(res) + 1) + 3) if RECHERCHE else 760 if _a_cote else 430),
            key=f"tableau_{page}_{'r' if RECHERCHE else ''}{'c' if _a_cote else ''}",
            on_select="rerun", selection_mode="single-row",
            column_order=_ordre,
            column_config={**SCK_CONFIG,
                "contrat_fin": st.column_config.DateColumn(
                    "Fin contrat", format="MM/YYYY",
                    help="Fin de contrat selon Impect. Vide = non renseignée."),
                "pivot_score_pct": st.column_config.ProgressColumn(
                    "Pivot aérien (bêta)", min_value=0, max_value=100, format="P%.0f",
                    help="Percentile du score de pivot aérien parmi les avant-centres de la saison (score déjà ramené "
                         "vers 50 quand il a disputé peu de ballons). Score 0-100 et détail dans la fiche."),
                "pivot_n": st.column_config.NumberColumn(
                    "Ballons aériens", format="%d",
                    help="Ballons aériens joués vers l'avant dans la zone, dont il est le premier concerné "
                         "(gagnés ou perdus en duel), sur la saison."),
                "pivot_par90": st.column_config.NumberColumn(
                    "Par 90", format="%.1f", help="Ballons aériens disputés dans la zone par 90 minutes."),
                "cpa_centreur_score_pct": st.column_config.ProgressColumn(
                    "Centreur CPA", min_value=0, max_value=100, format="P%.0f",
                    help='Centreur sur coups de pied arrêtés (percentile parmi les joueurs au score publié ; score 0-100 dans la fiche) : centres directs sur corner et coups francs indirects centrés, jeu court exclu. xG des tirs dans les 5 s, 1er contact gagné par un coéquipier, tir obtenu, buts par centre, pxT, volume. Toute la carrière (saisons récentes plus lourdes). Vide si trop peu de centres pour un score fiable. Indicatif, hors score.'),
                "cpa_receveur_score_pct": st.column_config.ProgressColumn(
                    "Receveur aérien CPA", min_value=0, max_value=100, format="P%.0f",
                    help='Receveur aérien sur coups de pied arrêtés (percentile parmi les joueurs au score publié ; score 0-100 dans la fiche) : 60 % offensif (xG de ses tirs, buts par tir, duels aériens, 1er contact sur corners, coups francs centrés, touches longues) + 40 % défensif (duels aériens, 1er contact sur les CPA adverses). Seuls les volets fiables comptent. Toute la carrière. Indicatif, hors score.'),
                "cpa_cfd_score_pct": st.column_config.ProgressColumn(
                    "Coup franc direct", min_value=0, max_value=100, format="P%.0f",
                    help='Tireur de coup franc direct (percentile parmi les joueurs au score publié ; score 0-100 dans la fiche) : qualité de frappe (xG post-tir − xG), % cadrés, buts − xG, buts par coup franc, xG moyen. Penalties exclus. Toute la carrière. Vide si trop peu de tirs. Indicatif, hors score.'),
                "fiab_cpa": st.column_config.TextColumn(
                    "Fiabilité CPA", help="Fiabilité de chaque pilier CPA, mesurée séparément : bonne, moy. (moyenne) ou – (trop peu d'actions, score masqué). Récep. = offensif/défensif."),
                "pivot_fiabilite_classe": st.column_config.TextColumn(
                    "Fiabilité pivot", help="Bonne, moyenne ou faible selon le nombre de ballons disputés."),
                "alerte_400": st.column_config.TextColumn(
                    "Alerte", width=48,
                    help="❗ Alerte d'entrée : joueur pas encore trié dont le total de minutes de la saison à ce "
                         "poste a franchi 400 minutes au cours des 30 derniers jours. Aucune autre "
                         "alerte (progression…) n'est signalée ici."),
                "prudence": st.column_config.TextColumn(
                    "⚠", width=30,
                    help=f"Moins de {MINUTES_FIABLES} minutes à ce poste : profil RCSC et jeu sous "
                         "pression calculés sur un échantillon réduit, à prendre avec précaution."),
                "score": st.column_config.ProgressColumn(lecture, min_value=SC_MIN, max_value=SC_MAX, format=SC_FMT,
                                                         help=LECTURES[lecture]["aide"]),
                "qualite": st.column_config.NumberColumn("Qualité", format="%.1f",
                                                         help=LECTURES["Qualité actuelle (niveau JPL)"]["aide"]),
                "score_v8": st.column_config.NumberColumn(
                    "Score", format="%.1f", help=LECTURES["Score (performance + niveau + âge)"]["aide"]),
                "aj_niveau": st.column_config.NumberColumn(
                    "Aj. niveau", format="%+.1f",
                    help=f"Ajustement du Score pour le niveau du club : {_pente_niv:.0f} points par point "
                         "de rating d'écart avec la référence (0,49), linéaire."),
                "aj_traduction": st.column_config.NumberColumn(
                    "Trad. JPL", format="%+.1f",
                    help="Traduction au niveau JPL (lecture Qualité actuelle) : de combien sa performance "
                         "baisserait (ou monterait) dans un club moyen de JPL, pente mesurée sur les "
                         "transferts réels."),
                "role_milieu": st.column_config.TextColumn(
                    "Rôle", help="Rôle qu'Impect lui attribue le plus souvent : 6 (milieu défensif) ou 8 "
                                 "(milieu central), au moins 2/3 du temps de jeu ; 6/8 sinon."),
                "profil_principal": st.column_config.TextColumn(
                    "Profil RCSC", help="Profil du poste dont la correspondance est la plus haute. "
                                        "Détail dans la fiche."),
                "corr_profil": st.column_config.ProgressColumn(
                    "Correspondance", min_value=0, max_value=100, format="%.0f", width=LARG_SERREES["profil"],
                    help="Ressemblance au profil (0-100) : un style, pas un niveau."),
                "progression": st.column_config.NumberColumn("Progression", help="Évolution estimée (points de niveau) entre ses derniers matchs et le reste de la saison, dès 675 min. Moins il a joué, plus elle est ramenée vers zéro. Au-delà de ±3 = changement notable. Courbe dans la fiche."),
                "coef_adv": st.column_config.NumberColumn("Coef adv.", help="Coefficient adversaire moyen : >1 = calendrier plus dur que son club"),
                **_cfg_liste,   # 05/12/2026 : largeurs et libelles des Listes (resserres) l'emportent
            })
        if _col_prudence:
            st.caption(f"⚠ = moins de {MINUTES_FIABLES} minutes à ce poste ({int(_reduits.sum())} joueur"
                       f"{'s' if _reduits.sum() > 1 else ''} sur cette page) : profil RCSC et jeu sous "
                       "pression calculés sur un échantillon réduit, à prendre avec précaution.")
        if n_pages > 1:
            p1, p2, p3 = st.columns([1, 2, 1])
            if p1.button("◀ 500 précédents", disabled=page == 0, width="stretch"):
                st.session_state["page"] = page - 1
                st.rerun()
            p2.markdown(f"<div style='text-align:center;padding-top:6px'>Page {page + 1} / {n_pages}</div>",
                        unsafe_allow_html=True)
            if p3.button("500 suivants ▶", disabled=page >= n_pages - 1, width="stretch"):
                st.session_state["page"] = page + 1
                st.rerun()

        d1, d2, d3 = st.columns([2, 2, 1])
        d1.download_button("Télécharger la page affichée (CSV)", en_csv(res),
                           f"scouting_{archetype}.csv", "text/csv", width="stretch")
        clubs = res[["club", "squadId", "iterationId"]].drop_duplicates().sort_values("club")
        club_choisi = d2.selectbox("Voir l'effectif d'un club", ["—"] + clubs["club"].tolist(),
                                   label_visibility="collapsed")
        if club_choisi != "—" and d3.button("Ouvrir", width="stretch"):
            c_ = clubs[clubs["club"] == club_choisi].iloc[0]
            st.query_params["club"] = f"{int(c_.squadId)}-{int(c_.iterationId)}"
            st.rerun()
        lignes = event.selection["rows"] if event and "rows" in event.selection else []
        if _a_cote:
            with _d_liste:
                apercu_a_cote(res.iloc[lignes[0] if lignes and lignes[0] < len(res) else 0])
        else:
            st.divider()
            carte_joueur(res.iloc[lignes[0] if lignes and lignes[0] < len(res) else 0])

# ============================================================================
# ONGLET SPORTING DE CHARLEROI -- effectif maison et equipe type 4-2-3-1
# ============================================================================
# Repond a trois questions : qui du RSC Charleroi est evalue par la plateforme,
# qui joue le plus a chaque poste, et quel archetype s'applique a ce poste.
# Le squadId est fige (374) : chercher "charleroi" par le nom ramenerait aussi
# l'Olympic Charleroi, qui est un autre club (Challenger Pro League).
RCSC_SQUAD_ID = 374

# Un poste Impect -> une case du 4-2-3-1. Les deux axes centraux (charniere,
# double pivot) prennent deux joueurs, d'ou la colonne "places".
FORMATION_4231 = [
    # (ligne, [(case, poste Impect, places)])
    ("Attaque",   [("Buteur", "CENTER_FORWARD", 1)]),
    ("Soutien",   [("Ailier gauche", "LEFT_WINGER", 1),
                   ("Meneur", "ATTACKING_MIDFIELD", 1),
                   ("Ailier droit", "RIGHT_WINGER", 1)]),
    ("Double pivot", [("Milieu central", "DEFENSE_CENTRAL_MIDFIELD", 2)]),
    ("Defense",   [("Latéral gauche", "LEFT_WINGBACK_DEFENDER", 1),
                   ("Défenseur central", "CENTRAL_DEFENDER", 2),
                   ("Latéral droit", "RIGHT_WINGBACK_DEFENDER", 1)]),
    ("But",       [("Gardien", "GOALKEEPER", 1)]),
]


# 14/12/2026 (Alex) : cote reel aux postes doubles (Impect laisse `side` vide). G = case de gauche.
COTE_RCSC = {"Check Keita": "G", "Aiham Ousou": "D"}


def ordre_cote(cand: pd.DataFrame, places: int) -> pd.DataFrame:
    """Les `places` joueurs retenus (les plus utilises), ranges gauche -> droite selon COTE_RCSC."""
    if places < 2 or cand.empty:
        return cand
    tete = cand.head(places)
    rang = tete["nom"].map(lambda n: {"G": 0, "D": 2}.get(COTE_RCSC.get(str(n)), 1))
    return pd.concat([tete.assign(_cote=rang).sort_values("_cote", kind="stable").drop(columns="_cote"),
                      cand.iloc[places:]])


@st.cache_data(show_spinner=False)
def effectif_rcsc(saison_choisie: str, poids: tuple = POIDS_DEFAUT) -> pd.DataFrame:
    """Joueurs du RSC Charleroi evalues par la plateforme sur cette saison.

    Un joueur de DEFENSE_CENTRAL_MIDFIELD sort DEUX fois (archetypes SIX et
    EIGHT, memes minutes) : on regroupe par joueur+poste et on garde le
    meilleur archetype comme principal, en conservant la liste complete pour
    l'affichage -- c'est precisement ce qu'Alex veut voir poste par poste.
    """
    d = requete("""
        SELECT playerId, squadId, iterationId, position, archetype, nom,
               minutes_jouees AS minutes, round(score,1) AS score,
               round(score_performance,1) AS performance,
               round(qualite_actuelle,1) AS qualite, round(age_years,1) AS age,
               pied_fort, taille_cm, profil_principal, pilier_fort, pilier_faible,
               round(progression_credible,1) AS progression, rang_archetype AS rang,
               side, saison
        FROM v_joueurs WHERE squadId = ? AND saison = ?
        ORDER BY minutes_jouees DESC, score DESC""",
        (RCSC_SQUAD_ID, saison_choisie))
    if d.empty:
        return d
    # Archetype principal = celui au meilleur score pour ce joueur a ce poste.
    d = d.sort_values(["playerId", "position", "score"], ascending=[True, True, False])
    grp = d.groupby(["playerId", "position"], as_index=False)
    princ = grp.head(1).copy()
    tous = (d.groupby(["playerId", "position"])["archetype"]
              .apply(lambda x: " / ".join(dict.fromkeys(x))).rename("archetypes").reset_index())
    princ = princ.merge(tous, on=["playerId", "position"], how="left")
    # Colonnes objet contenant None : st.dataframe ecrit litteralement "None".
    # On force le numerique (vide = vide) et on remplace les textes manquants.
    for c in ("score", "performance", "qualite", "progression", "age",
              "taille_cm", "rang", "minutes"):
        princ[c] = pd.to_numeric(princ[c], errors="coerce")
    for c in ("pilier_fort", "pilier_faible"):
        princ[c] = noms_piliers(princ[c], princ["archetype"])
    for c in ("profil_principal", "pilier_fort", "pilier_faible", "pied_fort"):
        princ[c] = princ[c].astype("object").where(princ[c].notna(), "—")
    return princ.sort_values("minutes", ascending=False).reset_index(drop=True)


def _carte_poste(col, titre: str, joueur, saison_choisie: str, num: int = 0) -> None:
    """Une case de l'equipe type. Sans joueur, la case reste visible et dit
    pourquoi -- une equipe type trouee est une information, pas un bug."""
    # 09/12/2026 : cle = classe CSS st-key-case_rcsc_* (case blanche par-dessus les lignes du terrain)
    _k = "".join(c if c.isascii() and c.isalnum() else "_" for c in titre) + (f"_{num}" if num else "")
    with col.container(border=True, key=f"case_rcsc_{_k}"):
        # 09/12/2026 : tout le texte en UN bloc (intitule, nom, meta) -- plusieurs st.markdown
        # se chevauchaient sur le terrain (marges de Streamlit + espacement serre).
        if joueur is None:
            st.markdown(f"<div class='rcsc-carte'><div class='rcsc-case'>{tr(titre)}</div>"
                        f"<div class='rcsc-vide'>—<br><span>{tr('aucun joueur évalué')}</span></div></div>",
                        unsafe_allow_html=True)
            return
        _profil = str(joueur.profil_principal)
        st.markdown(
            f"<div class='rcsc-carte'><div class='rcsc-case'>{tr(titre)}</div>"
            f"<div class='rcsc-nom'>{joueur.nom}</div>"
            f"<div class='rcsc-meta'><b>{joueur.archetypes}</b>"
            f"{' · ' + tr(_profil) if _profil not in ('nan', 'None', '—') else ''}"
            f"<br>{joueur.minutes:,.0f} min · {n_(joueur.age, '{:.0f}')} {tr('ans')}"
            f"<br>{COURT} <b>{n_(joueur.score)}</b> · perf {n_(joueur.performance)}</div></div>"
            .replace(",", " "), unsafe_allow_html=True)
        if st.button("Fiche →", key=f"rcsc_{saison_choisie}_{joueur.playerId}_{joueur.position}",
                     type="tertiary"):
            st.session_state["_archetype_a_appliquer"] = joueur.archetype
            st.query_params["fiche"] = "~".join(str(v) for v in (
                int(joueur.playerId), int(joueur.squadId), int(joueur.iterationId),
                joueur.position, joueur.archetype))
            st.rerun()


# ============================================================ jeu sous pression
# Onglet « Jeu sous pression » (09/10/2026, Alex) : qui sont les meilleurs sous
# pression, metrique par metrique, en tenant compte du NIVEAU et de la PRESSION
# du championnat -- puis un score d'ensemble.
#
# AJUSTEMENT AU CONTEXTE. Une reussite de +3 sous pression en D2 ne vaut pas +3
# en Premier League. L'ecart est MESURE, pas suppose : sur les joueurs presents
# dans les deux jeux de saisons de l'etude (saison terminee -> saison en cours,
# meme poste), on regresse la variation de chaque metrique sur la variation du
# rating du championnat et de la pression qu'on y subit a ce poste. Mesure du
# 09/10/2026, paires a 800 minutes et plus dans la saison en cours (~4 200) :
#     reussite sous pression vs attendu   -5,4 par point de rating (t -5,9)
#     reussite vs attendu (toutes passes) -2,9 par point de rating (t -6,1),
#                                         -0,23 par point de pression (t -5,1)
#     entrees dans la surface / 90        -0,54 par point de rating (t -10,3)
#     passes progressives sous pression/90  -0,39 (t -4,4) ; +0,05 par point de
#                                         pression (t +5,6)
#     maintien de l'ambition              +0,26 par point de rating (t +3,3)
#     part de passes progressives sous pression, adversaires elimines vs
#     attendu : pas d'effet net -- non ajustes
# Les coefficients sont recalcules a chaque chargement de la base, et un
# coefficient n'est applique que s'il est net (|t| >= PRESSION_T_MIN). Chaque
# valeur est ensuite ramenee a ce qu'elle vaudrait en JPL (niveau et pression de
# la JPL au meme poste) : c'est la meme logique que la lecture Qualite actuelle.
#
# SCORE DE PRESSION. Trois axes, en percentiles du poste (apres ajustement) :
#   Resister  ne pas perdre le ballon quand on est presse          40 %
#   Oser      continuer a jouer vers l'avant quand on est presse    30 %
#   Peser     ce que ses passes produisent                          30 %
# Les poids suivent la demande (la reussite sous pression d'abord) et la fidelite
# mesuree de chaque metrique : le volume par 90, fidele a 0,26 seulement, ne
# pese que 5 %. Le score est ramene vers 50 sous PRESSION_MINUTES_PLEINES.
PRESSION_POSTES = {"CB": "Défenseurs centraux", "FB": "Latéraux", "DMCM": "Milieux défensifs et centraux",
                   "AM": "Milieux offensifs", "WG": "Ailiers", "CF": "Avant-centres", "GK": "Gardiens"}
# metrique -> (intitule, axe, poids dans le score, format, lecture)
PRESSION_METRIQUES = {
    "reussite_fp_vs_attendu_100": (
        "Réussite sous pression vs attendu", "Résister", 0.30, "%+.1f",
        "Passes réussies au-dessus de l'attendu, pour 100 passes sous forte pression, à poste, zone "
        "et distance comparables."),
    "reussite_vs_attendu_100": (
        "Réussite vs attendu (toutes passes)", "Résister", 0.10, "%+.1f",
        "La même mesure sur toutes ses passes, pressé ou non."),
    "part_prog_fp": (
        "Passes progressives sous pression (%)", "Oser", 0.20, "%.0f",
        "Part de ses passes sous forte pression qui gagnent du terrain vers le but."),
    "maintien_ambition": (
        "Maintien de l'ambition", "Oser", 0.10, "%.2f",
        "Cette part rapportée à la même part sans pression : 1,00 = il joue pareil pressé ou libre."),
    "bypassed_vs_attendu_p90": (
        "Adversaires éliminés vs attendu / 90", "Peser", 0.20, "%+.1f",
        "Adversaires supprimés par ses passes, au-dessus de l'attendu."),
    "entrees_surface_p90": (
        "Entrées dans la surface / 90", "Peser", 0.05, "%.2f",
        "Passes réussies qui font entrer le ballon dans la surface adverse."),
    "prog_fp_p90": (
        "Passes progressives sous pression / 90", "Peser", 0.05, "%.1f",
        "Volume brut, très dépendant du volume de jeu de l'équipe."),
}
PRESSION_AXES = ["Résister", "Oser", "Peser"]
PRESSION_T_MIN = 2.5                 # un coefficient d'ajustement n'est applique que s'il est net
PRESSION_CALIB_MINUTES = 800         # minutes de la saison en cours pour entrer dans la calibration
PRESSION_MINUTES_PLEINES = 900
PRESSION_REFERENCE = "Jupiler Pro League"


def _centile_ref(valeurs: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Percentile de chaque valeur dans la population `ref` (masque), comme
    profils_rcsc._rang : les joueurs de reference sont classes entre eux, les
    autres sont situes parmi eux sans y entrer."""
    out = np.full(len(valeurs), np.nan)
    base = np.sort(valeurs[ref & ~np.isnan(valeurs)])
    if not len(base):
        return out
    ok = ~np.isnan(valeurs)
    g, d = np.searchsorted(base, valeurs[ok], "left"), np.searchsorted(base, valeurs[ok], "right")
    out[ok] = np.where(d > g, (g + d + 1) / 2, g) / len(base) * 100
    return np.clip(out, 0, 100)


@st.cache_data(ttl=DUREE_CACHE, show_spinner=False)
def calibration_pression() -> pd.DataFrame:
    """Effet mesure d'un changement de championnat sur chaque metrique : une
    ligne par metrique, coefficients par point de rating et par point de pression
    du championnat, avec leur t. Paires = meme joueur, meme poste, jeu de saisons
    'passe' puis 'cours'."""
    p = requete("""SELECT p.playerId, p.pos, p.jeu_saisons, s.rating_moyen_championnat AS rating,
               l.pression_passe AS ligue_pp, p.* EXCLUDE (playerId, pos, jeu_saisons)
        FROM fait_pression p JOIN dim_saison s USING (iterationId)
        LEFT JOIN dim_pression_championnat l ON l.iterationId = p.iterationId AND l.pos = p.pos""")
    a = p[p["jeu_saisons"] == "passe"].drop_duplicates(["playerId", "pos"])
    b = p[p["jeu_saisons"] == "cours"].drop_duplicates(["playerId", "pos"])
    x = a.merge(b, on=["playerId", "pos"], suffixes=("_a", "_b"))
    # Seulement les paires ou la saison en cours a assez de minutes. Les mesures
    # sont retrecies vers zero quand le joueur a peu joue : avec toutes les
    # paires, la variation est ecrasee et l'effet du niveau sous-estime (reussite
    # sous pression : -3,0 par point de rating sur toutes les paires, -5,4 sur
    # celles a 800 minutes et plus).
    x = x[pd.to_numeric(x["minutes_b"], errors="coerce") >= PRESSION_CALIB_MINUTES]
    lignes = []
    for m in PRESSION_METRIQUES:
        y = pd.to_numeric(x[f"{m}_b"], errors="coerce") - pd.to_numeric(x[f"{m}_a"], errors="coerce")
        dr, dp = x["rating_b"] - x["rating_a"], x["ligue_pp_b"] - x["ligue_pp_a"]
        ok = (y.notna() & dr.notna() & dp.notna()).to_numpy()
        ligne = {"metrique": m, "paires": int(ok.sum()), "coef_rating": 0.0, "t_rating": np.nan,
                 "coef_pression": 0.0, "t_pression": np.nan}
        if ok.sum() >= 500:
            X = np.column_stack([np.ones(ok.sum()), dr[ok].to_numpy(float), dp[ok].to_numpy(float)])
            beta, *_ = np.linalg.lstsq(X, y[ok].to_numpy(float), rcond=None)
            residus = y[ok].to_numpy(float) - X @ beta
            se = np.sqrt(np.diag(residus.var(ddof=3) * np.linalg.inv(X.T @ X)))
            ligne.update(coef_rating=float(beta[1]), t_rating=float(beta[1] / se[1]),
                         coef_pression=float(beta[2]), t_pression=float(beta[2] / se[2]))
        # Un coefficient flou vaut zero : on n'ajuste pas sur du bruit.
        ligne["applique_rating"] = ligne["coef_rating"] if abs(ligne["t_rating"]) >= PRESSION_T_MIN else 0.0
        ligne["applique_pression"] = ligne["coef_pression"] if abs(ligne["t_pression"]) >= PRESSION_T_MIN else 0.0
        lignes.append(ligne)
    return pd.DataFrame(lignes)


@st.cache_data(ttl=DUREE_CACHE, show_spinner=False)
def donnees_pression() -> pd.DataFrame:
    """Une ligne par joueur x club x saison x poste ayant des mesures de pression :
    valeurs brutes, valeurs ramenees au contexte de la JPL (aj_*), percentiles du
    poste (pc_*), les trois axes et le score."""
    metriques = ", ".join(f"any_value(p.{m}) AS {m}" for m in PRESSION_METRIQUES)
    d = requete(f"""SELECT v.playerId, v.squadId, v.iterationId, v.position, min(v.archetype) AS archetype,
               any_value(v.nom) AS nom, any_value(v.club) AS club, any_value(v.competition) AS competition,
               any_value(v.pays) AS pays, any_value(v.top5_europe) AS top5_europe, any_value(v.saison) AS saison,
               any_value(round(v.age_years, 1)) AS age, any_value(v.minutes_jouees) AS minutes,
               {"any_value(v.contrat_fin)" if contrat_dispo() else "NULL"} AS contrat_fin,
               any_value(s.rating_moyen_championnat) AS rating, any_value(p.pos) AS pos,
               any_value(p.jeu_saisons) AS jeu, any_value(p.pression_passe) AS pression_subie,
               any_value(p.pct_passes_forte_pression) AS part_forte_pression,
               any_value(l.pression_passe) AS ligue_pp, {metriques}
        FROM v_joueurs v
        JOIN dim_poste_pression m USING (position)
        JOIN fait_pression p ON p.playerId = v.playerId AND p.iterationId = v.iterationId AND p.pos = m.pos
        JOIN dim_saison s ON s.iterationId = v.iterationId
        LEFT JOIN dim_pression_championnat l ON l.iterationId = p.iterationId AND l.pos = p.pos
        GROUP BY v.playerId, v.squadId, v.iterationId, v.position""")
    # Deux clubs dans la meme saison : la mesure de pression est par joueur x saison
    # x poste, on la rattache au club ou il a le plus joue.
    d = (d.sort_values("minutes", ascending=False).drop_duplicates(["playerId", "iterationId", "pos"])
          .reset_index(drop=True))
    cal = calibration_pression().set_index("metrique")
    # Contexte de reference : la JPL du meme jeu de saisons, au meme poste.
    jpl = d[d["competition"] == PRESSION_REFERENCE]
    rating_ref = jpl.groupby("jeu")["rating"].mean()
    pp_ref = jpl.groupby(["jeu", "pos"])["ligue_pp"].mean()
    d_rating = (d["rating"] - d["jeu"].map(rating_ref).fillna(d["rating"].mean())).fillna(0.0)
    ref_pp = pd.Series(list(zip(d["jeu"], d["pos"])), index=d.index).map(pp_ref)
    d_pp = (d["ligue_pp"] - ref_pp).fillna(0.0)
    fiable = (d["minutes"] >= PRESSION_MINUTES_PLEINES).to_numpy()
    groupes = d.groupby(["jeu", "pos"]).indices
    for m in PRESSION_METRIQUES:
        v = pd.to_numeric(d[m], errors="coerce")
        # valeur en JPL = valeur ici - effet du contexte d'ici par rapport a la JPL
        d[f"aj_{m}"] = v - cal.loc[m, "applique_rating"] * d_rating - cal.loc[m, "applique_pression"] * d_pp
        pc = np.full(len(d), np.nan)
        for _, lignes in groupes.items():
            pc[lignes] = _centile_ref(d[f"aj_{m}"].to_numpy(dtype=float)[lignes], fiable[lignes])
        d[f"pc_{m}"] = pc
    poids_tot, somme = np.zeros(len(d)), np.zeros(len(d))
    for axe in PRESSION_AXES:
        ms = [m for m, x in PRESSION_METRIQUES.items() if x[1] == axe]
        w = np.array([PRESSION_METRIQUES[m][2] for m in ms])
        vals = d[[f"pc_{m}" for m in ms]].to_numpy(dtype=float)
        ok = ~np.isnan(vals)
        den = (ok * w).sum(axis=1)
        d[f"axe_{axe}"] = np.where(den > 0, np.where(ok, vals, 0.0).dot(w) / np.where(den > 0, den, 1), np.nan)
        somme += np.where(ok, vals, 0.0).dot(w)
        poids_tot += den
    brut = np.where(poids_tot > 0, somme / np.where(poids_tot > 0, poids_tot, 1), np.nan)
    # Sans la reussite sous pression, pas de score : c'est la mesure centrale. Et il
    # faut au moins 60 % du poids mesure (gardiens : la partie progression manque).
    brut = np.where(d["pc_reussite_fp_vs_attendu_100"].isna() | (poids_tot < 0.6), np.nan, brut)
    volume = (d["minutes"].fillna(0) / PRESSION_MINUTES_PLEINES).clip(0, 1).to_numpy(dtype=float)
    d["score_brut"] = brut
    d["fiabilite"] = np.round(100 * volume, 0)
    d["score_pression"] = np.round(50 + (brut - 50) * (0.5 + 0.5 * volume), 1)
    d["couverture"] = np.round(100 * poids_tot, 0)
    return d


def vue_pression() -> None:
    st.markdown("#### Étude de pression")
    st.title("Jeu sous pression")
    rayures(fine=True)
    if not pression_dispo():
        st.warning("La base ne contient pas l'étude de pression.")
        return
    d = donnees_pression()
    f1, f2, f3 = st.columns([2, 2, 3])
    pos = f1.selectbox("Poste", list(PRESSION_POSTES), format_func=PRESSION_POSTES.get, key="pr_poste")
    jeu = f2.radio("Saisons", ["cours", "passe"], horizontal=True, key="pr_jeu",
                   format_func={"cours": "Saison en cours", "passe": "Saisons terminées"}.get)
    CLASSER = {"score_pression": "Score de pression",
               **{m: x[0] for m, x in PRESSION_METRIQUES.items()}}
    tri = f3.selectbox("Classer par", list(CLASSER), format_func=CLASSER.get, key="pr_tri")
    g1, g2, g3, g4 = st.columns([2, 2, 2, 2])
    age_max_p = g1.slider("Âge maximum", 16, 40, 40, key="pr_age")
    min_p = g2.slider("Minutes minimum", 400, 3000, 900, step=100, key="pr_min")
    sans_top5 = g3.checkbox("Sans les 5 grands championnats", key="pr_top5")
    # La MLS seule, comme dans la barre laterale : MLS Next Pro et les USL restent.
    sans_mls = g3.checkbox("Exclure la MLS", key="pr_mls")
    sans_non_appr = g3.checkbox("Exclure les championnats non appréciés", key="pr_nonappr", help=_aide_non_appr())
    sans_jeunes = g3.checkbox("Exclure les championnats de jeunes", key="pr_jeunes", help="Retire les championnats réservés aux équipes de jeunes (U17 à U23, Primavera, Premier League 2…). MLS Next Pro, Regionalliga et autres championnats seniors avec des équipes réserves restent.")
    ajuste = g4.toggle("Ajusté au contexte de la JPL", value=True, key="pr_ajuste",
                       help="Chaque valeur est ramenée à ce qu'elle vaudrait en JPL, d'après l'effet mesuré "
                            "du niveau et de la pression du championnat. Décoché : valeurs brutes.")
    pays_p = st.multiselect("Pays", sorted(d["pays"].dropna().unique()), key="pr_pays",
                            placeholder="Tous les pays")
    # Fin de contrat : meme calendrier et memes cases que dans la barre laterale.
    plage_p, garder_sans_date_p, sans_depasse_p = (), False, False
    if contrat_dispo():
        h1, h2, h3 = st.columns([2, 2, 2])
        _auj = pd.Timestamp.now().date()
        plage_p = h1.date_input(
            "Fin de contrat entre", value=(), min_value=_auj.replace(year=_auj.year - 5),
            max_value=_auj.replace(year=_auj.year + 10), format="DD/MM/YYYY", key="pr_contrat",
            help="Clique une première date puis une seconde : seuls restent les joueurs dont le contrat "
                 "se termine entre les deux. Vide = pas de filtre.")
        plage_p = tuple(plage_p) if isinstance(plage_p, (tuple, list)) else (plage_p,)
        garder_sans_date_p = h2.checkbox("Garder aussi les joueurs sans date", key="pr_contrat_sans",
                                         disabled=len(plage_p) != 2)
        sans_depasse_p = h3.checkbox("Exclure les fins de contrat dépassées", key="pr_contrat_dep")
        if len(plage_p) == 1:
            h1.caption("Choisis la seconde date pour activer le filtre.")
    v = d[(d["pos"] == pos) & (d["jeu"] == jeu) & (d["minutes"] >= min_p)]
    if age_max_p < 40:
        v = v[v["age"] <= age_max_p]
    if sans_top5:
        v = v[~v["top5_europe"].fillna(False).astype(bool)]
    if sans_mls:
        v = v[v["competition"] != "Major League Soccer"]
    if sans_non_appr:
        v = v[~v["competition"].isin(ligues_non_appreciees())]
    if sans_jeunes:
        v = v[~v["competition"].isin(LIGUES_JEUNES)]
    _fin = pd.to_datetime(v["contrat_fin"], errors="coerce")
    if len(plage_p) == 2:
        _d1, _d2 = (pd.Timestamp(x) for x in sorted(plage_p))
        v = v[_fin.between(_d1, _d2) | (_fin.isna() & garder_sans_date_p)]
        _fin = _fin.loc[v.index]
    if sans_depasse_p:
        v = v[_fin.isna() | (_fin >= pd.Timestamp.now().normalize())]
    if pays_p:
        v = v[v["pays"].isin(pays_p)]
    pref = "aj_" if ajuste else ""
    col_tri = tri if tri == "score_pression" else f"{pref}{tri}"
    v = v.dropna(subset=[col_tri]).sort_values(col_tri, ascending=False).reset_index(drop=True)
    if v.empty:
        st.warning("Aucun joueur ne correspond à ces filtres.")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Joueurs", f"{len(v):,}".replace(",", " "))
    c2.metric("Score de pression médian", n_(v["score_pression"].median()))
    c3.metric("Championnats", v["competition"].nunique())
    c4.metric("Âge médian", n_(v["age"].median()))
    vue = v.head(PAR_PAGE).copy()
    vue.insert(0, "rang", np.arange(1, len(vue) + 1))
    vue["prudence"] = np.where(vue["minutes"] < PRESSION_MINUTES_PLEINES, "⚠", "")
    st.caption(f"Joueurs **1 à {len(vue)}** sur {len(v)}, classés par **{CLASSER[tri].lower()}**"
               + (" (valeur ramenée au contexte de la JPL)" if ajuste and tri != "score_pression" else "")
               + ". :material/touch_app: Clique sur une ligne pour ouvrir la fiche du joueur.")
    cols_m = [f"{pref}{m}" for m in PRESSION_METRIQUES]
    ev = st.dataframe(
        vue, hide_index=True, width="stretch", height=430, key=f"pr_tbl_{pos}_{jeu}_{tri}_{ajuste}",
        on_select="rerun", selection_mode="single-row",
        column_order=["rang", "nom", "club", "competition", "saison", "age", "contrat_fin", "minutes",
                      "prudence", "score_pression"] + [f"axe_{a}" for a in PRESSION_AXES] + cols_m
                     + ["pression_subie", "part_forte_pression"],
        column_config={
            "rang": st.column_config.NumberColumn("Rang", format="%d"),
            "contrat_fin": st.column_config.DateColumn("Fin contrat", format="MM/YYYY",
                                                       help="Fin de contrat selon Impect. Vide = non renseignée."),
            "minutes": st.column_config.NumberColumn("Min", format="%d"),
            "prudence": st.column_config.TextColumn(
                "⚠", width="small", help=f"Moins de {PRESSION_MINUTES_PLEINES} minutes : mesures moins fiables, "
                                         "score ramené vers 50."),
            "score_pression": st.column_config.ProgressColumn(
                "Score de pression", min_value=0, max_value=100, format="%.1f",
                help="Résister 40 % · Oser 30 % · Peser 30 %, en percentiles du poste après ajustement "
                     "au contexte de la JPL. 50 = joueur médian du poste."),
            **{f"axe_{a}": st.column_config.NumberColumn(a, format="%.0f",
                                                         help=f"Percentile du poste sur l'axe « {a} ».")
               for a in PRESSION_AXES},
            **{f"{pref}{m}": st.column_config.NumberColumn(x[0], format=x[3], help=x[4])
               for m, x in PRESSION_METRIQUES.items()},
            "pression_subie": st.column_config.NumberColumn(
                "Pression subie", format="%.1f",
                help="Pression adverse moyenne (0-100) quand il donne le ballon. Contexte, hors score : "
                     "elle décrit son rôle et sa zone."),
            "part_forte_pression": st.column_config.NumberColumn(
                "% passes pressées", format="%.0f", help="Part de ses passes faites sous forte pression."),
        })
    choix = ev.selection["rows"] if ev and "rows" in ev.selection else []
    st.download_button("Télécharger le classement affiché (CSV)",
                       en_csv(vue[[c for c in vue.columns if not c.startswith("pc_")]]),
                       f"pression_{pos}_{jeu}.csv", "text/csv")
    # 28/10/2026 (Alex) : la fiche s'ouvre sous le tableau, comme dans Scouting et
    # Monitoring. Avant, un clic menait a une autre vue et le retour remettait les
    # filtres par defaut.
    if choix:
        c = vue.iloc[choix[0]]
        st.divider()
        fiche_pr = requete(f"""SELECT {CHAMPS} FROM v_joueurs
            WHERE playerId=? AND squadId=? AND iterationId=? AND position=? AND archetype=?""",
                           (int(c.playerId), int(c.squadId), int(c.iterationId), c.position, c.archetype))
        if fiche_pr.empty:
            st.info("Pas de fiche de saison pour ce joueur à ce poste.")
        else:
            carte_joueur(fiche_pr.iloc[0])

    # ---- Les meilleurs, metrique par metrique
    st.markdown("##### Les meilleurs sur chaque métrique")
    st.caption("Mêmes filtres que le classement. Cinq premiers par métrique"
               + (", valeurs ramenées au contexte de la JPL." if ajuste else ", valeurs brutes."))
    liste = list(PRESSION_METRIQUES.items())
    for debut in range(0, len(liste), 3):
        for col, (m, x) in zip(st.columns(3), liste[debut:debut + 3]):
            top = v.dropna(subset=[f"{pref}{m}"]).nlargest(5, f"{pref}{m}")
            with col.container(border=True):
                st.markdown(f"**{x[0]}**  \n:gray[axe {x[1]} · {x[2] * 100:.0f} % du score]")
                st.dataframe(top[["nom", "club", f"{pref}{m}"]], hide_index=True, width="stretch",
                             column_config={f"{pref}{m}": st.column_config.NumberColumn("Valeur", format=x[3]),
                                            "nom": st.column_config.TextColumn("Joueur"),
                                            "club": st.column_config.TextColumn("Club")})

    # ---- Methode
    with st.expander("Comment ces chiffres sont construits"):
        cal = calibration_pression()
        fia = pression_fiabilite()
        st.markdown(
            "**1. Les mesures** viennent de l'étude de pression : chaque passe est comparée à l'attendu de "
            "sa situation (poste, niveau de pression, zone, distance). Elles sont calculées par poste.\n\n"
            "**2. L'ajustement au contexte.** Sur les joueurs présents dans deux saisons de l'étude au même "
            "poste, on mesure de combien chaque métrique bouge quand le championnat change de niveau "
            "(rating Impect) et de pression. Un coefficient n'est appliqué que s'il est net "
            f"(|t| ≥ {PRESSION_T_MIN}) ; sinon la métrique n'est pas ajustée. Chaque valeur est ensuite "
            f"ramenée à ce qu'elle vaudrait en {PRESSION_REFERENCE}, au même poste.")
        _effet = float(cal.set_index("metrique").loc["reussite_fp_vs_attendu_100", "coef_rating"])
        t = cal.assign(metrique=cal["metrique"].map(lambda m: PRESSION_METRIQUES[m][0]),
                       fidelite=cal["metrique"].map(fia))
        st.dataframe(
            t[["metrique", "paires", "coef_rating", "t_rating", "applique_rating", "coef_pression",
               "t_pression", "applique_pression", "fidelite"]], hide_index=True, width="stretch",
            column_config={
                "metrique": st.column_config.TextColumn("Métrique"),
                "paires": st.column_config.NumberColumn("Paires", format="%d"),
                "coef_rating": st.column_config.NumberColumn("Effet par point de rating", format="%+.2f"),
                "t_rating": st.column_config.NumberColumn("t", format="%+.1f"),
                "applique_rating": st.column_config.NumberColumn("Appliqué", format="%+.2f"),
                "coef_pression": st.column_config.NumberColumn("Effet par point de pression", format="%+.3f"),
                "t_pression": st.column_config.NumberColumn("t", format="%+.1f"),
                "applique_pression": st.column_config.NumberColumn("Appliqué", format="%+.3f"),
                "fidelite": st.column_config.NumberColumn(
                    "Fidélité", format="%.2f", help="Matchs pairs vs impairs. Au-dessus de 0,60 la mesure "
                                                    "décrit le joueur.")})
        st.markdown(
            f"Lecture : un effet de {_effet:+.1f} par point de rating veut dire que la réussite sous "
            f"pression d'un joueur bouge de {_effet:+.1f} quand il monte d'un point de rating (de la D2 "
            f"belge à la JPL : +0,26 de rating, soit {_effet * 0.26:+.1f}). "
            "Un joueur d'un championnat plus fort que la JPL est donc relevé, un joueur d'un championnat "
            "plus faible abaissé.\n\n"
            "**3. Le score de pression** : percentile du poste sur chaque métrique ajustée, puis "
            "**Résister 40 %** (réussite sous pression 30, réussite toutes passes 10), **Oser 30 %** "
            "(part de passes progressives sous pression 20, maintien de l'ambition 10), **Peser 30 %** "
            "(adversaires éliminés vs attendu 20, entrées dans la surface 5, volume par 90 : 5). Les "
            f"percentiles sont pris parmi les joueurs à {PRESSION_MINUTES_PLEINES} minutes et plus ; sous ce "
            "volume le score est ramené vers 50 et la ligne porte un ⚠.\n\n"
            "**À garder en tête** : ces mesures décrivent un style et une solidité sous pression. L'étude a "
            "montré qu'elles prédisent très peu la performance de la saison suivante une fois le score "
            "connu : ce classement complète le Score, il ne le remplace pas.")


with onglet_pression:
    if VUE_PRESSION and not fiche_param and not club_param:
        vue_pression()


# ============================================================ jeunes internationaux
# 29/10/2026 (Alex) : comme Scouting saison, pour les competitions internationales
# jeunes (U17 a U21, JO). Une fiche par joueur et par tournoi, des 90 minutes au
# poste. Score = performance + age, SANS ajustement de niveau (le niveau d'une
# selection ne se compare pas a celui d'un club) ; references de score figees sur
# les championnats. Le calendrier garde les tournois joues dans la periode.
JEUNES_TRI = {"Score (performance + âge)": "score", "Performance": "score_performance"}


def vue_jeunes() -> None:
    global BASE_JEUNES
    st.markdown("#### Compétitions internationales jeunes")
    st.title("Jeunes internationaux")
    rayures(fine=True)
    if JEUNES_DB is None:
        st.warning("La base des compétitions jeunes n'est pas encore construite (prochain cycle).")
        return
    BASE_JEUNES = True
    try:
        _vue_jeunes()
    finally:
        BASE_JEUNES = False


def _vue_jeunes() -> None:
    ed = requete("SELECT iterationId, competition, season, date_debut, date_fin FROM dim_saison")
    ed["date_debut"] = pd.to_datetime(ed["date_debut"]).dt.date
    ed["date_fin"] = pd.to_datetime(ed["date_fin"]).dt.date
    f1, f2, f3 = st.columns([2, 3, 3])
    arch = f1.selectbox("Poste", list(ARCHETYPES), format_func=ARCHETYPES.get, key="jn_arch")
    comps = sorted(ed["competition"].dropna().unique())
    choix_c = f2.multiselect("Compétitions", comps, default=comps, key="jn_comp")
    d0 = ed["date_debut"].min() or pd.Timestamp("2025-01-01").date()
    # 07/12/2026 (Alex) : la periode va jusqu'a aujourd'hui (et non au dernier match en base), pour suivre un
    # tournoi en cours ; la date du dernier match livre par Impect est affichee sous le tableau.
    d1 = max(ed["date_fin"].max() or d0, pd.Timestamp.now().date())
    periode = f3.date_input("Période (tournois joués entre ces dates)", value=(d0, d1),
                            min_value=d0, max_value=d1, format="DD/MM/YYYY", key="jn_dates")
    g1, g2, g3 = st.columns(3)
    min_min = g1.number_input("Minutes minimum au poste", min_value=90, max_value=2000, value=90,
                              step=30, key="jn_min")
    age_max = g2.slider("Âge maximum", 15, 30, 30, key="jn_age")
    tri = g3.selectbox("Classer par", list(JEUNES_TRI), key="jn_tri")
    debut, fin = (periode if isinstance(periode, (tuple, list)) and len(periode) == 2 else (d0, d1))
    ids = ed[(ed["competition"].isin(choix_c)) & (ed["date_fin"] >= debut)
             & (ed["date_debut"] <= fin)]["iterationId"].astype(int).tolist()
    if not ids:
        st.info("Aucun tournoi dans cette période pour ces compétitions.")
        return
    marques = ",".join("?" * len(ids))
    v = requete(f"""SELECT {CHAMPS} FROM v_joueurs
        WHERE archetype = ? AND minutes_jouees >= ? AND (age_years IS NULL OR age_years <= ?)
          AND iterationId IN ({marques})
        ORDER BY {JEUNES_TRI[tri]} DESC NULLS LAST""", (arch, int(min_min), float(age_max), *ids))
    v = v.merge(ed[["iterationId", "date_debut", "date_fin"]], on="iterationId", how="left")
    # Club actuel : saison de championnat la plus recente du joueur, toutes minutes (db_build.clubs_actuels).
    try:
        v = v.merge(requete("SELECT playerId, club_actuel, championnat_actuel FROM club_actuel"), on="playerId", how="left")
    except duckdb.Error:
        v["club_actuel"], v["championnat_actuel"] = None, None
    v.insert(0, "rang", np.arange(1, len(v) + 1))
    c1, c2, c3 = st.columns(3)
    c1.metric("Joueurs", f"{v['playerId'].nunique():,}".replace(",", " "))
    c2.metric("Tournois", len(ids))
    c3.metric("Âge médian", n_(v["age"].median()))
    st.caption("Score = performance au poste (ajustée selon l'adversaire de chaque match) + âge, sans "
               "ajustement de niveau. Références de score figées sur les championnats. "
               ":material/touch_app: Clique sur une ligne : la fiche s'affiche en dessous.")
    # Tournois en cours : jusqu'ou Impect a livre les matchs (base reconstruite chaque nuit)
    _encours = ed[ed["iterationId"].isin(ids)
                  & (ed["date_fin"] >= pd.Timestamp.now().date() - pd.Timedelta(days=30))]
    if not _encours.empty:
        st.caption("Dernier match livré par Impect : " + ", ".join(
            f"{r.competition} {r.season} {r.date_fin:%d/%m}" for r in _encours.sort_values("date_fin").itertuples())
                   + ". Les matchs suivants arrivent avec le cycle de nuit, dès qu'Impect les a traités.")
    ev = st.dataframe(
        v, hide_index=True, width="stretch", height=430, key=f"jn_tbl_{arch}_{tri}",
        on_select="rerun", selection_mode="single-row",
        column_order=["rang", "nom", "club_actuel", "championnat_actuel", "club", "competition", "saison", "age",
                      "minutes", "matchs",
                      "score_v8", "performance", "aj_age", "pilier_fort", "pilier_faible", "pied_fort",
                      "taille_cm", "date_debut", "date_fin"],
        column_config={
            "rang": st.column_config.NumberColumn("Rang", format="%d"),
            "club_actuel": st.column_config.TextColumn(
                "Club actuel", help="Club de sa saison de championnat la plus récente chez Impect (vide : aucun "
                                    "championnat suivi)."),
            "championnat_actuel": st.column_config.TextColumn("Championnat"),
            "club": st.column_config.TextColumn("Sélection"),
            "competition": st.column_config.TextColumn("Compétition"),
            "saison": st.column_config.TextColumn("Édition"),
            "age": st.column_config.NumberColumn("Âge", format="%.1f"),
            "minutes": st.column_config.NumberColumn("Min", format="%d"),
            "matchs": st.column_config.NumberColumn("Matchs", format="%d"),
            "score_v8": st.column_config.ProgressColumn(
                "Score", min_value=0, max_value=120, format="%.1f",
                help="Performance + ajustement d'âge, même échelle que le Score de saison."),
            "performance": st.column_config.NumberColumn("Performance", format="%.1f",
                                                         help="50 = joueur médian du poste en championnat."),
            "aj_age": st.column_config.NumberColumn("Aj. âge", format="%+.1f"),
            "pilier_fort": st.column_config.TextColumn("Point fort"),
            "pilier_faible": st.column_config.TextColumn("Point faible"),
            "pied_fort": st.column_config.TextColumn("Pied"),
            "taille_cm": st.column_config.NumberColumn("Taille", format="%d"),
            "date_debut": st.column_config.DateColumn("Début", format="DD/MM/YYYY"),
            "date_fin": st.column_config.DateColumn("Fin", format="DD/MM/YYYY"),
        })
    st.download_button("Télécharger le classement (CSV)", en_csv(v), f"jeunes_{arch}.csv", "text/csv")
    choix = ev.selection["rows"] if ev and "rows" in ev.selection else []
    if choix:
        st.divider()
        j = v.iloc[choix[0]]
        carte_joueur(j, extra=lambda: section_matchs_jeunes(j))


def section_matchs_jeunes(j) -> None:
    """Matchs du joueur dans le tournoi (base jeunes, table jeunes_match) : adversaire et niveau de chaque
    match, comme le bloc « Niveau de chaque match » du Monitoring."""
    try:
        m = requete("""SELECT * FROM jeunes_match WHERE playerId=? AND squadId=? AND iterationId=? AND archetype=?
            ORDER BY date""", (int(j.playerId), int(j.squadId), int(j.iterationId), j.archetype_courant))
    except duckdb.Error:
        return
    st.markdown("##### :material/calendar_month: Ses matchs dans ce tournoi")
    if m.empty:
        st.caption("Aucun match détaillé à ce poste dans ce tournoi.")
        return
    st.plotly_chart(graphe_matchs(m, SimpleNamespace(perf_brute=np.nan, performance=j.performance)),
                    width="stretch", key=f"jn_matchs_{j.playerId}_{j.iterationId}_{j.archetype_courant}")
    st.caption("Chaque barre = un match, scoré seul contre la référence de saison. Impect ne note pas les "
               "sélections jeunes : pas de niveau d'adversaire ni d'ajustement selon l'adversaire. Un match isolé "
               "est très bruité : c'est la série qui compte. La ligne pleine est sa performance sur tout le tournoi.")
    vue = m.assign(date=pd.to_datetime(m["date"]).dt.strftime("%d/%m/%Y"),
                   palier=m["palier"].map(LIBELLE_PALIER), niveau=m["niveau"].round(0),
                   opp_rating=m["opp_rating"].round(3))
    st.dataframe(vue, hide_index=True, width="stretch",
                 column_order=["date", "adversaire", "minutes", "position", "niveau"],
                 column_config={"adversaire": st.column_config.TextColumn("Adversaire"),
                                "opp_rating": st.column_config.NumberColumn("Rating adverse"),
                                "palier": st.column_config.TextColumn("Niveau de l'adversaire"),
                                "minutes": st.column_config.NumberColumn("Min", format="%d"),
                                "niveau": st.column_config.NumberColumn("Niveau du match")})


with onglet_jeunes:
    if VUE_JEUNES and not fiche_param and not club_param:
        vue_jeunes()


with onglet_rcsc:
    if fiche_param:
        pass                      # la fiche ouverte depuis cet onglet s'affiche plus haut
    else:
        st.markdown("#### Effectif maison")
        st.title("Sporting de Charleroi")
        rayures(fine=True)

        _saisons_rcsc = requete(
            "SELECT DISTINCT saison FROM v_joueurs WHERE squadId = ? ORDER BY saison DESC",
            (RCSC_SQUAD_ID,))["saison"].tolist()
        if not _saisons_rcsc:
            st.warning("Aucun joueur du RSC Charleroi dans cette base.")
        else:
            saison_rcsc = st.radio("Saison", _saisons_rcsc, horizontal=True,
                                   key="saison_rcsc")
            eff = effectif_rcsc(saison_rcsc, cle_donnees())

            if eff.empty:
                st.warning(f"Aucun joueur évalué sur {saison_rcsc}.")
            else:
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Joueurs évalués", eff["playerId"].nunique())
                k2.metric(f"{COURT} médian", n_(eff["score"].median()))
                k3.metric("Âge médian", n_(eff["age"].median()))
                k4.metric("Minutes cumulées", f"{eff['minutes'].sum():,.0f}".replace(",", " "))
                st.caption(
                    "Seuls les joueurs ayant assez joué à un poste sont évalués par la pipeline "
                    "(400 minutes au minimum) : un joueur peu utilisé n'apparaît pas, "
                    "et un joueur ayant tenu deux postes apparaît une fois par poste.")

                # ---------------- equipe type ----------------
                st.markdown("#### Équipe type 4-2-3-1")
                st.caption("À chaque poste, le joueur qui a le plus joué **à ce poste** sur la "
                           "saison. :material/touch_app: Le bouton ouvre sa fiche complète.")
                # 09/12/2026 (Alex) : les joueurs poses sur un terrain dessine (CSS
                # st-key-terrain_rcsc : lignes noires sur fond blanc).
                with st.container(key="terrain_rcsc"):
                    pris: set = set()
                    for _ligne, cases in FORMATION_4231:
                        largeurs = []
                        for _t, _p, places in cases:
                            largeurs += [1] * places
                        # centrage : marges laterales sur les lignes courtes
                        marge = max(0, (4 - sum(1 for _ in largeurs)) / 2)
                        cols = st.columns(([marge] if marge else []) + largeurs
                                          + ([marge] if marge else []))
                        i = 1 if marge else 0
                        for titre, poste, places in cases:
                            candidats = ordre_cote(eff[(eff["position"] == poste)
                                                       & (~eff["playerId"].isin(pris))], places)
                            for k in range(places):
                                j = None
                                if len(candidats) > k:
                                    j = candidats.iloc[k]
                                    pris.add(int(j.playerId))
                                # 09/12/2026 (Alex) : meme intitule pour les deux cases d'un poste double
                                _carte_poste(cols[i], titre, j, saison_rcsc, num=0 if places == 1 else k + 1)
                                i += 1

                # ---------------- archetypes par poste ----------------
                st.markdown("#### Nos archétypes, poste par poste")
                st.caption("Quel archétype la plateforme applique à chaque poste du club, "
                           "et combien de joueurs y sont évalués.")
                lignes_arch = []
                for _ligne, cases in FORMATION_4231:
                    for titre, poste, _pl in cases:
                        sub = eff[eff["position"] == poste]
                        lignes_arch.append({
                            "Case": titre,
                            "Poste Impect": poste,
                            "Archétype(s)": " / ".join(dict.fromkeys(sub["archetypes"]))
                                            if not sub.empty else "—",
                            "Joueurs": len(sub),
                            "Minutes": int(sub["minutes"].sum()) if not sub.empty else 0,
                            # texte : une colonne numerique vide s'affiche "None"
                            f"Meilleur {COURT.lower()}":
                                f"{sub['score'].max():.1f}" if not sub.empty else "—",
                        })
                st.dataframe(pd.DataFrame(lignes_arch), hide_index=True, width="stretch")

                # ---------------- effectif complet ----------------
                st.markdown("#### Tous les joueurs évalués")
                st.caption("Un joueur ayant tenu deux postes apparaît une ligne par poste. "
                           ":material/touch_app: Coche une ligne pour ouvrir sa fiche.")
                # Une colonne entierement vide est affichee "None" par
                # st.dataframe des qu'elle a un format : on la retire plutot.
                # (la progression demande deux fenetres de match, elle n'existe
                # donc pas en debut de saison)
                _cols_rcsc = [c for c in
                              ["nom", "position", "archetypes", "profil_principal", "minutes",
                               "score", "performance", "qualite", "progression", "age",
                               "pied_fort", "taille_cm", "pilier_fort", "pilier_faible", "rang"]
                              if eff[c].notna().any()]
                ev_rcsc = st.dataframe(
                    eff, hide_index=True, width="stretch", key="tbl_rcsc",
                    on_select="rerun", selection_mode="single-row",
                    column_order=_cols_rcsc,
                    column_config={
                        "nom": st.column_config.TextColumn("Joueur"),
                        "position": st.column_config.TextColumn("Poste"),
                        "minutes": st.column_config.NumberColumn("Minutes", format="%d"),
                        "age": st.column_config.NumberColumn("Âge", format="%.1f"),
                        "pied_fort": st.column_config.TextColumn("Pied"),
                        "archetypes": st.column_config.TextColumn("Archétype(s)"),
                        "profil_principal": st.column_config.TextColumn("Profil RCSC"),
                        "score": st.column_config.ProgressColumn(
                            COURT, min_value=0, max_value=120, format="%.1f"),
                        "performance": st.column_config.NumberColumn("Perf.", format="%.1f"),
                        "qualite": st.column_config.NumberColumn("Qualité", format="%.1f"),
                        "progression": st.column_config.NumberColumn("Progr.", format="%+.1f"),
                        "taille_cm": st.column_config.NumberColumn("Taille", format="%d"),
                        "pilier_fort": st.column_config.TextColumn("Point fort"),
                        "pilier_faible": st.column_config.TextColumn("Point faible"),
                        "rang": st.column_config.NumberColumn("Rang mondial", format="%d"),
                    })
                _sel_r = ev_rcsc.selection["rows"] if ev_rcsc and "rows" in ev_rcsc.selection else []
                if _sel_r:
                    _j = eff.iloc[_sel_r[0]]
                    if st.button(f"Ouvrir la fiche de {_j.nom}", type="primary",
                                 key="rcsc_ouvrir", width="stretch"):
                        st.session_state["_archetype_a_appliquer"] = _j.archetype
                        st.query_params["fiche"] = "~".join(str(v) for v in (
                            int(_j.playerId), int(_j.squadId), int(_j.iterationId),
                            _j.position, _j.archetype))
                        st.rerun()
                st.download_button(
                    "Exporter l'effectif (CSV)", en_csv(eff),
                    f"rcsc_{saison_rcsc.replace('/', '-')}.csv", "text/csv", key="dl_rcsc")

# ----------------------------------------------------------------- mes listes
# Refonte 02/10/2026 : la liste n'est plus un tableau mort. Les lignes stockees
# ne gardent que le nom/club/score du jour de l'ajout -- on les RE-JOINT a
# v_joueurs pour afficher des valeurs a jour, ouvrir la fiche d'un clic,
# comparer plusieurs joueurs et deplacer des joueurs entre listes.
st.divider()


@st.cache_data(show_spinner=False)
def enrichir_liste(player_ids: tuple, lecture_col: str, poids: tuple = POIDS_DEFAUT) -> pd.DataFrame:
    """Valeurs actuelles des joueurs d'une liste, meilleure ligne par joueur.

    Un joueur peut avoir plusieurs lignes (saisons, postes) : on garde celle de
    score le plus haut, sinon la liste afficherait des doublons sans que l'on
    sache lequel est le bon.
    """
    if not player_ids:
        return pd.DataFrame()
    marques = ",".join("?" * len(player_ids))
    return requete(f"""
        SELECT playerId, nom AS nom_actuel, club AS club_actuel, competition, pays, saison,
               archetype AS archetype_actuel, position AS position_actuelle,
               round({lecture_col},1) AS score_actuel,
               round(score_performance,1) AS performance, round(qualite_actuelle,1) AS qualite,
               round(progression_credible,1) AS progression, round(age_years,1) AS age,
               minutes_jouees AS minutes, pied_fort, taille_cm, profil_principal,
               pilier_fort, pilier_faible, rang_archetype AS rang, squadId, iterationId
        FROM v_joueurs WHERE playerId IN ({marques})
        QUALIFY row_number() OVER (PARTITION BY playerId ORDER BY {lecture_col} DESC) = 1
        """, tuple(int(p) for p in player_ids))


@st.cache_data(show_spinner=False)
def _piliers_bruts_de(cles: tuple) -> pd.DataFrame:
    if not cles:
        return pd.DataFrame()
    ou = " OR ".join(["(playerId=? AND squadId=? AND iterationId=? AND position=? AND archetype=?)"] * len(cles))
    pa = [v for c in cles for v in c]
    return requete(f"""SELECT playerId, squadId, iterationId, position, archetype, pilier, poids, percentile
        FROM fait_pilier WHERE {ou}""", tuple(pa))


def piliers_de(cles: tuple) -> pd.DataFrame:
    """Percentiles par pilier pour un lot de joueurs (comparaison), ajustes au niveau du club (06/12/2026)."""
    p = _piliers_bruts_de(cles)
    if p.empty:
        return p
    p = ajuster_piliers(p, list(zip(p.playerId, p.squadId, p.iterationId, p.position, p.archetype)))
    return p[["playerId", "pilier", "poids", "percentile"]]


# 13/12/2026 (Alex) : section « Mes listes » retiree ; reste la liste des joueurs exclus,
# repliee, pour pouvoir en retirer un. Le code d'affichage d'une liste est inchange.
_toutes = []                                   # plus de liste vers laquelle deplacer
_n_exclus = len(contenu("exclus"))
_ong = st.expander(f"Joueurs exclus ({_n_exclus})", icon=":material/block:", expanded=False)
for nom_liste in ["exclus"]:
    with _ong:
        contenu_df = contenu(nom_liste)
        if contenu_df.empty:
            st.info("Liste vide. Ajoute des joueurs depuis leur fiche "
                    f"(bouton « Ajouter à « {nom_liste} » »).")
            continue

        vivant = enrichir_liste(tuple(contenu_df["playerId"].tolist()), SC, cle_donnees())
        df = contenu_df.merge(vivant, on="playerId", how="left")
        # Valeurs a jour quand le joueur est encore dans le build, valeurs
        # figees a l'ajout sinon (joueur sorti du perimetre).
        df["nom"] = df["nom_actuel"].fillna(df["nom"])
        df["club"] = df["club_actuel"].fillna(df["club"])
        if not SC_COTE:                   # le score fige a l'ajout n'est pas une cote
            df["score_actuel"] = df["score_actuel"].fillna(df["score"])
        df["archetype"] = df["archetype_actuel"].fillna(df["archetype"])
        df["position"] = df["position_actuelle"].fillna(df["poste"])
        df["priorite"] = df["priorite"].fillna("")
        df["note"] = df["note"].fillna("")
        _perdus = int(df["squadId"].isna().sum())

        # ---- Synthese de la liste
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Joueurs", len(df))
        k2.metric(f"{COURT} médian", n_(df["score_actuel"].median()))
        k3.metric("Âge médian", n_(df["age"].median()))
        k4.metric("Postes", df["archetype"].nunique())
        _rep = df["archetype"].value_counts()
        st.caption("Répartition : " + " · ".join(f"**{a}** {n}" for a, n in _rep.items())
                   + (f"  \n:material/warning: {_perdus} joueur(s) absent(s) du dernier build "
                      "(plus assez de minutes, ou saison non reprise) : valeurs figées à l'ajout."
                      if _perdus else ""))

        # ---- Tri / filtre interne
        f1, f2, f3 = st.columns([2, 2, 2])
        TRIS = {f"{COURT} ▼": ("score_actuel", False), "Progression ▼": ("progression", False),
                "Âge ▲": ("age", True), "Nom A→Z": ("nom", True),
                "Ajout récent ▼": ("ajoute_le", False), "Priorité": ("priorite", True)}
        _tri = f1.selectbox("Trier par", list(TRIS), key=f"tri_{nom_liste}")
        _col_tri, _asc = TRIS[_tri]
        _postes_liste = sorted(df["archetype"].dropna().unique())
        _f_poste = f2.multiselect("Filtrer par poste", _postes_liste, key=f"fp_{nom_liste}")
        _f_prio = f3.multiselect("Filtrer par priorité",
                                 [p for p in PRIORITES if p and p in set(df["priorite"])],
                                 key=f"fpr_{nom_liste}")
        vue = df.copy()
        if _f_poste:
            vue = vue[vue["archetype"].isin(_f_poste)]
        if _f_prio:
            vue = vue[vue["priorite"].isin(_f_prio)]
        vue = vue.sort_values(_col_tri, ascending=_asc, na_position="last").reset_index(drop=True)
        for _c in ("pilier_fort", "pilier_faible"):
            if _c in vue:
                vue[_c] = noms_piliers(vue[_c], vue["archetype"])

        st.caption(":material/touch_app: Coche une ligne pour ouvrir sa fiche, plusieurs pour comparer ou déplacer.")
        ev_liste = st.dataframe(
            vue, hide_index=True, width="stretch", height=min(430, 80 + 36 * len(vue)),
            key=f"tbl_{nom_liste}", on_select="rerun", selection_mode="multi-row",
            column_order=["priorite", "nom", "archetype", "club", "competition", "saison",
                          "score_actuel", "performance", "progression", "age", "minutes",
                          "pied_fort", "profil_principal", "pilier_fort", "pilier_faible",
                          "rang", "note"],
            column_config={
                "priorite": st.column_config.TextColumn("", width="small"),
                "score_actuel": st.column_config.ProgressColumn(
                    SC_COL, min_value=SC_MIN, max_value=SC_MAX, format=SC_FMT,
                    help=LECTURES[lecture]["aide"]),
                "performance": st.column_config.NumberColumn("Perf.", format="%.1f"),
                "progression": st.column_config.NumberColumn(
                    "Progr.", format="%+.1f",
                    help="Évolution estimée (points de niveau) entre ses derniers matchs et le reste de la saison, dès 675 min. "
                         "Moins il a joué, plus elle est ramenée vers zéro. Au-delà de ±3 = changement notable. Courbe dans "
                         "la fiche."),
                "archetype": st.column_config.TextColumn("Poste"),
                "profil_principal": st.column_config.TextColumn("Profil RCSC"),
                "pilier_fort": st.column_config.TextColumn("Point fort"),
                "pilier_faible": st.column_config.TextColumn("Point faible"),
                "rang": st.column_config.NumberColumn("Rang", format="%d"),
                "note": st.column_config.TextColumn("Note", width="medium"),
            })
        _sel = ev_liste.selection["rows"] if ev_liste and "rows" in ev_liste.selection else []
        choisis = vue.iloc[_sel] if _sel else vue.iloc[0:0]

        # ---- Actions groupees
        with st.container(border=True):
            if choisis.empty:
                st.caption("Sélectionne au moins un joueur pour agir dessus.")
            else:
                st.markdown(f"**{len(choisis)} sélectionné(s)** : "
                            + ", ".join(choisis["nom"].astype(str).head(6))
                            + ("…" if len(choisis) > 6 else ""))
                a1, a2, a3 = st.columns([2, 2, 2])
                _ids = [int(x) for x in choisis["playerId"]]
                if a1.button("Retirer de la liste", key=f"rm_{nom_liste}", width="stretch"):
                    for _p in _ids:
                        retirer(nom_liste, _p)
                    st.toast(f"{len(_ids)} joueur(s) retiré(s) de « {nom_liste} »")
                    st.rerun()
                _cibles = [n for n in _toutes if n != nom_liste] or []
                _dest = a2.selectbox("Vers la liste", ["—"] + _cibles,
                                     key=f"dest_{nom_liste}", label_visibility="collapsed")
                c1, c2 = a3.columns(2)
                if c1.button("Déplacer →", key=f"mv_{nom_liste}", width="stretch",
                             disabled=_dest == "—"):
                    n = deplacer(nom_liste, _dest, _ids, copier=False)
                    st.toast(f"{n} joueur(s) déplacé(s) vers « {_dest} »")
                    st.rerun()
                if c2.button("Copier", key=f"cp_{nom_liste}", width="stretch",
                             disabled=_dest == "—"):
                    n = deplacer(nom_liste, _dest, _ids, copier=True)
                    st.toast(f"{n} joueur(s) copié(s) vers « {_dest} »")
                    st.rerun()

        # ---- Annotation du joueur selectionne
        if len(choisis) == 1:
            j_ = choisis.iloc[0]
            with st.expander(f"Annoter {j_.nom}", expanded=False):
                n1, n2 = st.columns([1, 3])
                _p0 = j_["priorite"] if j_["priorite"] in PRIORITES else ""
                _prio = n1.selectbox("Priorité", PRIORITES, index=PRIORITES.index(_p0),
                                     key=f"prio_{nom_liste}_{j_.playerId}")
                _note = n2.text_input("Note", value=str(j_["note"] or ""),
                                      placeholder="ex. à revoir contre un bloc bas",
                                      key=f"note_{nom_liste}_{j_.playerId}")
                if st.button("Enregistrer", key=f"save_{nom_liste}_{j_.playerId}"):
                    annoter(nom_liste, int(j_.playerId), _note, _prio)
                    st.toast("Annotation enregistrée")
                    st.rerun()

        # ---- Comparaison par piliers
        if 2 <= len(choisis) <= 5:
            cles = tuple((int(r.playerId), int(r.squadId), int(r.iterationId), r.position, r.archetype)
                         for r in choisis.itertuples() if pd.notna(r.squadId))
            pil = piliers_de(cles)
            if not pil.empty:
                st.markdown("##### Comparaison par piliers")
                _memes = choisis["archetype"].nunique() == 1
                if not _memes:
                    st.warning(":material/warning: Postes différents : les piliers ne portent pas sur les mêmes "
                               "compétences, la comparaison n'a de sens que pilier par pilier "
                               "quand le nom est identique.")
                noms = dict(zip(choisis["playerId"].astype(int), choisis["nom"].astype(str)))
                pil["joueur"] = pil["playerId"].map(noms)
                _arch = dict(zip(choisis["playerId"].astype(int), choisis["archetype"].astype(str)))
                pil["pilier"] = noms_piliers(pil["pilier"], pil["playerId"].map(_arch))
                fig = go.Figure()
                for jn, g in pil.groupby("joueur"):
                    g = g.sort_values("poids", ascending=False)
                    fig.add_trace(go.Bar(x=g["pilier"], y=g["percentile"], name=str(jn)))
                fig.add_hline(y=50, line_dash="dot", line_color="grey")
                fig.update_layout(barmode="group", height=360, yaxis_title="Percentile du poste",
                                  yaxis_range=[0, 100], margin=dict(t=10, b=0, l=0, r=0),
                                  legend=dict(orientation="h", y=1.12))
                st.plotly_chart(fig, width="stretch")
                st.caption("50 = médiane du poste. Piliers classés par poids dans le score.")
        elif len(choisis) > 5:
            st.caption("Comparaison limitée à 5 joueurs : réduis la sélection.")

        # ---- Ouvrir la fiche
        if len(choisis) == 1 and pd.notna(choisis.iloc[0].get("squadId")):
            j_ = choisis.iloc[0]
            if st.button(f"Ouvrir la fiche de {j_.nom}", key=f"open_{nom_liste}",
                         width="stretch", type="primary"):
                st.session_state["_archetype_a_appliquer"] = j_.archetype
                st.query_params["fiche"] = "~".join(str(v) for v in (
                    int(j_.playerId), int(j_.squadId), int(j_.iterationId),
                    j_.position, j_.archetype))
                st.rerun()

        # ---- Export : la liste telle qu'elle est triee et filtree a l'ecran
        x1, x2, _ = st.columns([1, 1, 2])
        x1.download_button("Exporter la liste (CSV)",
                           en_csv(vue.drop(columns=[c for c in ("squadId", "iterationId") if c in vue])),
                           f"{nom_liste}.csv", "text/csv", key=f"dl_{nom_liste}", width="stretch")
        if EXCEL_DISPO:
            # Colonnes du tableau a l'ecran, dans le meme ordre, avec des intitules
            # lisibles : c'est un document a transmettre, pas un fichier technique.
            _export = vue[[c for c in EXPORT_LISTE if c in vue]].rename(columns=EXPORT_LISTE) \
                .rename(columns={"Score": COURT})
            # Un export qui echoue ne doit jamais emporter la page : sans ce garde-fou
            # l'erreur d'une liste empechait d'afficher toutes les listes suivantes.
            try:
                _xlsx = en_excel(_export, nom_liste)
            except Exception as _e:  # noqa: BLE001
                _xlsx = None
                x2.caption(f"Export Excel indisponible pour cette liste ({type(_e).__name__}).")
            if _xlsx is not None:
                x2.download_button(
                    "Exporter la liste (Excel)", _xlsx, f"{nom_liste}.xlsx",
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key=f"dlx_{nom_liste}", width="stretch")


# ======================================================================= accueil
# 13/12/2026 (Alex) : onglet « Accueil », tableau de bord commun a tous les utilisateurs
# (les listes Tri sont partagees). Blocs : etat des donnees, raccourcis, alertes du jour,
# etat des listes, contrats proches des joueurs suivis, effectif Charleroi. Les tableaux
# de joueurs sont cliquables (fiche complete). Requetes courtes, en cache (requete()).
ACCUEIL_LISTES_CONTRAT = ("tres_interessant", "suivi")   # listes surveillees pour les contrats
ACCUEIL_MOIS_CONTRAT = 12                                   # horizon des contrats proches
_GIF_VIDE = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"


def _accueil_lignes(paires: pd.DataFrame) -> pd.DataFrame:
    """Ligne la plus recente de chaque (playerId, archetype) demande, avec de quoi ouvrir la fiche."""
    if paires.empty:
        return pd.DataFrame()
    pids = sorted({int(p) for p in paires["playerId"]})
    d = requete(f"""SELECT playerId, archetype, nom, club, squadId, iterationId, position,
               round(score_percentile, 0) AS pct, score_percentile AS pct_x, round(age_years, 1) AS age,
               minutes_jouees AS minutes, contrat_fin, saison, competition, top5_europe,
               round(progression_credible, 1) AS progression
        FROM v_joueurs WHERE playerId IN ({','.join('?' * len(pids))})
        QUALIFY row_number() OVER (PARTITION BY playerId, archetype
                                   ORDER BY {FIN_SAISON_SQL} DESC, minutes_jouees DESC) = 1""",
                tuple(pids))
    if d.empty:
        return d
    paires = paires.assign(playerId=pd.to_numeric(paires["playerId"]).astype("int64"))
    d = d.assign(playerId=pd.to_numeric(d["playerId"]).astype("int64"))
    return paires.merge(d, on=["playerId", "archetype"], how="inner")


def _teinte_pct(v) -> str:
    """Fond rouge -> jaune -> vert selon le percentile (0 -> 100), en teinte legere."""
    if pd.isna(v):
        return ""
    t = max(0.0, min(1.0, float(v) / 100))
    rouge, jaune, vert = (215, 48, 39), (254, 224, 139), (26, 152, 80)
    a, z, u = (rouge, jaune, t * 2) if t < 0.5 else (jaune, vert, t * 2 - 1)
    r, g, b = (round(a[i] + (z[i] - a[i]) * u) for i in range(3))
    return f"background-color: rgba({r},{g},{b},0.35)"


def _accueil_tableau(d: pd.DataFrame, colonnes: dict, formats: dict, cle: str,
                     hauteur: int | str = "auto") -> None:
    """Tableau cliquable -> fiche complete. Cle tournante : au retour de la fiche,
    l'ancienne selection ne rouvre pas la fiche."""
    tour = st.session_state.get("_acc_tour", 0)
    vue = d.reset_index(drop=True).copy()
    if "blason" in colonnes:
        vue["blason"] = vue["squadId"].map(url_blason).fillna(_GIF_VIDE)
        if "club" in colonnes:             # 26/12/2026 (Alex) : a droite du club, pas a gauche du joueur
            _c = [c for c in colonnes if c != "blason"]
            _c.insert(_c.index("club") + 1, "blason")
            colonnes = {c: colonnes[c] for c in _c}
    sty = vue[list(colonnes)].style.format(formats, na_rep="")
    for c in ("pct", "pct_q"):
        if c in colonnes:
            sty = sty.map(_teinte_pct, subset=[c])
    # 14/12/2026 : le clic est lu dans le tableau tel qu'AFFICHE (memorise), pas dans celui recalcule
    # au rerun du clic -- l'ordre pouvait changer et ouvrir la fiche d'un autre joueur.
    affiche = st.session_state.get(f"_acc_vue_{cle}_{tour}")
    st.session_state[f"_acc_vue_{cle}_{tour}"] = vue[["playerId", "squadId", "iterationId", "position",
                                                      "archetype"]].copy()
    ev = st.dataframe(sty, hide_index=True, width="stretch", key=f"{cle}_{tour}", height=hauteur,
                      on_select="rerun", selection_mode="single-row", column_config=colonnes)
    lignes = ev.selection["rows"] if ev and "rows" in ev.selection else []
    if lignes:
        ref = affiche if affiche is not None and lignes[0] < len(affiche) else vue
        r = ref.iloc[lignes[0]]
        for k in [k for k in st.session_state if str(k).startswith("_acc_vue_")]:
            del st.session_state[k]
        st.session_state["_acc_tour"] = tour + 1
        ouvrir_fiche(r["playerId"], r["squadId"], r["iterationId"], r["position"], r["archetype"])


def _col(titre: str, **kw):
    return st.column_config.Column(tr(titre), **kw)


def _poste(a) -> str:
    return tr(ARCHETYPES.get(a, a))


def _accueil_donnees() -> None:
    st.markdown("##### " + tr("État des données"))
    k1, k2, k3, k4 = st.columns(4)
    _gl = pd.to_datetime(genere_le, errors="coerce")
    k1.metric(tr("Données du"), genere_le if pd.isna(_gl) else f"{_gl:%d/%m/%Y %H:%M}")
    if MON is not None:
        m = requete("""SELECT max(date) AS d,
                count(DISTINCT matchId) FILTER (WHERE date > (SELECT max(date) FROM mon.mon_match)
                                                - to_days(7)) AS n
            FROM mon.mon_match""").iloc[0]
        _d = pd.to_datetime(m["d"], errors="coerce")
        k2.metric(tr("Dernier match"), "—" if pd.isna(_d) else f"{_d:%d/%m/%Y}")
        k3.metric(tr("Matchs (7 jours)"), f"{int(m['n']):,}".replace(",", " "))
    n = requete(f"""SELECT count(DISTINCT competition) AS n FROM v_joueurs
        WHERE {FIN_SAISON_SQL} >= (SELECT max({FIN_SAISON_SQL}) FROM v_joueurs) - 1""").iloc[0]["n"]
    k4.metric(tr("Championnats en cours"), int(n))


def _aller(onglet: str, sous: str | None = None) -> None:
    st.session_state["onglet"] = tr(onglet)
    if sous:
        st.session_state["tri_onglet"] = tr(sous)


RACCOURCIS = [("Trier", ":material/style:", "Tri & listes", "Trier"),
              ("Alertes", ":material/notifications:", "Tri & listes", "Alertes"),
              ("Listes", ":material/checklist:", "Tri & listes", "Listes"),
              ("Scouting", ":material/search:", "Scouting saison", None),
              ("Monitoring", ":material/monitoring:", "Monitoring", None),
              ("Graphiques", ":material/scatter_plot:", "Graphiques", None),
              ("Charleroi", ":material/stadium:", "Sporting de Charleroi", None)]


def _accueil_raccourcis() -> None:
    st.markdown("##### " + tr("Raccourcis"))
    with st.container(key="acc_raccourcis"):       # 2 par ligne au telephone (CSS)
        _cols = st.columns(len(RACCOURCIS))
    for col, (lib, ico, ong, sous) in zip(_cols, RACCOURCIS):
        col.button(tr(lib), icon=ico, key=f"acc_va_{lib}", width="stretch",
                   on_click=_aller, args=(ong, sous))


ACCUEIL_ALERTES_PAS = 25          # « Afficher plus » ajoute 25 lignes
ACCUEIL_ALERTES_DEBUT = 15


def _hauteur_tableau(n: int, maxi: int = 760) -> int:
    """Hauteur d'un st.dataframe montrant n lignes (35 px par ligne + en-tete), plafonnee."""
    return min(maxi, 35 * (n + 1) + 3)


def _clubs_top5() -> set:
    d = requete("""SELECT DISTINCT squadId FROM v_joueurs WHERE top5_europe
                   AND saison = (SELECT max(saison) FROM v_joueurs WHERE top5_europe)""")
    return {int(x) for x in pd.to_numeric(d["squadId"], errors="coerce").dropna()}


def _alertes_n(v) -> None:
    st.session_state["acc_alertes_n"] = v


AJOUTS_FICHIER = next((d / "alertes_ajout.parquet" for d in (_ICI / "data", _ICI)
                       if (d / "alertes_ajout.parquet").exists()), None)
AJOUTS_CHOIX = {"Tous": None, "Aujourd'hui": 0, "Depuis hier": 1, "7 jours": 7}


@st.cache_data(show_spinner=False)
def _alertes_ajouts(signature: float) -> pd.DataFrame:
    """Jour d'entree de chaque joueur dans les alertes (dates_ajout.py, chaque nuit)."""
    return pd.read_parquet(AJOUTS_FICHIER)[["playerId", "archetype", "ajoute_le"]]


def _accueil_alertes() -> None:
    if MON is None:
        st.markdown("##### " + tr("Alertes du jour"))
        st.caption(tr("Monitoring indisponible."))
        return
    jours = int(MON["periode_defaut"])
    classes = {int(r[0]) for r in sql_listes("SELECT DISTINCT playerId FROM tri_listes", [])}
    paires = [(i, a) for a in ARCHETYPES for i in _alerte_400_mon(a, jours, MINUTES_ALERTE)
              if i not in classes]
    d = _accueil_lignes(pd.DataFrame(paires, columns=["playerId", "archetype"]))
    # 14/12/2026 (Alex) : par defaut, pas de joueurs du top 5 (clubs du top 5 compris, en coupe aussi)
    # ni de MLS -- meme regle que le filtre « Exclure top 5 » du scouting.
    st.session_state.setdefault("acc_excl_top5", True)
    if st.session_state["acc_excl_top5"] and not d.empty:
        top5 = _clubs_top5()
        sq = pd.to_numeric(d["squadId"], errors="coerce")
        d = d[~d["top5_europe"].fillna(False).astype(bool) & ~sq.isin(top5)
              & (d["competition"] != "Major League Soccer")]
    if AJOUTS_FICHIER is not None and not d.empty:         # 26/12/2026 (Alex) : date d'ajout dans l'app
        d = d.merge(_alertes_ajouts(AJOUTS_FICHIER.stat().st_mtime), on=["playerId", "archetype"], how="left")
    else:
        d["ajoute_le"] = pd.NaT
    # 26/12/2026 : une ligne par joueur (un 6 / 8 sortait deux fois) ; la mieux classee ouvre la fiche
    d = d.sort_values(["pct_x", "nom", "playerId", "archetype"], ascending=[False, True, True, True],
                      kind="stable", na_position="last") if not d.empty else d
    if not d.empty:
        _g = d.groupby("playerId")
        _postes, _dates = _g["archetype"].agg(lambda x: "/".join(dict.fromkeys(x))), _g["ajoute_le"].min()
        d = d.drop_duplicates("playerId")
        d = d.assign(poste=d["playerId"].map(_postes), ajoute_le=d["playerId"].map(_dates))
    _p80 = int((d["pct_x"] >= 80).sum()) if not d.empty else 0
    st.markdown("##### " + tr("Alertes du jour")
                + (" · " + tr("{a} au-dessus de P80, {n} en tout").format(a=_p80, n=len(d)) if not d.empty else ""))
    st.caption(tr("Pas encore triés : le total de la saison à leur poste a franchi {m} minutes sur les "
                  "{j} derniers jours.").format(m=MINUTES_ALERTE, j=jours))
    st.toggle(tr("Exclure top 5 et MLS"), key="acc_excl_top5")
    if d.empty:
        st.caption(tr("Aucune nouvelle alerte."))
        return
    if AJOUTS_FICHIER is not None:
        _choix = st.segmented_control(tr("Ajoutés"), list(AJOUTS_CHOIX), default="Tous", key="acc_ajoutes",
                                       label_visibility="collapsed",
                                       help="Jour où le joueur est entré dans les alertes de la plateforme.") or "Tous"
        if (_j := AJOUTS_CHOIX[_choix]) is not None:
            _auj = pd.Timestamp.now(tz="Europe/Brussels").tz_localize(None).normalize()
            d = d[d["ajoute_le"] >= _auj - pd.Timedelta(days=_j)]
            if d.empty:
                st.caption(tr("Aucun joueur ajouté sur cette période."))
                return
    compte = d["archetype"].value_counts()
    st.caption(" · ".join(f"{a} {int(compte[a])}" for a in ARCHETYPES if a in compte))
    n = int(st.session_state.get("acc_alertes_n", ACCUEIL_ALERTES_DEBUT))
    vue = d.head(n)
    # 26/12/2026 : largeurs serrees, tout tient dans la demi-page (date d'ajout comprise)
    _accueil_tableau(vue, {"blason": st.column_config.ImageColumn("", width=30),
                           "nom": _col("Joueur", width=106), "poste": _col("Poste", width=72), "club": _col("Club", width=80),
                           "age": _col("Âge", width=42), "pct": _col("Pct", width=42, help=tr("Percentile du Score au poste.")),
                           **({"ajoute_le": st.column_config.DateColumn(tr("Ajouté"), format="DD/MM", width=58,
                                                                        help=tr("Jour d'ajout dans les alertes."))}
                              if AJOUTS_FICHIER is not None else {}), "minutes": _col("Min.", width=48)},
                     {"age": "{:.1f}", "minutes": "{:.0f}", "pct": "{:.0f}"}, "acc_alertes",
                     hauteur=_hauteur_tableau(len(vue)))
    # 14/12/2026 (Alex) : creuser au-dela des 15 premiers
    b1, b2, b3 = st.columns([1, 1, 1])
    b1.caption(tr("{n} affichés sur {t}").format(n=len(vue), t=len(d)))
    if len(vue) < len(d):
        b2.button(tr("Afficher plus"), icon=":material/expand_more:", key="acc_al_plus", width="stretch",
                  on_click=_alertes_n, args=(n + ACCUEIL_ALERTES_PAS,))
        b3.button(tr("Tout afficher"), icon=":material/unfold_more:", key="acc_al_tout", width="stretch",
                  on_click=_alertes_n, args=(len(d),))
    elif n > ACCUEIL_ALERTES_DEBUT:
        b3.button(tr("Réduire"), icon=":material/expand_less:", key="acc_al_moins", width="stretch",
                  on_click=_alertes_n, args=(ACCUEIL_ALERTES_DEBUT,))


# 14/12/2026 (Alex) : etat des listes en tableau illustre (pictogrammes des listes, badges de poste)
TRI_COULEURS = {"tres_interessant": "26,152,80", "suivi": "44,127,184", "trop_cher": "184,134,11",
                "pas_assez_fort": "215,48,39", "neutre": "120,120,120"}
_CSS_LISTES = """<style>
.acc-ms{font-family:'Material Symbols Rounded';font-weight:normal;font-style:normal;font-size:1.15rem;
  line-height:1;letter-spacing:normal;text-transform:none;display:inline-block;white-space:nowrap;
  -webkit-font-feature-settings:'liga';font-feature-settings:'liga';vertical-align:-.2em;}
table.acc-listes{width:100%;border-collapse:separate;border-spacing:0;font-size:.82rem;margin:.2rem 0 .6rem;}
table.acc-listes th{font-family:var(--mono);font-size:.6rem;letter-spacing:.08em;text-transform:uppercase;
  color:var(--encre-3);font-weight:600;text-align:center;padding:.3rem .2rem .45rem;border-bottom:1px solid #1a1a1a;
  vertical-align:bottom;line-height:1.3;}
table.acc-listes th:first-child{text-align:left;}
table.acc-listes td{padding:.32rem .2rem;border-bottom:1px solid #ececec;text-align:center;}
table.acc-listes tr:hover td{background:#fafafa;}
table.acc-listes td.acc-p{text-align:left;white-space:nowrap;}
table.acc-listes tfoot td{border-top:1px solid #1a1a1a;border-bottom:0;font-weight:700;}
.acc-badge{display:inline-block;min-width:2.4em;text-align:center;font-family:var(--mono);font-size:.64rem;
  font-weight:700;letter-spacing:.06em;background:#111;color:#fff;border-radius:3px;padding:.12rem .3rem;margin-right:.45rem;}
.acc-n{display:inline-block;min-width:1.9em;border-radius:10px;padding:.08rem .4rem;font-weight:700;}
.acc-zero{color:#c8c8c8;}
.acc-tot{display:flex;align-items:center;gap:.4rem;justify-content:flex-end;}
.acc-bar{height:5px;background:#111;border-radius:3px;}
.acc-mvt{display:flex;align-items:center;gap:.55rem;padding:.38rem 0;border-bottom:1px solid #ececec;font-size:.82rem;}
.acc-mvt .acc-ms{font-size:1.25rem;}
.acc-mvt .acc-qui{margin-left:auto;color:var(--encre-3);font-family:var(--mono);font-size:.66rem;white-space:nowrap;}
.acc-mvt .acc-liste{color:var(--encre-2);}
</style>"""


def _ico_cat(c: str, taille: str = "") -> str:
    ico = TRI_CATEGORIES.get(c, ("", ":material/label:", ""))[1]
    nom = ico.removeprefix(":material/").removesuffix(":")
    st_ = f"color:rgb({TRI_COULEURS.get(c, '17,17,17')});" + (f"font-size:{taille};" if taille else "")
    return f"<span class='acc-ms' style='{st_}'>{nom}</span>"


def _accueil_listes() -> None:
    import html as _h
    st.markdown("##### " + tr("État des listes"))
    t = tri_places()
    if t.empty:
        st.caption(tr("Aucun joueur classé."))
        return
    postes = [a for a in ARCHETYPES] + sorted(set(t["archetype"].dropna()) - set(ARCHETYPES))
    cats = list(TRI_CATEGORIES)
    piv = (pd.crosstab(t["archetype"], t["categorie"]).reindex(index=postes, columns=cats, fill_value=0))
    tot = piv.sum(axis=1)
    maxi = {c: max(1, int(piv[c].max())) for c in cats}
    tmax = max(1, int(tot.max()))
    tete = "".join(f"<th title='{_h.escape(tr(TRI_CATEGORIES[c][0]))}'>{_ico_cat(c)}<br>"
                   f"{_h.escape(tr(TRI_CATEGORIES[c][2]))}</th>" for c in cats)
    lignes = []
    for a in postes:
        cases = []
        for c in cats:
            v = int(piv.at[a, c])
            if v:
                alpha = 0.12 + 0.38 * v / maxi[c]
                cases.append(f"<td><span class='acc-n' style='background:rgba({TRI_COULEURS[c]},{alpha:.2f})'>"
                             f"{v}</span></td>")
            else:
                cases.append("<td><span class='acc-zero'>·</span></td>")
        larg = round(46 * int(tot[a]) / tmax)
        lignes.append(f"<tr><td class='acc-p'><span class='acc-badge'>{_h.escape(a)}</span>"
                      f"{_h.escape(_poste(a))}</td>{''.join(cases)}"
                      f"<td><div class='acc-tot'><div class='acc-bar' style='width:{larg}px'></div>"
                      f"<b>{int(tot[a])}</b></div></td></tr>")
    pied = "".join(f"<td>{int(piv[c].sum())}</td>" for c in cats)
    st.markdown(_CSS_LISTES + "<table class='acc-listes'><thead><tr><th>" + _h.escape(tr("Poste")) + "</th>"
                + tete + "<th>" + _h.escape(tr("Total")) + "</th></tr></thead><tbody>" + "".join(lignes)
                + "</tbody><tfoot><tr><td class='acc-p'>" + _h.escape(tr("Total")) + "</td>" + pied
                + f"<td>{int(tot.sum())}</td></tr></tfoot></table>", unsafe_allow_html=True)
    st.markdown("###### " + tr("Derniers mouvements"))
    t = t.assign(le=pd.to_datetime(t["modifie_le"], errors="coerce")).sort_values("le", ascending=False).head(6)
    mvts = []
    for r in t.itertuples():
        liste = tr(TRI_CATEGORIES[r.categorie][2]) if r.categorie in TRI_CATEGORIES else str(r.categorie)
        quand = r.le.strftime("%d/%m %H:%M") if pd.notna(r.le) else ""
        par = str(r.modifie_par) if pd.notna(r.modifie_par) and str(r.modifie_par) else ""
        mvts.append(f"<div class='acc-mvt'>{_ico_cat(r.categorie)}<span class='acc-badge'>{_h.escape(str(r.archetype))}"
                    f"</span><b>{_h.escape(str(r.nom))}</b><span class='acc-liste'>→ {_h.escape(liste)}</span>"
                    f"<span class='acc-qui'>{_h.escape(par)}{' · ' if par and quand else ''}{quand}</span></div>")
    st.markdown("".join(mvts), unsafe_allow_html=True)


def _accueil_contrats() -> None:
    st.markdown("##### " + tr("Contrats proches de la fin"))
    st.caption(tr("Contrat qui finit dans les {n} mois.").format(n=ACCUEIL_MOIS_CONTRAT))
    # 14/12/2026 (Alex) : choix des listes, « Suivi très intéressant » seul par defaut
    c1, c2 = st.columns(2)
    voir = [c for c, col, defaut in zip(ACCUEIL_LISTES_CONTRAT, (c1, c2), (True, False))
            if col.checkbox(tr(TRI_CATEGORIES[c][0]), value=defaut, key=f"acc_ctr_{c}")]
    t = tri_places()
    t = t[t["categorie"].isin(voir)]
    d = _accueil_lignes(t[["playerId", "archetype", "categorie"]])
    if not d.empty:
        fin = pd.to_datetime(d["contrat_fin"], errors="coerce")
        auj = pd.Timestamp.today().normalize()
        d = d.assign(_fin=fin)[(fin >= auj) & (fin <= auj + pd.DateOffset(months=ACCUEIL_MOIS_CONTRAT))]
    if d.empty:
        st.caption(tr("Aucun contrat ne finit dans cet horizon."))
        return
    d = d.sort_values(["_fin", "pct", "nom", "playerId"], ascending=[True, False, True, True],
                      kind="stable").drop_duplicates("playerId")
    d = d.assign(contrat=d["_fin"].dt.strftime("%m/%Y"), poste=d["archetype"].map(_poste),
                 liste=d["categorie"].map(lambda c: tr(TRI_CATEGORIES[c][2])))
    _accueil_tableau(d, {"blason": st.column_config.ImageColumn("", width=30),
                         "nom": _col("Joueur"), "poste": _col("Poste"), "club": _col("Club"),
                         "liste": _col("Liste"), "contrat": _col("Contrat"), "pct": _col("Score pct")},
                     {"pct": "{:.0f}"}, "acc_contrats")


def _accueil_progressions() -> None:
    """16/12/2026 (Alex) : joueurs des listes suivies, tous postes, meilleure progression d'abord."""
    st.markdown("##### " + tr("Meilleures progressions"))
    st.caption(tr("Joueurs suivis, tous postes : évolution récente du niveau (±3 = changement notable)."))
    c1, c2 = st.columns(2)
    voir = [c for c, col, defaut in zip(ACCUEIL_LISTES_CONTRAT, (c1, c2), (True, False))
            if col.checkbox(tr(TRI_CATEGORIES[c][0]), value=defaut, key=f"acc_prog_{c}")]
    t = tri_places()
    t = t[t["categorie"].isin(voir)]
    d = _accueil_lignes(t[["playerId", "archetype", "categorie"]])
    if not d.empty:
        d = d[d["progression"].notna()]
    if d.empty:
        st.caption(tr("Aucune progression disponible pour ces listes."))
        return
    d = d.sort_values(["progression", "pct", "nom", "playerId"], ascending=[False, False, True, True],
                      kind="stable").drop_duplicates("playerId")
    d = d.assign(poste=d["archetype"].map(_poste),
                 liste=d["categorie"].map(lambda c: tr(TRI_CATEGORIES[c][2])))
    _accueil_tableau(d, {"blason": st.column_config.ImageColumn("", width=30),
                         "nom": _col("Joueur"), "poste": _col("Poste"), "club": _col("Club"),
                         "liste": _col("Liste"), "progression": _col("Progression"),
                         "pct": _col("Score pct")},
                     {"progression": "{:+.1f}", "pct": "{:.0f}"}, "acc_progressions", hauteur=400)


# 14/12/2026 (Alex) : effectif = terrain 4-2-3-1 miniature (V2b : dessin propre a la miniature,
# cases compactes « poste · score » + nom cliquable -> fiche ; minutes et archetype en infobulle).
MINI_ABR = {"Buteur": "BU", "Ailier gauche": "AG", "Meneur": "MO", "Ailier droit": "AD",
            "Milieu central": "MC", "Latéral gauche": "LG", "Défenseur central": "DC",
            "Latéral droit": "LD", "Gardien": "GB"}
_CSS_MINI = """<style>
.st-key-terrain_mini{max-width:600px;margin:.2rem auto 0;padding:1rem .7rem;gap:.9rem;border-radius:6px;
  background:#fff url("__SVG__") center/100% 100% no-repeat;}
[class*="st-key-mini_case_"]{background:#fff;border:1px solid #1a1a1a;border-radius:5px;padding:.22rem .25rem .18rem;
  gap:0;box-shadow:0 1px 4px rgba(0,0,0,.07);transition:transform .15s ease,box-shadow .15s ease;}
[class*="st-key-mini_case_"]:hover{transform:translateY(-1px);box-shadow:0 4px 10px rgba(0,0,0,.1);}
[class*="st-key-mini_case_"] [data-testid="stElementContainer"]{width:100%;}
[class*="st-key-mini_case_"] .stMarkdown p,[class*="st-key-mini_case_"] [data-testid="stMarkdownContainer"]{margin:0;}
[class*="st-key-mini_case_"] .stButton>button{border:0!important;background:transparent!important;box-shadow:none!important;
  min-height:0!important;padding:0 .1rem!important;width:100%;}
[class*="st-key-mini_case_"] .stButton>button p{font-size:.74rem!important;font-weight:700;line-height:1.15;color:#111;
  white-space:normal;text-align:center;}
[class*="st-key-mini_case_"] .stButton>button:hover p{text-decoration:underline;}
.mini-case{font-family:var(--mono);font-size:.55rem;letter-spacing:.08em;color:var(--encre-3);font-weight:600;
  text-align:center;line-height:1.3;}
.mini-case b{color:#111;}
.mini-vide{font-family:var(--mono);color:#bbb;text-align:center;font-size:.8rem;line-height:1.2;}
</style>""".replace("__SVG__", "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 68 105' preserveAspectRatio='none'%3E%3Cg fill='none' stroke='%23b5b5b5' stroke-width='1' vector-effect='non-scaling-stroke'%3E%3Crect x='1' y='1' width='66' height='103' vector-effect='non-scaling-stroke'/%3E%3Cline x1='1' y1='52.5' x2='67' y2='52.5' vector-effect='non-scaling-stroke'/%3E%3Cellipse cx='34' cy='52.5' rx='9.15' ry='7' vector-effect='non-scaling-stroke'/%3E%3Crect x='14' y='1' width='40' height='16.5' vector-effect='non-scaling-stroke'/%3E%3Crect x='14' y='87.5' width='40' height='16.5' vector-effect='non-scaling-stroke'/%3E%3Crect x='25' y='1' width='18' height='5.5' vector-effect='non-scaling-stroke'/%3E%3Crect x='25' y='98.5' width='18' height='5.5' vector-effect='non-scaling-stroke'/%3E%3C/g%3E%3C/svg%3E")


def _mini_case(col, titre: str, j, num: int) -> None:
    _k = MINI_ABR.get(titre, "X") + (f"_{num}" if num else "")
    with col.container(key=f"mini_case_{_k}"):
        abr = tr(MINI_ABR.get(titre, titre))
        if j is None:
            st.markdown(f"<div class='mini-case' title='{tr(titre)}'>{abr}</div><div class='mini-vide'>—</div>",
                        unsafe_allow_html=True)
            return
        st.markdown(f"<div class='mini-case' title='{tr(titre)}'>{abr} · <b>{n_(j.score, '{:.0f}')}</b></div>",
                    unsafe_allow_html=True)
        if st.button(str(j.nom), key=f"acc_mini_{_k}_{int(j.playerId)}", type="tertiary", width="stretch",
                     help=f"{j.archetypes} · {COURT} {n_(j.score, '{:.1f}')} · "
                          f"{j.minutes:,.0f} min".replace(",", " ")):
            ouvrir_fiche(j.playerId, j.squadId, j.iterationId, j.position, j.archetype)


def _accueil_effectif() -> None:
    st.markdown("##### " + tr("Effectif Charleroi"))
    s = requete(f"""SELECT saison FROM v_joueurs WHERE squadId = ?
                    ORDER BY {FIN_SAISON_SQL} DESC LIMIT 1""", (RCSC_SQUAD_ID,))
    if s.empty:
        st.caption(tr("Aucun joueur du RSC Charleroi dans cette base."))
        return
    saison = str(s.iloc[0]["saison"])
    eff = effectif_rcsc(saison)
    if eff.empty:
        st.caption(tr("Aucun joueur du RSC Charleroi dans cette base."))
        return
    st.caption(tr("Saison {s} : le joueur le plus utilisé à chaque poste. Clique sur un nom pour ouvrir "
                  "sa fiche.").format(s=saison))
    st.markdown(_CSS_MINI, unsafe_allow_html=True)
    with st.container(key="terrain_mini"):
        pris: set = set()
        for _ligne, cases in FORMATION_4231:
            largeurs = [1] * sum(p for _t, _p, p in cases)
            marge = max(0, (4 - len(largeurs)) / 2)
            cols = st.columns(([marge] if marge else []) + largeurs + ([marge] if marge else []), gap="small")
            i = 1 if marge else 0
            for titre, poste, places in cases:
                cand = ordre_cote(eff[(eff["position"] == poste) & (~eff["playerId"].isin(pris))], places)
                for k in range(places):
                    j = None
                    if len(cand) > k:
                        j = cand.iloc[k]
                        pris.add(int(j.playerId))
                    _mini_case(cols[i], titre, j, 0 if places == 1 else k + 1)
                    i += 1


def _bloc_sur(f) -> None:
    """Un bloc en panne (base des listes injoignable...) ne casse pas la page."""
    try:
        f()
    except Exception as e:                     # noqa: BLE001 -- affichage seulement
        st.caption(f"{tr('Bloc indisponible')} ({type(e).__name__})")


def vue_accueil() -> None:
    st.markdown("#### " + tr("Tableau de bord"))
    st.title(tr("Accueil"))
    rayures(fine=True)
    _bloc_sur(_accueil_donnees)
    _bloc_sur(_accueil_raccourcis)
    st.caption(":material/touch_app: " + tr("Clique sur une ligne pour ouvrir la fiche."))
    # 14/12/2026 (Alex) : deux colonnes independantes -- plus de trous entre blocs de hauteurs differentes
    g, d = st.columns(2, gap="large")
    with g:
        _bloc_sur(_accueil_alertes)
        _bloc_sur(_accueil_contrats)
    with d:
        _bloc_sur(_accueil_listes)
        _bloc_sur(_accueil_effectif)
        _bloc_sur(_accueil_progressions)


with onglet_accueil:
    if VUE_ACCUEIL:
        vue_accueil()


# 13/12/2026 (Alex) : double-clic sur « Fin de contrat » / « Taille » d'une fiche -> fenetre de correction
ecoute_double_clic()
