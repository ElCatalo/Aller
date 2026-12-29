"""Commentaire « volume / qualité / réussite » de chaque pilier (29/12/2026, demande d'Alex).

Le score reste un modèle de volume. Ce module dit COMMENT le joueur obtient sa note : beaucoup
d'actions ou peu, bien faites ou non. AFFICHAGE SEUL, rien n'entre dans un score.

  volume    nombre d'actions par 90 minutes ;
  qualité   ce que rapporte une action (adversaires et défenseurs éliminés, xG par tir...) ;
  réussite  part d'actions réussies.

Entrée : lignes de la table fait_kpi_theme (KPI Impect bruts, taux par 90 minutes, minutes_kpi).
Partagé par app.py (fiche, centiles toutes ligues) et Rapport_Adversaire/export_artefact.py
(centiles JPL). Bilingue : chaque texte existe en FR et en EN ici, rien à ajouter à i18n_en.json.

FIABILITE = répétition de la qualité d'une moitié de saison à l'autre, même joueur, même club
(Etude_Qualite_Performance/54_fiabilite_lecture.py). Une qualité qui ne se répète pas décrit ce qui
s'est passé, pas le joueur : le commentaire le dit et ne conclut pas.
"""
from __future__ import annotations

import html

import numpy as np
import pandas as pd

A = "_BY_ACTION_"
PASSES = ["LOW_PASS", "DIAGONAL_PASS", "CHIPPED_PASS", "SHORT_AERIAL_PASS"]
CENTRES = ["LOW_CROSS", "HIGH_CROSS"]
HAUT, BAS = 65, 35              # centiles : beaucoup / peu, bonne / faible
FIABLE, INDICATIF = 0.40, 0.25  # répétition de la qualité


def _s(d, *cols):
    return sum(pd.to_numeric(d[c], errors="coerce").fillna(0.0) for c in cols)


def _elim(d, p):
    return _s(d, f"BYPASSED_OPPONENTS{A}{p}", f"BYPASSED_DEFENDERS{A}{p}")


def _rec(d, *lieux):
    return _s(d, *(f"OFFENSIVE_TOUCHES{A}AVAILABILITY_{x}" for x in lieux))


def _rec_elim(d, *lieux):
    return _s(d, *(f"BYPASSED_{q}_RECEIVING{A}AVAILABILITY_{x}" for x in lieux for q in ("OPPONENTS", "DEFENDERS")))


def _tirs(d):
    return (_s(d, "SHOT_AT_GOAL_NUMBER") - _s(d, f"SHOT_AT_GOAL_NUMBER{A}PENALTY_KICK")).clip(lower=0)


def _npxg(d):
    return (_s(d, "SHOT_XG") - _s(d, f"SHOT_XG{A}PENALTY_KICK")).clip(lower=0)


def _attendu(d, moy):
    """Éliminations attendues pour ses types de passes (moy : éliminés par passe réussie, par type, au poste)."""
    return sum(_s(d, f"SUCCESSFUL_PASSES{A}{p}") * moy[p] for p in PASSES)


# Duels aériens (29/12/2026, Alex) : quantités séparées, réussite commune à tous les duels. Une moitié de saison donne trop peu de duels
# de chaque type ; réunis, la réussite se répète un peu mieux (Etude_Qualite_Performance/75). Chaque type est comparé à sa propre
# moyenne au poste, car un duel défensif se gagne plus souvent. La réussite n'est écrite qu'une fois, sur le pilier principal du poste.
AERIENS = {"aerien_defensif": "DEF", "aerien_offensif": "OFF"}
AER_PRINCIPAL = {"NINE": "aerien_offensif", "WG": "aerien_offensif", "TEN": "aerien_offensif"}      # ailleurs : aerien_defensif


def _duels(d, t):
    """gagnés, disputés (par 90 minutes)."""
    return _s(d, f"WON_AERIAL_DUELS_{t}"), _s(d, f"WON_AERIAL_DUELS_{t}", f"LOST_AERIAL_DUELS_{t}")


def _duels_tous(d, moy):
    """Duels gagnés au-dessus de l'attendu (attendu = moyenne du poste pour chaque type), duels disputés."""
    (wd, nd), (wo, no) = _duels(d, "DEF"), _duels(d, "OFF")
    return wd + wo - nd * moy["DEF"] - no * moy["OFF"], nd + no


# pilier -> v : volume ; q : (numérateur, dénominateur) de la qualité ; r : (numérateur, dénominateur) de la réussite ;
#   den : nombre d'actions sous la qualité ; mini : nombre minimum sur la saison ; sens -1 : moins = mieux ;
#   noms FR / EN : actions, qualité, réussite ; fmt : écriture de la qualité.
PILIERS = {
    "progression_passe": dict(
        v=lambda d: _s(d, *(f"SUCCESSFUL_PASSES{A}{p}" for p in PASSES)), q="attendu", mini=200, fmt="ecart",
        r=lambda d: (_s(d, "SUCCESSFUL_PASSES") - _s(d, "EXPECTED_PASSES"), _s(d, "SUCCESSFUL_PASSES", "UNSUCCESSFUL_PASSES")), rfmt="pts",
        fr=("passes", "adversaires éliminés par passe, contre l'attendu pour les mêmes types de passes", "précision contre l'attendu"),
        en=("passes", "opponents bypassed per pass, versus expected for these pass types", "accuracy versus expected")),
    "progression_dribble": dict(
        v=lambda d: _s(d, f"BYPASSED_OPPONENTS_NUMBER{A}DRIBBLE"),
        q=lambda d: (_elim(d, "DRIBBLE"), _s(d, f"BYPASSED_OPPONENTS_NUMBER{A}DRIBBLE")), mini=30, fmt=".1f",
        r=lambda d: (_s(d, "WON_GROUND_DUELS_OFF"), _s(d, "WON_GROUND_DUELS_OFF", "LOST_GROUND_DUELS_OFF")), rfmt="%",
        fr=("conduites qui éliminent", "adversaires éliminés par conduite", "duels offensifs gagnés"),
        en=("bypassing carries", "opponents bypassed per carry", "offensive duels won")),
    "reception_btl": dict(
        v=lambda d: _rec(d, "BTL"), q=lambda d: (_rec_elim(d, "BTL"), _rec(d, "BTL")), mini=40, fmt=".1f",
        fr=("réceptions entre les lignes", "adversaires éliminés par réception", ""),
        en=("receptions between the lines", "opponents bypassed per reception", "")),
    "reception_box": dict(
        v=lambda d: _rec(d, "IN_THE_BOX"), q=lambda d: (_rec_elim(d, "IN_THE_BOX"), _rec(d, "IN_THE_BOX")), mini=25, fmt=".1f",
        fr=("réceptions dans la surface", "adversaires éliminés par réception", ""),
        en=("receptions in the box", "opponents bypassed per reception", "")),
    "reception_profondeur": dict(
        v=lambda d: _rec(d, "FDR"), q=lambda d: (_rec_elim(d, "FDR"), _rec(d, "FDR")), mini=20, fmt=".1f",
        fr=("réceptions en profondeur", "adversaires éliminés par réception", ""),
        en=("receptions in behind", "opponents bypassed per reception", "")),
    "reception_large": dict(
        v=lambda d: _rec(d, "OUT_WIDE", "FDR"), q=lambda d: (_rec_elim(d, "OUT_WIDE", "FDR"), _rec(d, "OUT_WIDE", "FDR")), mini=40, fmt=".1f",
        fr=("réceptions côté et profondeur", "adversaires éliminés par réception", ""),
        en=("wide and deep receptions", "opponents bypassed per reception", "")),
    "centre": dict(
        v=lambda d: _s(d, *(f"{r}SUCCESSFUL_PASSES{A}{p}" for p in CENTRES for r in ("", "UN"))),
        q=lambda d: (_s(d, *(f"BYPASSED_DEFENDERS{A}{p}" for p in CENTRES)), _s(d, *(f"{r}SUCCESSFUL_PASSES{A}{p}" for p in CENTRES for r in ("", "UN")))),
        mini=20, fmt=".2f",
        r=lambda d: (_s(d, *(f"SUCCESSFUL_PASSES{A}{p}" for p in CENTRES)), _s(d, *(f"{r}SUCCESSFUL_PASSES{A}{p}" for p in CENTRES for r in ("", "UN")))), rfmt="%",
        fr=("centres", "défenseurs éliminés par centre", "centres réussis"), en=("crosses", "defenders bypassed per cross", "crosses completed")),
    "creation": dict(
        v=lambda d: _s(d, "SHOT_ASSISTS"), q=lambda d: (_s(d, "EXPECTED_GOAL_ASSISTS"), _s(d, "SHOT_ASSISTS")), mini=15, fmt=".2f",
        fr=("passes menant à un tir", "xA par passe menant à un tir", ""), en=("shot assists", "xA per shot assist", "")),
    "finition": dict(
        v=_tirs, q=lambda d: (_npxg(d), _tirs(d)), mini=15, fmt=".2f",
        fr=("tirs", "xG par tir, hors penalty", ""), en=("shots", "non-penalty xG per shot", "")),
    "interventions": dict(
        v=lambda d: _s(d, "BALL_WIN_NUMBER"), q=lambda d: (_s(d, "BALL_WIN_REMOVED_OPPONENTS"), _s(d, "BALL_WIN_NUMBER")), mini=40, fmt=".1f",
        r=lambda d: (_s(d, "WON_GROUND_DUELS_DEF"), _s(d, "WON_GROUND_DUELS_DEF", "LOST_GROUND_DUELS_DEF")), rfmt="%",
        fr=("ballons récupérés", "adversaires éliminés par ballon récupéré", "duels défensifs gagnés"),
        en=("ball wins", "opponents removed per ball win", "defensive duels won")),
    "pressing": dict(
        # Pas de réussite : les récupérations par pressing baissent mécaniquement quand on presse beaucoup (lien -0,7).
        # Intensité (29/12/2026, Alex) : pressings ramenés au ballon adverse, colonne calculée par themes_graphiques.py.
        v=lambda d: _s(d, "NUMBER_OF_PRESSES"), q=lambda d: (_s(d, "INTENSITE_PRESSIONS"), _s(d, "NUMBER_OF_PRESSES") * 0 + 1), mini=60, fmt=".1f",
        fr=("pressings", "", ""), en=("pressures", "", "")),
    "aerien_defensif": dict(
        v=lambda d: _s(d, "WON_AERIAL_DUELS_DEF", "LOST_AERIAL_DUELS_DEF"),
        q="aerien", mini=20, fmt="%",
        fr=("duels aériens défensifs", "duels gagnés", ""), en=("defensive aerial duels", "duels won", "")),
    "aerien_offensif": dict(
        v=lambda d: _s(d, "WON_AERIAL_DUELS_OFF", "LOST_AERIAL_DUELS_OFF"),
        q="aerien", mini=20, fmt="%",
        fr=("duels aériens offensifs", "duels gagnés", ""), en=("offensive aerial duels", "duels won", "")),
    "securite_balle": dict(
        v=lambda d: _s(d, "OFFENSIVE_TOUCHES"), q=lambda d: (100 * _s(d, "BALL_LOSS_NUMBER"), _s(d, "OFFENSIVE_TOUCHES")), mini=300, fmt=".1f", sens=-1,
        fr=("ballons touchés", "pertes pour 100 touches", ""), en=("touches", "losses per 100 touches", "")),
}
PILIERS["recuperation"] = PILIERS["interventions"]

# commentaires_clairs (29/12/2026, Alex) : une ligne par mesure, avec le nom de ce qui est compté.
# pilier -> (FR, EN) ; chaque langue : quantité, (étiquette, phrase) de la qualité, (étiquette, phrase) de la réussite. {x} = valeur.
_DBL_FR, _DBL_EN = ", défenseurs comptés double", ", defenders counted twice"
_REC = lambda fr, en: ((fr, ("Qualité", "{x} adversaire{s} éliminé{s} par réception" + _DBL_FR), None),
                       (en, ("Quality", "{x} opponents bypassed per reception" + _DBL_EN), None))
_AER = lambda fr, en: ((fr, ("Réussite", "{x} de duels aériens gagnés, défensifs et offensifs réunis"), None), (en, ("Success", "{x} of aerial duels won, defensive and offensive combined"), None))
TEXTES = {
    "progression_passe": (("passe{s} réussie{s}", ("Qualité", ""), ("Précision", "")), ("completed passes", ("Quality", ""), ("Accuracy", ""))),
    "progression_dribble": (
        ("conduite{s} de balle éliminant au moins un adversaire", ("Qualité", "{x} adversaire{s} éliminé{s} par conduite" + _DBL_FR), ("Réussite", "{x} de duels offensifs gagnés")),
        ("carries bypassing at least one opponent", ("Quality", "{x} opponents bypassed per carry" + _DBL_EN), ("Success", "{x} of offensive duels won"))),
    "reception_btl": _REC("ballon{s} reçu{s} entre les lignes", "balls received between the lines"),
    "reception_box": _REC("ballon{s} reçu{s} dans la surface", "balls received in the box"),
    "reception_profondeur": _REC("ballon{s} reçu{s} en profondeur", "balls received in behind"),
    "reception_large": _REC("ballon{s} reçu{s} sur le côté ou en profondeur", "balls received out wide or in behind"),
    "centre": (("centre{s} tenté{s}", ("Qualité", "{x} défenseur{s} éliminé{s} par centre"), ("Réussite", "{x} de centres réussis")),
               ("crosses attempted", ("Quality", "{x} defenders bypassed per cross"), ("Success", "{x} of crosses completed"))),
    "creation": (("passe{s} menant à un tir", ("Qualité", "{x} xG offert par passe menant à un tir"), None),
                 ("passes leading to a shot", ("Quality", "{x} xG created per pass leading to a shot"), None)),
    "finition": (("tir{s} hors penalty", ("Qualité", "{x} xG par tir, hors penalty"), None),
                 ("non-penalty shots", ("Quality", "{x} xG per shot, penalties excluded"), None)),
    "interventions": (("ballon{s} récupéré{s}", ("Qualité", "{x} adversaire{s} éliminé{s} par ballon récupéré"), ("Réussite", "{x} de duels défensifs gagnés")),
                      ("ball wins", ("Quality", "{x} opponents removed per ball win"), ("Success", "{x} of defensive duels won"))),
    "pressing": (("pressing{s}", ("Intensité", "{x} pressings par 90 min, à temps de ballon adverse égal"), None),
                 ("pressures", ("Intensity", "{x} pressures per 90 min, at equal opponent possession"), None)),
    "aerien_defensif": _AER("duel{s} aérien{s} défensif{s} disputé{s}", "defensive aerial duels contested"),
    "aerien_offensif": _AER("duel{s} aérien{s} offensif{s} disputé{s}", "offensive aerial duels contested"),
    "securite_balle": (("ballon{s} touché{s}", ("Pertes", "{x} ballon{s} perdu{s} pour 100 touches"), None),
                       ("touches", ("Losses", "{x} balls lost per 100 touches"), None)),
}
TEXTES["recuperation"] = TEXTES["interventions"]


# Qualité en mots simples : (faible, haute). Un fait, pas un jugement : « peu d'éliminations par passe » est normal dans un jeu de position.
_ELIM_FR, _ELIM_EN = "adversaires éliminés par ", "opponents bypassed per "
MOTS = {p: (f"peu d'{_ELIM_FR}{a}", f"beaucoup d'{_ELIM_FR}{a}", f"few {_ELIM_EN}{b}", f"many {_ELIM_EN}{b}") for p, a, b in (
    ("progression_passe", "passe", "pass"), ("progression_dribble", "conduite", "carry"), ("reception_btl", "réception", "reception"),
    ("reception_box", "réception", "reception"), ("reception_profondeur", "réception", "reception"), ("reception_large", "réception", "reception"),
    ("interventions", "ballon récupéré", "ball win"), ("recuperation", "ballon récupéré", "ball win"))}
MOTS |= {"centre": ("peu de défenseurs éliminés par centre", "beaucoup de défenseurs éliminés par centre", "few defenders bypassed per cross", "many defenders bypassed per cross"),
         "creation": ("des occasions offertes peu dangereuses", "des occasions offertes dangereuses", "low-danger chances created", "dangerous chances created"),
         "finition": ("des occasions peu dangereuses", "des occasions dangereuses", "low-quality chances", "high-quality chances"),
         "aerien_defensif": ("faible réussite sur l'ensemble de ses duels aériens", "bonne réussite sur l'ensemble de ses duels aériens", "low success across all his aerial duels", "good success across all his aerial duels"),
         "securite_balle": ("beaucoup de pertes", "peu de pertes", "many losses", "few losses")}
MOTS["aerien_offensif"] = MOTS["aerien_defensif"]
MOTS["pressing"] = ("une intensité faible", "une intensité forte", "low intensity", "high intensity")

# Répétition de la qualité par poste (54_fiabilite_lecture.py, 29/12/2026).
FIABILITE: dict[str, dict[str, float]] = {
    "progression_passe": {"CB": 0.62, "FB": 0.59, "SIX": 0.59, "EIGHT": 0.59, "NINE": 0.55, "TEN": 0.57, "WG": 0.59},
    "progression_dribble": {"CB": 0.18, "FB": 0.21, "SIX": 0.2, "EIGHT": 0.2, "TEN": 0.21, "WG": 0.2},
    "reception_btl": {"CB": 0.38, "FB": 0.37, "SIX": 0.58, "EIGHT": 0.58, "NINE": 0.45, "TEN": 0.5, "WG": 0.37},
    "reception_large": {"CB": 0.32, "FB": 0.68, "SIX": 0.55, "EIGHT": 0.55, "NINE": 0.59, "TEN": 0.64, "WG": 0.58},
    "finition": {"CB": 0.26, "FB": 0.44, "SIX": 0.51, "EIGHT": 0.51, "NINE": 0.34, "TEN": 0.34, "WG": 0.36},
    "interventions": {"CB": 0.39, "FB": 0.5, "SIX": 0.56, "EIGHT": 0.56, "NINE": 0.26, "TEN": 0.38, "WG": 0.3},
    "aerien_defensif": {"CB": 0.22, "FB": 0.21, "SIX": 0.22, "EIGHT": 0.22, "NINE": 0.46, "TEN": 0.27, "WG": 0.24},      # réussite sur tous les duels
    "aerien_offensif": {"CB": 0.22, "FB": 0.21, "SIX": 0.22, "EIGHT": 0.22, "NINE": 0.46, "TEN": 0.27, "WG": 0.24},      # réussite sur tous les duels
    "securite_balle": {"CB": 0.76, "FB": 0.78, "SIX": 0.8, "EIGHT": 0.8, "NINE": 0.68, "TEN": 0.8, "WG": 0.75},
    "recuperation": {"CB": 0.39, "FB": 0.5, "SIX": 0.56, "EIGHT": 0.56, "NINE": 0.26, "TEN": 0.38, "WG": 0.3},
    "centre": {"FB": 0.05, "SIX": 0.04, "EIGHT": 0.04, "WG": 0.08},
    "creation": {"FB": 0.25, "SIX": 0.23, "EIGHT": 0.23, "NINE": 0.27, "TEN": 0.17, "WG": 0.23},
    "reception_box": {"NINE": 0.23, "WG": 0.14},
    "reception_profondeur": {"NINE": 0.21, "WG": 0.11},
    "pressing": {"CB": 0.62, "FB": 0.59, "SIX": 0.61, "EIGHT": 0.61, "NINE": 0.66, "TEN": 0.64, "WG": 0.61},      # intensité (74_fiabilite_intensite.py)
}


def colonnes() -> list[str]:
    """KPI lus par ce module (tous présents dans fait_kpi_theme)."""
    vus: list[str] = []

    class _Espion(dict):
        def __missing__(self, c):
            if c not in vus:
                vus.append(c)
            return pd.Series([1.0])
    e = _Espion()
    for p in PILIERS.values():
        p["v"](e)
        (_attendu(e, dict.fromkeys(PASSES, 1.0)), [_elim(e, x) for x in PASSES]) if p["q"] == "attendu" else _duels_tous(e, dict(DEF=0.5, OFF=0.5)) if p["q"] == "aerien" else p["q"] and p["q"](e)
        if "r" in p:
            p["r"](e)
    return vus


def moyennes_passes(pool: pd.DataFrame) -> dict[str, float]:
    m = pd.to_numeric(pool["minutes_kpi"], errors="coerce").fillna(0)
    o = {p: float((_elim(pool, p) * m).sum() / max((_s(pool, f"SUCCESSFUL_PASSES{A}{p}") * m).sum(), 1e-9)) for p in PASSES}
    for t in AERIENS.values():      # part de duels aériens gagnés au poste, par type
        w, n = _duels(pool, t)
        o[t] = float((w * m).sum() / max((n * m).sum(), 1e-9))
    return o


def valeurs(d: pd.DataFrame, pilier: str, moy: dict[str, float], part: float = 1.0) -> pd.DataFrame:
    """v (par 90), n (actions sur la saison sous la qualité), q, r. Qualité vide sous le nombre minimum d'actions."""
    p, m = PILIERS[pilier], pd.to_numeric(d["minutes_kpi"], errors="coerce") / 90
    v = p["v"](d)
    vide = pd.Series(np.nan, index=d.index)
    num, den = (sum(_elim(d, x) for x in PASSES), _attendu(d, moy)) if p["q"] == "attendu" else _duels_tous(d, moy) if p["q"] == "aerien" else p["q"](d) if p["q"] else (vide, vide)
    o = pd.DataFrame({"v": v, "n": (den if p["q"] == "aerien" else v) * m, "q": num / den.where(den > 0)}, index=d.index)
    o.loc[o["n"] < part * p["mini"], "q"] = np.nan      # part 0,5 : lecture d'un joueur, prudente sous le minimum
    if "r" in p:
        a, b = p["r"](d)
        o["r"] = (a / b.where(b > 0)).where(b * m >= 25)
    else:
        o["r"] = np.nan
    return o


def reference(pool: pd.DataFrame) -> dict:
    """Répartition du volume, de la qualité et de la réussite chez les joueurs du poste (déjà filtrés aux minutes)."""
    moy, ref = moyennes_passes(pool), {}
    for p in PILIERS:
        x = valeurs(pool, p, moy)
        ref[p] = {c: np.sort(x[c].dropna().to_numpy(dtype=float)) for c in ("v", "q", "r")}
    return {"moy": moy, "ref": ref}


def _centile(x, tri, sens=1):
    if x is None or not np.isfinite(x) or len(tri) < 15:
        return None
    c = 100 * (np.searchsorted(tri, x, "left") + np.searchsorted(tri, x, "right")) / 2 / len(tri)
    return float(c if sens > 0 else 100 - c)


def _phrase(x, fmt, modele, en):
    """Valeur en toutes lettres. « ecart » et « pts » se lisent contre l'attendu ; les autres remplissent le modèle."""
    if fmt == "ecart":
        n = round(100 * (x - 1))
        if n == 0:
            return ("as many opponents bypassed as the position average, for the same types of passes" if en
                    else "autant d'adversaires éliminés que la moyenne du poste, pour les mêmes types de passes")
        return (f"{abs(n)}% {'more' if n > 0 else 'fewer'} opponents bypassed than the position average, for the same types of passes" if en
                else f"{abs(n)} % d'adversaires éliminés en {'plus' if n > 0 else 'moins'} que la moyenne du poste, pour les mêmes types de passes")
    if fmt == "pts":
        n = round(100 * x, 1)
        if n == 0:
            return "as many passes completed as expected given their difficulty" if en else "autant de passes réussies qu'attendu vu leur difficulté"
        t, pl = f"{abs(n):.1f}", "s" if abs(n) >= 2 else ""
        return (f"pass completion {t} points {'above' if n > 0 else 'below'} expected given their difficulty" if en
                else f"{t.replace('.', ',')} point{pl} de passes réussies de {'plus' if n > 0 else 'moins'} qu'attendu vu leur difficulté")
    t = (f"{100 * x:.0f}%" if en else f"{100 * x:.0f} %") if fmt == "%" else f"{x:{fmt}}"
    return modele.format(x=t if en else t.replace(".", ","), s="s" if round(x, 2) >= 2 else "")


def _pct(c, en):
    c = int(round(min(max(c, 1), 99)))
    return f"{c}%" if en else f"{c} %"


def lire(ligne: pd.DataFrame, ref: dict, piliers, arch: str, en: bool = False) -> dict[str, dict]:
    """ligne : une ligne de fait_kpi_theme. Rend {pilier: lecture} : titre (la phrase), détail, fiabilité, centiles."""
    sortie = {}
    for p in piliers:
        if p not in PILIERS or ligne is None or ligne.empty:
            continue
        d, k = PILIERS[p], PILIERS[p]["en" if en else "fr"]
        x, t = valeurs(ligne.iloc[[0]], p, ref["moy"], 0.5).iloc[0], ref["ref"][p]
        cv = _centile(x["v"], t["v"])
        if cv is None:
            continue
        aer = p in AERIENS
        principal = AER_PRINCIPAL.get(arch, "aerien_defensif")
        renvoi = aer and p != principal and principal in piliers      # réussite déjà écrite sur l'autre pilier aérien
        if renvoi:
            x["q"] = np.nan
        cq, cr = _centile(x["q"], t["q"], d.get("sens", 1)), _centile(x["r"], t["r"])
        fia = FIABILITE.get(p, {}).get(arch)
        peu = bool(cq is not None and x["n"] < d["mini"])      # assez pour donner la qualité, pas pour conclure
        juge = cq is not None and not peu and fia is not None and fia >= INDICATIF
        nv = 2 if cv >= HAUT else 0 if cv < BAS else 1
        nq = None if cq is None else 2 if cq >= HAUT else 0 if cq < BAS else 1
        if en:
            vol = ("Few ", "Average number of ", "Many ")[nv] + k[0]
        else:
            vol = ("Peu ", "Nombre moyen ", "Beaucoup ")[nv] + ("d'" if k[0][0] in "aeiouyhéèê" else "de ") + k[0]
        if nq is None:
            suite = ""
        elif nq == 1:
            suite = {"Réussite": (", réussite moyenne", ", average success"), "Pertes": (", nombre de pertes moyen", ", average number of losses"), "Intensité": (", intensité moyenne", ", average intensity")}.get(
                TEXTES[p][0][1][0], (", qualité moyenne", ", average quality"))[1 if en else 0]
        else:      # « mais » quand volume et qualité vont en sens contraire, « et » quand ils vont ensemble
            mot = MOTS[p][(2 if en else 0) + (nq == 2)]
            suite = (", " if nv == 1 else (", and " if en else ", et ") if nv == nq else (", but " if en else ", mais ")) + mot
        (nom_v, tq, tr_), lab = TEXTES[p][1 if en else 0], ": " if en else " : "
        nb = f"{x['v']:.1f}"
        if cq is not None and not juge:
            suite += " this season" if en else " cette saison"
        nom_v = nom_v.format(s="s" if round(x["v"], 1) >= 2 else "")
        lignes = [("Quantity", f"{nb} {nom_v} per 90 min, more than {_pct(cv, en)} of players in the position") if en
                  else ("Quantité", f"{nb.replace('.', ',')} {nom_v} par 90 min, plus que {_pct(cv, en)} des joueurs du poste")]
        if aer:
            m90 = float(ligne["minutes_kpi"].iloc[0]) / 90
            (wd, nd), (wo, no) = [tuple(int(round(float(z.iloc[0]) * m90)) for z in _duels(ligne.iloc[[0]], t_)) for t_ in ("DEF", "OFF")]
        for c, y, fmt, t in ((cq, (wd + wo) / max(nd + no, 1) if aer else x["q"], d["fmt"], tq), (cr, x["r"], d.get("rfmt"), tr_)):
            if c is not None and t:
                lignes.append((t[0], _phrase(y, fmt, t[1], en) + (f" (better than {_pct(c, en)} of players)" if en else f" (mieux que {_pct(c, en)} des joueurs)")))
        if aer and not renvoi and nd + no:
            lignes.append(("Detail", f"{wd} of {nd} won in defence, {wo} of {no} in attack") if en else ("Détail", f"{wd} gagné{'s' if wd > 1 else ''} sur {nd} en défensif, {wo} sur {no} en offensif"))
        quoi = tq[0].lower() if tq else ""      # qualité, réussite ou pertes : ce que juge la phrase de stabilité
        if d["q"] is None:
            f = ("Quantity only: winning the ball per pressure drops mechanically for players who press a lot." if en
                 else "Quantité seulement : plus un joueur presse, plus sa part de ballons récupérés par pressing baisse mécaniquement.")
        elif renvoi:
            f = (f"Success is judged once, on all his aerial duels: see {'offensive' if principal == 'aerien_offensif' else 'defensive'} aerial play." if en
                 else f"La réussite est jugée une seule fois, sur tous ses duels aériens : voir le jeu aérien {'offensif' if principal == 'aerien_offensif' else 'défensif'}.")
        elif aer and cq is None and not np.isfinite(x["q"]):
            f = (f"Too few aerial duels this season to judge success, even with defensive and offensive combined ({nd + no}, {d['mini']} needed)." if en
                 else f"Trop peu de duels aériens cette saison pour juger la réussite, même défensifs et offensifs réunis ({nd + no}, il en faut {d['mini']}).")
        elif cq is None and np.isfinite(x["q"]):
            f = ("Too few comparable players in the position to rank quality." if en
                 else "Trop peu de joueurs comparables au poste pour situer la qualité.")
        elif cq is None:
            f = (f"Too few actions to judge quality ({x['n']:.0f}, {d['mini']} needed)." if en
                 else f"Trop peu d'actions cette saison pour juger la qualité ({x['n']:.0f}, il en faut {d['mini']}).")
        elif peu:
            f = (f"Handle with care: {quoi} based on only {x['n']:.0f} actions this season ({d['mini']} needed to judge it)." if en
                 else f"À prendre avec prudence : {quoi} calculée sur {x['n']:.0f} actions seulement cette saison (il en faut {d['mini']} pour juger).".replace("pertes calculée", "pertes calculées"))
        elif not juge:
            f = (f"For information only: this level of {quoi} changes too much from one half-season to the next to describe the player." if en
                 else f"Pour information seulement : ce niveau de {quoi} change trop d'une moitié de saison à l'autre pour décrire le joueur.")
        elif fia < FIABLE:
            f = (f"Trend to be confirmed: this level of {quoi} only partly repeats from one half-season to the next." if en
                 else f"Tendance à confirmer : ce niveau de {quoi} ne se répète qu'en partie d'une moitié de saison à l'autre.")
        else:
            f = (f"Stable trend: this level of {quoi} repeats from one half-season to the next." if en
                 else f"Tendance stable : ce niveau de {quoi} se répète d'une moitié de saison à l'autre.")
        if p == "progression_passe" and nv == 2 and nq == 0:
            f += (" Common in possession-based teams: many short, safe passes." if en
                  else " Profil fréquent dans une équipe de possession : beaucoup de passes courtes et sûres.")
        f = f.replace("de intensité", "d'intensité")
        sortie[p] = dict(titre=vol + suite, detail="\n".join(a + lab + b for a, b in lignes), lignes=lignes, fiabilite=f, cv=cv, cq=cq, cr=cr, juge=juge, fiable=bool(juge and fia >= FIABLE),
                         sep=lab, peu_mais_bien=bool(juge and nv == 0 and nq == 2), beaucoup_faible=bool(juge and nv == 2 and nq == 0))
    return sortie


# Piliers sans volume / qualité dans fait_kpi_theme : commentaire tiré des centiles de leurs métriques (z orienté : haut = mieux).
MET_TEXTES = {   # métrique -> (FR, EN)
    "DEVIATION_CHANCES": ("Protection contre les occasions adverses", "Protection against opposition chances"),
    "DEVIATION_BYPASSED_DEFENDERS": ("Protection contre l'élimination de la défense", "Protection against defenders being bypassed"),
    "DEF_PXT_PASS": ("Protection de sa zone contre les passes", "Protection of his zone against passes"),
    "NPXG_P90": ("Occasions de but (xG hors penalty)", "Goal chances (non-penalty xG)"),
    "AVAILABILITY_IN_THE_BOX_SCORE": ("Disponibilité dans la surface", "Availability in the box"),
    "SHOT_XG_BY_ACTION_HEADER": ("Danger de la tête (xG)", "Heading threat (xG)"),
    "OFFENSIVE_TOUCHES_IN_PITCH_POSITION_OPPONENT_BOX": ("Ballons touchés dans la surface adverse", "Touches in the opposition box"),
    "GK_PREVENTED_GOALS_TOTAL_POSTSHOT_XG_PERCENT": ("Buts évités par rapport aux tirs subis", "Goals prevented relative to shots faced"),
    "SUCCESSFUL_PASSES_CLEAN": ("Nombre de passes réussies", "Number of completed passes"),
    "LOW_PASS_SCORE_CORR": ("Jeu au sol", "Ground passing"),
    "GK_CAUGHT_HIGH_BALLS_PERCENT": ("Ballons aériens captés", "High balls caught"),
    "GK_CAUGHT_AND_PUNCHED_HIGH_BALLS_PERCENT": ("Ballons aériens captés ou boxés", "High balls caught or punched"),
    "GK_SUCCESSFUL_LAUNCHES_PERCENT": ("Relances longues réussies", "Successful long launches"),
    "PASSING_ACCURACY_OVER_EXPECTED": ("Précision des passes vu leur difficulté", "Passing accuracy given difficulty"),
    "GOAL_KICK_SCORE": ("Dégagements aux 6 mètres", "Goal kicks"),
    "DIAGONAL_PASS_SCORE_CORR": ("Passes diagonales", "Diagonal passes"),
    "BALL_LOSS_REMOVED_TEAMMATES_PER_100_TOUCHES": ("Maîtrise des pertes qui éliminent des coéquipiers", "Control of losses that take teammates out"),
    "CRITICAL_BALL_LOSS_PER_100_TOUCHES": ("Maîtrise des pertes critiques", "Control of critical losses"),
    "DEF_PXT_BALL_LOSS_PER_100_TOUCHES": ("Maîtrise du danger après ses pertes", "Control of the danger after his losses"),
    "GK_DEFENSIVE_TOUCHES_OUTSIDE_OWN_BOX": ("Interventions hors de sa surface", "Actions outside his box"),
}


def par_metriques(pilier: str, arch: str) -> bool:
    return arch == "GK" or pilier in ("positionnement", "dernier_tiers")


def lire_metriques(mesures: dict, arch: str, en: bool = False) -> dict[str, dict]:
    """mesures : pilier -> [(métrique, centile orienté : 100 = meilleur)], de la plus lourde à la plus légère. Même sortie que lire()."""
    sortie = {}
    for p, lot in mesures.items():
        m = [(MET_TEXTES[k][1 if en else 0], float(c)) for k, c in lot if k in MET_TEXTES and c is not None and np.isfinite(c)]
        if not par_metriques(p, arch) or not m:
            continue
        haut, bas = max(m, key=lambda x: x[1]), min(m, key=lambda x: x[1])
        fort, faible = haut[1] >= HAUT, bas[1] < BAS
        if len(m) == 1:
            t = (("Strong point", "Weak point", "Average for the position") if en else ("Point fort", "Point faible", "Dans la moyenne du poste"))[0 if fort else 1 if faible else 2]
        elif bas[1] >= HAUT:
            t = "Strong on every measure" if en else "Bon sur toutes les mesures"
        elif haut[1] < BAS:
            t = "Weak on every measure" if en else "Faible sur toutes les mesures"
        elif not fort and not faible:
            t = "Average for the position, no clear strong or weak point" if en else "Dans la moyenne du poste, sans point fort ni point faible net"
        else:
            a, b, c = ("Strong point: ", "Weak point: ", "; weak point: ") if en else ("Point fort : ", "Point faible : ", " ; point faible : ")
            bn, hn = bas[0][0].lower() + bas[0][1:], haut[0][0].lower() + haut[0][1:]
            t = a + hn + (c + bn if faible else "") if fort else b + bn
        lignes = [(k, f"better than {_pct(c, en)} of players in the position" if en else f"mieux que {_pct(c, en)} des joueurs du poste") for k, c in m]
        if p == "positionnement":
            f = ("Mostly a team measure: it depends heavily on how his whole team defends." if en
                 else "Mesure surtout collective : elle dépend beaucoup de la façon de défendre de toute son équipe.")
        else:
            f = "Stability over time not measured for this pillar." if en else "Stabilité dans le temps non mesurée pour ce pilier."
        lab = ": " if en else " : "
        sortie[p] = dict(titre=t, detail="\n".join(a + lab + b for a, b in lignes), lignes=lignes, sep=lab, fiabilite=f, cv=None, cq=None, cr=None,
                         juge=False, fiable=False, peu_mais_bien=False, beaucoup_faible=False)
    return sortie


def bloc_html(x: dict) -> str:
    """Bloc ajouté au panneau du pilier dans la fiche."""
    e = html.escape
    corps = "".join(f"<br>{e(a)}{x['sep']}<b>{e(b)}</b>" for a, b in x["lignes"])
    return (f'<div class="ctx"><p><b>{e(x["titre"])}</b>{corps}</p>'
            f'<p class="sous">{e(x["fiabilite"])}</p></div>')
