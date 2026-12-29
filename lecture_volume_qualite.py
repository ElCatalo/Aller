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
        # Pas de qualité : les récupérations par pressing baissent mécaniquement quand on presse beaucoup (lien -0,7).
        v=lambda d: _s(d, "NUMBER_OF_PRESSES"), q=None, mini=0, fmt="", fr=("pressings", "", ""), en=("pressures", "", "")),
    "aerien_defensif": dict(
        v=lambda d: _s(d, "WON_AERIAL_DUELS_DEF", "LOST_AERIAL_DUELS_DEF"),
        q=lambda d: (_s(d, "WON_AERIAL_DUELS_DEF"), _s(d, "WON_AERIAL_DUELS_DEF", "LOST_AERIAL_DUELS_DEF")), mini=20, fmt="%",
        fr=("duels aériens défensifs", "duels gagnés", ""), en=("defensive aerial duels", "duels won", "")),
    "aerien_offensif": dict(
        v=lambda d: _s(d, "WON_AERIAL_DUELS_OFF", "LOST_AERIAL_DUELS_OFF"),
        q=lambda d: (_s(d, "WON_AERIAL_DUELS_OFF"), _s(d, "WON_AERIAL_DUELS_OFF", "LOST_AERIAL_DUELS_OFF")), mini=20, fmt="%",
        fr=("duels aériens offensifs", "duels gagnés", ""), en=("offensive aerial duels", "duels won", "")),
    "securite_balle": dict(
        v=lambda d: _s(d, "OFFENSIVE_TOUCHES"), q=lambda d: (100 * _s(d, "BALL_LOSS_NUMBER"), _s(d, "OFFENSIVE_TOUCHES")), mini=300, fmt=".1f", sens=-1,
        fr=("ballons touchés", "pertes pour 100 touches", ""), en=("touches", "losses per 100 touches", "")),
}
PILIERS["recuperation"] = PILIERS["interventions"]

# Qualité en mots simples : (faible, haute). Un fait, pas un jugement : « peu d'éliminations par passe » est normal dans un jeu de position.
_ELIM_FR, _ELIM_EN = "adversaires éliminés par ", "opponents bypassed per "
MOTS = {p: (f"peu d'{_ELIM_FR}{a}", f"beaucoup d'{_ELIM_FR}{a}", f"few {_ELIM_EN}{b}", f"many {_ELIM_EN}{b}") for p, a, b in (
    ("progression_passe", "passe", "pass"), ("progression_dribble", "conduite", "carry"), ("reception_btl", "réception", "reception"),
    ("reception_box", "réception", "reception"), ("reception_profondeur", "réception", "reception"), ("reception_large", "réception", "reception"),
    ("interventions", "ballon récupéré", "ball win"), ("recuperation", "ballon récupéré", "ball win"))}
MOTS |= {"centre": ("peu de défenseurs éliminés par centre", "beaucoup de défenseurs éliminés par centre", "few defenders bypassed per cross", "many defenders bypassed per cross"),
         "creation": ("des occasions offertes peu dangereuses", "des occasions offertes dangereuses", "low-danger chances created", "dangerous chances created"),
         "finition": ("des occasions peu dangereuses", "des occasions dangereuses", "low-quality chances", "high-quality chances"),
         "aerien_defensif": ("peu de duels gagnés", "beaucoup de duels gagnés", "few of them won", "many of them won"),
         "securite_balle": ("beaucoup de pertes", "peu de pertes", "many losses", "few losses")}
MOTS["aerien_offensif"] = MOTS["aerien_defensif"]

# Répétition de la qualité par poste (54_fiabilite_lecture.py, 29/12/2026).
FIABILITE: dict[str, dict[str, float]] = {
    "progression_passe": {"CB": 0.62, "FB": 0.59, "SIX": 0.59, "EIGHT": 0.59, "NINE": 0.55, "TEN": 0.57, "WG": 0.59},
    "progression_dribble": {"CB": 0.18, "FB": 0.21, "SIX": 0.2, "EIGHT": 0.2, "TEN": 0.21, "WG": 0.2},
    "reception_btl": {"CB": 0.38, "FB": 0.37, "SIX": 0.58, "EIGHT": 0.58, "NINE": 0.45, "TEN": 0.5, "WG": 0.37},
    "reception_large": {"CB": 0.32, "FB": 0.68, "SIX": 0.55, "EIGHT": 0.55, "NINE": 0.59, "TEN": 0.64, "WG": 0.58},
    "finition": {"CB": 0.26, "FB": 0.44, "SIX": 0.51, "EIGHT": 0.51, "NINE": 0.34, "TEN": 0.34, "WG": 0.36},
    "interventions": {"CB": 0.39, "FB": 0.5, "SIX": 0.56, "EIGHT": 0.56, "NINE": 0.26, "TEN": 0.38, "WG": 0.3},
    "aerien_defensif": {"CB": 0.25, "FB": 0.2, "SIX": 0.22, "EIGHT": 0.22},
    "aerien_offensif": {"CB": 0.13, "FB": 0.28, "SIX": 0.22, "EIGHT": 0.22, "NINE": 0.44, "WG": 0.23},
    "securite_balle": {"CB": 0.76, "FB": 0.78, "SIX": 0.8, "EIGHT": 0.8, "NINE": 0.68, "TEN": 0.8, "WG": 0.75},
    "recuperation": {"CB": 0.39, "FB": 0.5, "SIX": 0.56, "EIGHT": 0.56, "NINE": 0.26, "TEN": 0.38, "WG": 0.3},
    "centre": {"FB": 0.05, "SIX": 0.04, "EIGHT": 0.04, "WG": 0.08},
    "creation": {"FB": 0.25, "SIX": 0.23, "EIGHT": 0.23, "NINE": 0.27, "TEN": 0.17, "WG": 0.23},
    "reception_box": {"NINE": 0.23, "WG": 0.14},
    "reception_profondeur": {"NINE": 0.21, "WG": 0.11},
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
        (_attendu(e, dict.fromkeys(PASSES, 1.0)), [_elim(e, x) for x in PASSES]) if p["q"] == "attendu" else p["q"] and p["q"](e)
        if "r" in p:
            p["r"](e)
    return vus


def moyennes_passes(pool: pd.DataFrame) -> dict[str, float]:
    m = pd.to_numeric(pool["minutes_kpi"], errors="coerce").fillna(0)
    return {p: float((_elim(pool, p) * m).sum() / max((_s(pool, f"SUCCESSFUL_PASSES{A}{p}") * m).sum(), 1e-9)) for p in PASSES}


def valeurs(d: pd.DataFrame, pilier: str, moy: dict[str, float]) -> pd.DataFrame:
    """v (par 90), n (actions sur la saison sous la qualité), q, r. Qualité vide sous le nombre minimum d'actions."""
    p, m = PILIERS[pilier], pd.to_numeric(d["minutes_kpi"], errors="coerce") / 90
    v = p["v"](d)
    vide = pd.Series(np.nan, index=d.index)
    num, den = (sum(_elim(d, x) for x in PASSES), _attendu(d, moy)) if p["q"] == "attendu" else p["q"](d) if p["q"] else (vide, vide)
    o = pd.DataFrame({"v": v, "n": v * m, "q": num / den.where(den > 0)}, index=d.index)
    o.loc[o["n"] < p["mini"], "q"] = np.nan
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


def _nb(x, fmt, en):
    if fmt == "ecart":
        t = f"{100 * (x - 1):+.0f} %"
    elif fmt == "%":
        t = f"{100 * x:.0f} %"
    elif fmt == "pts":
        t = f"{100 * x:+.1f} pts"
    else:
        t = f"{x:{fmt}}"
    return t.replace(" %", "%") if en else t.replace(".", ",")


def _rang(c, en):
    c = int(round(min(max(c, 1), 99)))
    if not en:
        return "1er centile" if c == 1 else f"{c}e centile"
    s = "th" if 10 <= c % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(c % 10, "th")
    return f"{c}{s} percentile"


def lire(ligne: pd.DataFrame, ref: dict, piliers, arch: str, en: bool = False) -> dict[str, dict]:
    """ligne : une ligne de fait_kpi_theme. Rend {pilier: lecture} : titre (la phrase), détail, fiabilité, centiles."""
    sortie = {}
    for p in piliers:
        if p not in PILIERS or ligne is None or ligne.empty:
            continue
        d, k = PILIERS[p], PILIERS[p]["en" if en else "fr"]
        x, t = valeurs(ligne.iloc[[0]], p, ref["moy"]).iloc[0], ref["ref"][p]
        cv = _centile(x["v"], t["v"])
        if cv is None:
            continue
        cq, cr = _centile(x["q"], t["q"], d.get("sens", 1)), _centile(x["r"], t["r"])
        fia = FIABILITE.get(p, {}).get(arch)
        juge = cq is not None and fia is not None and fia >= INDICATIF
        nv = 2 if cv >= HAUT else 0 if cv < BAS else 1
        nq = None if not juge else 2 if cq >= HAUT else 0 if cq < BAS else 1
        if en:
            vol = ("Few ", "Average number of ", "Many ")[nv] + k[0]
        else:
            vol = ("Peu ", "Nombre moyen ", "Beaucoup ")[nv] + ("d'" if k[0][0] in "aeiouyhéèê" else "de ") + k[0]
        if nq is None:
            suite = ""
        elif nq == 1:
            suite = ", average quality" if en else ", qualité moyenne"
        else:      # « mais » quand volume et qualité vont en sens contraire, « et » quand ils vont ensemble
            mot = MOTS[p][(2 if en else 0) + (nq == 2)]
            suite = (", " if nv == 1 else (", and " if en else ", et ") if nv == nq else (", but " if en else ", mais ")) + mot
        det = [f"{_nb(x['v'], '.1f', en)} / 90 ({_rang(cv, en)})"]
        if cq is not None:
            det.append(f"{k[1]} : {_nb(x['q'], d['fmt'], en)} ({_rang(cq, en)})".replace(" : ", ": " if en else " : "))
        if cr is not None and k[2]:
            det.append(f"{k[2]} : {_nb(x['r'], d['rfmt'], en)} ({_rang(cr, en)})".replace(" : ", ": " if en else " : "))
        if d["q"] is None:
            f = ("Volume only: winning the ball per pressure drops mechanically for players who press a lot." if en
                 else "Volume seulement : les récupérations par pressing baissent mécaniquement chez ceux qui pressent beaucoup.")
        elif cq is None:
            f = (f"Too few actions to judge quality ({x['n']:.0f}, {d['mini']} needed)." if en
                 else f"Trop peu d'actions pour juger la qualité ({x['n']:.0f}, il en faut {d['mini']}).")
        elif not juge:
            f = ("Quality given for information: it changes too much from one half-season to the next to describe the player." if en
                 else "Qualité donnée pour information : elle change trop d'une demi-saison à l'autre pour décrire le joueur.")
        elif fia < FIABLE:
            f = "Quality to be confirmed: only partly repeats over time." if en else "Qualité à confirmer : elle ne se répète qu'en partie dans le temps."
        else:
            f = "Reliable quality: it repeats over time." if en else "Qualité fiable : elle se répète dans le temps."
        if p == "progression_passe" and nv == 2 and nq == 0:
            f += (" Common in a positional game: many short, safe passes." if en
                  else " Fréquent dans un jeu de position : beaucoup de passes courtes et sûres.")
        sortie[p] = dict(titre=vol + suite, detail=" · ".join(det), fiabilite=f, cv=cv, cq=cq, cr=cr, juge=juge, fiable=bool(juge and fia >= FIABLE),
                         peu_mais_bien=bool(nv == 0 and nq == 2), beaucoup_faible=bool(nv == 2 and nq == 0))
    return sortie


def bloc_html(x: dict) -> str:
    """Bloc ajouté au panneau du pilier dans la fiche."""
    e = html.escape
    return (f'<div class="ctx"><p><b>{e(x["titre"])}</b><br>{e(x["detail"])}</p>'
            f'<p class="sous">{e(x["fiabilite"])}</p></div>')
