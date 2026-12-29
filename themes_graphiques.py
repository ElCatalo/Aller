"""Onglet « Graphiques » de la plateforme (07/12/2026, demande d'Alex).

Nuages de points préfaits par thématique (passe, progression, réception, conduite, tir,
création, interventions, pressing, perte de balle, jeu sous pression) sur les joueurs
retenus par les filtres de la barre latérale, pour repérer les profils qui sortent du lot.

Trois blocs dans ce module, partagés par db_build.py et app.py :
  KPI_BRUTS   colonnes Impect (réponse player-kpis, TAUX PAR 90 MINUTES) copiées par
              db_build.py dans la table fait_kpi_theme ;
  METRIQUES   métriques affichées, calculées dans l'app à partir de ces colonnes
              (ou de colonnes de v_joueurs : jeu sous pression, âge, score) ;
  THEMES      graphiques préfaits (axe X, axe Y, question posée), libellés FR + EN.

Rien ici n'entre dans un score : c'est une lecture des KPI bruts, non ajustés au niveau
du championnat. Les traductions anglaises sont recopiées dans i18n_en.json par
patch_i18n_graphiques.py (à relancer après toute modification des libellés).
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

TABLE = "fait_kpi_theme"
CLES = ["playerId", "squadId", "iterationId", "position"]

# ------------------------------------------------------------------ KPI bruts
# Passes jouées au pied dans le jeu (sans coups de pied arrêtés ni dégagements).
PASSES_PIED = ["LOW_PASS", "DIAGONAL_PASS", "CHIPPED_PASS", "SHORT_AERIAL_PASS", "LOW_CROSS", "HIGH_CROSS"]
LONGUES = ["DIAGONAL_PASS", "CHIPPED_PASS"]
CENTRES = ["LOW_CROSS", "HIGH_CROSS"]
# Réceptions selon la situation (classement Impect des actions « availability »).
RECEPTIONS = ["IN_THE_BACK", "OUT_WIDE", "BTL", "FDR", "IN_THE_BOX"]

KPI_BRUTS = (
    # progression, toutes actions
    ["BYPASSED_OPPONENTS", "BYPASSED_DEFENDERS", "BYPASSED_OPPONENTS_NUMBER",
     "BYPASSED_OPPONENTS_AT_PHASE_IN_POSSESSION", "BYPASSED_OPPONENTS_AT_PHASE_ATTACKING_TRANSITION",
     "BYPASSED_OPPONENTS_NUMBER_TO_PITCH_POSITION_FINAL_THIRD",
     "BYPASSED_OPPONENTS_NUMBER_TO_PITCH_POSITION_OPPONENT_BOX"]
    # passes
    + ["SUCCESSFUL_PASSES", "UNSUCCESSFUL_PASSES", "EXPECTED_PASSES", "PXT_PASS"]
    + [f"{p}_BY_ACTION_{a}" for a in PASSES_PIED
       for p in ("BYPASSED_OPPONENTS", "BYPASSED_DEFENDERS", "BYPASSED_OPPONENTS_NUMBER",
                 "SUCCESSFUL_PASSES", "UNSUCCESSFUL_PASSES")]
    # création
    + ["EXPECTED_GOAL_ASSISTS", "EXPECTED_SHOT_ASSISTS", "SHOT_ASSISTS", "ASSISTS", "PRE_ASSISTS",
       "SHOT_CREATING_ACTIONS"]
    # réception
    + ["BYPASSED_OPPONENTS_RECEIVING", "BYPASSED_DEFENDERS_RECEIVING", "BYPASSED_OPPONENTS_RECEIVING_NUMBER",
       "PXT_REC", "OFFENSIVE_TOUCHES", "OFFENSIVE_TOUCHES_IN_PITCH_POSITION_OPPONENT_BOX",
       "OFFENSIVE_TOUCHES_BY_ACTION_HOLD_UP_PLAY", "BYPASSED_OPPONENTS_RECEIVING_BY_ACTION_HOLD_UP_PLAY"]
    + [f"OFFENSIVE_TOUCHES_BY_ACTION_AVAILABILITY_{s}" for s in RECEPTIONS]
    + [f"{p}_RECEIVING_BY_ACTION_AVAILABILITY_{s}" for s in ("BTL", "FDR", "IN_THE_BOX", "OUT_WIDE")
       for p in ("BYPASSED_OPPONENTS", "BYPASSED_DEFENDERS")]
    # conduite
    + ["BYPASSED_OPPONENTS_BY_ACTION_DRIBBLE", "BYPASSED_DEFENDERS_BY_ACTION_DRIBBLE",
       "BYPASSED_OPPONENTS_NUMBER_BY_ACTION_DRIBBLE", "WON_GROUND_DUELS_OFF", "LOST_GROUND_DUELS_OFF",
       "PXT_DRIBBLE", "DISTANCE_TO_GOAL_COVERED_DRIBBLE", "BALL_LOSS_REMOVED_TEAMMATES_BY_ACTION_DRIBBLE",
       "NUMBER_OF_FOULS_WON"]
    # tir
    + ["SHOT_AT_GOAL_NUMBER", "SHOT_AT_GOAL_NUMBER_ON_TARGET", "SHOT_AT_GOAL_NUMBER_BLOCKED",
       "SHOT_AT_GOAL_NUMBER_BY_ACTION_PENALTY_KICK", "SHOT_AT_GOAL_NUMBER_BY_ACTION_HEADER",
       "SHOT_AT_GOAL_NUMBER_BY_ACTION_LONG_RANGE_SHOT", "SHOT_AT_GOAL_NUMBER_IN_PITCH_POSITION_OPPONENT_BOX",
       "SHOT_XG", "SHOT_XG_BY_ACTION_PENALTY_KICK", "SHOT_XG_BY_ACTION_HEADER", "POSTSHOT_XG",
       "GOALS", "GOALS_BY_ACTION_PENALTY_KICK"]
    # interventions, duels
    + ["BALL_WIN_NUMBER", "BALL_WIN_REMOVED_OPPONENTS", "PXT_BALL_WIN", "SECOND_BALL_WIN", "NUMBER_OF_FOULS",
       "WON_GROUND_DUELS_DEF", "LOST_GROUND_DUELS_DEF", "WON_AERIAL_DUELS_DEF", "LOST_AERIAL_DUELS_DEF",
       "WON_AERIAL_DUELS_OFF", "LOST_AERIAL_DUELS_OFF"]
    + [f"BALL_WIN_NUMBER_BY_ACTION_{a}" for a in ("INTERCEPTION", "DUEL", "LOOSE_BALL_REGAIN", "HEADER", "BLOCK")]
    + [f"BALL_WIN_NUMBER_IN_PITCH_POSITION_{z}" for z in ("FINAL_THIRD", "OPPONENT_BOX")]
    # pressing
    + ["NUMBER_OF_PRESSES", "NUMBER_OF_PRESSES_BUILD_UP", "NUMBER_OF_PRESSES_BETWEEN_THE_LINES",
       "NUMBER_OF_PRESSES_COUNTER_PRESS",
       # 07/12/2026 : intensité du pressing (récupérations dans la transition défensive = juste après la perte)
       "BALL_WIN_NUMBER_AT_PHASE_DEFENSIVE_TRANSITION", "BALL_WIN_REMOVED_OPPONENTS_AT_PHASE_DEFENSIVE_TRANSITION"]
    # perte de balle
    + ["BALL_LOSS_NUMBER", "CRITICAL_BALL_LOSS_NUMBER", "BALL_LOSS_REMOVED_TEAMMATES"]
)


# 29/12/2026 : pressions ramenees au ballon adverse (meme idee que la V10) : pressions du match x touches adverses moyennes du championnat
# / touches adverses de ce match. Calculee ici, a partir des caches match_kpis_, pour tous les postes ; sans coefficient d'adversaire.
CALCULES = ["INTENSITE_PRESSIONS"]


def _facteur_intensite(cache_dir, it: int) -> "pd.DataFrame | None":
    """playerId, squadId, position -> intensite / nombre de pressions sur la saison. None si le cache par match manque."""
    f = Path(cache_dir) / f"match_kpis_{it}.pkl"
    if not f.exists():
        return None
    try:
        m = pd.read_pickle(f)[["matchId", "playerId", "squadId", "position", "NUMBER_OF_PRESSES", "OFFENSIVE_TOUCHES"]]
    except Exception:                                       # cache illisible ou ancien format
        return None
    m = m[m["playerId"] != -1].copy()
    for c in ("playerId", "squadId", "NUMBER_OF_PRESSES", "OFFENSIVE_TOUCHES"):
        m[c] = pd.to_numeric(m[c], errors="coerce")
    adverses = m.groupby("matchId")["OFFENSIVE_TOUCHES"].transform("sum") - m.groupby(["matchId", "squadId"])["OFFENSIVE_TOUCHES"].transform("sum")
    adverses = adverses.where(adverses > 100)
    m["i"] = m["NUMBER_OF_PRESSES"] * (adverses.groupby([m["matchId"], m["squadId"]]).first().mean() / adverses).fillna(1.0)
    g = m.groupby(["playerId", "squadId", "position"], as_index=False)[["i", "NUMBER_OF_PRESSES"]].sum()
    g["facteur"] = g["i"] / g["NUMBER_OF_PRESSES"].where(g["NUMBER_OF_PRESSES"] > 0)
    return g[["playerId", "squadId", "position", "facteur"]]


# ------------------------------------------------------------------ construction (db_build.py)
def construire(cache_dir, cles: pd.DataFrame, merge_positions, postes_voisins: dict,
               log=print, speciales: "dict | None" = None) -> pd.DataFrame:
    """fait_kpi_theme : KPI bruts par joueur x club x saison x poste, au format des lignes
    de fait_joueur_saison (memes regroupements de postes que la V10).

    AUCUN APPEL API : relit les caches kpis_*.pkl (reponse player-kpis complete, une ligne
    par poste occupe, valeurs en taux par 90 minutes).
    - postes fusionnes (DM + CM...) : merge_positions de la V10, moyenne au prorata du temps de jeu ;
    - postes voisins (ailier gauche + droit, latéral gauche + droit, 10 + 9) : meme fusion ;
    - fiches speciales (29/12/2026) : {playerId: (archetype, postes)} -> ligne SPECIALE_<ARCH>, meme fusion ;
    - on ne garde que les lignes presentes dans fait_joueur_saison (`cles`).
    """
    voulues = set(pd.to_numeric(cles["iterationId"], errors="coerce").dropna().astype(int))
    morceaux, sans = [], 0
    for f in sorted(glob.glob(str(Path(cache_dir) / "kpis_*.pkl"))):
        try:
            it = int(Path(f).stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        if it not in voulues:
            continue
        try:
            k = pd.read_pickle(f)
        except Exception:                                   # cache illisible : championnat saute
            sans += 1
            continue
        if not {"playerId", "squadId", "position", "playDuration"} <= set(k.columns):
            sans += 1
            continue
        cols = [c for c in KPI_BRUTS if c in k.columns]
        k = k[["playerId", "squadId", "position", "playDuration"] + cols].copy()
        for c in ["playerId", "squadId", "playDuration"] + cols:
            k[c] = pd.to_numeric(k[c], errors="coerce")
        k = k.dropna(subset=["playerId", "squadId"]).drop_duplicates(["playerId", "squadId", "position"])
        k["iterationId"] = it
        fac = _facteur_intensite(cache_dir, it)             # 29/12/2026
        k["INTENSITE_PRESSIONS"] = np.nan
        if fac is not None and "NUMBER_OF_PRESSES" in k.columns:
            k = k.drop(columns="INTENSITE_PRESSIONS").merge(fac, on=["playerId", "squadId", "position"], how="left")
            k["INTENSITE_PRESSIONS"] = k["NUMBER_OF_PRESSES"] * k.pop("facteur").where(k["NUMBER_OF_PRESSES"] > 0, 1.0)
        morceaux.append(k)
    if not morceaux:
        log("  [info] aucun cache kpis_*.pkl : pas d'onglet Graphiques")
        return pd.DataFrame(columns=CLES + ["minutes_kpi"] + KPI_BRUTS + CALCULES)
    brut = pd.concat(morceaux, ignore_index=True)
    for c in KPI_BRUTS:                                     # KPI absent d'un vieux cache : vide
        if c not in brut.columns:
            brut[c] = np.nan
    brut = brut[CLES + ["playDuration"] + KPI_BRUTS + CALCULES]
    fusion = merge_positions(brut, CLES)                    # DM + CM -> DEFENSE_CENTRAL_MIDFIELD
    voisins = []
    for nom, postes in postes_voisins.items():
        v = fusion[fusion["position"].isin(postes)].assign(position=nom)
        if len(v):
            voisins.append(merge_positions(v, CLES))
    for pid, (arch, postes) in (speciales or {}).items():
        v = brut[(brut["playerId"] == pid) & brut["position"].isin(postes)].assign(position=f"SPECIALE_{arch}")
        if len(v):
            voisins.append(merge_positions(v, CLES))
    tout = pd.concat([fusion] + voisins, ignore_index=True)
    c = cles[CLES].drop_duplicates()
    for col in ("playerId", "squadId", "iterationId"):
        c[col] = pd.to_numeric(c[col], errors="coerce").astype("int64")
        tout[col] = pd.to_numeric(tout[col], errors="coerce").astype("int64")
    tout = tout.merge(c, on=CLES, how="inner")
    tout["minutes_kpi"] = (tout["playDuration"] / 60).round(0)
    tout = tout.drop(columns=["playDuration"])
    # 3 chiffres significatifs (decimales selon l'ordre de grandeur du 9e decile de la colonne) :
    # mesure du 07/12/2026, 59 -> 33 Mo dans DuckDB, sans effet visible sur un nuage de points.
    for col in KPI_BRUTS + CALCULES + ["minutes_kpi"]:
        q = float(pd.to_numeric(tout[col], errors="coerce").abs().quantile(0.9) or 0)
        dec = int(np.clip(3 - np.floor(np.log10(q)), 1, 4)) if q > 0 else 3
        tout[col] = tout[col].astype("float64").round(dec).astype("float32")
    tout = tout.sort_values(["iterationId", "position", "playerId"]).reset_index(drop=True)
    log(f"  {TABLE} : {len(tout):,} lignes sur {len(c):,} joueurs-saisons-postes ({len(tout) / max(len(c), 1):.0%}),"
        f" {len(morceaux)} championnats-saisons lus, {sans} caches illisibles".replace(",", " "))
    return tout[CLES + ["minutes_kpi"] + KPI_BRUTS + CALCULES]


# ------------------------------------------------------------------ métriques
def _s(d: pd.DataFrame, *cols) -> pd.Series:
    """Somme de colonnes (valeurs par 90)."""
    return sum(d[c] for c in cols)


def _r(a: pd.Series, b: pd.Series, k: float = 1.0) -> pd.Series:
    """Ratio a / b, vide quand b est nul."""
    return a / b.where(b > 0) * k


def _passes(d, actions=PASSES_PIED):
    return _s(d, *[f"{p}_BY_ACTION_{a}" for a in actions for p in ("SUCCESSFUL_PASSES", "UNSUCCESSFUL_PASSES")])


def _reussies(d, actions):
    return _s(d, *[f"SUCCESSFUL_PASSES_BY_ACTION_{a}" for a in actions])


def _par_action(d, prefixe, actions=PASSES_PIED):
    return _s(d, *[f"{prefixe}_BY_ACTION_{a}" for a in actions])


def _receptions(d):
    return _s(d, *[f"OFFENSIVE_TOUCHES_BY_ACTION_AVAILABILITY_{s}" for s in RECEPTIONS])


def _tirs_np(d):
    return d["SHOT_AT_GOAL_NUMBER"] - d["SHOT_AT_GOAL_NUMBER_BY_ACTION_PENALTY_KICK"].fillna(0)


def _npxg(d):
    return d["SHOT_XG"] - d["SHOT_XG_BY_ACTION_PENALTY_KICK"].fillna(0)


def _npg(d):
    return d["GOALS"] - d["GOALS_BY_ACTION_PENALTY_KICK"].fillna(0)


def _tous(d):
    return _s(d, "SUCCESSFUL_PASSES", "UNSUCCESSFUL_PASSES")


METRIQUES: dict[str, dict] = {}


def _m(cle, groupe, lib, en, calc, aide="", aide_en="", unite="/90", sens=1, vol=None, vmin=0,
       source="kpi", fmt=".2f"):
    """Déclare une métrique.
    sens   : 1 = plus est mieux, -1 = moins est mieux (axe inversé dans les graphiques) ;
    vol    : volume par 90 du dénominateur d'un ratio, vmin : nombre minimum sur la saison ;
    source : 'kpi' (fait_kpi_theme) ou 'vj' (colonne de v_joueurs, calc = nom de la colonne) ;
             'pilier', 'sc', 'sim' : colonnes ajoutees par app.py (piliers, SkillCorner, similarite)."""
    METRIQUES[cle] = dict(cle=cle, groupe=groupe, lib=lib, en=en, calc=calc, aide=aide, aide_en=aide_en,
                          unite=unite, sens=sens, vol=vol, vmin=vmin, source=source, fmt=fmt)


# --- passe
_m("passes", "Passe", "Passes tentées /90", "Passes attempted /90", _tous,
   "Toutes les passes tentées (réussies + ratées), coups de pied arrêtés compris.",
   "All attempted passes (completed + failed), set pieces included.", fmt=".1f")
_m("precision", "Passe", "Précision des passes (%)", "Pass accuracy (%)",
   lambda d: _r(d["SUCCESSFUL_PASSES"], _tous(d), 100),
   "Passes réussies / passes tentées. À partir de 150 passes sur la saison.",
   "Completed / attempted passes. From 150 passes in the season.", unite="%", vol=_tous, vmin=150, fmt=".1f")
_m("precision_vs_att", "Passe", "Précision vs attendu (pts)", "Accuracy vs expected (pts)",
   lambda d: _r(d["SUCCESSFUL_PASSES"] - d["EXPECTED_PASSES"], _tous(d), 100),
   "Passes réussies au-delà de ce que la difficulté de ses passes laisse attendre (modèle Impect), en points "
   "de pourcentage. Positif = plus juste qu'attendu. À partir de 150 passes.",
   "Completed passes above what the difficulty of his passes predicts (Impect model), in percentage points. "
   "Positive = more accurate than expected. From 150 passes.", unite="pts", vol=_tous, vmin=150, fmt="+.1f")
_m("po_passe", "Passe", "Adversaires éliminés par la passe /90", "Opponents bypassed by passing /90",
   lambda d: _par_action(d, "BYPASSED_OPPONENTS"),
   "Packing Impect : adversaires mis hors de jeu par ses passes dans le jeu (au sol, longues, centres).",
   "Impect packing: opponents taken out of the game by his open-play passes (ground, long, crosses).", fmt=".1f")
_m("pd_passe", "Passe", "Défenseurs éliminés par la passe /90", "Defenders bypassed by passing /90",
   lambda d: _par_action(d, "BYPASSED_DEFENDERS"),
   "Défenseurs adverses (dernière ligne) mis hors de jeu par ses passes : la passe qui casse la dernière ligne.",
   "Opposing defenders (last line) taken out by his passes: the pass that breaks the last line.")
_m("passes_prog", "Passe", "Passes progressives /90", "Progressive passes /90",
   lambda d: _par_action(d, "BYPASSED_OPPONENTS_NUMBER"),
   "Passes qui éliminent au moins un adversaire.", "Passes that bypass at least one opponent.")
_m("part_prog", "Passe", "Part de passes progressives (%)", "Share of progressive passes (%)",
   lambda d: _r(_par_action(d, "BYPASSED_OPPONENTS_NUMBER"), _passes(d), 100),
   "Passes progressives / passes au pied dans le jeu. À partir de 150 passes.",
   "Progressive passes / open-play foot passes. From 150 passes.", unite="%", vol=_passes, vmin=150, fmt=".1f")
_m("po_par_passe", "Passe", "Adversaires éliminés par passe tentée", "Opponents bypassed per attempted pass",
   lambda d: _r(_par_action(d, "BYPASSED_OPPONENTS"), _passes(d)),
   "Ambition de la passe : adversaires éliminés en moyenne à chaque passe tentée. À partir de 150 passes.",
   "Passing ambition: average opponents bypassed per attempted pass. From 150 passes.",
   unite="", vol=_passes, vmin=150)
_m("pxt_passe", "Passe", "Menace créée par la passe (PxT /90)", "Threat created by passing (PxT /90)",
   lambda d: d["PXT_PASS"],
   "Gain de probabilité de but (packing expected threat) apporté par ses passes.",
   "Goal-probability gain (packing expected threat) added by his passes.", fmt=".3f")
_m("po_sol", "Passe", "Adversaires éliminés par passes au sol /90", "Opponents bypassed by ground passes /90",
   lambda d: d["BYPASSED_OPPONENTS_BY_ACTION_LOW_PASS"], "Passes au sol uniquement.", "Ground passes only.",
   fmt=".1f")
_m("precision_sol", "Passe", "Précision des passes au sol (%)", "Ground pass accuracy (%)",
   lambda d: _r(_reussies(d, ["LOW_PASS"]), _passes(d, ["LOW_PASS"]), 100),
   "À partir de 150 passes au sol.", "From 150 ground passes.", unite="%",
   vol=lambda d: _passes(d, ["LOW_PASS"]), vmin=150, fmt=".1f")
_m("passes_longues", "Passe", "Passes longues tentées /90", "Long passes attempted /90",
   lambda d: _passes(d, LONGUES), "Diagonales et passes piquées.", "Diagonals and chipped passes.")
_m("precision_longues", "Passe", "Précision des passes longues (%)", "Long pass accuracy (%)",
   lambda d: _r(_reussies(d, LONGUES), _passes(d, LONGUES), 100),
   "Diagonales et passes piquées réussies. À partir de 40 passes longues.",
   "Completed diagonals and chipped passes. From 40 long passes.", unite="%",
   vol=lambda d: _passes(d, LONGUES), vmin=40, fmt=".1f")
_m("po_longues", "Passe", "Adversaires éliminés par passes longues /90", "Opponents bypassed by long passes /90",
   lambda d: _par_action(d, "BYPASSED_OPPONENTS", LONGUES), fmt=".1f")
_m("centres", "Passe", "Centres tentés /90", "Crosses attempted /90", lambda d: _passes(d, CENTRES),
   "Centres hauts et centres au sol, dans le jeu.", "High and low crosses, open play.")
_m("precision_centres", "Passe", "Centres réussis (%)", "Successful crosses (%)",
   lambda d: _r(_reussies(d, CENTRES), _passes(d, CENTRES), 100),
   "Centre réussi = reçu par un coéquipier. À partir de 20 centres.",
   "Successful cross = received by a teammate. From 20 crosses.", unite="%",
   vol=lambda d: _passes(d, CENTRES), vmin=20, fmt=".1f")
_m("pd_centres", "Passe", "Défenseurs éliminés par centres /90", "Defenders bypassed by crosses /90",
   lambda d: _par_action(d, "BYPASSED_DEFENDERS", CENTRES))

# --- progression (toutes actions)
_m("po_total", "Progression", "Adversaires éliminés, toutes actions /90", "Opponents bypassed, all actions /90",
   lambda d: d["BYPASSED_OPPONENTS"], "Passes, conduites, dégagements : tout ce qui élimine des adversaires.",
   "Passes, carries, clearances: everything that bypasses opponents.", fmt=".1f")
_m("pd_total", "Progression", "Défenseurs éliminés, toutes actions /90", "Defenders bypassed, all actions /90",
   lambda d: d["BYPASSED_DEFENDERS"])
_m("vers_dernier_tiers", "Progression", "Actions qui éliminent vers le dernier tiers /90",
   "Bypassing actions into the final third /90",
   lambda d: d["BYPASSED_OPPONENTS_NUMBER_TO_PITCH_POSITION_FINAL_THIRD"],
   "Passes ou conduites qui éliminent un adversaire et arrivent dans le dernier tiers.",
   "Passes or carries that bypass an opponent and end in the final third.")
_m("vers_surface", "Progression", "Actions qui éliminent vers la surface /90", "Bypassing actions into the box /90",
   lambda d: d["BYPASSED_OPPONENTS_NUMBER_TO_PITCH_POSITION_OPPONENT_BOX"],
   "Passes ou conduites qui éliminent un adversaire et arrivent dans la surface adverse.",
   "Passes or carries that bypass an opponent and end in the opposition box.")
_m("po_possession", "Progression", "Adversaires éliminés en possession /90", "Opponents bypassed in possession /90",
   lambda d: d["BYPASSED_OPPONENTS_AT_PHASE_IN_POSSESSION"], "Phase de possession installée (Impect).",
   "Settled possession phase (Impect).", fmt=".1f")
_m("po_transition", "Progression", "Adversaires éliminés en transition /90", "Opponents bypassed in transition /90",
   lambda d: d["BYPASSED_OPPONENTS_AT_PHASE_ATTACKING_TRANSITION"], "Phase de transition offensive (Impect).",
   "Attacking transition phase (Impect).", fmt=".1f")

# --- création
_m("xa", "Création", "xA /90", "xA /90", lambda d: d["EXPECTED_GOAL_ASSISTS"],
   "Passes décisives attendues : xG des tirs que ses passes ont amenés.",
   "Expected assists: xG of the shots his passes set up.", fmt=".3f")
_m("xsa", "Création", "Passes clés attendues (xSA) /90", "Expected shot assists (xSA) /90",
   lambda d: d["EXPECTED_SHOT_ASSISTS"], "Modèle Impect : probabilité que ses passes mènent à un tir.",
   "Impect model: probability that his passes lead to a shot.")
_m("shot_assists", "Création", "Passes menant à un tir /90", "Shot assists /90", lambda d: d["SHOT_ASSISTS"])
_m("assists", "Création", "Passes décisives /90", "Assists /90", lambda d: d["ASSISTS"], fmt=".3f")
_m("pre_assists", "Création", "Avant-dernières passes /90", "Pre-assists /90", lambda d: d["PRE_ASSISTS"],
   fmt=".3f")
_m("sca", "Création", "Actions menant à un tir /90", "Shot-creating actions /90",
   lambda d: d["SHOT_CREATING_ACTIONS"])
_m("xa_par_passe_cle", "Création", "xA par passe menant à un tir", "xA per shot assist",
   lambda d: _r(d["EXPECTED_GOAL_ASSISTS"], d["SHOT_ASSISTS"]),
   "Qualité des occasions offertes. À partir de 15 passes menant à un tir.",
   "Quality of the chances created. From 15 shot assists.", unite="", vol=lambda d: d["SHOT_ASSISTS"], vmin=15,
   fmt=".3f")

# --- réception
_m("receptions", "Réception", "Réceptions /90", "Receptions /90", _receptions,
   "Ballons reçus d'une passe, toutes situations (bloc arrière, côté, entre les lignes, profondeur, surface).",
   "Balls received from a pass, all situations (back line, wide, between the lines, in behind, box).", fmt=".1f")
_m("rec_prog", "Réception", "Réceptions qui éliminent /90", "Bypassing receptions /90",
   lambda d: d["BYPASSED_OPPONENTS_RECEIVING_NUMBER"],
   "Réceptions d'une passe qui a éliminé au moins un adversaire.",
   "Receptions of a pass that bypassed at least one opponent.")
_m("po_rec", "Réception", "Adversaires éliminés à la réception /90", "Opponents bypassed when receiving /90",
   lambda d: d["BYPASSED_OPPONENTS_RECEIVING"], "Packing des passes qu'il reçoit : se rendre disponible derrière "
   "des adversaires.", "Packing of the passes he receives: being available behind opponents.", fmt=".1f")
_m("pd_rec", "Réception", "Défenseurs éliminés à la réception /90", "Defenders bypassed when receiving /90",
   lambda d: d["BYPASSED_DEFENDERS_RECEIVING"], "Recevoir derrière la dernière ligne ou face à elle.",
   "Receiving behind or facing the last line.")
_m("part_rec_prog", "Réception", "Part de réceptions qui éliminent (%)", "Share of bypassing receptions (%)",
   lambda d: _r(d["BYPASSED_OPPONENTS_RECEIVING_NUMBER"], _receptions(d), 100),
   "À partir de 150 réceptions.", "From 150 receptions.", unite="%", vol=_receptions, vmin=150, fmt=".1f")
_m("rec_btl", "Réception", "Réceptions entre les lignes /90", "Receptions between the lines /90",
   lambda d: d["OFFENSIVE_TOUCHES_BY_ACTION_AVAILABILITY_BTL"])
_m("po_rec_btl", "Réception", "Adversaires éliminés, réceptions entre les lignes /90",
   "Opponents bypassed, receptions between the lines /90",
   lambda d: d["BYPASSED_OPPONENTS_RECEIVING_BY_ACTION_AVAILABILITY_BTL"], fmt=".1f")
_m("rec_fdr", "Réception", "Réceptions en profondeur /90", "Receptions in behind /90",
   lambda d: d["OFFENSIVE_TOUCHES_BY_ACTION_AVAILABILITY_FDR"], "Appels dans le dos de la défense servis.",
   "Runs in behind the defence that were found.")
_m("pd_rec_fdr", "Réception", "Défenseurs éliminés, réceptions en profondeur /90",
   "Defenders bypassed, receptions in behind /90",
   lambda d: d["BYPASSED_DEFENDERS_RECEIVING_BY_ACTION_AVAILABILITY_FDR"])
_m("rec_box", "Réception", "Réceptions dans la surface /90", "Receptions in the box /90",
   lambda d: d["OFFENSIVE_TOUCHES_BY_ACTION_AVAILABILITY_IN_THE_BOX"])
_m("rec_large", "Réception", "Réceptions côté /90", "Wide receptions /90",
   lambda d: d["OFFENSIVE_TOUCHES_BY_ACTION_AVAILABILITY_OUT_WIDE"])
_m("touches_box", "Réception", "Touches dans la surface /90", "Touches in the box /90",
   lambda d: d["OFFENSIVE_TOUCHES_IN_PITCH_POSITION_OPPONENT_BOX"])
_m("pxt_rec", "Réception", "Menace par la réception (PxT /90)", "Threat from receiving (PxT /90)",
   lambda d: d["PXT_REC"], "Gain de probabilité de but au moment où il reçoit.",
   "Goal-probability gain at the moment he receives.", fmt=".3f")
_m("hold_up", "Réception", "Jeu en pivot, dos au but /90", "Hold-up play, back to goal /90",
   lambda d: d["OFFENSIVE_TOUCHES_BY_ACTION_HOLD_UP_PLAY"])
_m("po_hold_up", "Réception", "Adversaires éliminés en pivot /90", "Opponents bypassed in hold-up play /90",
   lambda d: d["BYPASSED_OPPONENTS_RECEIVING_BY_ACTION_HOLD_UP_PLAY"])

# --- conduite / dribble
_m("po_dribble", "Conduite", "Adversaires éliminés en conduite /90", "Opponents bypassed by carrying /90",
   lambda d: d["BYPASSED_OPPONENTS_BY_ACTION_DRIBBLE"],
   "Conduites de balle (Impect « dribble ») : adversaires dépassés balle au pied.",
   "Ball carries (Impect \"dribble\"): opponents passed with the ball.")
_m("pd_dribble", "Conduite", "Défenseurs éliminés en conduite /90", "Defenders bypassed by carrying /90",
   lambda d: d["BYPASSED_DEFENDERS_BY_ACTION_DRIBBLE"], fmt=".3f")
_m("dribbles_prog", "Conduite", "Conduites qui éliminent /90", "Bypassing carries /90",
   lambda d: d["BYPASSED_OPPONENTS_NUMBER_BY_ACTION_DRIBBLE"])
_m("duels_off", "Conduite", "Duels offensifs au sol /90", "Offensive ground duels /90",
   lambda d: _s(d, "WON_GROUND_DUELS_OFF", "LOST_GROUND_DUELS_OFF"),
   "Duels balle au pied face à un adversaire : le volume de 1 contre 1 tentés (Impect ne compte pas les "
   "dribbles tentés à part).",
   "Ground duels with the ball against an opponent: the volume of 1v1s attempted (Impect does not count "
   "attempted dribbles separately).")
_m("duels_off_pct", "Conduite", "Duels offensifs au sol gagnés (%)", "Offensive ground duels won (%)",
   lambda d: _r(d["WON_GROUND_DUELS_OFF"], _s(d, "WON_GROUND_DUELS_OFF", "LOST_GROUND_DUELS_OFF"), 100),
   "Réussite en 1 contre 1 balle au pied. À partir de 25 duels.", "1v1 success with the ball. From 25 duels.",
   unite="%", vol=lambda d: _s(d, "WON_GROUND_DUELS_OFF", "LOST_GROUND_DUELS_OFF"), vmin=25, fmt=".1f")
_m("metres_conduite", "Conduite", "Mètres gagnés vers le but en conduite /90",
   "Metres gained towards goal by carrying /90", lambda d: d["DISTANCE_TO_GOAL_COVERED_DRIBBLE"], fmt=".0f")
_m("pxt_dribble", "Conduite", "Menace créée en conduite (PxT /90)", "Threat created by carrying (PxT /90)",
   lambda d: d["PXT_DRIBBLE"], fmt=".3f")
_m("pertes_conduite", "Conduite", "Coût des pertes en conduite /90", "Cost of losses when carrying /90",
   lambda d: d["BALL_LOSS_REMOVED_TEAMMATES_BY_ACTION_DRIBBLE"],
   "Coéquipiers mis hors de jeu quand il perd le ballon en conduite. Moins = mieux.",
   "Teammates taken out of the game when he loses the ball while carrying. Less = better.", sens=-1)
_m("fautes_subies", "Conduite", "Fautes subies /90", "Fouls won /90", lambda d: d["NUMBER_OF_FOULS_WON"])

# --- tir
_m("tirs_np", "Tir", "Tirs hors penalty /90", "Non-penalty shots /90", _tirs_np)
_m("npxg", "Tir", "npxG /90", "npxG /90", _npxg, "xG hors penaltys.", "Non-penalty xG.", fmt=".3f")
_m("npxg_tir", "Tir", "npxG par tir", "npxG per shot", lambda d: _r(_npxg(d), _tirs_np(d)),
   "Qualité moyenne des occasions. À partir de 15 tirs.", "Average chance quality. From 15 shots.",
   unite="", vol=_tirs_np, vmin=15, fmt=".3f")
_m("npg", "Tir", "Buts hors penalty /90", "Non-penalty goals /90", _npg, fmt=".3f")
_m("finition", "Tir", "Buts − npxG /90", "Goals − npxG /90", lambda d: _npg(d) - _npxg(d),
   "Buts marqués au-delà des occasions (hors penaltys). Très instable d'une saison à l'autre : une tendance, "
   "pas une qualité. À partir de 15 tirs.",
   "Goals scored above chances (non-penalty). Very unstable from one season to the next: a trend, not a "
   "skill. From 15 shots.", unite="", vol=_tirs_np, vmin=15, fmt="+.3f")
_m("psxg_xg", "Tir", "Qualité de frappe : PSxG − xG /90", "Shot placement: PSxG − xG /90",
   lambda d: d["POSTSHOT_XG"] - d["SHOT_XG"],
   "Valeur ajoutée par la frappe (placement, puissance) par rapport à l'occasion. Penaltys compris (Impect ne "
   "les sépare pas). À partir de 15 tirs.",
   "Value added by the strike (placement, power) over the chance. Penalties included (Impect does not split "
   "them). From 15 shots.", unite="", vol=_tirs_np, vmin=15, fmt="+.3f")
_m("cadres_pct", "Tir", "Tirs cadrés (%)", "Shots on target (%)",
   lambda d: _r(d["SHOT_AT_GOAL_NUMBER_ON_TARGET"], d["SHOT_AT_GOAL_NUMBER"], 100),
   "À partir de 15 tirs.", "From 15 shots.", unite="%", vol=lambda d: d["SHOT_AT_GOAL_NUMBER"], vmin=15,
   fmt=".1f")
_m("contres_pct", "Tir", "Tirs contrés (%)", "Shots blocked (%)",
   lambda d: _r(d["SHOT_AT_GOAL_NUMBER_BLOCKED"], d["SHOT_AT_GOAL_NUMBER"], 100),
   "Moins = mieux. À partir de 15 tirs.", "Less = better. From 15 shots.", unite="%", sens=-1,
   vol=lambda d: d["SHOT_AT_GOAL_NUMBER"], vmin=15, fmt=".1f")
_m("part_surface", "Tir", "Tirs dans la surface (%)", "Shots inside the box (%)",
   lambda d: _r(d["SHOT_AT_GOAL_NUMBER_IN_PITCH_POSITION_OPPONENT_BOX"], d["SHOT_AT_GOAL_NUMBER"], 100),
   "À partir de 15 tirs.", "From 15 shots.", unite="%", vol=lambda d: d["SHOT_AT_GOAL_NUMBER"], vmin=15,
   fmt=".1f")
_m("tirs_loin", "Tir", "Tirs de loin /90", "Long-range shots /90",
   lambda d: d["SHOT_AT_GOAL_NUMBER_BY_ACTION_LONG_RANGE_SHOT"])
_m("tirs_tete", "Tir", "Tirs de la tête /90", "Headed shots /90", lambda d: d["SHOT_AT_GOAL_NUMBER_BY_ACTION_HEADER"])
_m("xg_tete", "Tir", "xG de la tête /90", "Headed xG /90", lambda d: d["SHOT_XG_BY_ACTION_HEADER"], fmt=".3f")

# --- interventions / duels
_m("recups", "Interventions", "Ballons récupérés /90", "Ball wins /90", lambda d: d["BALL_WIN_NUMBER"])
_m("po_recup", "Interventions", "Adversaires éliminés par les récupérations /90",
   "Opponents removed by ball wins /90", lambda d: d["BALL_WIN_REMOVED_OPPONENTS"],
   "Packing défensif : adversaires remis derrière le ballon par ses récupérations. Récupérer là où ça compte.",
   "Defensive packing: opponents put back behind the ball by his ball wins. Winning it where it matters.",
   fmt=".1f")
_m("interceptions", "Interventions", "Interceptions /90", "Interceptions /90",
   lambda d: d["BALL_WIN_NUMBER_BY_ACTION_INTERCEPTION"])
_m("recups_duel", "Interventions", "Récupérations en duel /90", "Ball wins in duels /90",
   lambda d: d["BALL_WIN_NUMBER_BY_ACTION_DUEL"])
_m("ballons_libres", "Interventions", "Ballons libres récupérés /90", "Loose balls recovered /90",
   lambda d: d["BALL_WIN_NUMBER_BY_ACTION_LOOSE_BALL_REGAIN"])
_m("seconds_ballons", "Interventions", "Seconds ballons gagnés /90", "Second balls won /90",
   lambda d: d["SECOND_BALL_WIN"])
_m("contres", "Interventions", "Contres /90", "Blocks /90", lambda d: d["BALL_WIN_NUMBER_BY_ACTION_BLOCK"])
_m("recups_hautes", "Interventions", "Récupérations dans le dernier tiers /90", "Ball wins in the final third /90",
   lambda d: _s(d, "BALL_WIN_NUMBER_IN_PITCH_POSITION_FINAL_THIRD", "BALL_WIN_NUMBER_IN_PITCH_POSITION_OPPONENT_BOX"),
   fmt=".2f")
_m("pxt_recup", "Interventions", "Menace créée par les récupérations (PxT /90)", "Threat created by ball wins (PxT /90)",
   lambda d: d["PXT_BALL_WIN"], "Probabilité de but de son équipe juste après ses récupérations.",
   "His team's goal probability right after his ball wins.", fmt=".3f")
_m("duels_def", "Interventions", "Duels défensifs au sol /90", "Defensive ground duels /90",
   lambda d: _s(d, "WON_GROUND_DUELS_DEF", "LOST_GROUND_DUELS_DEF"))
_m("duels_def_pct", "Interventions", "Duels défensifs au sol gagnés (%)", "Defensive ground duels won (%)",
   lambda d: _r(d["WON_GROUND_DUELS_DEF"], _s(d, "WON_GROUND_DUELS_DEF", "LOST_GROUND_DUELS_DEF"), 100),
   "À partir de 25 duels.", "From 25 duels.", unite="%",
   vol=lambda d: _s(d, "WON_GROUND_DUELS_DEF", "LOST_GROUND_DUELS_DEF"), vmin=25, fmt=".1f")
_m("aerien_def", "Interventions", "Duels aériens défensifs /90", "Defensive aerial duels /90",
   lambda d: _s(d, "WON_AERIAL_DUELS_DEF", "LOST_AERIAL_DUELS_DEF"))
_m("aerien_def_pct", "Interventions", "Duels aériens défensifs gagnés (%)", "Defensive aerial duels won (%)",
   lambda d: _r(d["WON_AERIAL_DUELS_DEF"], _s(d, "WON_AERIAL_DUELS_DEF", "LOST_AERIAL_DUELS_DEF"), 100),
   "À partir de 20 duels.", "From 20 duels.", unite="%",
   vol=lambda d: _s(d, "WON_AERIAL_DUELS_DEF", "LOST_AERIAL_DUELS_DEF"), vmin=20, fmt=".1f")
_m("aerien_off", "Interventions", "Duels aériens offensifs /90", "Offensive aerial duels /90",
   lambda d: _s(d, "WON_AERIAL_DUELS_OFF", "LOST_AERIAL_DUELS_OFF"))
_m("aerien_off_pct", "Interventions", "Duels aériens offensifs gagnés (%)", "Offensive aerial duels won (%)",
   lambda d: _r(d["WON_AERIAL_DUELS_OFF"], _s(d, "WON_AERIAL_DUELS_OFF", "LOST_AERIAL_DUELS_OFF"), 100),
   "À partir de 20 duels.", "From 20 duels.", unite="%",
   vol=lambda d: _s(d, "WON_AERIAL_DUELS_OFF", "LOST_AERIAL_DUELS_OFF"), vmin=20, fmt=".1f")
_m("fautes", "Interventions", "Fautes commises /90", "Fouls committed /90", lambda d: d["NUMBER_OF_FOULS"],
   "Moins = mieux.", "Less = better.", sens=-1)

# --- pressing
_m("pressing", "Pressing", "Pressings /90", "Pressures /90", lambda d: d["NUMBER_OF_PRESSES"], fmt=".1f")
_m("pressing_relance", "Pressing", "Pressings sur la relance adverse /90", "Pressures on the opponent's build-up /90",
   lambda d: d["NUMBER_OF_PRESSES_BUILD_UP"])
_m("pressing_lignes", "Pressing", "Pressings entre les lignes /90", "Pressures between the lines /90",
   lambda d: d["NUMBER_OF_PRESSES_BETWEEN_THE_LINES"])
_m("contre_pressing", "Pressing", "Contre-pressings /90", "Counter-pressures /90",
   lambda d: d["NUMBER_OF_PRESSES_COUNTER_PRESS"], "Pressing juste après la perte du ballon.",
   "Pressure right after losing the ball.")
# 07/12/2026 (Alex) : intensité du pressing. Impect ne donne que des nombres de pressings, pas leur intensité
# (vitesse, distance au porteur, durée) : on lit l'intensité par la part de contre-pressing et par ce qu'il
# récupère juste après la perte ; l'intensité physique sans ballon vient de SkillCorner (plus bas).
_m("part_contre_pressing", "Pressing", "Part de contre-pressing (%)", "Counter-pressing share (%)",
   lambda d: _r(d["NUMBER_OF_PRESSES_COUNTER_PRESS"], d["NUMBER_OF_PRESSES"], 100),
   "Part de ses pressings faits juste après la perte du ballon. À partir de 100 pressings sur la saison.",
   "Share of his pressures made right after losing the ball. From 100 pressures in the season.",
   unite="%", vol=lambda d: d["NUMBER_OF_PRESSES"], vmin=100, fmt=".1f")
_m("recup_transition", "Pressing", "Récupérations juste après la perte /90", "Ball wins right after losing it /90",
   lambda d: d["BALL_WIN_NUMBER_AT_PHASE_DEFENSIVE_TRANSITION"],
   "Ballons qu'il récupère pendant la transition défensive (phase Impect), donc dans les secondes après la "
   "perte : le contre-pressing qui aboutit.",
   "Balls he wins during the defensive transition (Impect phase), i.e. in the seconds after losing the ball: "
   "counter-pressing that pays off.")
_m("recup_cp_100", "Pressing", "Récupérations après la perte pour 100 contre-pressings",
   "Ball wins after losing it per 100 counter-pressures",
   lambda d: _r(d["BALL_WIN_NUMBER_AT_PHASE_DEFENSIVE_TRANSITION"], d["NUMBER_OF_PRESSES_COUNTER_PRESS"], 100),
   "Rendement de son contre-pressing (ratio de volumes : la récupération ne suit pas forcément son propre "
   "pressing). À partir de 40 contre-pressings.",
   "Yield of his counter-pressing (ratio of volumes: the ball win does not necessarily follow his own "
   "pressure). From 40 counter-pressures.",
   unite="", vol=lambda d: d["NUMBER_OF_PRESSES_COUNTER_PRESS"], vmin=40, fmt=".1f")
_m("elim_transition", "Pressing", "Adversaires éliminés par ses récupérations après la perte /90",
   "Opponents removed by his ball wins after losing it /90",
   lambda d: d["BALL_WIN_REMOVED_OPPONENTS_AT_PHASE_DEFENSIVE_TRANSITION"],
   "Adversaires mis hors jeu par ses récupérations en transition défensive : un contre-pressing haut et "
   "agressif en élimine beaucoup.",
   "Opponents taken out by his ball wins in defensive transition: a high, aggressive counter-press removes many.",
   fmt=".2f")
_m("recup_hautes_100", "Pressing", "Récupérations hautes pour 100 pressings", "High ball wins per 100 pressures",
   lambda d: _r(_s(d, "BALL_WIN_NUMBER_IN_PITCH_POSITION_FINAL_THIRD",
                   "BALL_WIN_NUMBER_IN_PITCH_POSITION_OPPONENT_BOX"), d["NUMBER_OF_PRESSES"], 100),
   "Récupérations dans le dernier tiers rapportées à son volume de pressing. À partir de 100 pressings.",
   "Ball wins in the final third relative to his pressing volume. From 100 pressures.",
   unite="", vol=lambda d: d["NUMBER_OF_PRESSES"], vmin=100, fmt=".1f")

# --- perte de balle
_m("touches", "Perte de balle", "Touches de balle offensives /90", "Offensive touches /90",
   lambda d: d["OFFENSIVE_TOUCHES"], fmt=".1f")
_m("pertes", "Perte de balle", "Pertes de balle /90", "Ball losses /90", lambda d: d["BALL_LOSS_NUMBER"],
   "Moins = mieux.", "Less = better.", sens=-1)
_m("pertes_100", "Perte de balle", "Pertes pour 100 touches", "Losses per 100 touches",
   lambda d: _r(d["BALL_LOSS_NUMBER"], d["OFFENSIVE_TOUCHES"], 100),
   "Moins = mieux. À partir de 300 touches.", "Less = better. From 300 touches.", unite="", sens=-1,
   vol=lambda d: d["OFFENSIVE_TOUCHES"], vmin=300, fmt=".1f")
_m("pertes_dang_100", "Perte de balle", "Pertes dangereuses pour 100 touches", "Dangerous losses per 100 touches",
   lambda d: _r(d["CRITICAL_BALL_LOSS_NUMBER"], d["OFFENSIVE_TOUCHES"], 100),
   "Pertes qui offrent une occasion à l'adversaire (Impect « critical »). Moins = mieux. À partir de 300 touches.",
   "Losses that give the opponent a chance (Impect \"critical\"). Less = better. From 300 touches.", unite="",
   sens=-1, vol=lambda d: d["OFFENSIVE_TOUCHES"], vmin=300)
_m("cout_pertes", "Perte de balle", "Coéquipiers éliminés par ses pertes /90", "Teammates removed by his losses /90",
   lambda d: d["BALL_LOSS_REMOVED_TEAMMATES"], "Moins = mieux.", "Less = better.", sens=-1, fmt=".1f")

# --- jeu sous pression (étude de pression, colonnes de v_joueurs)
_m("pression_passe", "Sous pression", "Pression subie à la passe (0-100)", "Pressure faced when passing (0-100)",
   "pression_passe", "Pression adverse moyenne sur ses passes : plus haut = il joue dans des zones plus pressées.",
   "Average opponent pressure on his passes: higher = he plays in more pressed areas.", unite="", source="vj",
   fmt=".1f")
_m("pression_reception", "Sous pression", "Pression subie à la réception (0-100)",
   "Pressure faced when receiving (0-100)", "pression_reception", unite="", source="vj", fmt=".1f")
_m("pct_forte_pression", "Sous pression", "Passes sous forte pression (%)", "Passes under high pressure (%)",
   "pct_passes_forte_pression", unite="%", source="vj", fmt=".1f")
_m("reussite_fp", "Sous pression", "Réussite sous forte pression vs attendu (pts)",
   "Success under high pressure vs expected (pts)", "reussite_fp_vs_attendu_100",
   "Passes réussies sous forte pression au-delà de l'attendu, pour 100 passes.",
   "Passes completed under high pressure above expected, per 100 passes.", unite="pts", source="vj", fmt="+.1f")
_m("part_prog_fp", "Sous pression", "Passes progressives sous forte pression (%)",
   "Progressive passes under high pressure (%)", "part_prog_fp", unite="%", source="vj", fmt=".1f")
_m("maintien_ambition", "Sous pression", "Maintien de l'ambition sous pression", "Ambition kept under pressure",
   "maintien_ambition", "Part de sa progressivité habituelle conservée sous forte pression (1 = intacte).",
   "Share of his usual progressiveness kept under high pressure (1 = intact).", unite="", source="vj")
_m("bypassed_vs_att", "Sous pression", "Adversaires éliminés vs attendu /90", "Opponents bypassed vs expected /90",
   "bypassed_vs_attendu_p90", "Packing de ses passes au-delà de l'attendu compte tenu de la pression subie.",
   "Packing of his passes above expected given the pressure faced.", source="vj", fmt="+.1f")
_m("entrees_surface", "Sous pression", "Entrées dans la surface /90", "Box entries /90", "entrees_surface_p90",
   source="vj")

# 07/12/2026 (Alex) : percentiles des filtres « Progresse / Résiste / Élimine » de Tri & listes (pas des doublons
# des valeurs brutes ci-dessus : percentiles du poste, ceux que lisent les listes).
_m("pct_progresse", "Sous pression", "Progresse sous pression (percentile)", "Progresses under pressure (percentile)",
   "pct_part_prog_fp", "Percentile du poste de la part de passes progressives sous forte pression (filtre "
   "« Progresse » de Tri & listes).", "Position percentile of the share of progressive passes under high pressure "
   "(« Progresses » filter of Sort & lists).", unite="", source="vj", fmt=".0f")
_m("pct_resiste", "Sous pression", "Résiste à la pression (percentile)", "Resists pressure (percentile)",
   "pct_reussite_fp_vs_attendu_100", "Percentile du poste de la réussite sous forte pression vs attendu (filtre "
   "« Résiste »).", "Position percentile of success under high pressure vs expected (« Resists » filter).",
   unite="", source="vj", fmt=".0f")
_m("pct_elimine", "Sous pression", "Élimine sous pression (percentile)", "Bypasses under pressure (percentile)",
   "pct_bypassed_vs_attendu_p90", "Percentile du poste des adversaires éliminés vs attendu (filtre « Élimine »).",
   "Position percentile of opponents bypassed vs expected (« Bypasses » filter).", unite="", source="vj", fmt=".0f")

# --- scores maison (07/12/2026, Alex) : lectures du Score, piliers, pivot aérien, CPA, physique SkillCorner
_m("qualite", "Scores", "Qualité actuelle", "Current quality", "qualite",
   "Performance traduite au niveau de la JPL, sans l'âge.", "Performance translated to JPL level, without age.",
   unite="", source="vj", fmt=".1f")
_m("performance", "Scores", "Performance (avant niveau et âge)", "Performance (before level and age)", "performance",
   "Performance au poste, ajustée selon l'adversaire, avant les ajustements de niveau du club et d'âge.",
   "Performance at the position, opponent-adjusted, before club-level and age adjustments.",
   unite="", source="vj", fmt=".1f")

# Piliers du Score : percentile du joueur à son poste, ajusté au niveau du club comme dans la fiche.
# source « pilier » : colonne pil_<pilier> ajoutée par app.py (table fait_pilier). Seuls les piliers du poste
# choisi sont proposés.
PILIERS = {
    "progression_passe": ("Progression par la passe", "Progression by passing"),
    "progression_dribble": ("Progression balle au pied", "Progression by carrying"),
    "creation": ("Création", "Chance creation"),
    "reception_btl": ("Réception entre les lignes", "Receiving between the lines"),
    "reception_box": ("Réception dans la surface", "Receiving in the box"),
    "reception_profondeur": ("Réception en profondeur", "Receiving in behind"),
    "reception_large": ("Réception profondeur/large", "Receiving in behind/wide"),
    "centre": ("Centre", "Crossing"),
    "finition": ("Finition", "Finishing"),
    "dernier_tiers": ("Dernier tiers", "Final third"),
    "interventions": ("Interventions", "Defensive actions"),
    "recuperation": ("Récupération", "Ball recovery"),
    "positionnement": ("Positionnement défensif", "Defensive positioning"),
    "pressing": ("Pressing", "Pressing"),
    "aerien_defensif": ("Aérien défensif", "Defensive aerial"),
    "aerien_offensif": ("Aérien offensif", "Offensive aerial"),
    "securite_balle": ("Perte de balle", "Ball losses"),
    "arrets": ("Arrêts", "Shot stopping"),
    "sorties_profondeur": ("Sorties dans la profondeur", "Sweeping"),
    "jeu_aerien": ("Jeu aérien (gardien)", "Aerial play (goalkeeper)"),
    "construction": ("Construction", "Build-up"),
    "relance_longue": ("Relance longue", "Long distribution"),
}
for _p, (_fr, _en) in PILIERS.items():
    _m(f"pil_{_p}", "Piliers du Score", f"Pilier {_fr} (percentile)", f"Pillar {_en} (percentile)", f"pil_{_p}",
       "Percentile du joueur à son poste sur ce pilier, ajusté au niveau du club comme dans la fiche.",
       "Player percentile at his position on this pillar, adjusted for club level as in the player card.",
       unite="", source="pilier", fmt=".0f")

# Pivot aérien des 9 (Pivot_Aerien_Nine) : colonnes de v_joueurs, avant-centres seulement.
PIVOT = [("pivot_score", "Score pivot aérien", "Aerial target score",
          "Score du pivot aérien (duel, conservation, précision, progression, danger, volume).",
          "Aerial target score (duel, retention, accuracy, progression, danger, volume).", ".1f"),
         ("pct_pivot_duel", "Pivot : duel gagné (percentile)", "Target: duel won (percentile)", "", "", ".0f"),
         ("pct_pivot_contact", "Pivot : 1er contact (percentile)", "Target: first contact (percentile)", "", "",
          ".0f"),
         ("pct_pivot_conservation", "Pivot : conservation (percentile)", "Target: retention (percentile)", "", "",
          ".0f"),
         ("pct_pivot_precision", "Pivot : précision de la remise (percentile)",
          "Target: lay-off accuracy (percentile)", "", "", ".0f"),
         ("pct_pivot_progression", "Pivot : progression (percentile)", "Target: progression (percentile)", "", "",
          ".0f"),
         ("pct_pivot_danger", "Pivot : danger créé (percentile)", "Target: danger created (percentile)", "", "",
          ".0f"),
         ("pct_pivot_volume", "Pivot : volume de ballons (percentile)", "Target: volume of balls (percentile)",
          "", "", ".0f")]
for _c, _fr, _en, _a, _ae, _f in PIVOT:
    _m(_c, "Pivot aérien (9)", _fr, _en, _c, _a, _ae, unite="", source="vj", fmt=_f)

# Piliers CPA (CPA_Joueurs, carrière entière, indicatifs) : score 0-100 et nombre de ballons derrière.
CPA = [("cpa_centreur", "CPA : centreur", "Set pieces: crosser", "centres tirés", "crosses taken"),
       ("cpa_receveur", "CPA : receveur (global)", "Set pieces: receiver (overall)", "ballons", "balls"),
       ("cpa_rec_off", "CPA : receveur offensif", "Set pieces: attacking receiver", "ballons", "balls"),
       ("cpa_rec_def", "CPA : receveur défensif", "Set pieces: defensive receiver", "ballons", "balls"),
       ("cpa_cfd", "CPA : coup franc direct", "Set pieces: direct free kick", "coups francs", "free kicks")]
for _c, _fr, _en, _n, _ne in CPA:
    _m(_c, "Coups de pied arrêtés", _fr, _en, f"{_c}_score",
       f"Score CPA indicatif (carrière entière). À partir de 10 {_n}." if _c != "cpa_receveur" else
       "Score CPA indicatif (carrière entière), offensif et défensif combinés.",
       f"Indicative set-piece score (whole career). From 10 {_ne}." if _c != "cpa_receveur" else
       "Indicative set-piece score (whole career), attacking and defensive combined.",
       unite="", source="vj", fmt=".1f",
       vol=(None if _c == "cpa_receveur" else f"{_c}_n"), vmin=(0 if _c == "cpa_receveur" else 10))

# Physique SkillCorner (championnats couverts par l'abonnement seulement) : source « sc », colonne du fichier
# skillcorner_joueurs.parquet, jointe par app.py sur le joueur et la saison (sc_<colonne>).
SKILLCORNER = [
    ("v_otip_hi30", "Haute intensité sans ballon (m / 30 min)", "High intensity out of possession (m / 30 min)",
     "Distance à haute intensité quand l'adversaire a le ballon, pour 30 minutes de possession adverse "
     "(SkillCorner) : l'intensité physique du pressing.",
     "High-intensity distance when the opponent has the ball, per 30 minutes of opponent possession "
     "(SkillCorner): the physical intensity of pressing.", ".0f"),
    ("v_otip_n_hi30", "Efforts haute intensité sans ballon / 30 min", "High-intensity efforts out of possession / 30 min",
     "Nombre d'efforts à haute intensité pour 30 minutes de possession adverse (SkillCorner).",
     "Number of high-intensity efforts per 30 minutes of opponent possession (SkillCorner).", ".1f"),
    ("v_mpm_otip", "Mètres par minute sans ballon", "Metres per minute out of possession",
     "Distance par minute quand l'adversaire a le ballon (SkillCorner).",
     "Distance per minute when the opponent has the ball (SkillCorner).", ".0f"),
    ("s_sans", "Score physique sans ballon (SC)", "Physical score out of possession (SC)",
     "Score SkillCorner 0-100 : centile tous championnats confondus.",
     "SkillCorner score 0-100: percentile within his league.", ".0f"),
    ("s_intensite", "Score physique intensité (SC)", "Physical intensity score (SC)",
     "Score SkillCorner 0-100 : centile tous championnats confondus.",
     "SkillCorner score 0-100: percentile within his league.", ".0f"),
]
for _c, _fr, _en, _a, _ae, _f in SKILLCORNER:
    _m(f"sc_{_c}", "Physique (SkillCorner)", _fr, _en, f"sc_{_c}", _a, _ae, unite="", source="sc", fmt=_f)

# Similarite aux joueurs de reference de Charleroi (09/12/2026, Alex) : colonnes sim_<suffixe> (0-100,
# 100 = identique, 50 = deux joueurs du poste au hasard) et pct_sim_<suffixe> (percentile dans le poste),
# ajoutees par app.py (ajouter_sim_ref). MEME liste que SIM_REF dans app.py : (suffixe, nom) par poste ;
# le graphique libre ne propose que les references du poste choisi.
SIMILARITE = {
    "GK": [("kone", "Koné")],
    "CB": [("keita", "Keita"), ("ousou", "Ousou")],
    "FB": [("nzita", "Nzita"), ("vdk", "Van den Kerkhof")],
    "WG": [("mbemba", "Mbemba")],
    "SIX": [("boukamir", "Boukamir"), ("khalifi", "Khalifi")],
    "EIGHT": [("boukamir", "Boukamir"), ("khalifi", "Khalifi")],
    "TEN": [("romsaas", "Romsaas")],
    "NINE": [("scheidler", "Scheidler")],
}
# _suf (et pas _s : _s est la fonction de somme des KPI, l ecraser casse toutes les metriques KPI)
for _suf, _nom in dict.fromkeys(r for refs in SIMILARITE.values() for r in refs):
    _m(f"sim_{_suf}", "Similarité", f"Similarité {_nom}", f"Similarity {_nom}", f"sim_{_suf}",
       f"Similarité avec {_nom}, même calcul que « Trouver des profils similaires » : ses qualités d'abord, "
       "sans le niveau du club. 100 = identique, 50 = aussi proches que deux joueurs du poste pris au hasard.",
       f"Similarity with {_nom}, same calculation as « Find similar profiles »: his qualities first, without "
       "club level. 100 = identical, 50 = as close as two random players of the position.",
       unite="", source="sim", fmt=".0f")
    _m(f"pct_sim_{_suf}", "Similarité", f"Similarité {_nom} (percentile)", f"Similarity {_nom} (percentile)",
       f"pct_sim_{_suf}",
       f"Percentile de la similarité avec {_nom} parmi les joueurs du poste (900 minutes et plus, toutes saisons).",
       f"Percentile of the similarity with {_nom} among players of the position (900 minutes or more, all seasons).",
       unite="", source="sim", fmt=".0f")

# --- repères (v_joueurs)
# (noms des colonnes tels que les rend CHAMPS dans app.py : age, score = lecture choisie, minutes)
_m("age", "Repères", "Âge", "Age", "age", unite="", source="vj", sens=-1, fmt=".1f")
_m("score", "Repères", "Score", "Score", "score", unite="", source="vj", fmt=".1f")
_m("minutes", "Repères", "Minutes jouées", "Minutes played", "minutes", unite="", source="vj", fmt=".0f")
_m("taille", "Repères", "Taille (cm)", "Height (cm)", "taille_cm", unite="", source="vj", fmt=".0f")

COLONNES_VJ = sorted({m["calc"] for m in METRIQUES.values() if m["source"] == "vj"}
                     | {m["vol"] for m in METRIQUES.values() if m["source"] == "vj" and isinstance(m["vol"], str)})
# colonnes de skillcorner_joueurs.parquet (rendues sc_<colonne> par app.py)
COLONNES_SC = sorted(m["calc"][3:] for m in METRIQUES.values() if m["source"] == "sc")

# ------------------------------------------------------------------ graphiques préfaits
# (titre, titre EN, question, question EN, axe X, axe Y)
THEMES: list[tuple[str, str, list[tuple]]] = [
    ("Passe", "Passing", [
        ("Éliminer des adversaires ou la dernière ligne ?", "Bypass opponents or the last line?",
         "À droite : il élimine beaucoup d'adversaires par la passe. En haut : ses passes cassent la dernière ligne.",
         "Right: he bypasses many opponents with his passes. Top: his passes break the last line.",
         "po_passe", "pd_passe"),
        ("Précis et progressif", "Accurate and progressive",
         "À droite : il rate peu de passes. En haut : beaucoup de passes qui éliminent.",
         "Right: he misplaces few passes. Top: many passes that bypass opponents.",
         "precision", "passes_prog"),
        ("Ambition et justesse", "Ambition and accuracy",
         "À droite : chaque passe élimine en moyenne plus d'adversaires. En haut : plus juste que ne le laisse "
         "attendre la difficulté de ses passes.",
         "Right: each pass bypasses more opponents on average. Top: more accurate than the difficulty of his "
         "passes predicts.", "po_par_passe", "precision_vs_att"),
        ("Volume et menace", "Volume and threat",
         "À droite : beaucoup de passes progressives. En haut : ses passes augmentent nettement la probabilité "
         "de but.", "Right: many progressive passes. Top: his passes clearly raise goal probability.",
         "passes_prog", "pxt_passe"),
        ("Jeu long", "Long game", "À droite : il joue souvent long. En haut : ses passes longues arrivent.",
         "Right: he often goes long. Top: his long passes find a teammate.", "passes_longues", "precision_longues"),
        ("Jeu au sol", "Ground game",
         "À droite : il élimine par des passes au sol. En haut : il les réussit.",
         "Right: he bypasses opponents with ground passes. Top: he completes them.", "po_sol", "precision_sol"),
        ("Centres", "Crosses", "À droite : il centre beaucoup. En haut : ses centres trouvent un partenaire.",
         "Right: he crosses a lot. Top: his crosses find a teammate.", "centres", "precision_centres"),
    ]),
    ("Progression", "Progression", [
        ("Par la passe ou par la conduite ?", "By passing or by carrying?",
         "À droite : il fait progresser le jeu par la passe. En haut : balle au pied.",
         "Right: he moves the ball forward by passing. Top: by carrying.", "po_passe", "po_dribble"),
        ("Faire progresser et être trouvé", "Progressing and being found",
         "À droite : ses passes éliminent des adversaires. En haut : il reçoit des passes qui éliminent.",
         "Right: his passes bypass opponents. Top: he receives passes that bypass opponents.",
         "po_passe", "po_rec"),
        ("Casser la dernière ligne : à la passe ou à la réception", "Breaking the last line: passing or receiving",
         "À droite : ses passes éliminent des défenseurs. En haut : il reçoit derrière ou face à la dernière ligne.",
         "Right: his passes bypass defenders. Top: he receives behind or facing the last line.",
         "pd_passe", "pd_rec"),
        ("Vers le dernier tiers et la surface", "Into the final third and the box",
         "À droite : il amène le ballon dans le dernier tiers. En haut : jusque dans la surface.",
         "Right: he brings the ball into the final third. Top: all the way into the box.",
         "vers_dernier_tiers", "vers_surface"),
        ("Possession ou transition", "Possession or transition",
         "À droite : il élimine en possession installée. En haut : en transition.",
         "Right: he bypasses opponents in settled possession. Top: in transition.", "po_possession", "po_transition"),
    ]),
    ("Réception", "Receiving", [
        ("Être trouvé, et dans quelles conditions", "Being found, and how",
         "À droite : il reçoit beaucoup de ballons. En haut : beaucoup de réceptions qui éliminent des adversaires.",
         "Right: he receives many balls. Top: many receptions that bypass opponents.", "receptions", "rec_prog"),
        ("Adversaires ou défenseurs éliminés à la réception", "Opponents or defenders bypassed when receiving",
         "À droite : il se rend disponible derrière des adversaires. En haut : derrière ou face à la dernière ligne.",
         "Right: he makes himself available behind opponents. Top: behind or facing the last line.",
         "po_rec", "pd_rec"),
        ("Entre les lignes", "Between the lines",
         "À droite : il reçoit souvent entre les lignes. En haut : ces réceptions éliminent beaucoup d'adversaires.",
         "Right: he often receives between the lines. Top: those receptions bypass many opponents.",
         "rec_btl", "po_rec_btl"),
        ("En profondeur", "In behind",
         "À droite : ses appels en profondeur sont servis. En haut : ils éliminent des défenseurs.",
         "Right: his runs in behind are found. Top: they bypass defenders.", "rec_fdr", "pd_rec_fdr"),
        ("Présence dans la surface", "Presence in the box",
         "À droite : il reçoit dans la surface. En haut : il s'y procure des occasions.",
         "Right: he receives in the box. Top: he gets chances there.", "rec_box", "npxg"),
        ("Dos au but", "Back to goal",
         "À droite : il joue souvent en pivot. En haut : son jeu en pivot élimine des adversaires.",
         "Right: he often plays with his back to goal. Top: his hold-up play bypasses opponents.",
         "hold_up", "po_hold_up"),
    ]),
    ("Conduite", "Carrying", [
        ("Adversaires ou défenseurs éliminés balle au pied", "Opponents or defenders bypassed with the ball",
         "À droite : ses conduites éliminent beaucoup d'adversaires. En haut : elles éliminent des défenseurs.",
         "Right: his carries bypass many opponents. Top: they bypass defenders.", "po_dribble", "pd_dribble"),
        ("1 contre 1 : volume et réussite", "1v1: volume and success",
         "À droite : il tente beaucoup de duels balle au pied. En haut : il les gagne.",
         "Right: he attempts many duels with the ball. Top: he wins them.", "duels_off", "duels_off_pct"),
        ("Conduites qui éliminent et terrain gagné", "Bypassing carries and ground gained",
         "À droite : beaucoup de conduites qui éliminent. En haut : beaucoup de mètres gagnés vers le but.",
         "Right: many bypassing carries. Top: many metres gained towards goal.", "dribbles_prog", "metres_conduite"),
        ("Menace et coût des pertes", "Threat and cost of losses",
         "À droite : ses conduites créent de la menace. En haut : ses pertes en conduite coûtent peu (axe inversé).",
         "Right: his carries create threat. Top: his losses when carrying cost little (reversed axis).",
         "pxt_dribble", "pertes_conduite"),
        ("Provoquer", "Drawing fouls",
         "À droite : il provoque en 1 contre 1. En haut : il obtient des fautes.",
         "Right: he takes players on. Top: he wins fouls.", "duels_off", "fautes_subies"),
    ]),
    ("Tir", "Shooting", [
        ("Volume et qualité des occasions", "Volume and chance quality",
         "À droite : il tire beaucoup. En haut : ses tirs sont de bonnes occasions.",
         "Right: he shoots a lot. Top: his shots are good chances.", "tirs_np", "npxg_tir"),
        ("Occasions et buts", "Chances and goals",
         "À droite : il se procure beaucoup d'occasions. En haut : il marque beaucoup.",
         "Right: he gets many chances. Top: he scores a lot.", "npxg", "npg"),
        ("Finition", "Finishing",
         "À droite : beaucoup d'occasions. En haut : il marque plus que ses occasions ne le laissent attendre "
         "(tendance, très instable).",
         "Right: many chances. Top: he scores more than his chances predict (a trend, very unstable).",
         "npxg", "finition"),
        ("Qualité de frappe", "Shot quality",
         "À droite : il cadre. En haut : sa frappe ajoute de la valeur à l'occasion (placement, puissance).",
         "Right: he hits the target. Top: his strike adds value to the chance (placement, power).",
         "cadres_pct", "psxg_xg"),
        ("Où tire-t-il ?", "Where does he shoot from?",
         "À droite : il tire surtout dans la surface. En haut : il s'y procure beaucoup d'occasions.",
         "Right: he mostly shoots inside the box. Top: he gets many chances.", "part_surface", "npxg"),
        ("Jeu de tête offensif", "Attacking headers",
         "À droite : il dispute beaucoup de duels aériens offensifs. En haut : il se procure des occasions de la tête.",
         "Right: he contests many attacking aerial duels. Top: he gets headed chances.", "aerien_off", "xg_tete"),
    ]),
    ("Création", "Chance creation", [
        ("Passes menant à un tir et leur qualité", "Shot assists and their quality",
         "À droite : beaucoup de passes menant à un tir. En haut : beaucoup de passes décisives attendues (xA).",
         "Right: many shot assists. Top: many expected assists (xA).", "shot_assists", "xa"),
        ("Progresser et créer", "Progressing and creating",
         "À droite : il élimine par la passe. En haut : il crée des occasions.",
         "Right: he bypasses opponents with his passes. Top: he creates chances.", "po_passe", "xa"),
        ("Actions menant à un tir et passes décisives", "Shot-creating actions and assists",
         "À droite : il participe aux tirs de son équipe. En haut : il donne des passes décisives.",
         "Right: he is involved in his team's shots. Top: he provides assists.", "sca", "assists"),
        ("Amener le ballon dans la surface", "Getting the ball into the box",
         "À droite : il amène le ballon dans la surface. En haut : ses passes mènent souvent à un tir (xSA).",
         "Right: he gets the ball into the box. Top: his passes often lead to a shot (xSA).", "vers_surface", "xsa"),
    ]),
    ("Interventions", "Defending", [
        ("Récupérer, et récupérer là où ça compte", "Winning the ball, where it matters",
         "À droite : il récupère beaucoup de ballons. En haut : ses récupérations remettent beaucoup "
         "d'adversaires derrière le ballon.",
         "Right: he wins the ball a lot. Top: his ball wins put many opponents back behind the ball.",
         "recups", "po_recup"),
        ("Anticiper ou aller au duel", "Reading the game or tackling",
         "À droite : il intercepte. En haut : il récupère en duel.",
         "Right: he intercepts. Top: he wins the ball in duels.", "interceptions", "recups_duel"),
        ("Duels au sol : volume et réussite", "Ground duels: volume and success",
         "À droite : il dispute beaucoup de duels défensifs. En haut : il les gagne.",
         "Right: he contests many defensive duels. Top: he wins them.", "duels_def", "duels_def_pct"),
        ("Duels aériens défensifs : volume et réussite", "Defensive aerial duels: volume and success",
         "À droite : il dispute beaucoup de duels aériens défensifs. En haut : il les gagne.",
         "Right: he contests many defensive aerial duels. Top: he wins them.", "aerien_def", "aerien_def_pct"),
        ("Récupérer haut", "Winning it high",
         "À droite : il récupère dans le dernier tiers. En haut : ses récupérations créent de la menace.",
         "Right: he wins the ball in the final third. Top: his ball wins create threat.",
         "recups_hautes", "pxt_recup"),
        ("Seconds ballons et ballons libres", "Second balls and loose balls",
         "À droite : il gagne les seconds ballons. En haut : il récupère les ballons libres.",
         "Right: he wins second balls. Top: he recovers loose balls.", "seconds_ballons", "ballons_libres"),
    ]),
    ("Pressing", "Pressing", [
        ("Presser et récupérer haut", "Pressing and winning it high",
         "À droite : il presse beaucoup. En haut : il récupère dans le dernier tiers.",
         "Right: he presses a lot. Top: he wins the ball in the final third.", "pressing", "recups_hautes"),
        ("Sur la relance ou entre les lignes", "On the build-up or between the lines",
         "À droite : il presse la relance adverse. En haut : il presse entre les lignes.",
         "Right: he presses the opponent's build-up. Top: he presses between the lines.",
         "pressing_relance", "pressing_lignes"),
        ("Contre-pressing", "Counter-pressing",
         "À droite : il presse dès la perte. En haut : il récupère beaucoup de ballons.",
         "Right: he presses right after losing the ball. Top: he wins the ball a lot.", "contre_pressing", "recups"),
        # 07/12/2026 (Alex) : intensité du pressing
        ("Intensité du contre-pressing", "Counter-pressing intensity",
         "À droite : une grande part de ses pressings suit la perte. En haut : il récupère souvent le ballon "
         "juste après la perte.",
         "Right: a large share of his pressures follow a ball loss. Top: he often wins the ball back right after "
         "losing it.", "part_contre_pressing", "recup_transition"),
        ("Contre-pressing : volume et rendement", "Counter-pressing: volume and yield",
         "À droite : il contre-presse beaucoup. En haut : ses contre-pressings débouchent sur des récupérations.",
         "Right: he counter-presses a lot. Top: his counter-pressing leads to ball wins.",
         "contre_pressing", "recup_cp_100"),
        ("Pressing et intensité physique", "Pressing and physical intensity",
         "À droite : il presse beaucoup (Impect). En haut : il court beaucoup à haute intensité sans le ballon "
         "(SkillCorner, championnats couverts seulement).",
         "Right: he presses a lot (Impect). Top: he covers a lot of high-intensity distance out of possession "
         "(SkillCorner, covered leagues only).", "pressing", "sc_v_otip_hi30"),
    ]),
    ("Perte de balle", "Ball losses", [
        ("Volume et pertes", "Volume and losses",
         "À droite : il touche beaucoup le ballon. En haut : il le perd peu (axe inversé).",
         "Right: he touches the ball a lot. Top: he rarely loses it (reversed axis).", "touches", "pertes_100"),
        ("Ambition et pertes dangereuses", "Ambition and dangerous losses",
         "À droite : chaque passe élimine en moyenne plus d'adversaires. En haut : peu de pertes dangereuses "
         "(axe inversé).",
         "Right: each pass bypasses more opponents on average. Top: few dangerous losses (reversed axis).",
         "po_par_passe", "pertes_dang_100"),
        ("Progresser sans le payer", "Progressing without paying for it",
         "À droite : il élimine beaucoup d'adversaires. En haut : ses pertes coûtent peu à son équipe (axe inversé).",
         "Right: he bypasses many opponents. Top: his losses cost his team little (reversed axis).",
         "po_total", "cout_pertes"),
    ]),
    ("Sous pression", "Under pressure", [
        ("Pression subie et réussite", "Pressure faced and success",
         "À droite : il joue dans des zones très pressées. En haut : sous forte pression, il réussit plus de "
         "passes qu'attendu.",
         "Right: he plays in heavily pressed areas. Top: under high pressure, he completes more passes than "
         "expected.", "pression_passe", "reussite_fp"),
        ("Rester ambitieux sous pression", "Staying ambitious under pressure",
         "À droite : sous forte pression, beaucoup de ses passes restent progressives. En haut : il garde son "
         "ambition habituelle.",
         "Right: under high pressure, many of his passes stay progressive. Top: he keeps his usual ambition.",
         "part_prog_fp", "maintien_ambition"),
        ("Éliminer malgré la pression", "Bypassing despite pressure",
         "À droite : il subit beaucoup de pression. En haut : il élimine plus d'adversaires qu'attendu.",
         "Right: he faces a lot of pressure. Top: he bypasses more opponents than expected.",
         "pression_passe", "bypassed_vs_att"),
    ]),
]

GROUPES = ["Passe", "Progression", "Création", "Réception", "Conduite", "Tir", "Interventions", "Pressing",
           "Perte de balle", "Sous pression", "Scores", "Piliers du Score", "Pivot aérien (9)",
           "Coups de pied arrêtés", "Physique (SkillCorner)", "Similarité", "Repères"]
GROUPES_EN = dict(zip(GROUPES, ["Passing", "Progression", "Chance creation", "Receiving", "Carrying", "Shooting",
                                "Defending", "Pressing", "Ball losses", "Under pressure", "Scores",
                                "Score pillars", "Aerial target (9)", "Set pieces", "Physical (SkillCorner)",
                                "Similarity", "Reference"]))


def calculer(d: pd.DataFrame, cle: str) -> pd.Series:
    """Valeur d'une métrique pour chaque ligne (NaN si la donnée manque)."""
    m = METRIQUES[cle]
    if m["source"] != "kpi":           # vj, pilier, sc : colonne toute prête
        return pd.to_numeric(d[m["calc"]], errors="coerce") if m["calc"] in d.columns else \
            pd.Series(np.nan, index=d.index)
    with np.errstate(divide="ignore", invalid="ignore"):
        return pd.to_numeric(m["calc"](d), errors="coerce").replace([np.inf, -np.inf], np.nan)


def volume(d: pd.DataFrame, cle: str) -> pd.Series | None:
    """Nombre de tentatives derrière un ratio, ou None : KPI = taux /90 x minutes ; autre source = colonne
    de comptage nommée dans vol (ex. cpa_centreur_n)."""
    m = METRIQUES[cle]
    if m["vol"] is None:
        return None
    if isinstance(m["vol"], str):
        return pd.to_numeric(d[m["vol"]], errors="coerce") if m["vol"] in d.columns else None
    if m["source"] != "kpi":
        return None
    return m["vol"](d) * d["minutes_kpi"] / 90


def paires_i18n() -> dict[str, str]:
    """Textes FR -> EN du module, recopiés dans i18n_en.json."""
    p = {}
    for m in METRIQUES.values():
        p[m["lib"]] = m["en"]
        if m["aide"]:
            p[m["aide"]] = m["aide_en"]
    for theme, en, graphes in THEMES:
        p[theme] = en
        for titre, titre_en, question, question_en, *_ in graphes:
            p[titre] = titre_en
            p[question] = question_en
    p.update(GROUPES_EN)
    return {k: v for k, v in p.items() if k and v and k != v}
