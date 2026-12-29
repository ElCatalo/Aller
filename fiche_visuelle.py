"""
Visuels interactifs de la fiche joueur (20/12/2026, Alex)
=========================================================
Appele par app.py. Aucun acces aux donnees ici : des tables en entree, de l'affichage en sortie.

  camembert(...)    piliers en parts, regroupes par thematique ; clic sur une part -> ses metriques
  bandes(...)       une mesure par ligne : valeur, courbe de la population, mediane, top 10 %, percentile
  evolution(...)    periodes et matchs cliquables, matchs non joues compris

Les composants sont du SVG dans la page (st.components.v2) : un clic repond sans relancer l'app.
Tout texte venu des donnees passe par _h() (ou esc() cote JavaScript) avant d'entrer dans le HTML.
"""
from __future__ import annotations

import hashlib
import html
import math

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------- thematiques
# Meme ordre partout (sens horaire depuis le haut), pour comparer deux fiches d'un coup d'oeil.
# 20/12/2026 (Alex) : aérien défensif en tête de la défense, donc à côté d'aérien offensif (dernier du tour).
_CHAMP = [("Défense", ["aerien_defensif", "interventions", "positionnement", "pressing"]),
          ("Progression", ["progression_passe", "progression_dribble", "securite_balle"]),
          ("Réception", ["reception_btl", "reception_large", "reception_profondeur", "reception_box"]),
          ("Dernier tiers", ["creation", "centre", "finition", "aerien_offensif"])]
THEMES = {
    "GK": [("Arrêts", ["arrets"]), ("Sorties", ["jeu_aerien", "sorties_profondeur"]),
           ("Relance", ["construction", "relance_longue", "securite_balle"])],
    "CB": [("Défense", ["aerien_defensif", "recuperation", "positionnement", "pressing"]),
           ("Progression", ["progression_passe", "progression_dribble", "securite_balle"]),
           ("Surface adverse", ["dernier_tiers", "aerien_offensif"])],
    # Physique SkillCorner : memes parts que l'artefact adversaire (CAM_SKC)
    "SKC": [("Course", ["volume", "hsr", "spr"]), ("Explosivité", ["vitesse", "explosivite", "cod"]),
            ("Possession", ["avec", "sans"])],
}
COURTS = {"interventions": "Interventions", "recuperation": "Récupération", "positionnement": "Position. déf.",
          "pressing": "Pressing", "aerien_defensif": "Aérien déf.", "aerien_offensif": "Aérien off.",
          "progression_passe": "Passe", "progression_dribble": "Dribble", "securite_balle": "Perte de balle",
          "reception_btl": "Entre lignes", "reception_large": "Prof. / large",
          "reception_profondeur": "Profondeur", "reception_box": "Surface", "creation": "Création",
          "centre": "Centre", "finition": "Finition", "dernier_tiers": "Danger surface", "arrets": "Arrêts",
          "relance_longue": "Relance longue", "jeu_aerien": "Jeu aérien", "sorties_profondeur": "Sorties prof.",
          "construction": "Construction",
          # « | » = retour a la ligne dans le camembert
          "volume": "Volume|(mètres / 90 min)", "hsr": "Courses rapides|(20-25 km/h)", "spr": "Sprints|(> 25 km/h)",
          "vitesse": "Vitesse", "explosivite": "Explosivité", "cod": "Changements|de direction",
          "avec": "Courses équipe|avec ballon", "sans": "Courses équipe|sans ballon"}

# Nom complet, en clair (l'app garde ses noms techniques ailleurs).
NOMS = {"interventions": "Interventions défensives", "recuperation": "Récupération", "positionnement": "Positionnement défensif",
        "pressing": "Pressing", "aerien_defensif": "Jeu aérien défensif", "aerien_offensif": "Jeu aérien offensif",
        "progression_passe": "Progression par la passe", "progression_dribble": "Progression balle au pied",
        "securite_balle": "Perte de balle", "reception_btl": "Réception entre les lignes",
        "reception_large": "Réception sur l'aile et en profondeur", "reception_profondeur": "Réception en profondeur",
        "reception_box": "Présence dans la surface", "creation": "Création d'occasions", "centre": "Centres", "finition": "Finition",
        "dernier_tiers": "Danger dans la surface adverse", "arrets": "Arrêts", "jeu_aerien": "Sorties aériennes",
        "sorties_profondeur": "Sorties hors de la surface", "construction": "Jeu au pied court", "relance_longue": "Relance longue"}


def nom(p: str, tr, defaut: str = "") -> str:
    """Nom du pilier ; garde la pastille de couleur que l'app ajoute au positionnement."""
    return tr(NOMS.get(p, defaut or p)) + "".join(" " + c for c in str(defaut) if ord(c) > 0x1F000)


# Une phrase par pilier, pour quelqu'un qui ne connait pas la data (contenu : metriques de la grille V10).
EXPLICATIONS = {
    "interventions": "Ses interceptions, ses ballons gagnés et ses interventions pour arrêter l'attaque adverse.",
    "recuperation": "Ses ballons gagnés, ses interceptions et ses interventions, jusqu'à celles de la dernière chance.",
    "positionnement": "Ce que l'adversaire réussit à créer quand il défend. Dépend beaucoup de son équipe.",
    "pressing": "Combien et où il presse, et les ballons qu'il gagne haut sur le terrain.",
    "aerien_defensif": "Ses duels de la tête sur les ballons envoyés par l'adversaire.",
    "aerien_offensif": "Ses duels et ses ballons de la tête quand c'est son équipe qui envoie le ballon.",
    "progression_passe": "Sa capacité à faire avancer le ballon et à éliminer des adversaires par la passe.",
    "progression_dribble": "Sa capacité à faire avancer le ballon et à éliminer des adversaires balle au pied.",
    "securite_balle": "Les ballons qu'il perd et le danger que ces pertes créent, par ballon touché. Note haute = il en perd peu de dangereux.",
    "reception_btl": "Se rend-il disponible entre les lignes adverses, et tient-il le ballon ?",
    "reception_large": "Se rend-il disponible sur l'aile et dans le dos de la défense ?",
    "reception_profondeur": "Se rend-il disponible dans le dos de la défense ?",
    "reception_box": "Se rend-il disponible et touche-t-il des ballons dans la surface adverse ?",
    "creation": "Les occasions qu'il offre à ses coéquipiers.",
    "centre": "La qualité de ses centres, hauts et au sol.",
    "finition": "Les occasions de but qu'il se procure et la qualité de ses tirs.",
    "dernier_tiers": "Le danger qu'il apporte dans la surface adverse : tirs, têtes, ballons touchés.",
    "arrets": "Les buts qu'il évite par rapport à un gardien moyen sur les mêmes tirs.",
    "jeu_aerien": "Les ballons aériens qu'il capte ou boxe.",
    "sorties_profondeur": "Ses interventions hors de la surface, dans le dos de sa défense.",
    "construction": "Son jeu au pied court, pour lancer les attaques.",
    "relance_longue": "La précision de ses relances longues et de ses dégagements.",
    "volume": "Combien il court : distance totale et distance entre 15 et 20 km/h, par 90 minutes.",
    "hsr": "Ses courses rapides, entre 20 et 25 km/h : les mètres parcourus et le nombre de courses.",
    "spr": "Ses sprints, au-dessus de 25 km/h : les mètres parcourus et le nombre de sprints.",
    "vitesse": "Sa vitesse de pointe, en moyenne et dans ses meilleurs matchs.",
    "explosivite": "Sa capacité à accélérer fort et à atteindre vite une vitesse élevée.",
    "cod": "Ses changements de direction, ses freinages et la vitesse de ses redémarrages.",
    "avec": "Ce qu'il court quand son équipe a le ballon (pas forcément lui).",
    "sans": "Ce qu'il court quand l'adversaire a le ballon, freinages compris.",
}
MOTS = [(90, "excellent"), (75, "très bon"), (60, "bon"), (40, "moyen"), (25, "un peu faible"), (0, "faible")]


def mot(p) -> str:
    """Le percentile en un mot."""
    return "" if p is None or pd.isna(p) else next(m for s, m in MOTS if p >= s)


def themes_du_poste(arch: str, presents) -> list[tuple[str, list[str]]]:
    presents = list(presents)
    out = [(t, [p for p in ps if p in presents]) for t, ps in THEMES.get(arch, _CHAMP)]
    ranges = {p for _, ps in out for p in ps}
    reste = [p for p in presents if p not in ranges]      # pilier ajoute plus tard a la V10 : jamais perdu
    return [(t, ps) for t, ps in out if ps] + ([("Autres", reste)] if reste else [])


def _h(t) -> str:
    return html.escape(str(t), quote=True)


def couleur(p) -> str:
    """Rouge (0) -> ambre (50) -> vert (100), meme degrade que app._couleur_percentile."""
    if p is None or pd.isna(p):
        return "#BBBBBB"
    p = max(0.0, min(100.0, float(p))) / 100
    a, b, c = (192, 57, 43), (226, 163, 54), (30, 132, 73)
    x, y, k = (a, b, p / 0.5) if p < 0.5 else (b, c, (p - 0.5) / 0.5)
    return "#%02X%02X%02X" % tuple(round(x[i] + (y[i] - x[i]) * k) for i in range(3))


def nombre(v) -> str:
    """Valeur brute d'une metrique V10 : ordres de grandeur tres differents selon la metrique."""
    a = abs(v)
    return f"{v:.0f}" if a >= 100 else f"{v:.1f}" if a >= 10 else f"{v:.2f}" if a >= 0.1 or a == 0 else f"{v:.3f}"


CSS = """
.fv{font-family:"Inter",-apple-system,"Segoe UI",sans-serif;color:#0C0C0D;font-feature-settings:"tnum";font-size:13px;line-height:1.35}
.fv *{box-sizing:border-box}
.fv .deux{display:grid;grid-template-columns:minmax(330px,44%) 1fr;gap:26px;align-items:start}
.fv .deux>div:first-child{position:sticky;top:8px}
@media (max-width:820px){.fv .deux{display:block}}
.fv svg{display:block;width:100%;height:auto}
.fv [data-cle]{cursor:pointer}
.fv .part{transition:opacity .15s}
.fv .choisi .part:not(.actif){opacity:.28}
.fv g.part:hover .val{stroke:#0C0C0D;stroke-width:1.4}
.fv .th{display:grid;grid-template-columns:1fr 1fr;gap:18px 26px}
@media (max-width:1000px){.fv .th{grid-template-columns:1fr}}
.fv .tt{display:flex;justify-content:space-between;align-items:baseline;border-bottom:1.5px solid #0C0C0D;padding-bottom:3px;margin-bottom:5px;font-weight:600;font-size:13.5px}
.fv .tt b{font-size:16px}
.fv .li{display:grid;grid-template-columns:1fr 74px 26px;gap:8px;align-items:center;padding:3px 4px;border-radius:4px}
.fv .li:hover{background:#F2F2EE}
.fv .ba{height:6px;border-radius:3px;background:#ECECE6;overflow:hidden}
.fv .ba i{display:block;height:100%;border-radius:3px}
.fv .li span:last-child{text-align:right;font-weight:600}
.fv .ret{border:1px solid #C9C9C2;background:#fff;border-radius:4px;font:inherit;font-size:12px;padding:3px 9px;cursor:pointer;margin-bottom:8px}
.fv .ret:hover{border-color:#0C0C0D}
.fv h5{margin:0 0 2px;font-size:15px;font-weight:600}
.fv .sous{color:#71757B;font-size:12px;margin:0 0 6px}
.fv .bd{display:grid;grid-template-columns:minmax(120px,32%) 74px 1fr 44px;gap:10px;align-items:center;padding:5px 0;border-top:1px solid #ECECE6}
.fv .bd .v{text-align:right;font-weight:600;font-size:14px}
.fv .bd .v small{display:block;font-weight:400;color:#71757B;font-size:10.5px}
.fv .bd .sv{max-width:420px}
.fv .p{display:inline-block;min-width:38px;text-align:center;border-radius:4px;color:#fff;font-weight:600;font-size:12px;padding:3px 4px}
.fv .aide{position:relative;color:#71757B;border:1px solid #C9C9C2;border-radius:50%;display:inline-block;width:14px;height:14px;line-height:12px;font-size:10px;text-align:center;cursor:help;margin-left:4px}
.fv .aide:hover::after{content:attr(data-aide);position:absolute;left:-6px;top:19px;z-index:50;width:270px;background:#0C0C0D;color:#FBFBF9;padding:8px 10px;border-radius:5px;font-size:12px;line-height:1.4;text-align:left;white-space:normal}
.fv .tete{display:flex;flex-wrap:wrap;gap:8px 26px;align-items:baseline;margin:2px 0 8px}
.fv .tete .g{font-size:24px;font-weight:700}
.fv .tete div span{color:#71757B;font-size:12px}
.fv .clair{border-left:3px solid #0C0C0D;background:#F2F2EE;padding:9px 14px;font-size:14px;border-radius:0 5px 5px 0}
.fv .clair p{margin:2px 0 0}
.fv .pf{font-size:12.5px;margin:0 0 6px}
.fv .ctx{border:1px solid #C9C9C2;border-radius:5px;padding:8px 11px;margin:0 0 10px;font-size:12.5px}
.fv .ctx p{margin:0 0 5px}
.fv .ctx .sous{font-size:11.5px;margin:0}
.fv .leg i{display:inline-block;margin:0 5px 0 12px;font-style:normal}
.fv .leg i:first-child{margin-left:0}
.fv .leg .bo{width:18px;height:9px;background:#E4E4DD;border-radius:9px 9px 0 0}
.fv .leg .ro{width:9px;height:9px;border-radius:50%;background:#3A3C40}
.fv .leg .tr{width:2px;height:11px;background:#1E8449;vertical-align:-2px}
.fv .leg .tg{font-size:8px;vertical-align:1px}
.fv .etroit .bd{grid-template-columns:1fr 62px 44px}
.fv .etroit .bd .sv{grid-column:1/-1;order:5}
.fv details.dec>summary{list-style:none;cursor:pointer}
.fv details.dec>summary::-webkit-details-marker{display:none}
.fv details.dec>summary:hover .bd{background:#F2F2EE}
.fv .dec .ou{display:block;white-space:nowrap;color:#71757B;font-size:11px;text-decoration:underline;text-underline-offset:2px}
.fv .dec .ou::after{content:" ▾"}
.fv .dec[open] .ou::after{content:" ▴"}
.fv .dc{border-left:3px solid #0C0C0D;background:#F7F7F3;padding:8px 11px;margin:0 0 10px;font-size:12.5px}
.fv .dc p{margin:0 0 6px;font-size:12.5px}
.fv .dc .nt{margin:8px 0 6px;font-size:12.5px}
.fv .dc .sous{font-size:11.5px;margin:0}
.fv .dl{display:grid;grid-template-columns:minmax(110px,1fr) 52px 62px 46px minmax(96px,30%);gap:8px;align-items:center;padding:3px 0;border-top:1px solid #E2E2DD}
.fv .dl>span:not(:first-child):not(.ef){text-align:right}
.fv .dl.dt{border-top:0;color:#71757B;font-size:11px;align-items:end}
.fv .dl .ef{display:flex;align-items:center;gap:6px}
.fv .dl .dv{position:relative;flex:1;height:9px;background:linear-gradient(#C9C9C2,#C9C9C2) center/1px 100% no-repeat}
.fv .dl .dv i{position:absolute;top:0;height:100%;border-radius:1px}
.fv .dl small{width:44px;text-align:right;font-size:11px}
.fv .etroit .dl{grid-template-columns:minmax(90px,1fr) 46px 40px 104px;gap:6px}
.fv .etroit .dl .mp{display:none}
.fv .dc{container-type:inline-size}
@container (max-width:420px){.fv .dl{grid-template-columns:minmax(90px,1fr) 46px 40px 104px;gap:6px}.fv .dl .mp{display:none}}
"""

# ---------------------------------------------------------------- bandes de distribution


def _densite(q: np.ndarray, a: float, b: float, n: int = 46) -> np.ndarray:
    """Forme de la population entre a et b, tiree des 101 quantiles."""
    bords = np.linspace(a, b, n + 1)
    qq = q + np.linspace(0, 1e-9 * max(1.0, abs(b - a)), len(q))       # quantiles egaux (beaucoup de zeros)
    d = np.diff(np.interp(bords, qq, np.linspace(0, 1, len(q)), left=0, right=1))
    noyau = np.exp(-0.5 * (np.arange(-6, 7) / 2.4) ** 2)
    d = np.convolve(np.pad(d, 6, mode="edge"), noyau / noyau.sum(), mode="valid")
    return d / d.max() if d.max() > 0 else d


def _svg_bande(q, x_joueur, coul: str, inverse: bool, fmt, reperes, tr) -> str:
    q = np.asarray(q, float)
    a, b = float(q[1]), float(q[99])
    if not b > a:
        return ""
    L, H, base = 300, 46, 30

    def pos(v):
        return 6 + (L - 12) * ((b - v) if inverse else (v - a)) / (b - a)

    def borne(v):
        return min(max(pos(v), 6), L - 6)

    d = _densite(q, a, b)
    xs = np.linspace(a, b, len(d))
    pts = sorted((pos(x), base - 22 * y) for x, y in zip(xs, d))
    aire = f"M{pts[0][0]:.1f},{base} " + " ".join(f"L{x:.1f},{y:.1f}" for x, y in pts) + f" L{pts[-1][0]:.1f},{base} Z"
    med, top = float(q[50]), float(q[10] if inverse else q[90])
    xm, xt = borne(med), borne(top)
    s = [f'<svg viewBox="0 0 {L} {H}" role="img">',
         f'<path d="{aire}" fill="#E4E4DD"/><line x1="6" x2="{L - 6}" y1="{base}" y2="{base}" stroke="#C9C9C2"/>',
         f'<line x1="{xm:.1f}" x2="{xm:.1f}" y1="8" y2="{base + 3}" stroke="#71757B" stroke-dasharray="2 2"/>',
         f'<line x1="{xt:.1f}" x2="{xt:.1f}" y1="14" y2="{base + 3}" stroke="#1E8449"/>']
    for nom, v in reperes:
        if v is not None and not pd.isna(v):
            x = borne(v)
            s.append(f'<g><title>{_h(nom)} : {_h(fmt(v))}</title><rect x="{x - 4:.1f}" y="{base - 9}" width="8" height="11" '
                     f'fill="transparent"/><path d="M{x:.1f},{base - 1} l-3,-6 h6 z" fill="#0C0C0D" opacity=".75"/></g>')
    if x_joueur is not None and not pd.isna(x_joueur):
        x = borne(x_joueur)
        s.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="5" y2="{base}" stroke="{coul}" stroke-width="2"/>'
                 f'<circle cx="{x:.1f}" cy="{base}" r="5.5" fill="{coul}" stroke="#fff" stroke-width="1.5"/>')
    # Etiquettes : largeur estimee, puis ecartees l'une de l'autre et gardees dans le cadre.
    tm, tt = f"{tr('médiane')} {fmt(med)}", f"top 10 % {fmt(top)}"
    lm, lt = 5.2 * len(tm), 5.2 * len(tt)
    gm, gt = xm - lm / 2, xt - lt / 2
    if gm + lm + 6 > gt:
        milieu = (xm + xt) / 2
        gm, gt = milieu - 3 - lm, milieu + 3
    if gt + lt > L:
        gt = L - lt
        gm = min(gm, gt - 6 - lm)
    if gm < 0:
        gm = 0
        gt = max(gt, lm + 6)
    s.append(f'<text x="{gm:.1f}" y="{H - 4}" font-size="9.5" fill="#71757B">{_h(tm)}</text>'
             f'<text x="{gt:.1f}" y="{H - 4}" font-size="9.5" fill="#1E8449">{_h(tt)}</text></svg>')
    return "".join(s)


def bande(m: dict, tr) -> str:
    """m : libelle, valeur, pct, q (101 quantiles ou None), x (position sur l'echelle), inverse, fmt, aide,
    note (petit texte sous la valeur), reperes [(nom, valeur)]."""
    fmt = m.get("fmt") or nombre
    aide = f'<span class="aide" data-aide="{_h(m["aide"])}">i</span>' if m.get("aide") else ""
    coul = "#6F7378" if m.get("neutre") else couleur(m["pct"])
    note = f"<small>{_h(m['note'])}</small>" if m.get("note") else ""
    sv = _svg_bande(m["q"], m.get("x", m["valeur"]), coul, bool(m.get("inverse")), fmt,
                    m.get("reperes") or [], tr) if m.get("q") is not None else ""
    ok = m["pct"] is not None and not pd.isna(m["pct"])
    p = f"P{m['pct']:.0f}" if ok else "–"
    info = f"{tr('Mieux que' if not m.get('neutre') else 'Plus élevé que')} {m['pct']:.0f} % {tr(m.get('population') or 'des joueurs du poste')}" if ok else ""
    ouvrir = f'<span class="ou">{_h(tr("composition du score"))}</span>' if m.get("dec") else ""
    ligne = (f'<div class="bd"><div>{_h(m["libelle"])}{aide}{ouvrir}</div><div class="v">{_h(fmt(m["valeur"]))}{note}</div>'
            f'<div class="sv">{sv}</div><div><span class="p" title="{_h(info)}" style="background:'
            f'{coul}">{p}</span></div></div>')
    if not m.get("dec"):
        return ligne
    return f'<details class="dec"><summary>{ligne}</summary>{html_decomposition(m["dec"], tr, m["valeur"])}</details>'


# ---------------------------------------------------------------- composition d'un score (25/12/2026)
# Aucune formule ici (depot public) : colonnes a lire, moyennes et poids viennent des fichiers prives decomposition_*.parquet,
# construits par decomposition_scores.py. Chaque ligne vaut p x a x b x c ; l'ecart au joueur moyen est partage entre a, b et c.
def decomposer(vals: pd.DataFrame, rep: pd.DataFrame, anglais: bool = False) -> dict | None:
    """vals : lignes joueur x poste Impect d'une fiche (totaux) ; rep : lignes du score pour ce poste."""
    if vals is None or vals.empty or rep is None or rep.empty:
        return None
    ms = vals["matchShare"].to_numpy(float)
    w = ms / ms.sum()
    lire = lambda c: vals[c].to_numpy(float) if "|" in c else vals[c].to_numpy(float) / ms    # noqa: E731
    total, reste, out = 0.0, {"b": 0.0, "c": 0.0}, []
    for r in rep.sort_values("role").to_dict("records"):         # « a » : ingredients, puis « b » (volume) et « c » (contexte)
        cols = [lire(c) for c in r["col_v"].split("+")] if r["col_v"] else []
        if r["unite"] == "%":
            n, d = float(w @ cols[0]), float(w @ (cols[0] + cols[1]))
            valeur = 100 * n / d if d > 0 else float("nan")
        else:
            valeur = float(w @ sum(cols)) if cols else float("nan")
        if r["role"] != "a":
            ecart = reste[r["role"]]
        else:
            a, b, c = (lire(r[k]) if r[k] else np.ones(len(ms)) for k in ("col_a", "col_b", "col_c"))
            a0, b0, c0 = r["a"], r["b"], r["c"]
            ecart = float(w @ (r["p"] * (a - a0) * (b * c + b0 * c0) / 2))
            reste["b"] += float(w @ (r["p"] * (a + a0) / 2 * (b - b0) * (c + c0) / 2))
            reste["c"] += float(w @ (r["p"] * (a + a0) / 2 * (c - c0) * (b + b0) / 2))
            total += float(w @ (r["p"] * a * b * c))
        out.append(dict(nom=r["nom_en"] if anglais else r["nom"], valeur=valeur, unite=r["unite"], moyenne=r["valeur"],
                        poids=r["poids"], ecart=ecart, contexte=r["role"] == "c"))
    r0 = rep.iloc[0]
    return dict(score=total, moyenne=total - sum(x["ecart"] for x in out), indicatif=bool(r0["indicatif"]),
                note=r0["note_en"] if anglais else r0["note"], lignes=sorted(out, key=lambda x: (x["contexte"], -x["poids"])))


def html_decomposition(dec: dict, tr, notee=None) -> str:
    """Tableau : valeur du joueur, moyenne du poste, poids, effet sur son score (barre verte ou rouge)."""
    def signe(v) -> str:
        return "0" if abs(v) < 5e-4 else f"{v:+.3f}".replace("-", "−")

    f = lambda v, u: "–" if pd.isna(v) else f"{v:.0f} %" if u == "%" else nombre(v)            # noqa: E731
    borne = max([abs(x["ecart"]) for x in dec["lignes"]] + [1e-9])
    h = (f'<div class="dl dt"><span>{_h(tr("Ingrédient"))}</span><span>{_h(tr("Lui"))}</span><span class="mp">{_h(tr("Moyenne du poste"))}</span>'
         f'<span>{_h(tr("Poids"))}</span><span class="ef">{_h(tr("Effet sur son score"))}</span></div>')
    for x in dec["lignes"]:
        e, l = x["ecart"], 50 * abs(x["ecart"]) / borne
        barre = (f'<i style="width:{l:.1f}%;{"left:50%" if e >= 0 else f"left:{50 - l:.1f}%"};'
                 f'background:{"#1E8449" if e >= 0 else "#C0392B"}"></i>') if abs(e) >= 5e-4 else ""
        p = round(x["poids"])
        h += (f'<div class="dl"><span>{_h(x["nom"])}</span><span><b>{_h(f(x["valeur"], x["unite"]))}</b></span>'
              f'<span class="mp">{_h(f(x["moyenne"], x["unite"]))}</span><span>{p if p > 0 else 0} %</span>'
              f'<span class="ef"><span class="dv">{barre}</span><small>{_h(signe(e))}</small></span></div>')
    e = dec["score"] - dec["moyenne"]
    t = (f'<p><b>{_h(tr("Score de la saison"))} : {dec["score"]:.3f}</b> · {_h(tr("joueur moyen du poste"))} {dec["moyenne"]:.3f} '
         f'({_h(signe(e))})</p>{h}')
    if dec["note"]:
        t += f'<p class="nt">{_h(dec["note"])}</p>'
    aide = tr("Valeurs par 90 min. Poids : part de l’ingrédient dans les écarts entre joueurs du poste (total 100 %). "
              "Effet : ce qu’il ajoute ou retire à son score par rapport au joueur moyen du poste.")
    if notee is not None and not pd.isna(notee):
        aide += " " + tr("La note utilise la moyenne match par match, ajustée à l’adversaire") + f" ({nombre(notee)})."
    if dec["indicatif"]:
        aide += " " + tr("Pour les passes et les centres, elle peut s’écarter du score de saison : lecture indicative.")
    return f'<div class="dc">{t}<p class="sous">{_h(aide)}</p></div>'


def bloc_decomposition(titre: str, dec: dict, tr, notee=None) -> None:
    """Fiche classique : meme tableau, sous le tableau des metriques du pilier."""
    st.html(f'<style>{CSS}</style><div class="fv"><b>{_h(titre)}</b>{html_decomposition(dec, tr, notee)}</div>')


def forts_faibles(mesures: list[dict], tr) -> str:
    """Une ligne au lieu d'un paragraphe : ce qui ressort, en haut et en bas."""
    m = [x for x in mesures if x["pct"] is not None and not pd.isna(x["pct"]) and not x.get("neutre")]
    haut = sorted([x for x in m if x["pct"] >= 70], key=lambda x: -x["pct"])[:3]
    bas = sorted([x for x in m if x["pct"] <= 30], key=lambda x: x["pct"])[:2]
    bout = []
    for titre, lot, c in ((tr("Ressort"), haut, "#1E8449"), (tr("À surveiller"), bas, "#C0392B")):
        if lot:
            bout.append(f'<b style="color:{c}">{_h(titre)}</b> '
                        + " · ".join(f"{_h(x['libelle'])} (P{x['pct']:.0f})" for x in lot))
    return f'<p class="pf">{" &nbsp; ".join(bout)}</p>' if bout else ""


def fiabilite_points(classe) -> str:
    n = {"forte": 3, "bonne": 3, "élevée": 3, "elevee": 3, "moyenne": 2}.get(str(classe).lower(), 1)
    return "●" * n + "○" * (3 - n)


_JS_BANDES = """
export default function({ parentElement, data }) { parentElement.querySelector('.fv').innerHTML = data.html; }
"""


def bandes(mesures: list[dict], tr, tete: list[tuple[str, str]] = (), resume: bool = True, cle: str = "",
           legende: bool = True, etroit: bool = False) -> None:
    """Bloc de lecture d'une specialite : chiffres de tete, ce qui ressort, une bande par mesure."""
    h = ""
    if tete:
        h += '<div class="tete">' + "".join(
            f'<div><div class="g">{_h(v)}</div><span>{_h(k)}</span></div>' for k, v in tete) + "</div>"
    if resume:
        h += forts_faibles(mesures, tr)
    if legende and any(m.get("q") is not None for m in mesures):
        h += (f'<p class="sous leg"><i class="bo"></i>{_h(tr("les joueurs du poste"))} <i class="ro"></i>{_h(tr("lui"))} '
              f'<i class="tr"></i>{_h(tr("seuil des 10 % meilleurs"))}'
              + (f' <i class="tg">▲</i>{_h(tr("joueurs du Sporting"))}' if any(m.get("reperes") for m in mesures) else "") + "</p>")
    h += "".join(bande(m, tr) for m in mesures)
    # st.html retire les SVG : il faut un composant. Cle derivee du contenu : deux blocs identiques ne peuvent coexister.
    ident = hashlib.md5((cle + h).encode("utf-8")).hexdigest()[:16]
    _composant("rcsc_bandes", _JS_BANDES, CSS)(key=f"bd_{ident}", data={"html": f'<div class="{"etroit" if etroit else ""}">{h}</div>'})


def en_clair(phrases: list[str], tr) -> None:
    """Encadre de lecture simple, en tete de fiche."""
    st.html(f'<style>{CSS}</style><div class="fv"><div class="clair"><b>{_h(tr("En clair"))}</b>'
            + "".join(f"<p>{_h(x)}</p>" for x in phrases) + "</div></div>")


# ---------------------------------------------------------------- camembert
_JS_CAMEMBERT = """
export default function({ parentElement, data }) {
  const r = parentElement.querySelector('.fv');
  if (r.dataset.id !== data.id) { r.dataset.id = data.id; r.dataset.k = 'accueil'; }
  r.innerHTML = data.html;
  const montrer = (k) => {
    if (!r.querySelector('[data-panneau="' + k + '"]')) k = 'accueil';
    r.dataset.k = k;
    r.querySelectorAll('[data-panneau]').forEach((p) => { p.style.display = p.dataset.panneau === k ? '' : 'none'; });
    const svg = r.querySelector('svg.cam');
    if (svg) {
      svg.classList.toggle('choisi', k !== 'accueil');
      svg.querySelectorAll('.part').forEach((g) =>
        g.classList.toggle('actif', g.dataset.cle === k || 't:' + g.dataset.theme === k));
    }
  };
  r.onclick = (e) => {
    const c = e.target.closest('[data-cle]');
    if (c) montrer(c.dataset.cle === r.dataset.k ? 'accueil' : c.dataset.cle);
  };
  montrer(r.dataset.k || 'accueil');
}
"""


@st.cache_resource
def _composant(nom: str, js: str, css: str):
    return st.components.v2.component(nom, html='<div class="fv"></div>', css=css, js=js)


def _pt(cx, cy, r, a):
    return cx + r * math.sin(a), cy - r * math.cos(a)


def _secteur(cx, cy, r0, r1, a0, a1) -> str:
    (x0, y0), (x1, y1) = _pt(cx, cy, r1, a0), _pt(cx, cy, r1, a1)
    (x2, y2), (x3, y3) = _pt(cx, cy, r0, a1), _pt(cx, cy, r0, a0)
    g = 1 if a1 - a0 > math.pi else 0
    return (f"M{x0:.2f},{y0:.2f} A{r1:.2f},{r1:.2f} 0 {g} 1 {x1:.2f},{y1:.2f} L{x2:.2f},{y2:.2f} "
            f"A{r0:.2f},{r0:.2f} 0 {g} 0 {x3:.2f},{y3:.2f} Z")


def moyenne_theme(d: pd.DataFrame, ps: list[str]) -> float:
    s = d[d["pilier"].isin(ps)].dropna(subset=["percentile"])
    w = s["poids"].to_numpy(float)
    return float(np.average(s["percentile"], weights=w if w.sum() > 0 else None)) if len(s) else float("nan")


def _svg_camembert(d: pd.DataFrame, themes, centre, tr, compact: bool, ident: str, feux: dict | None = None) -> str:
    val = d.set_index("pilier")["percentile"].to_dict()
    n = sum(len(ps) for _, ps in themes)
    jeu_t, cx, cy = 0.05, 250, 222                              # jeu_t : espace entre deux thematiques
    r0, R, ra, rb = 33, 138, 144, 161
    part = (2 * math.pi - jeu_t * len(themes)) / n
    f_lab, f_val = (14.5, 13.5) if compact else (12.5, 12)
    s = ['<svg class="cam" viewBox="-24 8 548 432" role="img">']
    a, arcs = jeu_t / 2, []
    for it, (theme, ps) in enumerate(themes):
        a_t0 = a
        for p in ps:
            v = val.get(p)
            v_ok = v is not None and not pd.isna(v)
            a1, am = a + part, a + part / 2
            lignes = [_h(x) for x in tr(COURTS.get(p, p.replace("_", " "))).split("|")]
            nom = " ".join(lignes)
            if feux and feux.get(p):                                # pastille collee au nom, toujours visible
                lignes[-1] += " " + feux[p]
            info = f"P{v:.0f}" if v_ok else "–"
            g = [f'<g class="part" data-cle="{_h(p)}" data-theme="{_h(theme)}"><title>{nom} : {info}</title>'
                 f'<path d="{_secteur(cx, cy, r0, R, a + .012, a1 - .012)}" fill="#EFEFEA"/>']
            if v_ok:
                rv = r0 + (R - r0) * max(2.0, float(v)) / 100
                g.append(f'<path class="val" d="{_secteur(cx, cy, r0, rv, a + .012, a1 - .012)}" fill="{couleur(v)}"/>')
                dedans = v >= 34
                xt, yt = _pt(cx, cy, rv - 13 if dedans else rv + 12, am)
                g.append(f'<text x="{xt:.1f}" y="{yt + 4:.1f}" text-anchor="middle" font-size="{f_val}" font-weight="700" '
                         f'fill="{"#fff" if dedans else "#0C0C0D"}">{v:.0f}</text>')
            xl, yl = _pt(cx, cy, rb + 9, am)
            sn, cs = math.sin(am), math.cos(am)
            ancre = "middle" if abs(sn) < .22 else ("start" if sn > 0 else "end")
            yl += 4 + (5 if cs < -.85 else -3 if cs > .85 else 0)
            if len(lignes) > 1:                                     # moitie haute : on monte, moitie basse : on descend
                yl -= f_lab * 1.1 * (len(lignes) - 1) * (1 + cs) / 2
            texte = lignes[0] + "".join(f'<tspan x="{xl:.1f}" dy="{f_lab * 1.1:.1f}">{x}</tspan>' for x in lignes[1:])
            g.append(f'<text x="{xl:.1f}" y="{yl:.1f}" text-anchor="{ancre}" font-size="{f_lab}" fill="#0C0C0D">{texte}</text></g>')
            s.append("".join(g))
            a = a1
        moy = moyenne_theme(d, ps)
        bas = math.cos((a_t0 + a) / 2) < -0.05                  # moitie basse : texte retourne pour rester lisible
        rt = (ra + rb) / 2 + (3.6 if bas else -3.6)
        b0, b1 = (a - .02, a_t0 + .02) if bas else (a_t0 + .02, a - .02)
        (x0, y0), (x1, y1) = _pt(cx, cy, rt, b0), _pt(cx, cy, rt, b1)
        grand = 1 if a - a_t0 > math.pi else 0
        pid = f"arc{ident}{it}"
        txt = tr(theme).upper() + ("" if pd.isna(moy) else f" · {moy:.0f}")
        taille = min(10.5, rt * (a - a_t0 - .06) / max(1, len(txt)) / .72)
        arcs.append(f'<g data-cle="t:{_h(theme)}"><path d="{_secteur(cx, cy, ra, rb, a_t0 + .006, a - .006)}" fill="#0C0C0D"/>'
                    f'<path id="{pid}" d="M{x0:.2f},{y0:.2f} A{rt:.2f},{rt:.2f} 0 {grand} {0 if bas else 1} {x1:.2f},{y1:.2f}" fill="none"/>'
                    f'<text font-size="{taille:.1f}" font-weight="600" letter-spacing=".4" fill="#FBFBF9"><textPath href="#{pid}" '
                    f'startOffset="50%" text-anchor="middle">{_h(txt)}</textPath></text></g>')
        a += jeu_t
    s.append(f'<circle cx="{cx}" cy="{cy}" r="{r0 + (R - r0) / 2:.1f}" fill="none" stroke="#0C0C0D" stroke-opacity=".35" '
             f'stroke-dasharray="2 3" pointer-events="none"/>')
    s += arcs
    if centre is not None and not pd.isna(centre):
        s.append(f'<text x="{cx}" y="{cy + 5}" text-anchor="middle" font-size="22" font-weight="700" fill="#0C0C0D">{centre:.0f}</text>'
                 f'<text x="{cx}" y="{cy + 18}" text-anchor="middle" font-size="8.5" fill="#71757B">{_h(tr("percentile"))}</text>')
    return "".join(s) + "</svg>"


def camembert(cle: str, piliers: pd.DataFrame, arch: str, noms: dict, mesures: dict[str, list[dict]], tr, centre=None,
              compact: bool = False, extra: dict[str, str] | None = None, population: str = "des joueurs du poste",
              poids_visible: bool = True, aide: str = "",
              feux: dict[str, str] | None = None, legende_feux: str = "") -> None:
    """piliers : pilier (nom technique), percentile, poids. mesures : pilier -> metriques (cf. bande).
    extra : pilier -> bloc HTML (deja echappe) ajoute dans son panneau ; feux : pilier -> pastille a cote de son nom. compact : fiche resume, panneau sous le camembert.
    population, poids_visible, aide : textes de la version physique (SkillCorner)."""
    themes = themes_du_poste(arch, piliers["pilier"])
    feux = {p: f for p, f in (feux or {}).items() if f}
    noms = {p: nom(p, tr, noms.get(p, p)) + (f" {feux[p]}" if p in feux else "") for p in piliers["pilier"]}
    legende = (f'<p class="sous" style="margin-top:6px{";text-align:center" if compact else ""}">{_h(legende_feux)}</p>'
               if legende_feux and any(p in feux for p in piliers["pilier"]) else "")
    d = piliers.set_index("pilier")
    ident = "".join(c for c in cle if c.isalnum())
    vide = f'<p class="sous">{_h(tr("Pas de métrique enregistrée pour ce pilier."))}</p>'

    def detail(p: str) -> str:
        v, w, titre = d.loc[p, "percentile"], d.loc[p, "poids"], noms[p]
        t = f'<h5>{_h(titre)}</h5><p class="sous">'
        t += (f"<b>{_h(tr(mot(v)).capitalize())}</b> · {_h(tr('mieux que'))} {v:.0f} % {_h(tr(population))}" if pd.notna(v) else "")
        t += (" · " if pd.notna(v) and poids_visible else "") + (f"{w * 100:.0f} % {_h(tr('du score'))}" if poids_visible else "") + "</p>"
        if p in EXPLICATIONS:
            t += f'<p class="pf">{_h(tr(EXPLICATIONS[p]))}</p>'
        if extra and extra.get(p):
            t += extra[p]
        return t + ("".join(bande(m, tr) for m in mesures.get(p, [])) or vide)

    retour = f'<button class="ret" data-cle="accueil">← {_h(tr("Tous les piliers"))}</button>'
    pan = []
    if compact:
        pan.append(f'<div data-panneau="accueil"><p class="sous" style="text-align:center">'
                   f'{_h(tr("Clique sur une part ou une thématique."))}</p>{legende}</div>')
    else:
        blocs = []
        for t, ps in themes:
            moy, li = moyenne_theme(piliers, ps), ""
            for p in sorted(ps, key=lambda x: -d.loc[x, "poids"]):
                v = d.loc[p, "percentile"]
                li += (f'<div class="li" data-cle="{_h(p)}"><span>{_h(noms.get(p, p))}</span><div class="ba"><i style="width:'
                       f'{0 if pd.isna(v) else v:.0f}%;background:{couleur(v)}"></i></div><span>{"–" if pd.isna(v) else f"{v:.0f}"}</span></div>')
            blocs.append(f'<div><div class="tt" data-cle="t:{_h(t)}"><span>{_h(tr(t))}</span><b style="color:{couleur(moy)}">'
                         f'{"–" if pd.isna(moy) else f"{moy:.0f}"}</b></div>{li}</div>')
        aide = aide or tr("Clique sur une part, une ligne ou une thématique pour voir ses métriques. Note de thématique : "
                          "moyenne de ses piliers, pondérée par leur poids dans le score.")
        pan.append(f'<div data-panneau="accueil"><div class="th">{"".join(blocs)}</div>'
                   f'<p class="sous" style="margin-top:12px">{_h(aide)}</p>{legende}</div>')
    for p in d.index:
        pan.append(f'<div data-panneau="{_h(p)}" style="display:none">{retour}{detail(p)}</div>')
    for t, ps in themes:
        pan.append(f'<div data-panneau="t:{_h(t)}" style="display:none">{retour}' + "<br>".join(detail(p) for p in ps) + "</div>")
    svg = _svg_camembert(piliers, themes, centre, tr, compact, ident, feux)
    corps = (f'<div>{svg}<div class="etroit">{"".join(pan)}</div></div>' if compact
             else f'<div class="deux"><div>{svg}</div><div>{"".join(pan)}</div></div>')
    _composant("rcsc_camembert", _JS_CAMEMBERT, CSS)(key=f"cam_{ident}", data={"id": cle, "html": corps})


# ---------------------------------------------------------------- evolution et matchs
_CSS_EVO = CSS + """
.fv .barre{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center;margin-bottom:8px}
.fv .grp{display:inline-flex;border:1px solid #C9C9C2;border-radius:5px;overflow:hidden;flex-wrap:wrap}
.fv .grp button{border:0;border-right:1px solid #E2E2DD;background:#fff;font:inherit;font-size:12.5px;padding:5px 11px;cursor:pointer;color:#3A3C40}
.fv .grp button:last-child{border-right:0}
.fv .grp button:hover{background:#F2F2EE}
.fv .grp button.on{background:#0C0C0D;color:#FBFBF9}
.fv .dr{margin-left:auto}
.fv .zone{overflow-x:auto;border:1px solid #E2E2DD;border-radius:6px;background:#fff}
.fv .zone svg{width:auto;max-width:none}
.fv .zone [data-i]{cursor:pointer}
.fv .zone .fond{fill:transparent}
.fv .zone g[data-i]:hover .fond{fill:#F2F2EE}
.fv .zone g.on .fond{fill:#E9E9E2}
.fv .res{display:flex;flex-wrap:wrap;gap:4px 18px;align-items:baseline;margin:12px 0 6px}
.fv .res b{font-size:15px}
.fv .res span{color:#3A3C40}
.fv .rs{display:inline-block;width:17px;height:17px;line-height:17px;border-radius:3px;text-align:center;font-size:10.5px;font-weight:600;color:#fff;margin-right:7px}
.fv .liste{max-height:640px;overflow-y:auto;border-top:1.5px solid #0C0C0D;position:relative}
.fv table{border-collapse:collapse;width:100%;font-size:13px}
.fv th{position:sticky;top:0;background:#FBFBF9;text-align:left;font-weight:500;color:#71757B;font-size:11.5px;padding:5px 8px;z-index:2}
.fv td{padding:4px 8px;border-top:1px solid #ECECE6;vertical-align:middle;white-space:nowrap}
.fv tr.non td{color:#9A9C9F}
.fv tr.sel td{background:#F2F2EE}
.fv td img{height:17px;width:17px;object-fit:contain;vertical-align:-4px;margin-right:6px}
.fv .mn{display:inline-block;width:70px;height:6px;background:#ECECE6;border-radius:3px;overflow:hidden;margin-right:7px;vertical-align:1px}
.fv .mn i{display:block;height:100%;background:#3A3C40}
"""

_JS_EVO = r"""
export default function({ parentElement, data }) {
  const r = parentElement.querySelector('.fv'), T = data.t;
  const E = r._etat && r._etat.id === data.id ? r._etat
    : { id: data.id, s: data.defaut, vue: 'periodes', zoom: 1, sel: null, non: true };
  r._etat = E;
  const esc = (x) => String(x == null ? '' : x).replace(/[&<>"']/g, (c) => '&#' + c.charCodeAt(0) + ';');
  const jour = (d) => d.slice(8, 10) + '/' + d.slice(5, 7);
  const jourAn = (d) => jour(d) + '/' + d.slice(2, 4);
  const saisons = () => E.s === 'toutes' ? data.saisons : data.saisons.filter((s) => s.id === E.s);
  const joue = (m) => m.min > 0;
  const res = (m) => {
    const b = String(m.sc || '').split('-').map(Number);
    if (b.length !== 2 || isNaN(b[0]) || isNaN(b[1])) return '';
    const k = b[0] > b[1] ? 0 : b[0] < b[1] ? 2 : 1;
    return '<span class="rs" style="background:' + ['#2E8B4F', '#9A9C9F', '#C8452F'][k] + '">' + esc(T.vnd[k]) + '</span>' + esc(m.sc);
  };
  const moy = (l) => { const w = l.reduce((a, m) => a + m.min, 0); return w ? l.reduce((a, m) => a + m.niv * m.min, 0) / w : null; };
  const H = 232, haut = 24, bas = 182, G = 44;
  const cadre = (W) => '<svg width="' + W + '" height="' + H + '" viewBox="0 0 ' + W + ' ' + H + '">';
  const texte = (x, y, t, o) => '<text x="' + x + '" y="' + y + '" font-size="' + (o && o.t || 10.5) + '" fill="' + (o && o.c || '#71757B')
    + '"' + (o && o.m ? ' text-anchor="middle"' : '') + (o && o.g ? ' font-weight="600"' : '') + '>' + esc(t) + '</text>';
  const ligne = (x0, y0, x1, y1, o) => '<line x1="' + x0 + '" y1="' + y0 + '" x2="' + x1 + '" y2="' + y1 + '" ' + o + '/>';

  function periodes() {
    const L = [];
    saisons().forEach((s) => s.blocs.forEach((b) => L.push({ ...b, s })));
    r._L = L;
    if (!L.length) return '<p class="sous" style="padding:14px">' + esc(T.pas_bloc) + '</p>';
    const R = data.med.bloc, vals = L.map((b) => b.niv).concat([R]), a = Math.min(...vals) - 8, z = Math.max(...vals) + 12;
    const larg = Math.max(r.clientWidth - 4, 300), pas = Math.max(46, (larg - G) / L.length) * E.zoom, W = G + pas * L.length;
    const y = (v) => bas - (bas - haut) * (v - a) / (z - a), x = (i) => G + pas * (i + .5);
    let h = cadre(W);
    L.forEach((b, i) => { h += '<g data-i="' + i + '" class="' + (E.sel === i ? 'on' : '') + '"><rect class="fond" x="' + (G + pas * i) + '" y="4" width="' + pas + '" height="' + (H - 6) + '" rx="4"/></g>'; });
    h += ligne(G - 4, y(R), W, y(R), 'stroke="#9A9C9F" stroke-dasharray="2 3"') + texte(3, y(R) + 3, T.mediane + ' ' + Math.round(R), { t: 10 });
    let i0 = 0;
    saisons().forEach((s) => {
      const n = s.blocs.length;
      if (!n) return;
      const m = moy(s.blocs);
      h += ligne(G + pas * i0 + 4, y(m), G + pas * (i0 + n) - 4, y(m), 'stroke="#0C0C0D" stroke-opacity=".35" stroke-dasharray="6 4"');
      h += '<polyline fill="none" stroke="#0C0C0D" stroke-width="1.6" points="' + s.blocs.map((b, k) => x(i0 + k) + ',' + y(b.niv)).join(' ') + '"/>';
      if (i0) h += ligne(G + pas * i0, 6, G + pas * i0, H - 6, 'stroke="#C9C9C2"');
      h += texte(G + pas * i0 + 6, 15, pas * n > 7 * s.nom.length ? s.nom : s.court, { t: 11, c: '#3A3C40', g: 1 });
      i0 += n;
    });
    L.forEach((b, i) => {
      h += '<g data-i="' + i + '"><title>' + esc(jourAn(b.d0) + ' → ' + jourAn(b.d1) + ' · ' + b.n + ' ' + T.matchs + ' · ' + b.min + ' min') + '</title>'
        + '<circle cx="' + x(i) + '" cy="' + y(b.niv) + '" r="' + (E.sel === i ? 8 : 6) + '" fill="' + b.coul + '" stroke="#fff" stroke-width="1.5"/>'
        + texte(x(i), y(b.niv) - 12, Math.round(b.niv), { t: 12.5, c: '#0C0C0D', g: 1, m: 1 })
        + texte(x(i), H - 26, jour(b.d0), { c: '#3A3C40', m: 1 }) + texte(x(i), H - 13, b.min + ' min', { m: 1 }) + '</g>';
    });
    return h + '</svg>';
  }

  // Matchs joues apres la derniere periode : trop peu de minutes pour en former une nouvelle.
  function reste() {
    let n = 0;
    saisons().forEach((s) => { if (s.blocs.length) { const f = s.blocs[s.blocs.length - 1].d1; n += s.matchs.filter((m) => joue(m) && m.d > f).length; } });
    return n && E.s !== 'toutes' ? ' ' + T.reste.replace('{n}', n) : '';
  }

  function matchs() {
    const L = [];
    saisons().forEach((s) => s.matchs.forEach((m) => { if (E.non || joue(m)) L.push({ ...m, s }); }));
    r._L = L;
    if (!L.length) return '<p class="sous" style="padding:14px">' + esc(T.pas_match) + '</p>';
    const larg = Math.max(r.clientWidth - 4, 300), pas = Math.max(3, (larg - G) / L.length) * E.zoom, W = G + pas * L.length;
    const z = Math.max(70, ...L.filter(joue).map((m) => m.niv)) + 6, y = (v) => 150 - (150 - haut) * Math.max(0, v) / z;
    const lb = Math.max(2, Math.min(26, pas * .72));
    const R = data.med.match;
    let h = cadre(W) + ligne(G - 4, y(R), W, y(R), 'stroke="#9A9C9F" stroke-dasharray="2 3"') + texte(3, y(R) + 3, T.mediane + ' ' + Math.round(R), { t: 10 }) + texte(20, 176, 'min', { t: 10 });
    let sp = null, mp = null, xm = -99;
    L.forEach((m, i) => {
      const x = G + pas * i, cx = x + pas / 2, mois = m.d.slice(0, 7);
      h += '<g data-i="' + i + '" class="' + (E.sel === i ? 'on' : '') + '"><title>' + esc(jourAn(m.d) + ' · ' + m.adv + (m.sc ? ' ' + m.sc : '') + ' · ' + (joue(m) ? m.min + ' min · ' + T.niveau + ' ' + Math.round(m.niv) : m.st))
        + '</title><rect class="fond" x="' + x + '" y="4" width="' + pas + '" height="' + (H - 6) + '"/>';
      if (joue(m)) {
        const hm = 22 * Math.min(90, m.min) / 90;
        h += '<rect x="' + (cx - lb / 2) + '" y="' + y(m.niv) + '" width="' + lb + '" height="' + (150 - y(m.niv)) + '" rx="' + Math.min(2.5, lb / 4) + '" fill="' + m.coul + '"' + (m.autre ? ' opacity=".45"' : '') + '/>'
          + '<rect x="' + (cx - lb / 2) + '" y="' + (182 - hm) + '" width="' + lb + '" height="' + hm + '" fill="#3A3C40"/>';
        if (pas >= 21) h += texte(cx, y(m.niv) - 4, Math.round(m.niv), { t: 11, c: '#0C0C0D', g: 1, m: 1 });
      } else {
        h += '<circle cx="' + cx + '" cy="146" r="' + Math.min(3, Math.max(1.2, pas * .2)) + '" fill="' + (m.code === 'B' ? '#fff' : '#C9C9C2') + '" stroke="#9A9C9F"/>';
      }
      if (pas >= 32) h += texte(cx, 196, jour(m.d), { t: 9.5, m: 1 });
      h += '</g>';
      if (pas < 32 && mois !== mp) { if (x - xm > 34) { h += texte(x, 196, m.d.slice(5, 7) + '/' + m.d.slice(2, 4), { t: 9.5 }); xm = x; } mp = mois; }
      if (m.s !== sp) {
        if (sp) h += ligne(x, 6, x, H - 6, 'stroke="#C9C9C2"');
        h += texte(x + 5, 14, saisons().length > 2 ? m.s.court : m.s.nom, { t: 11, c: '#3A3C40', g: 1 });
        sp = m.s;
      }
    });
    // Tendance : moyenne des 5 derniers matchs joues, ponderee par les minutes ; coupee a chaque saison.
    saisons().forEach((s) => {
      const pts = [], J = [];
      L.forEach((m, i) => { if (m.s === s && joue(m)) { J.push(m); if (J.length >= 3) pts.push((G + pas * (i + .5)) + ',' + y(moy(J.slice(-5)))); } });
      if (pts.length > 1) h += '<polyline pointer-events="none" fill="none" stroke="#0C0C0D" stroke-width="2" points="' + pts.join(' ') + '"/>';
    });
    return h + '</svg>';
  }

  function tableau() {
    let l, titre, sel = null, bloc = null;
    if (E.vue === 'periodes' && E.sel != null && r._L[E.sel]) {
      const b = bloc = r._L[E.sel];
      l = b.s.matchs.filter((m) => m.d >= b.d0 && m.d <= b.d1);
      titre = jourAn(b.d0) + ' → ' + jourAn(b.d1);
    } else {
      l = [];
      saisons().forEach((s) => l.push(...s.matchs));
      titre = E.s === 'toutes' || !saisons().length ? T.toutes : saisons()[0].nom;
      if (E.vue === 'matchs' && E.sel != null && r._L[E.sel]) sel = r._L[E.sel].id;
    }
    const J = l.filter(joue), tot = J.reduce((a, m) => a + m.min, 0), mieux = J.filter((m) => m.niv > data.med.match).length, nn = l.length - J.length;
    if (!E.non) l = J;
    const tri = J.filter((m) => m.min >= 45).sort((a, b) => b.niv - a.niv);
    let h = '<div class="res"><b>' + esc(titre) + '</b><span>' + J.length + ' ' + esc(T.joues) + ' · ' + tot + ' min</span>'
      + (bloc ? '<span>' + esc(T.niv_periode) + ' <b>' + Math.round(bloc.niv) + '</b></span>' : '')
      + (J.length ? '<span>' + esc(T.mieux) + ' <b>' + mieux + ' / ' + J.length + '</b></span>' : '')
      + (tri.length > 2 ? '<span>' + esc(T.meilleur) + ' ' + esc(tri[0].adv) + ' (' + Math.round(tri[0].niv) + ')</span>' : '')
      + (nn ? '<span style="color:#71757B">' + nn + ' ' + esc(T.sans_jouer) + '</span>' : '') + '</div>';
    h += '<div class="liste"><table><thead><tr><th>' + [T.date, T.adversaire, T.score, T.minutes, T.niveau_c, T.force, T.poste].map(esc).join('</th><th>') + '</th></tr></thead><tbody>';
    l.slice().reverse().forEach((m) => {
      h += '<tr class="' + (joue(m) ? '' : 'non') + (m.id === sel ? ' sel' : '') + '"><td>' + jourAn(m.d) + '</td><td>'
        + (m.img ? '<img loading="lazy" alt="" src="' + esc(m.img) + '">' : '') + esc(m.adv) + ' <span style="color:#9A9C9F">' + esc(m.lieu) + '</span></td><td>' + res(m) + '</td>';
      if (joue(m)) {
        h += '<td><span class="mn"><i style="width:' + Math.min(100, m.min / .9) + '%"></i></span>' + m.min + '</td><td><span class="p" style="background:' + m.coul + '">'
          + Math.round(m.niv) + '</span></td><td>' + esc(m.pal) + '</td><td>' + esc(m.po) + '</td>';
      } else h += '<td colspan="4">' + esc(m.st) + '</td>';
      h += '</tr>';
    });
    return h + '</tbody></table></div>';
  }

  function dessiner(defile) {
    const z0 = r.querySelector('.zone'), gauche = z0 ? z0.scrollLeft : 0;
    const bt = (k, v, t) => '<button data-a="' + k + '" data-v="' + esc(v) + '" class="' + (String(E[k]) === String(v) ? 'on' : '') + '">' + esc(t) + '</button>';
    r.innerHTML = '<div class="barre"><span class="grp">' + bt('vue', 'periodes', T.periodes) + bt('vue', 'matchs', T.match_par_match) + '</span><span class="grp">'
      + data.saisons.map((s) => bt('s', s.id, s.nom)).join('') + (data.saisons.length > 1 ? bt('s', 'toutes', T.toutes) : '') + '</span><span class="dr"></span>'
      + '<span class="grp"><button data-a="non">' + esc(E.non ? T.masquer : T.montrer) + '</button></span>'
      + '<span class="grp"><button data-a="zoom" data-v="-">−</button><button data-a="zoom" data-v="0">' + Math.round(E.zoom * 100) + ' %</button><button data-a="zoom" data-v="+">+</button></span></div>'
      + '<div class="zone"></div><p class="sous" style="margin:5px 0 0">' + esc(E.vue === 'periodes' ? T.legende_p + reste() : T.legende) + '</p><div class="bas"></div>';
    const zone = r.querySelector('.zone');
    zone.innerHTML = E.vue === 'periodes' ? periodes() : matchs();
    zone.scrollLeft = defile === 'fin' ? 1e6 : gauche;
    r.querySelector('.bas').innerHTML = tableau();
    const s = r.querySelector('tr.sel'), li = r.querySelector('.liste');
    if (s && li) li.scrollTop = s.offsetTop - 90;
  }
  r.onclick = (e) => {
    const b = e.target.closest('[data-a]'), g = e.target.closest('.zone [data-i]');
    if (b) {
      const a = b.dataset.a, v = b.dataset.v;
      if (a === 'non') { E.non = !E.non; if (E.vue === 'matchs') E.sel = null; }
      else if (a === 'zoom') E.zoom = v === '0' ? 1 : Math.min(8, Math.max(1, v === '+' ? E.zoom * 1.5 : E.zoom / 1.5));
      else { E[a] = v; E.sel = null; E.zoom = 1; }
      dessiner(a === 'zoom' ? 'fin' : '');
    } else if (g) { const i = +g.dataset.i; E.sel = E.sel === i ? null : i; dessiner(); }
  };
  r._dessiner = dessiner;
  dessiner('fin');
  if (!r._ro) {
    let w = r.clientWidth;
    r._ro = new ResizeObserver(() => { if (Math.abs(r.clientWidth - w) > 8) { w = r.clientWidth; r._dessiner('fin'); } });
    r._ro.observe(r);
  }
}
"""

_TEXTES_EVO = dict(
    periodes="Par périodes", match_par_match="Match par match", toutes="Toutes les saisons",
    masquer="Masquer les matchs non joués", montrer="Montrer les matchs non joués", matchs="matchs",
    joues="matchs joués", niv_periode="niveau de la période", mieux="meilleur que le match médian du poste :", meilleur="meilleur match :", sans_jouer="sans jouer",
    date="Date", adversaire="Adversaire", score="Score", minutes="Minutes", niveau_c="Niveau", niveau="niveau",
    force="Force adverse", poste="Poste", mediane="méd.",
    vnd="VND", reste="Ses {n} derniers matchs ne forment pas encore une période.",
    pas_bloc="Pas assez de matchs pour une courbe par périodes : ouvre « Match par match ».",
    pas_match="Aucun match disponible pour cette saison.",
    legende_p="Clique sur une période pour voir ses matchs. Pointillés : période médiane du poste. Tirets : moyenne du joueur sur la saison.",
    legende="Barre colorée : niveau du match. Barre grise : minutes. Trait noir : moyenne des 5 derniers matchs joués. "
            "Rond : match sans jouer. Pointillés : match médian du poste.")


def evolution(cle: str, saisons: list[dict], defaut: str, medianes: dict, tr) -> None:
    """saisons : id, nom, court, blocs [{d0, d1, niv, min, n, coul}], matchs [{id, d, adv, img, lieu, sc, min,
    niv, coul, pal, po, autre, st, code}] (du plus ancien au plus recent ; dates en AAAA-MM-JJ).
    medianes : niveau median d'un match et d'un bloc au poste ({match, bloc}) : un match isole vaut ~40, pas 50."""
    ident = "".join(c for c in cle if c.isalnum())
    _composant("rcsc_evolution", _JS_EVO, _CSS_EVO)(
        key=f"evo_{ident}", data={"id": cle, "saisons": saisons, "defaut": defaut, "med": medianes,
                                  "t": {k: tr(v) for k, v in _TEXTES_EVO.items()}})
