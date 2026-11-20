"""Faux dataset pour tester les scripts SANS les vraies données.

SÉCURITÉ : ne jamais lancer ce fichier directement dans le dépôt réel (il écrirait dans data/).
Utiliser tests/test_chaine.sh, qui travaille dans une COPIE temporaire du dépôt.
"""
import numpy as np
import pandas as pd

from src.config import ACTIFS, FINAL, INTERIM, MEGE_BRUT, PRIX_MENSUELS, RAW, TABLE_FUSIONNEE, VARIABLES_ENTREPRISES, VARIABLES_MARCHE

rng = np.random.default_rng(0)
ETF = [("EWZ", "bresil", "amerique_latine"), ("INDA", "inde", "asie"), ("FXI", "chine", "asie"), ("EWW", "mexique", "amerique_latine"),
       ("EZA", "afrique_du_sud", "afrique"), ("EIDO", "indonesie", "asie"), ("TUR", "turquie", "europe"), ("EWY", "coree_du_sud", "asie"),
       ("EWT", "taiwan", "asie"), ("THD", "thailande", "asie"), ("EPOL", "pologne", "europe"), ("ECH", "chili", "amerique_latine"),
       ("EPHE", "philippines", "asie")]
PAYS_ENT = ["taiwan", "chine", "bresil", "inde", "coree_du_sud"] + ["etats_unis"] * 10 + ["france", "suisse", "allemagne", "japon", "pays_bas"] * 2 + ["danemark", "royaume_uni"]
SECTEURS = ["technologie", "commerce_internet", "finance", "energie_matieres", "sante", "consommation", "industrie_auto"]
ENT = [f"FAUX{i:02d}" for i in range(1, 28)]


def faux_actifs():
    l = [(t, f"ETF {p}", "etf_pays", p, "emergent", r, None) for t, p, r in ETF]
    l += [(t, f"Faux {i}", "entreprise", PAYS_ENT[i], "emergent" if i < 5 else "developpe", "asie" if i < 5 else "amerique_nord", SECTEURS[i % 7])
          for i, t in enumerate(ENT)]
    l += [("EEM", "Emergents", "reference", "monde", "emergent", "monde", None), ("URTH", "Monde", "reference", "monde", "developpe", "monde", None)]
    return pd.DataFrame(l, columns=["ticker", "nom", "type", "pays", "zone", "region", "secteur"])


def ecrire_raw():
    for d in (RAW, INTERIM, FINAL):
        d.mkdir(parents=True, exist_ok=True)
    actifs = faux_actifs()
    actifs.to_csv(ACTIFS, index=False)
    jours = pd.bdate_range("2015-01-01", "2026-11-19")
    n = len(jours)
    vol_marche = np.where((jours >= "2020-02-20") & (jours <= "2020-04-30"), 0.045,
                          np.where((jours >= "2022-01-01") & (jours <= "2022-10-31"), 0.016, 0.008))
    marche = rng.normal(0.0003, vol_marche)
    marche[(jours >= "2020-03-09") & (jours <= "2020-03-23")] -= 0.03  # krach Covid
    adj, brut, divs, actions = [], [], [], []
    for a in actifs.itertuples():
        r = rng.uniform(0.6, 1.5) * marche + rng.normal(0, 0.009 if a.type == "entreprise" else 0.005, n)
        p = 50 * np.exp(np.cumsum(r))
        adj.append(pd.DataFrame({"date": jours, "ticker": a.ticker, "adj_close": p * 0.97, "volume": rng.integers(1e5, 5e6, n)}))
        brut.append(pd.DataFrame({"date": jours, "ticker": a.ticker, "close": p}))
        for m in pd.period_range("2015-03", "2026-10", freq="M")[::3]:
            idx = jours[jours.to_period("M") == m]
            if a.type != "reference" and len(idx) > 10 and not (a.ticker == "FAUX03"):  # FAUX03 ne verse rien
                divs.append(pd.DataFrame({"date": [idx[10]], "ticker": a.ticker, "dividend": [0.25]}))
        if a.type == "entreprise":
            mois = pd.date_range("2015-01-31", "2026-10-31", freq="ME")
            actions.append(pd.DataFrame({"date": mois, "ticker": a.ticker, "nb_actions": 1e9 * (1 + 0.001 * np.arange(len(mois)))}))
    pd.concat(adj).to_parquet(RAW / "prix_ajustes.parquet")
    pd.concat(brut).to_parquet(RAW / "prix_non_ajustes.parquet")
    pd.concat(divs).to_parquet(RAW / "dividendes.parquet")
    pd.concat(actions).to_parquet(RAW / "nb_actions.parquet")


def assembler_faux():
    """Mini étape 7 (le vrai assemblage est celui de Zakaria) + cibles de rendement (étape 8 A) + volatilité."""
    from src.etape8_cibles import ajouter_cibles_rendement, controles_rendement

    pm = pd.read_parquet(PRIX_MENSUELS)
    actifs = pd.read_csv(ACTIFS)
    t = pm[~pm["ticker"].isin(["EEM", "URTH"])].merge(actifs, on="ticker", how="left")
    t = t.merge(pd.read_parquet(VARIABLES_MARCHE), on=["date", "ticker"], how="left")
    t = t.merge(pd.read_parquet(VARIABLES_ENTREPRISES), on=["date", "ticker"], how="left")
    t = t[t["date"] >= "2016-01-31"]
    mois = np.sort(t["date"].unique())
    monde = pd.DataFrame({"date": mois, "vix": 15 + rng.normal(0, 3, len(mois)), "dollar_var_1m": rng.normal(0, 0.02, len(mois))})
    monde.loc[(monde["date"] >= "2020-03-01") & (monde["date"] <= "2020-05-31"), "vix"] += 30
    t = t.merge(monde, on="date", how="left")
    pays13 = sorted({p for _, p, _ in ETF})  # macro par pays : vide pour les entreprises hors des 13 pays
    macro = pd.DataFrame([(d, p, rng.normal(2, 1), rng.normal(5, 2)) for p in pays13 for d in mois], columns=["date", "pays", "pib_croissance", "inflation"])
    t = t.merge(macro, on=["date", "pays"], how="left")
    news = pd.DataFrame([(d, k, rng.normal(0, 1), rng.normal(1, 0.3), rng.normal(50, 10)) for k in ENT for d in mois],
                        columns=["date", "ticker", "gdelt_ton_ent", "gdelt_volume_ratio_ent", "trends"])
    t = t.merge(news, on=["date", "ticker"], how="left")
    t = t.sort_values(["ticker", "date"]).reset_index(drop=True)
    t.to_parquet(TABLE_FUSIONNEE)

    t = ajouter_cibles_rendement(t, pm)
    controles_rendement(t, pm)
    g = t.groupby("ticker")
    t["y_vol_1m"] = g["vol_1m"].shift(-1)
    med = g["vol_1m"].transform(lambda s: s.expanding(min_periods=12).median())
    t["y_vol_haute"] = (t["y_vol_1m"] > med).astype(float).where(t["y_vol_1m"].notna() & med.notna())
    t.to_parquet(MEGE_BRUT)
    print("faux brut :", t.shape, "|", t["ticker"].nunique(), "actifs")
    return t
