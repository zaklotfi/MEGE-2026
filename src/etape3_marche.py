"""Étape 3 · Variables de marché (Mohamed) -> data/interim/variables_marche.parquet (clé date + ticker).

Colonnes (dictionnaire) : ret_3m, ret_6m, mom_12_1, vol_1m, vol_3m, drawdown_6m, dist_max_12m,
beta_12m, rsi_14, ma_ratio, volume_ratio, ret_vs_ref_1m. Référence : EEM (etf_pays), URTH (entreprise).
Toutes les fenêtres ont min_periods. Les valeurs sont celles du dernier jour de bourse du mois.
"""
import numpy as np
import pandas as pd

from src.config import INTERIM, PRIX_MENSUELS, REFERENCES, VARIABLES_MARCHE
from src.etape2_prix import PRIX_AJUSTES
from src.outils import fin_de_mois, lire_actifs

A252 = np.sqrt(252)


def _pire_baisse(fenetre: np.ndarray) -> float:
    """Pire baisse d'un sommet à un creux à l'intérieur de la fenêtre."""
    return float((fenetre / np.maximum.accumulate(fenetre) - 1).min())


def _variables_quotidiennes(adj: pd.DataFrame, types: dict) -> pd.DataFrame:
    """Variables qui demandent des données journalières, relevées en fin de mois."""
    prix = adj.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    rend = prix.pct_change()
    sorties = []
    for t in prix.columns:
        s, r = prix[t].dropna(), rend[t].dropna()
        delta = s.diff()
        hausse = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14).mean()
        baisse = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14).mean()
        x = pd.DataFrame({
            "vol_3m": r.rolling(63, min_periods=40).std() * A252,
            "drawdown_6m": s.rolling(126, min_periods=100).apply(_pire_baisse, raw=True),
            "dist_max_12m": s / s.rolling(252, min_periods=200).max() - 1,
            "rsi_14": 100 - 100 / (1 + hausse / baisse.replace(0, np.nan)),
            "ma_ratio": s / s.rolling(200, min_periods=200).mean(),
        })
        ref = REFERENCES.get(types.get(t))
        if ref in rend:  # bêta glissant sur 12 mois de rendements journaliers
            rr = rend[ref]
            x["beta_12m"] = rend[t].rolling(252, min_periods=200).cov(rr) / rr.rolling(252, min_periods=200).var()
        else:
            x["beta_12m"] = np.nan
        mois = fin_de_mois(x)
        jours = r.groupby(r.index.to_period("M")).agg(["std", "count"])
        jours.index = (jours.index.to_timestamp() + pd.offsets.MonthEnd(0)).normalize()
        vol = jours["std"].where(jours["count"] >= 10) * A252  # < 10 jours de bourse : trop court
        mois["vol_1m"] = vol.reindex(mois.index)
        mois["ticker"] = t
        sorties.append(mois.rename_axis("date").reset_index())
    return pd.concat(sorties)


def construire():
    pm = pd.read_parquet(PRIX_MENSUELS).sort_values(["ticker", "date"]).reset_index(drop=True)
    adj = pd.read_parquet(PRIX_AJUSTES)
    adj["date"] = pd.to_datetime(adj["date"])
    types = lire_actifs().set_index("ticker")["type"].to_dict()
    g = pm.groupby("ticker")

    df = pm[["date", "ticker"]].copy()
    df["ret_3m"] = g["prix"].pct_change(3)
    df["ret_6m"] = g["prix"].pct_change(6)
    df["mom_12_1"] = g["prix"].shift(1) / g["prix"].shift(12) - 1  # M-12 -> M-1 : le dernier mois est exclu
    # volume du mois / moyenne des 12 mois PRÉCÉDENTS (le mois courant n'entre pas dans la moyenne)
    df["volume_ratio"] = pm["volume"] / g["volume"].transform(lambda s: s.shift(1).rolling(12, min_periods=12).mean())

    ref = {r: pm[pm["ticker"] == r].set_index("date")["ret_1m"] for r in set(REFERENCES.values())}
    ret_ref = pd.Series(np.nan, index=pm.index)
    for typ, tick in REFERENCES.items():
        m = pm["ticker"].map(types) == typ
        ret_ref[m] = pm.loc[m, "date"].map(ref[tick]).values
    df["ret_vs_ref_1m"] = pm["ret_1m"] - ret_ref

    df = df.merge(_variables_quotidiennes(adj, types), on=["date", "ticker"], how="left")
    cols = ["date", "ticker", "ret_3m", "ret_6m", "mom_12_1", "vol_1m", "vol_3m", "drawdown_6m",
            "dist_max_12m", "beta_12m", "rsi_14", "ma_ratio", "volume_ratio", "ret_vs_ref_1m"]
    out = df[cols].sort_values(["ticker", "date"]).reset_index(drop=True)
    assert not out.duplicated(["date", "ticker"]).any() and len(out) == len(pm)
    INTERIM.mkdir(parents=True, exist_ok=True)
    out.to_parquet(VARIABLES_MARCHE)
    print("variables_marche :", out.shape)
    return out


def controle_ewz_mars_2020():
    """Contrôle à la main : EWZ en mars 2020 (krach du Covid) doit montrer un très fort recul."""
    d = pd.read_parquet(VARIABLES_MARCHE)
    p = pd.read_parquet(PRIX_MENSUELS)
    print(d[(d["ticker"] == "EWZ") & (d["date"] == "2020-03-31")].T)
    print(p[(p["ticker"] == "EWZ") & (p["date"] == "2020-03-31")].T)


if __name__ == "__main__":
    construire()
