"""Étape 4 · Variables des entreprises (Mohamed) -> data/interim/variables_entreprises.parquet.

Colonnes (dictionnaire) : date, ticker, div_yield_12m, log_taille. Vides pour les ETF et les références.
Pas de PER. secteur/region/pays viennent de actifs.csv et sont ajoutés à l'étape 7.
Limite à noter : prix_brut est ajusté des splits mais pas des dividendes ; le nombre d'actions
historique de Yahoo peut ne pas l'être : à contrôler autour des splits (AAPL 2020, TSLA 2020/2022, ...).
"""
import numpy as np
import pandas as pd

from src.config import DEBUT, INTERIM, PRIX_MENSUELS, RAW, VARIABLES_ENTREPRISES
from src.outils import lire_actifs, noter_probleme

NB_ACTIONS = RAW / "nb_actions.parquet"  # date (NaT = valeur actuelle), ticker, nb_actions


def telecharger_actions():
    """Nombre d'actions via yfinance -> data/raw. Historique si disponible, sinon valeur actuelle (noté)."""
    import yfinance as yf

    a = lire_actifs()
    res = []
    for t in a.loc[a["type"] == "entreprise", "ticker"]:
        courant = None
        try:
            s = yf.Ticker(t).get_shares_full(start=DEBUT)
            if s is not None and len(s) > 12:
                s.index = pd.to_datetime(s.index).tz_localize(None)
                m = s.groupby(s.index).last().resample("ME").last()
                res.append(m.rename("nb_actions").rename_axis("date").reset_index().assign(ticker=t))
                continue
            courant = yf.Ticker(t).info.get("sharesOutstanding")
        except Exception as e:  # noqa: BLE001
            noter_probleme(4, t, f"échec du nombre d'actions ({type(e).__name__})")
        if courant:
            noter_probleme(4, t, "historique du nombre d'actions indisponible : valeur ACTUELLE utilisée (log_taille approximatif)")
            res.append(pd.DataFrame({"date": [pd.NaT], "ticker": t, "nb_actions": [float(courant)]}))
        else:
            noter_probleme(4, t, "aucun nombre d'actions : log_taille vide")
    RAW.mkdir(parents=True, exist_ok=True)
    pd.concat(res).to_parquet(NB_ACTIONS)


def construire():
    actifs = lire_actifs().set_index("ticker")["type"]
    pm = pd.read_parquet(PRIX_MENSUELS).sort_values(["ticker", "date"])
    df = pm[["date", "ticker", "prix_brut", "dividende"]].copy()

    # dividendes des 12 derniers mois / prix brut (min_periods=12 : pas de calcul sur un historique court)
    div12 = df.groupby("ticker")["dividende"].transform(lambda s: s.rolling(12, min_periods=12).sum())
    df["div_yield_12m"] = div12 / df["prix_brut"]

    df["nb_actions"] = np.nan
    if NB_ACTIONS.exists():
        a = pd.read_parquet(NB_ACTIONS)
        hist, const = a.dropna(subset=["date"]), a[a["date"].isna()].set_index("ticker")["nb_actions"]
        # Le nombre d'actions n'est publié que certains mois (environ une fois par trimestre) :
        # on prend le dernier nombre CONNU à la date (passé seulement, pas de fuite), au plus 6 mois avant.
        hist = hist.dropna(subset=["nb_actions"]).sort_values("date")
        df = pd.merge_asof(df.drop(columns="nb_actions").sort_values("date"), hist, on="date", by="ticker",
                           direction="backward", tolerance=pd.Timedelta(days=190))
        df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
        manque = df["nb_actions"].isna() & df["ticker"].isin(const.index)
        if manque.any():  # pandas 3 : une affectation vide de type texte dans une colonne float plante
            df.loc[manque, "nb_actions"] = df.loc[manque, "ticker"].map(const).astype(float)
    df["log_taille"] = np.log(df["nb_actions"] * df["prix_brut"])  # log de la capitalisation ($)

    hors_entreprise = df["ticker"].map(actifs) != "entreprise"  # vides pour les ETF et les références
    df.loc[hors_entreprise, ["div_yield_12m", "log_taille"]] = np.nan

    out = df[["date", "ticker", "div_yield_12m", "log_taille"]].reset_index(drop=True)
    assert not out.duplicated(["date", "ticker"]).any() and len(out) == len(pm)
    INTERIM.mkdir(parents=True, exist_ok=True)
    out.to_parquet(VARIABLES_ENTREPRISES)
    print("variables_entreprises :", out.shape)
    return out


if __name__ == "__main__":
    telecharger_actions()
    construire()
