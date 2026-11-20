"""Étape 2 · Prix et rendements (Mohamed) -> data/interim/prix_mensuels.parquet (clé date + ticker).

    python -m src.etape2_prix telecharger   # yfinance -> data/raw (bruts, jamais modifiés)
    python -m src.etape2_prix construire    # data/raw -> prix_mensuels.parquet

Colonnes (dictionnaire) : date, ticker, prix, prix_brut, dividende, volume, ret_1m.
"""
import sys

import pandas as pd

from src.config import DEBUT, INTERIM, PRIX_MENSUELS, RAW
from src.outils import lire_actifs, noter_probleme

PRIX_AJUSTES = RAW / "prix_ajustes.parquet"        # date, ticker, adj_close, volume (quotidien)
PRIX_NON_AJUSTES = RAW / "prix_non_ajustes.parquet"  # date, ticker, close (quotidien)
DIVIDENDES = RAW / "dividendes.parquet"            # date, ticker, dividend


def telecharger():
    import yfinance as yf

    tickers = lire_actifs()["ticker"].tolist()  # 40 actifs + EEM + URTH
    RAW.mkdir(parents=True, exist_ok=True)
    d = yf.download(tickers, start=DEBUT, auto_adjust=False, progress=False, group_by="column")

    def long(champ, nom):
        x = d[champ].melt(ignore_index=False, var_name="ticker", value_name=nom)
        return x.rename_axis("date").reset_index().dropna(subset=[nom])

    adj = long("Adj Close", "adj_close").merge(long("Volume", "volume"), on=["date", "ticker"], how="left")
    adj.to_parquet(PRIX_AJUSTES)
    long("Close", "close").to_parquet(PRIX_NON_AJUSTES)

    divs = []
    for t in tickers:
        s = yf.Ticker(t).dividends
        if len(s):
            s.index = s.index.tz_localize(None)
            divs.append(s.rename("dividend").rename_axis("date").reset_index().assign(ticker=t))
    (pd.concat(divs) if divs else pd.DataFrame(columns=["date", "ticker", "dividend"])).to_parquet(DIVIDENDES)

    for t in sorted(set(tickers) - set(adj["ticker"])):
        noter_probleme(2, t, "aucun prix téléchargé", "Chercher une autre source ou retirer l'actif")
    print("Téléchargé :", adj["ticker"].nunique(), "tickers,", len(adj), "lignes")


def sauts_de_prix(px: pd.DataFrame, seuil=0.30) -> pd.DataFrame:
    px = px.sort_values(["ticker", "date"]).copy()
    px["rendement"] = px.groupby("ticker")["adj_close"].pct_change()
    return px[px["rendement"].abs() > seuil][["date", "ticker", "rendement"]]


def construire(aujourdhui=None, ecrire_problemes=True):
    aujourdhui = pd.Timestamp(aujourdhui) if aujourdhui is not None else pd.Timestamp.today()
    adj, brut, div = (pd.read_parquet(p) for p in (PRIX_AJUSTES, PRIX_NON_AJUSTES, DIVIDENDES))
    for t in (adj, brut, div):
        t["date"] = pd.to_datetime(t["date"])

    if ecrire_problemes:
        for r in sauts_de_prix(adj).itertuples():
            noter_probleme(2, r.ticker, f"saut de prix {r.rendement:+.0%} le {r.date:%Y-%m-%d}", "À vérifier : krach réel ou split ?")

    def mensuel(df, agg):
        return df.set_index("date").groupby("ticker").resample("ME").agg(agg).reset_index()

    m = mensuel(adj, {"adj_close": "last", "volume": "sum"})
    m = m.merge(mensuel(brut, {"close": "last"}), on=["ticker", "date"], how="left")
    if div.empty:
        m["dividende"] = 0.0
    else:  # somme des dividendes du mois : 0 si aucun dividende versé
        m = m.merge(mensuel(div, {"dividend": "sum"}), on=["ticker", "date"], how="left")
        m["dividende"] = m["dividend"].fillna(0.0)
    m = m.rename(columns={"adj_close": "prix", "close": "prix_brut"})
    m = m.dropna(subset=["prix"]).sort_values(["ticker", "date"]).reset_index(drop=True)

    m = m[m["date"] <= aujourdhui]  # retire le mois en cours s'il est incomplet
    m["ret_1m"] = m.groupby("ticker")["prix"].pct_change()
    ecarts = m.groupby("ticker")["date"].diff().dt.days.dropna()
    assert ecarts.between(28, 31).all(), "mois manquant dans une série de prix : ret_1m serait faux"

    m = m[["date", "ticker", "prix", "prix_brut", "dividende", "volume", "ret_1m"]]
    assert not m.duplicated(["date", "ticker"]).any()
    INTERIM.mkdir(parents=True, exist_ok=True)
    m.to_parquet(PRIX_MENSUELS)
    print("prix_mensuels :", m.shape, m["date"].min().date(), "->", m["date"].max().date())
    return m


if __name__ == "__main__":
    {"telecharger": telecharger, "construire": construire}[sys.argv[1]]()
