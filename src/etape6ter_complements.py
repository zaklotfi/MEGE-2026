"""Étape 6 ter · Compléments (Zakaria).

    python -m src.etape6ter_complements telecharger   # BPA Yahoo -> data/raw/bpa_yahoo.parquet
    python -m src.etape6ter_complements construire    # -> complements_entreprises + complements_pays

complements_entreprises.parquet (date + ticker) :
  volume_dollar_ratio : (prix brut x volume) du mois / moyenne des 12 mois PRÉCÉDENTS
  surprise_bpa        : (BPA publié - BPA attendu) / |BPA attendu|, de la dernière publication connue à la fin
                        du mois (merge_asof backward, au plus 4 mois : une publication par trimestre)
complements_pays.parquet (date + pays), seulement si les fichiers saisis à la main existent :
  election_3m   : 1 si une élection nationale a lieu dans les 3 mois suivants ET que sa date était déjà connue
                  (élections anticipées : seulement à partir de leur date d'annonce)
  note_credit   : note souveraine S&P en 1-21 (21 = AAA), dernière note annoncée à la date
  note_var_12m  : variation de la note sur 12 mois (en crans)
Le calendrier (mois, janvier) est ajouté par l'étape 7. Pas de score ESG : aucune source gratuite (limite).
"""
import sys
import time

import numpy as np
import pandas as pd

from src.config import (ACTIFS, COMPLEMENTS_ENTREPRISES, COMPLEMENTS_PAYS, ELECTIONS, INTERIM, NOTES_CREDIT,
                        PRIX_MENSUELS, RAW)

BPA = RAW / "bpa_yahoo.parquet"
# ADR dont Yahoo n'a presque pas de BPA : on lit la cotation d'origine (même entreprise, monnaie locale ;
# la surprise est un pourcentage, donc la monnaie ne change rien). Vérifié le 22/11/2026 : 48 publications chacune.
COTATION_BPA = {"HSBC": "HSBA.L", "TM": "7203.T", "SIEGY": "SIE.DE", "RDY": "DRREDDY.NS"}
ECHELLE_SP = ["SD", "CC", "CCC-", "CCC", "CCC+", "B-", "B", "B+", "BB-", "BB", "BB+", "BBB-", "BBB", "BBB+",
              "A-", "A", "A+", "AA-", "AA", "AA+", "AAA"]  # rang 1 (D/SD) ... 21 (AAA)
NOTE_EN_NOMBRE = {n: i + 1 for i, n in enumerate(ECHELLE_SP)}


def telecharger():
    import yfinance as yf

    a = pd.read_csv(ACTIFS)
    res = []
    for t in a.loc[a["type"] == "entreprise", "ticker"]:
        source = COTATION_BPA.get(t, t)
        e = yf.Ticker(source).get_earnings_dates(limit=100)
        if e is not None and len(e):
            e = e.reset_index().rename(columns={e.index.name or "index": "date_publication"})
            e = e.assign(ticker=t, cotation_source=source)
            res.append(e)
        time.sleep(1)
    pd.concat(res, ignore_index=True).to_parquet(BPA)


def complements_entreprises() -> pd.DataFrame:
    pm = pd.read_parquet(PRIX_MENSUELS).sort_values(["ticker", "date"]).reset_index(drop=True)
    entreprises = set(pd.read_csv(ACTIFS).query("type == 'entreprise'")["ticker"])
    out = pm[["date", "ticker"]].copy()

    # Volume en dollars : liquidité du titre ; moyenne des 12 mois PRÉCÉDENTS (le mois courant n'y entre pas)
    vd = pm["prix_brut"] * pm["volume"]
    moy = vd.groupby(pm["ticker"]).transform(lambda s: s.shift(1).rolling(12, min_periods=12).mean())
    out["volume_dollar_ratio"] = vd / moy

    # Surprise de BPA : publication datée du jour de l'annonce -> connue à la fin de ce mois-là
    b = pd.read_parquet(BPA)
    b["date_publication"] = pd.to_datetime(b["date_publication"], utc=True).dt.tz_localize(None)
    b = b.dropna(subset=["Reported EPS", "EPS Estimate"])
    b = b[b["EPS Estimate"].abs() > 1e-9]
    b["surprise_bpa"] = (b["Reported EPS"] - b["EPS Estimate"]) / b["EPS Estimate"].abs()
    b["date"] = (b["date_publication"] + pd.offsets.MonthEnd(0)).dt.normalize()
    b = (b.sort_values("date_publication").groupby(["ticker", "date"])["surprise_bpa"].last()
         .reset_index().sort_values("date"))
    b["date"] = b["date"].astype("datetime64[ns]")
    out["date"] = out["date"].astype("datetime64[ns]")
    out = pd.merge_asof(out.sort_values("date"), b, on="date", by="ticker", direction="backward",
                        tolerance=pd.Timedelta(days=125))
    out.loc[~out["ticker"].isin(entreprises), ["volume_dollar_ratio", "surprise_bpa"]] = np.nan
    out = out.sort_values(["ticker", "date"]).reset_index(drop=True)
    assert len(out) == len(pm) and not out.duplicated(["date", "ticker"]).any()
    return out


def complements_pays() -> pd.DataFrame | None:
    """Élections et notes de crédit, à partir des fichiers saisis et VÉRIFIÉS à la main (data/raw/manuel)."""
    if not ELECTIONS.exists() and not NOTES_CREDIT.exists():
        print("  elections.csv et notes_credit.csv absents : complements_pays non produit")
        return None
    pays = sorted(pd.read_csv(ACTIFS).query("type == 'etf_pays'")["pays"])
    mois = pd.date_range("2015-01-31", pd.read_parquet(PRIX_MENSUELS)["date"].max(), freq="ME")
    out = pd.MultiIndex.from_product([mois, pays], names=["date", "pays"]).to_frame(index=False)

    if ELECTIONS.exists():
        el = pd.read_csv(ELECTIONS, parse_dates=["date_election", "date_annonce"])
        non_verifiees = (el["verifie"].astype(str).str.lower() != "oui").sum()
        if non_verifiees:
            print(f"  ATTENTION : {non_verifiees} élection(s) non vérifiée(s) dans elections.csv")
        def prochaine(row):
            e = el[(el["pays"] == row.pays) & (el["date_election"] > row.date)
                   & (el["date_election"] <= row.date + pd.DateOffset(months=3))
                   & (el["date_annonce"].isna() | (el["date_annonce"] <= row.date))]
            return int(len(e) > 0)
        out["election_3m"] = [prochaine(r) for r in out.itertuples()]

    if NOTES_CREDIT.exists():
        nc = pd.read_csv(NOTES_CREDIT, parse_dates=["date_annonce"])
        nc["note_credit"] = nc["note"].str.strip().map(NOTE_EN_NOMBRE)
        assert nc["note_credit"].notna().all(), f"note inconnue : {nc.loc[nc['note_credit'].isna(), 'note'].tolist()}"
        nc = nc.sort_values("date_annonce").rename(columns={"date_annonce": "date"})[["date", "pays", "note_credit"]]
        out = pd.merge_asof(out.sort_values("date"), nc, on="date", by="pays", direction="backward")
        out = out.sort_values(["pays", "date"]).reset_index(drop=True)
        out["note_var_12m"] = out.groupby("pays")["note_credit"].diff(12)

    assert not out.duplicated(["date", "pays"]).any()
    return out


def construire():
    INTERIM.mkdir(parents=True, exist_ok=True)
    e = complements_entreprises()
    e.to_parquet(COMPLEMENTS_ENTREPRISES)
    print(f"complements_entreprises : {e.shape} | vides entreprises : "
          f"{e[['volume_dollar_ratio', 'surprise_bpa']].isna().mean().round(2).to_dict()}")
    p = complements_pays()
    if p is not None:
        p.to_parquet(COMPLEMENTS_PAYS)
        print(f"complements_pays : {p.shape}")


if __name__ == "__main__":
    {"telecharger": telecharger, "construire": construire}[sys.argv[1] if len(sys.argv) > 1 else "construire"]()
