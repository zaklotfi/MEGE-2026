"""Étape 6 bis (partie A) · Google Trends par entreprise (Mohamed) -> data/interim/trends.parquet.

Colonnes (dictionnaire) : date, ticker, trends (0 à 100), trends_var_3m (variation relative sur 3 mois).

    python -m src.etape6bis_trends test | complet | manquants   (manquants : relance les entreprises bloquées)

Limite à lister dans le rapport : Google normalise chaque série de 0 à 100 sur TOUTE la période demandée
(le maximum est vu en cours de route) et peut réviser ses valeurs ; on ne peut pas le corriger ici.
"""
import sys
import time

import pandas as pd

from src.config import DEBUT, INTERIM, TRENDS
from src.outils import lire_mots_cles, noter_probleme

PAUSE = 8


def serie_mensuelle(mot_cle: str, debut, fin) -> pd.Series:
    from pytrends.request import TrendReq

    # Pas de retries= ni backoff_factor= : avec urllib3 2.x, pytrends 4.9.2 plante (TypeError).
    for essai in range(1, 4):
        try:
            py = TrendReq(hl="en-US", tz=0)
            py.build_payload([mot_cle], timeframe=f"{debut:%Y-%m-%d} {fin:%Y-%m-%d}")
            s = py.interest_over_time()
            break
        except Exception:  # noqa: BLE001  (Google bloque parfois : 429)
            if essai == 3:
                raise
            time.sleep(60 * essai)
    return s[mot_cle].resample("ME").last() if len(s) else pd.Series(dtype=float)


def variation_3m(s: pd.Series) -> pd.Series:
    return s / s.shift(3).replace(0, float("nan")) - 1  # décimal ; vide si la valeur d'il y a 3 mois est 0


def construire(mode="complet"):
    mk = lire_mots_cles()
    fin = pd.Timestamp.today().normalize() + pd.offsets.MonthEnd(0) - pd.offsets.MonthEnd(1)
    debut = pd.Timestamp(DEBUT)
    deja = None
    if mode == "test":
        mk, debut = mk.head(3), fin - pd.DateOffset(years=1)
    elif mode == "manquants":  # relance seulement les entreprises absentes de trends.parquet (blocages Google)
        deja = pd.read_parquet(TRENDS)
        mk = mk[~mk["ticker"].isin(deja["ticker"])]
        print("À relancer :", mk["ticker"].tolist())
    morceaux = [] if deja is None else [deja]
    for r in mk.itertuples():
        try:
            s = serie_mensuelle(r.mot_cle, debut, fin)
        except Exception as e:  # noqa: BLE001
            noter_probleme("6 bis", r.ticker, f"Trends « {r.mot_cle} » : {type(e).__name__}", "Relancer plus tard")
            continue
        s = s[s.index <= fin]  # jamais le mois en cours
        morceaux.append(pd.DataFrame({"trends": s, "trends_var_3m": variation_3m(s)}).rename_axis("date").reset_index()
                        .assign(ticker=r.ticker))
        print(f"{r.ticker}: {s.notna().sum()} mois")
        time.sleep(PAUSE)
    out = pd.concat(morceaux)[["date", "ticker", "trends", "trends_var_3m"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    INTERIM.mkdir(parents=True, exist_ok=True)
    out.to_parquet(INTERIM / ("trends_TEST.parquet" if mode == "test" else TRENDS.name))
    return out


if __name__ == "__main__":
    construire(sys.argv[1] if len(sys.argv) > 1 else "complet")
