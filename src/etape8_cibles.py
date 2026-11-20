"""Étape 8 (partie A, Mohamed) · cibles de rendement. À intégrer avec la partie C de Zakaria (volatilité).

Zakaria appelle (après l'assemblage de l'étape 7, sur table_fusionnee, qui contient date, ticker, type) :

    from src.etape8_cibles import ajouter_cibles_rendement, controles_rendement
    table = ajouter_cibles_rendement(table)
    controles_rendement(table)

Colonnes ajoutées : y_ret_1m, y_exces_1m, y_bat_marche, y_ret_3m, y_ret_6m, y_ret_12m.
Définition retenue pour y_ret_3m/6m/12m (à confirmer en équipe, voir le message) :
rendement cumulé des mois M+1 à M+h, soit prix(M+h) / prix(M) - 1. Ce choix donne le même horizon que
l'embargo de 12 mois de CONVENTIONS.md. y_bat_marche vaut 0/1 ; vide quand la cible n'est pas connue.
"""
import numpy as np
import pandas as pd

from src.config import PRIX_MENSUELS, REFERENCES


def ajouter_cibles_rendement(table: pd.DataFrame, prix: pd.DataFrame | None = None) -> pd.DataFrame:
    prix = pd.read_parquet(PRIX_MENSUELS) if prix is None else prix
    prix = prix.sort_values(["ticker", "date"]).reset_index(drop=True)  # tri ticker, date avant tout shift
    assert prix.groupby("ticker")["date"].diff().dt.days.dropna().between(28, 31).all(), "mois manquant : shift(-1) faux"

    g = prix.groupby("ticker")
    cibles = prix[["date", "ticker"]].copy()
    cibles["y_ret_1m"] = g["ret_1m"].shift(-1)                      # rendement de M+1
    for h in (3, 6, 12):
        cibles[f"y_ret_{h}m"] = g["prix"].shift(-h) / prix["prix"] - 1   # mois M+1 à M+h

    ref = {typ: cibles[cibles["ticker"] == t].set_index("date")["y_ret_1m"] for typ, t in REFERENCES.items()}
    n = len(table)
    out = table.merge(cibles, on=["date", "ticker"], how="left")
    assert len(out) == n and not out.duplicated(["date", "ticker"]).any(), "la jointure des cibles a changé le nombre de lignes"
    y_ref = pd.Series(np.nan, index=out.index)
    for typ, s in ref.items():
        m = out["type"] == typ
        y_ref[m] = out.loc[m, "date"].map(s).values
    out["y_exces_1m"] = out["y_ret_1m"] - y_ref
    out["y_bat_marche"] = (out["y_exces_1m"] > 0).astype(float).where(out["y_exces_1m"].notna())
    return out


def controles_rendement(table: pd.DataFrame, prix: pd.DataFrame | None = None):
    prix = pd.read_parquet(PRIX_MENSUELS) if prix is None else prix
    b = table["y_bat_marche"].dropna().mean()
    print(f"y_bat_marche : {b:.1%} de 1 (équilibre attendu proche de 50 %)")
    px = prix.set_index(["ticker", "date"])["prix"]
    for r in table.dropna(subset=["y_ret_1m"]).sample(5, random_state=0).itertuples():
        suivant = r.date + pd.offsets.MonthEnd(1)
        assert np.isclose(px[(r.ticker, suivant)] / px[(r.ticker, r.date)] - 1, r.y_ret_1m), f"cible fausse : {r.ticker} {r.date:%Y-%m}"
    print("5 lignes vérifiées : la cible correspond bien au mois M+1.")
