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

from src.config import A_PREDIRE, FIN_TRAIN, FINAL, MEGE_BRUT, PRIX_MENSUELS, REFERENCES, TABLE_FUSIONNEE, VARIABLES_MARCHE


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
    train = table[table["date"] <= pd.Timestamp(FIN_TRAIN)]  # aucune cible 2023+ affichée ni lue avant le test final
    b = train["y_bat_marche"].dropna().mean()
    print(f"y_bat_marche (train 2016-2021) : {b:.1%} de 1 (équilibre attendu proche de 50 %)")
    px = prix.set_index(["ticker", "date"])["prix"]
    for r in train.dropna(subset=["y_ret_1m"]).sample(5, random_state=0).itertuples():
        suivant = r.date + pd.offsets.MonthEnd(1)
        assert np.isclose(px[(r.ticker, suivant)] / px[(r.ticker, r.date)] - 1, r.y_ret_1m), f"cible fausse : {r.ticker} {r.date:%Y-%m}"
    print("5 lignes vérifiées : la cible correspond bien au mois M+1.")


# ---------------------------------------------------------------------------------------------------
# Partie C (Zakaria) · cible de volatilité, puis assemblage de l'étape 8
#
#     python -m src.etape8_cibles
#
# y_vol_1m    = vol_1m du mois M+1 (shift(-1) par ticker)
# y_vol_haute = 1 si y_vol_1m dépasse la médiane expanding de vol_1m de l'actif calculée jusqu'au mois M
#               (seuil connu à la fin du mois M : aucune information de M+1 dans le seuil)
# ---------------------------------------------------------------------------------------------------
def ajouter_cibles_volatilite(table: pd.DataFrame, marche: pd.DataFrame | None = None) -> pd.DataFrame:
    # variables_marche commence en 2015 : l'historique de 2015 sert au seuil dès janvier 2016
    marche = pd.read_parquet(VARIABLES_MARCHE) if marche is None else marche
    m = marche[["date", "ticker", "vol_1m"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    assert m.groupby("ticker")["date"].diff().dt.days.dropna().between(28, 31).all(), "mois manquant : shift(-1) faux"

    g = m.groupby("ticker")["vol_1m"]
    m["y_vol_1m"] = g.shift(-1)                                                   # volatilité de M+1
    seuil = g.transform(lambda s: s.expanding(min_periods=12).median())           # médiane connue en M
    m["y_vol_haute"] = (m["y_vol_1m"] > seuil).astype(float).where(m["y_vol_1m"].notna() & seuil.notna())

    n = len(table)
    out = table.merge(m[["date", "ticker", "y_vol_1m", "y_vol_haute"]], on=["date", "ticker"], how="left")
    assert len(out) == n and not out.duplicated(["date", "ticker"]).any(), "la jointure des cibles a changé le nombre de lignes"
    return out


def controles_volatilite(table: pd.DataFrame, marche: pd.DataFrame | None = None):
    marche = pd.read_parquet(VARIABLES_MARCHE) if marche is None else marche
    train = table[table["date"] <= pd.Timestamp(FIN_TRAIN)]  # aucune cible 2023+ affichée ni lue avant le test final
    print(f"y_vol_haute (train 2016-2021) : {train['y_vol_haute'].dropna().mean():.1%} de 1 (proche de 50 % attendu)")
    v = marche.set_index(["ticker", "date"])["vol_1m"]
    for r in train.dropna(subset=["y_vol_1m"]).sample(5, random_state=1).itertuples():
        suivant = r.date + pd.offsets.MonthEnd(1)
        assert np.isclose(v[(r.ticker, suivant)], r.y_vol_1m), f"y_vol_1m faux : {r.ticker} {r.date:%Y-%m}"
    print("5 lignes vérifiées : y_vol_1m est bien la volatilité du mois M+1.")


def construire():
    table = pd.read_parquet(TABLE_FUSIONNEE)
    table = ajouter_cibles_rendement(table)          # partie A (Mohamed)
    controles_rendement(table)
    table = ajouter_cibles_volatilite(table)         # partie C (Zakaria)
    controles_volatilite(table)
    table = table.sort_values(["ticker", "date"]).reset_index(drop=True)

    # Les derniers mois n'ont pas encore de cible à 1 mois : ils vont dans a_predire (schéma, étape 8)
    sans_cible = table["y_ret_1m"].isna()
    FINAL.mkdir(parents=True, exist_ok=True)
    table[~sans_cible].to_parquet(MEGE_BRUT)
    table[sans_cible].to_parquet(A_PREDIRE)
    print(f"mege2026_brut : {(~sans_cible).sum()} lignes x {table.shape[1]} colonnes | "
          f"a_predire : {sans_cible.sum()} lignes ({table.loc[sans_cible, 'date'].dt.strftime('%Y-%m').unique().tolist()})")
    return table


if __name__ == "__main__":
    construire()
