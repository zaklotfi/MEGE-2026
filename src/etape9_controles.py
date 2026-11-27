"""Étape 9 · Contrôles et livraison (Zakaria) : vérifie mege2026_brut et écrit sa version CSV.

    python -m src.etape9_controles

Contrôles de structure (schéma, étape 9) : aucun doublon date + ticker, dates en fin de mois, nombre de mois
attendu par actif, types corrects (float, cibles 0/1), chaque colonne décrite dans le dictionnaire.
Affiche aussi 3 lignes à comparer à la main avec les sources, et le taux de vides par colonne.
"""
import re

import numpy as np
import pandas as pd

from src.config import CIBLES, MEGE_BRUT, MEGE_BRUT_CSV, RACINE

DICTIONNAIRE = RACINE / "docs" / "dictionnaire_variables.md"
BINAIRES = ["y_bat_marche", "y_vol_haute", "janvier", "election_3m"]


def colonnes_du_dictionnaire() -> set:
    texte = DICTIONNAIRE.read_text(encoding="utf-8")
    noms = set(re.findall(r"`([a-z][a-z0-9_]*)`", texte))
    return noms


def controler(b: pd.DataFrame) -> list:
    erreurs = []
    if b.duplicated(["date", "ticker"]).any():
        erreurs.append("doublons date + ticker")
    if not (b["date"] == b["date"] + pd.offsets.MonthEnd(0)).all():
        erreurs.append("dates hors fin de mois")
    attendu = len(pd.date_range(b["date"].min(), b["date"].max(), freq="ME"))
    courts = b.groupby("ticker").size().loc[lambda s: s != attendu]
    if len(courts):
        erreurs.append(f"actifs sans tous les mois ({attendu} attendus) : {courts.to_dict()}")
    for c in BINAIRES:
        if c in b and not b[c].dropna().isin([0, 1]).all():
            erreurs.append(f"{c} n'est pas 0/1")
    textes = {"ticker", "nom", "type", "pays", "zone", "region", "secteur"}
    non_num = [c for c in b.columns if c not in textes | {"date"} and not pd.api.types.is_numeric_dtype(b[c])]
    if non_num:
        erreurs.append(f"colonnes non numériques : {non_num}")
    manquantes = [c for c in CIBLES if c not in b]
    if manquantes:
        erreurs.append(f"cibles absentes : {manquantes}")
    hors_dico = sorted(c for c in b.columns if c not in colonnes_du_dictionnaire() and not c.startswith("rang_"))
    if hors_dico:
        erreurs.append(f"colonnes absentes du dictionnaire : {hors_dico}")
    return erreurs


def main():
    b = pd.read_parquet(MEGE_BRUT)
    print(f"mege2026_brut : {b.shape[0]} lignes x {b.shape[1]} colonnes | {b['ticker'].nunique()} actifs "
          f"({b.groupby('type')['ticker'].nunique().to_dict()}) | {b['date'].min():%Y-%m} -> {b['date'].max():%Y-%m}")
    erreurs = controler(b)
    print("Contrôles de structure :", "OK" if not erreurs else "")
    for e in erreurs:
        print("  ERREUR", e)

    vides = b.drop(columns=["date", "ticker"]).isna().groupby(b["type"]).mean().T.round(2)
    print("\nVides par colonne et par type (au-dessus de 20 %) :")
    print(vides[(vides > 0.2).any(axis=1)].to_string())

    print("\n3 lignes à vérifier à la main contre les sources (Yahoo Finance, FRED) :")
    # dates du train ou de l'embargo seulement : aucune cible y_* 2023+ n'est affichée avant le test final
    for t, d in [("EWZ", "2020-03-31"), ("AAPL", "2022-06-30"), ("TSM", "2021-12-31")]:
        r = b[(b["ticker"] == t) & (b["date"] == d)]
        if len(r):
            r = r.iloc[0]
            print(f"  {t} {d} : prix={r['prix']:.2f} $, ret_1m={r['ret_1m']:+.3f}, vix={r['vix']:.2f}, "
                  f"y_ret_1m={r['y_ret_1m']:+.3f}")

    b.to_csv(MEGE_BRUT_CSV, index=False)
    print(f"\nVersion CSV écrite : {MEGE_BRUT_CSV.relative_to(RACINE)}")
    if erreurs:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
