"""Nettoyage, découpage, Pipeline et classification sur le faux dataset (appelé par test_chaine.sh)."""
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from src.classification import validation_croisee
from src.config import MEGE_BRUT
from src.preprocessing import applicabilite, charger, nettoyer, preparer, splits_temporels

brut = charger(MEGE_BRUT)
propre = nettoyer(brut)
appl = applicabilite(propre)
assert "pib_croissance" in appl["etf_pays"] and "pib_croissance" not in appl["entreprise"], "macro pays mal traitée"
assert "trends" in appl["entreprise"] and "trends" not in appl["etf_pays"]
for niveau in ("prix", "prix_brut", "dividende", "volume"):
    assert all(niveau not in v for v in appl.values()), f"niveau brut {niveau} utilisé comme variable"
print("applicabilité OK :", {k: len(v) for k, v in appl.items()})

d = preparer(propre, "y_bat_marche", "entreprise")
assert not any(c in d.num_cols for c in ("pib_croissance", "inflation")), "macro dans le modèle des entreprises"
assert not any(c.startswith("y_") for c in d.num_cols + d.cat_cols), "une cible sert de variable explicative"
assert d.train["date"].max() <= pd.Timestamp("2021-12-31") and d._test["date"].min() >= pd.Timestamp("2023-01-31")
assert not d.train["date"].between("2022-01-01", "2022-12-31").any(), "embargo 2022 violé"
dd = preparer(propre, "y_ret_12m", "commun")
for tr, va in splits_temporels(dd.train["date"], 5, 12):
    assert dd.train["date"].iloc[tr].max() + pd.DateOffset(months=12) <= dd.train["date"].iloc[va].min() + pd.DateOffset(days=1)
print("anti-fuite OK : embargo, splits temporels, aucune cible en entrée")

plis, _, _ = validation_croisee(preparer(propre, "y_bat_marche", "commun"))
print("AUC moyens (bruit attendu ~0,5) :", plis.groupby("modele")["auc"].mean().round(3).to_dict())

# signal injecté : le pipeline doit le retrouver
p2 = propre.copy()
sc = p2["ret_3m"].fillna(0) + np.random.default_rng(1).normal(0, 0.05, len(p2))
p2["y_bat_marche"] = (sc > sc.median()).astype(float).where(p2["y_bat_marche"].notna())
plis, _, _ = validation_croisee(preparer(p2, "y_bat_marche", "commun"))
auc = plis.groupby("modele")["auc"].mean()
assert auc["logistique"] > 0.8, f"le pipeline ne retrouve pas un signal injecté : {auc.to_dict()}"
print("signal injecté retrouvé :", auc.round(3).to_dict())
