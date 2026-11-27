"""Nettoyage, découpage, Pipeline et classification sur le faux dataset (appelé par test_chaine.sh)."""
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from src.classification import score_persistance, validation_croisee
from src.config import MEGE_BRUT
from src.preprocessing import NIVEAUX_BRUTS, applicabilite, charger, nettoyer, preparer, splits_temporels
from src.regression import horloges_har

brut = charger(MEGE_BRUT)
propre = nettoyer(brut)
appl = applicabilite(propre)
assert "pib_croissance" in appl["etf_pays"] and "pib_croissance" not in appl["entreprise"], "macro pays mal traitée"
# trends (note 0-100 relative au pic de 2016-2026) est un niveau brut exclu (NIVEAUX_BRUTS) : il ne doit être dans aucun mode
assert all("trends" not in v for v in appl.values()), "le niveau brut trends est utilisé comme variable"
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

# aucune cible ni aucun niveau brut dans les variables d'entrée, quel que soit le mode
for mode in ("commun", "etf_pays", "entreprise"):
    dm = preparer(propre, "y_vol_haute", mode)
    entrees = dm.num_cols + dm.cat_cols
    assert not [c for c in entrees if c.startswith("y_")], f"cible en entrée ({mode})"
    interdits = [c for c in entrees if c in NIVEAUX_BRUTS or c.removeprefix("manque_") in NIVEAUX_BRUTS]
    assert not interdits, f"niveaux bruts en entrée ({mode}) : {interdits}"
print("entrées OK : ni y_* ni NIVEAUX_BRUTS dans les trois modes")

# références calculées sur tout l'historique (depuis 2015), puis découpées : aucun vide sur le train (dès 2016,
# donc a fortiori après 2017) ni sur le test, alors qu'un calcul sur le seul morceau reçu laisserait 11 mois vides
dp = preparer(propre, "y_vol_haute", "commun")
for nom, t in (("train", dp.train), ("test", dp._test)):   # faux dataset : on ne regarde que les X du test
    s_pers, _ = score_persistance(dp, frame=t)
    assert s_pers.notna().all(), f"{s_pers.isna().sum()} scores de persistance vides ({nom})"
dv = preparer(propre, "y_vol_1m", "commun")
for nom, t in (("train", dv.train), ("test", dv._test)):
    assert horloges_har(t).notna().all().all(), f"horloges HAR vides ({nom})"
print("références OK : persistance et HAR sans vide sur le train (2016-2021) ni sur le test")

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
