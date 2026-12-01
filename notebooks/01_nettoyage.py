# %% [markdown]
# # 01 · Nettoyage (Mohamed)
# Entrée : `mege2026_brut.parquet` (non nettoyé). Sortie : `mege2026_propre.parquet`.
# Règles : colonnes > 40 % vides (par type d'actif, sur le train) retirées, `manque_*`,
# `ffill(limit=2)` par ticker, jamais de `bfill`. Aucune médiane ici : elle est dans le Pipeline.

# %%
# Cellule de démarrage : on travaille depuis la racine du projet (Jupyter, Colab ou VS Code)
import os, sys
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, os.getcwd())

# %%
import pandas as pd
from src.config import FINAL, MEGE_BRUT
from src.preprocessing import applicabilite, charger, nettoyer, rapport_vides

brut = charger(MEGE_BRUT)
print(brut.shape, brut["ticker"].nunique(), "actifs")

# %% [markdown]
# ## Vides avant nettoyage

# %%
rv = rapport_vides(brut)
print(rv["par_colonne"].head(15))
print(brut.groupby("type")[[c for c in brut.columns if brut[c].dtype.kind == "f"]].apply(lambda g: g.isna().mean()).T
      .query("etf_pays > 0.4 or entreprise > 0.4").round(2))

# %% [markdown]
# ## Applicabilité des variables par type d'actif
# Une colonne vide à 100 % pour un type (PIB pour les entreprises) *ne s'applique pas* : elle n'est pas remplie.

# %%
appl = applicabilite(brut[brut["type"].isin(["etf_pays", "entreprise"])])
for k, v in appl.items():
    print(f"{k:11s}: {len(v)} variables")
print("seulement ETF  :", sorted(set(appl["etf_pays"]) - set(appl["entreprise"])))
print("seulement firme:", sorted(set(appl["entreprise"]) - set(appl["etf_pays"])))

# %% [markdown]
# ## Nettoyage et sauvegarde

# %%
propre = nettoyer(brut)
propre.to_parquet(FINAL / "mege2026_propre.parquet")
print(propre.shape, "·", [c for c in propre.columns if c.startswith("manque_")])
