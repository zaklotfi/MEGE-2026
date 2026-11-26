# %% [markdown]
# # 05 · Régression (Abdellah) : y_ret_1m et y_vol_1m
# Entrée : `mege2026_propre.parquet` (sortie du notebook 01 de Mohamed). Validation temporelle sur le
# **train 2016-2021 seulement** (fenêtre extensible, gap = horizon de la cible) ; le test 2023+ n'est
# pas touché ici. Modèles : moyenne (naïf), persistance, HAR (volatilité), ridge, arbre, forêt, dans le Pipeline commun.
# Résultats : `docs/regression_cv.csv`, `docs/variables_cles_regression.csv`, `docs/figures/reel_predit_*.png`.

# %%
import warnings
import pandas as pd
from src.config import FINAL, RACINE
# Les premiers plis (2016) n'ont pas encore de GDELT (début 2017) : l'imputeur les ignore, c'est attendu.
warnings.filterwarnings("ignore", message="Skipping features without any observed values")
from src.preprocessing import preparer
from src.regression import CIBLES_REG, coefficients_har, graphe_reel_predit, importance_variables, resume, validation_croisee

propre = pd.read_parquet(FINAL / "mege2026_propre.parquet")
FIG = RACINE / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Validation temporelle, trois modes : ETF seuls, entreprises seules, variables communes

# %%
plis, imps = [], []
for cible in CIBLES_REG:
    for mode in ("commun", "etf_pays", "entreprise"):
        d = preparer(propre, cible, mode)
        p, oof, y = validation_croisee(d)
        plis.append(p)
        graphe_reel_predit(oof, y, f"{cible} · {mode}", FIG / f"reel_predit_{cible}_{mode}.png")
        imps.append(importance_variables(d))
plis = pd.concat(plis)
res = resume(plis)
pd.set_option("display.width", 200)
print(res)

# %% [markdown]
# ## Meilleur modèle par cible et par mode (RMSE moyen) face aux références

# %%
moy = plis.groupby(["cible", "mode", "modele"])[["mae", "rmse", "r2"]].mean().reset_index()
for (c, m), g in moy.groupby(["cible", "mode"]):
    g = g.set_index("modele")
    best = g.drop(index=["naif", "persistance", "har"], errors="ignore")["rmse"].idxmin()
    print(f"{c:9s} {m:10s} meilleur = {best:6s} RMSE {g.loc[best, 'rmse']:.4f} (naïf {g.loc['naif', 'rmse']:.4f}, "
          f"persistance {g.loc['persistance', 'rmse']:.4f}) · MAE {g.loc[best, 'mae']:.4f} · R² {g.loc[best, 'r2']:+.3f}")

# %% [markdown]
# ## Variables clés (forêt et ridge)

# %%
imps = pd.concat(imps)
print(imps[imps["modele"] == "foret"].groupby(["cible", "mode"]).head(5).round(3).to_string(index=False))

# %% [markdown]
# ## HAR : le modèle simple de la finance face à nos modèles
# HAR (Corsi, 2009) prédit la volatilité du mois suivant avec 3 « horloges » : la volatilité du dernier mois, du dernier trimestre et la moyenne des 12 derniers mois. C'est la référence métier : la forêt doit faire au moins aussi bien.

# %%
har = moy[(moy["cible"] == "y_vol_1m") & moy["modele"].isin(["naif", "persistance", "ridge", "foret", "har"])]
print(har.pivot(index="mode", columns="modele", values="r2").round(3))
print("\nPoids du HAR (mode commun, tout le train) :")
print(coefficients_har(preparer(propre, "y_vol_1m", "commun")))

# %%
plis.to_csv(RACINE / "docs" / "regression_cv.csv", index=False)
imps.to_csv(RACINE / "docs" / "variables_cles_regression.csv", index=False)
