# %% [markdown]
# # 03 · Classification (Mohamed) : y_bat_marche et y_vol_haute
# Premier résultat (vendredi) : validation temporelle sur le **train 2016-2021** seulement.
# Le test 2023+ est utilisé une seule fois, samedi soir.

# %%
# Cellule de démarrage : on travaille depuis la racine du projet (Jupyter, Colab ou VS Code)
import os, sys
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, os.getcwd())

# %%
import pandas as pd
from src.config import FINAL, RACINE
from src.preprocessing import preparer
from src.classification import (CIBLES_CLASSIF, importance_variables, matrices_confusion,
                                resume, validation_croisee)

propre = pd.read_parquet(FINAL / "mege2026_propre.parquet")
FIG = RACINE / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Validation temporelle, trois modes : ETF seuls, entreprises seules, variables communes

# %%
plis, imps = [], []
for cible in CIBLES_CLASSIF:
    for mode in ("commun", "etf_pays", "entreprise"):
        d = preparer(propre, cible, mode)
        p, oof, y = validation_croisee(d)
        plis.append(p)
        matrices_confusion(oof, y, f"{cible} · {mode}", FIG / f"confusion_{cible}_{mode}.png")
        imps.append(importance_variables(d))
plis = pd.concat(plis)
resume(plis)

# %% [markdown]
# ## Les modèles battent-ils une règle en une ligne ?
# Référence « persistance » (rien à apprendre) : pour `y_vol_haute`, « le risque est déjà au-dessus de son habitude ce mois-ci » ; pour `y_bat_marche`, « il a battu son marché ce mois-ci ».

# %%
auc = plis.groupby(["cible", "mode", "modele"])["auc"].mean().unstack("modele").round(3)
auc[["naif", "persistance", "arbre", "foret", "logistique"]]

# %% [markdown]
# ## Variables clés (forêt et régression logistique)

# %%
imps = pd.concat(imps)
cles = imps[imps["modele"] == "foret"].groupby(["cible", "mode"]).head(5)
cles

# %% [markdown]
# ## Les modèles marchent-ils mieux en période calme, de reprise ou de crise ?
# Mêmes prédictions hors échantillon (validation temporelle), AUC calculée séparément dans chaque régime de marché
# (calme / reprise / crise, trouvés par K-means dans le notebook 04).

# %%
from src.classification import auc_par_regime
regimes = pd.read_parquet(FINAL / "regimes.parquet")["regime"]
par_reg = []
for cible in CIBLES_CLASSIF:
    for mode in ("commun", "etf_pays", "entreprise"):
        d = preparer(propre, cible, mode)
        _, oof, y = validation_croisee(d)
        par_reg.append(auc_par_regime(d, oof, y, regimes))
par_reg = pd.concat(par_reg)
par_reg.to_csv(RACINE / "docs" / "classification_par_regime.csv", index=False)
par_reg.pivot_table(index=["cible", "mode", "modele"], columns="regime", values="auc").round(3)[["calme", "reprise", "crise"]]

# %% [markdown]
# Lecture : la forêt est utile surtout en période de **REPRISE** (AUC 0,70 en mode commun) et inutile en période
# **calme** (0,45, moins bien que le hasard) ; en crise, elle est faible (0,56). La logistique suit le même schéma
# (0,47 calme, 0,63 reprise, 0,54 crise).
# La règle « risque déjà haut » (persistance) reste la meilleure partout (0,65 à 0,73 en mode commun, jusqu'à 0,76
# pour les entreprises en reprise). Pour `y_bat_marche`, tout reste autour de 0,50 dans les trois régimes (0,44 à
# 0,54) : le sens ne se prévoit dans aucune météo.
# Pour l'oral : « le régime change la qualité de nos modèles, mais pas la conclusion ».
# Note : chiffres calculés sans les niveaux bruts du Brent, du dollar et du cuivre (retirés le 27/11). Depuis le
# 27/11 (lot A), le seuil de la persistance est la médiane de vol_1m calculée sur tout l'historique depuis 2015 (le
# même que la cible) et la règle n'est notée que sur les mois de validation, comme les modèles : 0,650 / 0,721 / 0,726
# (calme / reprise / crise, mode commun) au lieu de 0,645 / 0,737 / 0,716.

# %%
plis.to_csv(RACINE / "docs" / "classification_cv.csv", index=False)
imps.to_csv(RACINE / "docs" / "variables_cles_classification.csv", index=False)
