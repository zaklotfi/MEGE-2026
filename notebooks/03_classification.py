# %% [markdown]
# # 03 · Classification (Mohamed) : y_bat_marche et y_vol_haute
# Premier résultat (vendredi) : validation temporelle sur le **train 2016-2021** seulement.
# Le test 2023+ est utilisé une seule fois, samedi soir.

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

# %%
plis.to_csv(RACINE / "docs" / "classification_cv.csv", index=False)
imps.to_csv(RACINE / "docs" / "variables_cles_classification.csv", index=False)
