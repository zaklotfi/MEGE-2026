# %% [markdown]
# # 06 · Détection d'anomalies (Mohamed) : forêt d'isolement
# Question : quelles lignes (un actif, un mois) sont les plus « bizarres », sans rien dire à l'ordinateur ?
# Apprise sur le train 2016-2021 seulement (imputation, échelle et forêt), puis appliquée à toutes les lignes.
# On demande le 1 % de lignes les plus isolées. Résultats : `docs/resultats/anomalies.csv`, `docs/figures/anomalies.png`.

# %%
# Cellule de démarrage : on travaille depuis la racine du projet (Jupyter, Colab ou VS Code)
import os, sys
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, os.getcwd())

# %%
import warnings; warnings.filterwarnings("ignore")
import pandas as pd
from IPython.display import Image, display
import src.anomalies as an

res = an.lancer()

# %% [markdown]
# Les 10 lignes les plus bizarres

# %%
res.head(10)[["date", "nom", "type", "ret_1m", "vol_1m", "drawdown_6m", "vix", "score"]].round(3)

# %% [markdown]
# Les mois qui ont le plus d'anomalies, et la figure

# %%
print(an.par_mois(res))
display(Image(an.FIG / "anomalies.png"))

# %% [markdown]
# ## Lecture
# - Sur les **29** lignes les plus isolées, **25 tombent en mars 2020** : sans connaître aucune date, la forêt
#   d'isolement a retrouvé le krach du Covid.
# - Les plus extrêmes sont des actifs brésiliens ou très liés au pétrole (**Embraer, Petrobras, Itaú**) : chute de
#   36 à 55 % dans le mois et volatilité de 125 à 219 %.
# - Les autres anomalies (mars 2016, août 2018, avril et mai 2020) sont des cas isolés : un actif seul, un mois donné.
# - Utilité : un système d'alerte. Une ligne signalée comme anomalie = « situation jamais vue », où les modèles
#   appris sur des mois normaux sont moins fiables.
# - Limite : on a fixé 1 % nous-mêmes (choix arbitraire) ; avec 2 %, on trouverait plus de mois.
