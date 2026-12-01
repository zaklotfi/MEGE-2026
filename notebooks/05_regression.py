# %% [markdown]
# # 05 · Régression (Abdellah) : y_ret_1m et y_vol_1m
# Entrée : `mege2026_propre.parquet` (sortie du notebook 01 de Mohamed). Validation temporelle sur le
# **train 2016-2021 seulement** (fenêtre extensible, gap = horizon de la cible) ; le test 2023+ n'est
# pas touché ici. Modèles : moyenne (naïf), persistance, HAR (volatilité), ridge, arbre, forêt, dans le Pipeline commun.
# Le niveau brut `trends` est retiré des modèles (`NIVEAUX_BRUTS`, src/preprocessing.py) : note 0-100 relative
# au pic de 2016-2026, donc une fuite du futur ; sa variation `trends_var_3m` reste.
# Résultats : `docs/ridge_alpha.csv`, `docs/regression_cv.csv`, `docs/variables_cles_regression.csv`,
# `docs/regression_presse.csv`, `docs/regression_par_regime.csv`, `docs/figures/reel_predit_*.png`.

# %%
# Cellule de démarrage : on travaille depuis la racine du projet (Jupyter, Colab ou VS Code)
import os, sys
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, os.getcwd())

# %%
import warnings
import pandas as pd
from src.config import FINAL, RACINE
# Les premiers plis (2016) n'ont pas encore de GDELT (début 2017) : l'imputeur les ignore, c'est attendu.
warnings.filterwarnings("ignore", message="Skipping features without any observed values")
from src.preprocessing import preparer
from src.regression import (ALPHA_RIDGE, CIBLES_REG, classement_risque, coefficients_har, comparaison_presse,
                            effet_niveaux, graphe_reel_predit, importance_variables, plis_gagnes, r2_par_regime,
                            recherche_alpha, resume, test_diebold_mariano, validation_croisee)

propre = pd.read_parquet(FINAL / "mege2026_propre.parquet")
FIG = RACINE / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
MODES = ("commun", "etf_pays", "entreprise")
pd.set_option("display.width", 200)
print("trends dans le mode entreprise :", [c for c in preparer(propre, "y_vol_1m", "entreprise").num_cols if "trends" in c])

# %% [markdown]
# ## Réglage du Ridge : le frein `alpha` (validation temporelle sur le train seulement)
# Plus alpha est grand, plus les poids sont tirés vers zéro (chaque poids est « tenu en laisse »). Trop peu de frein :
# le Ridge croit à des liens dus au hasard (sur-apprentissage) ; trop de frein : il prédit presque la moyenne.

# %%
grille = pd.concat([recherche_alpha(preparer(propre, c, m)) for c in CIBLES_REG for m in MODES])
grille.to_csv(RACINE / "docs" / "ridge_alpha.csv", index=False)
print(grille.groupby(["cible", "mode", "alpha"])["r2"].mean().unstack("alpha").round(3))
print("\nAlpha retenu (ALPHA_RIDGE) :", ALPHA_RIDGE)

# %% [markdown]
# Lecture : pour la volatilité, le meilleur frein est **1 000** dans les 3 modes. Pour le rendement, plus on freine,
# mieux c'est : le Ridge finit par prédire presque la moyenne, ce qui confirme qu'il n'y a rien à apprendre sur le
# rendement. Limite : alpha est choisi sur les mêmes plis que l'évaluation, le score du Ridge est donc un peu optimiste.

# %% [markdown]
# ## Validation temporelle, trois modes : ETF seuls, entreprises seules, variables communes

# %%
plis, imps, sorties = [], [], {}
for cible in CIBLES_REG:
    for mode in MODES:
        d = preparer(propre, cible, mode)
        p, oof, y = validation_croisee(d)
        plis.append(p)
        sorties[(cible, mode)] = (d, oof, y)
        graphe_reel_predit(oof, y, f"{cible} · {mode}", FIG / f"reel_predit_{cible}_{mode}.png")
        imps.append(importance_variables(d))
plis = pd.concat(plis)
res = resume(plis)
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

# %% [markdown]
# ## Ce qu'apporte la presse (FinBERT, GDELT) : mêmes modèles avec puis sans ces variables
# Le mode « commun » n'a aucune variable de presse (elles ne s'appliquent qu'à un seul type) : il n'apparaît pas.

# %%
presse = pd.concat([comparaison_presse(preparer(propre, c, m)) for c in CIBLES_REG for m in ("etf_pays", "entreprise")])
tab = presse.pivot_table(index=["cible", "mode", "modele"], columns="presse", values=["rmse", "r2"])
tab[("r2", "gain")] = tab[("r2", "avec")] - tab[("r2", "sans")]
print(tab.round(4))

# %% [markdown]
# ## Régression par régime de marché (calme, reprise, crise)
# Régimes trouvés par K-means (`data/final/regimes.parquet`). On reprend les prédictions hors échantillon de la
# validation temporelle ci-dessus et on calcule le R² séparément dans chaque régime : rien n'est réentraîné.

# %%
regimes = pd.read_parquet(FINAL / "regimes.parquet")["regime"]
par_reg = pd.concat([r2_par_regime(d, oof, y, regimes) for d, oof, y in sorties.values()])
par_reg.to_csv(RACINE / "docs" / "regression_par_regime.csv", index=False)
print(par_reg.pivot_table(index=["cible", "mode", "modele"], columns="regime", values="r2").round(3)[["calme", "reprise", "crise"]])

# %% [markdown]
# Lecture : tous les modèles prévoient beaucoup moins bien la volatilité en **crise** (R² entre 0,03 et 0,16)
# qu'en période calme ou de reprise (≈ 0,3 à 0,5, mode commun et entreprises). En crise, la volatilité fait des
# sauts que le passé n'annonce pas. HAR est le meilleur en période calme et en reprise (0,41 et 0,45 en mode commun) ;
# en crise, c'est le Ridge bien freiné qui résiste le mieux (0,14 commun, 0,16 entreprises), mais tous restent faibles.
# Pour les ETF, la reprise est mal prévue (R² très négatifs pour l'arbre et la forêt, à peine au-dessus de 0 pour le
# Ridge et le HAR) : peu de mois de reprise dans le train.
# Pour le rendement, rien ne bat la moyenne dans aucun des trois régimes : le gain ne se prévoit dans aucune météo.
# Pour l'oral : « nos modèles sont surtout utiles quand ça va bien ; en crise, il faut se fier au régime lui-même
# (alerte) plutôt qu'à la prévision chiffrée ».

# %% [markdown]
# ## HAR bat-il VRAIMENT la forêt ? (test de Diebold-Mariano, train seulement)
# Écart-type des R² entre plis très grand (±0,2) : on teste si l'écart HAR / forêt dépasse le hasard. Chaque mois,
# on compare les erreurs au carré des deux modèles (moyenne sur les actifs) ; p < 0,05 = écart significatif.

# %%
dm = pd.DataFrame([test_diebold_mariano(*sorties[("y_vol_1m", m)], a="har", b=b)
                   for m in MODES for b in ("foret", "ridge")])
dm = dm.merge(pd.concat([plis_gagnes(plis, "har", b) for b in ("foret", "ridge")]), on=["cible", "mode", "a", "b"])
dm.to_csv(RACINE / "docs" / "tests_significativite.csv", index=False)
print(dm[["mode", "a", "b", "plis_har_gagne", "plis", "part_mois_a_gagne", "stat_dm", "p_valeur"]].round(3).to_string(index=False))

# %% [markdown]
# Lecture : HAR fait mieux que la forêt dans **3 plis sur 5** et 58 à 70 % des mois, dans les trois modes ; face
# au Ridge freiné, il gagne 3 plis sur 5 et 57 à 65 % des mois. Mais aucun écart n'est **significatif**
# (p entre 0,21 et 0,90) : les mois de crise (2020) font varier les erreurs bien plus que l'écart entre modèles.
# Conclusion honnête pour l'oral : « un modèle de 3 lignes fait au moins aussi bien qu'une forêt de 300 arbres ; nos
# dizaines de variables n'apportent rien de démontrable au-delà de la volatilité passée ».

# %% [markdown]
# ## Où sera le risque ? Classer les placements entre eux, chaque mois
# Le VIX est le même pour tous les actifs un mois donné : il dit QUAND le marché sera agité, pas QUEL placement.
# Ici, chaque mois, on classe les actifs selon la volatilité prévue et on compare au classement réalisé
# (corrélation de rang de Spearman, 1 = classement parfait, 0 = hasard). « tiers_risque_juste » : part des
# placements annoncés dans le tiers le plus risqué qui y finissent vraiment (hasard = 0,33).

# %%
classement = pd.concat([classement_risque(*sorties[("y_vol_1m", m)]) for m in MODES])
classement.to_csv(RACINE / "docs" / "classement_risque.csv", index=False)
print(classement.round(3).to_string(index=False))

# %% [markdown]
# Lecture : c'est la réponse au « OÙ ». Chaque mois, le classement des placements par risque prévu ressemble
# fortement au classement réalisé : Spearman ≈ **0,72** (mode commun et entreprises, 0,63-0,66 pour les ETF), positif
# **presque tous les mois** (58 à 60 sur 60). Parmi les placements annoncés dans le tiers le plus risqué, environ
# **71 %** y finissent vraiment (70 à 73 % ; le hasard donnerait 33 %). Ridge, forêt et HAR font presque jeu égal (HAR
# légèrement devant, 0,74), un peu mieux que la simple persistance (0,66). Le modèle ne prévoit pas le gain, mais il sait **quels placements seront les plus agités**
# le mois suivant : de quoi répartir l'argent selon le risque (pondérer par l'inverse de la volatilité prévue).

# %% [markdown]
# ## Niveaux bruts du Brent, du dollar et du cuivre : retirés des modèles (décision d'équipe du 27/11)
# Comme le niveau de Google Trends, le prix du Brent et les niveaux du dollar et du cuivre dérivent dans le temps : un
# modèle peut s'en servir pour « reconnaître l'époque » plutôt que la situation. Mesure faite AVANT la décision avec
# `effet_niveaux` (Brent et dollar, résultats figés dans `docs/effet_niveaux_bruts.csv`) : sur la **volatilité**, les
# retirer ne coûtait rien et améliorait même un peu le R² (+0,002 à +0,007) ; sur le **rendement**, la forêt perdait
# jusqu'à 0,04 mais restait sous zéro dans les deux cas (le niveau l'aidait à reconnaître l'époque, pas à prévoir).
# Décision : `brent`, `dollar` et `cuivre` rejoignent `NIVEAUX_BRUTS` (src/preprocessing.py) ; leurs variations
# `_var_1m` / `_var_3m` restent. Tous les résultats de ce notebook sont donc calculés sans ces trois niveaux.

# %%
niveaux = pd.read_csv(RACINE / "docs" / "effet_niveaux_bruts.csv")  # mesure figée, faite avec les niveaux encore présents
tn = niveaux.pivot_table(index=["cible", "mode", "modele"], columns="niveaux", values="r2")
tn["ecart"] = tn["sans"] - tn["avec"]
print(tn.round(4))

# %%
plis.to_csv(RACINE / "docs" / "regression_cv.csv", index=False)
imps.to_csv(RACINE / "docs" / "variables_cles_regression.csv", index=False)
presse.to_csv(RACINE / "docs" / "regression_presse.csv", index=False)
