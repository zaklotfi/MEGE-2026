"""Démo « mélanger les mois » (rôle C · Zakaria) : pourquoi on valide dans le temps.

Même modèle (forêt de src/classification.py), même cible (y_vol_haute), mêmes variables (mode commun),
même TRAIN 2016-2021. Seule la façon de découper change :
  1. honnête  : validation temporelle (5 plis, on apprend sur le passé, on vérifie sur le mois d'après) ;
  2. triche   : KFold mélangé (5 plis au hasard) : un mois de 2020 sert à prédire 2019, et les actifs
                d'un même mois se retrouvent des deux côtés (le VIX du mois « souffle » la réponse) ;
  3. par cœur : le modèle noté sur les mois qu'il a appris (sur-apprentissage).
Le test 2023+ n'est jamais lu ici.

    python -m src.demo_melanger_mois
"""
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from src.classification import modeles
from src.config import FIN_TRAIN, FINAL, RACINE, RANDOM_STATE
from src.preprocessing import faire_pipeline, horizon_cible, preparer, splits_temporels

RES = RACINE / "docs" / "resultats"
CIBLE, MODE, MODELE = "y_vol_haute", "commun", "foret"


def auc_par_pli(d, splits, modele) -> pd.DataFrame:
    X, y = d.X_train.reset_index(drop=True), d.y_train.reset_index(drop=True)
    lignes = []
    for k, (tr, va) in enumerate(splits):
        pipe = faire_pipeline(modele, d.num_cols, d.cat_cols).fit(X.iloc[tr], y.iloc[tr])
        lignes.append({"pli": k,
                       "auc_validation": roc_auc_score(y.iloc[va], pipe.predict_proba(X.iloc[va])[:, 1]),
                       "auc_mois_appris": roc_auc_score(y.iloc[tr], pipe.predict_proba(X.iloc[tr])[:, 1])})
    return pd.DataFrame(lignes)


def demo(propre: pd.DataFrame) -> pd.DataFrame:
    d = preparer(propre, CIBLE, MODE)
    assert d.train["date"].max() <= pd.Timestamp(FIN_TRAIN), "la démo ne doit lire que le train"
    modele = modeles(d.y_train)[MODELE]
    temps = list(splits_temporels(d.train["date"], 5, gap_mois=horizon_cible(CIBLE)))
    hasard = list(KFold(5, shuffle=True, random_state=RANDOM_STATE).split(d.X_train))
    res = pd.concat([auc_par_pli(d, temps, modele).assign(decoupage="dans le temps (honnête)"),
                     auc_par_pli(d, hasard, modele).assign(decoupage="mois mélangés (triche)")])
    return res.assign(cible=CIBLE, mode=MODE, modele=MODELE)[
        ["cible", "mode", "modele", "decoupage", "pli", "auc_validation", "auc_mois_appris"]]


if __name__ == "__main__":
    res = demo(pd.read_parquet(FINAL / "mege2026_propre.parquet"))
    RES.mkdir(parents=True, exist_ok=True)
    res.round(4).to_csv(RES / "demo_melanger_mois.csv", index=False)
    moy = res.groupby("decoupage")[["auc_validation", "auc_mois_appris"]].mean()
    print(f"Démo « mélanger les mois » · {CIBLE}, {MODE}, {MODELE}, train 2016-2021")
    print(moy.round(3).to_string())
    print(f"→ en mélangeant les mois, l'AUC passe de {moy['auc_validation'].iloc[0]:.2f} à "
          f"{moy['auc_validation'].iloc[1]:.2f} : c'est de la triche, pas du talent.")
