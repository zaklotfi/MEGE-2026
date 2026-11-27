"""Classification (rôle A · Mohamed) : y_bat_marche et y_vol_haute.

Premier résultat du vendredi : validation temporelle sur le TRAIN uniquement (le test n'est
utilisé qu'une fois, samedi soir). Référence naïve, arbre, forêt, régression logistique.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE
from src.preprocessing import Donnees, aligner, faire_pipeline, historique_marche, horizon_cible, splits_temporels

CIBLES_CLASSIF = ["y_bat_marche", "y_vol_haute"]


def modeles(y):
    poids = "balanced" if min(y.mean(), 1 - y.mean()) < 0.45 else None  # class_weight si besoin
    return {
        "naif": DummyClassifier(strategy="prior"),
        "arbre": DecisionTreeClassifier(max_depth=5, min_samples_leaf=50, class_weight=poids, random_state=RANDOM_STATE),
        "foret": RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=30, class_weight=poids,
                                        n_jobs=-1, random_state=RANDOM_STATE),
        "logistique": LogisticRegression(C=1.0, max_iter=2000, class_weight=poids, random_state=RANDOM_STATE),
    }


def validation_croisee(d: Donnees, n_splits=5):
    """Prédictions hors échantillon (out-of-fold) sur le train, par modèle."""
    X, y = d.X_train.reset_index(drop=True), d.y_train.reset_index(drop=True)
    splits = list(splits_temporels(d.train["date"], n_splits, gap_mois=horizon_cible(d.cible)))
    lignes, oof = [], {}
    for nom, m in modeles(y).items():
        proba = pd.Series(np.nan, index=X.index)
        for k, (tr, va) in enumerate(splits):
            pipe = faire_pipeline(m, d.num_cols, d.cat_cols).fit(X.iloc[tr], y.iloc[tr])
            p = pipe.predict_proba(X.iloc[va])[:, 1]
            proba.iloc[va] = p
            lignes.append({"cible": d.cible, "mode": d.mode, "modele": nom, "pli": k,
                           "auc": roc_auc_score(y.iloc[va], p), "f1": f1_score(y.iloc[va], p > 0.5, zero_division=0)})
        oof[nom] = proba
    # Règle de persistance (rien à apprendre) : « ce qui se passe ce mois-ci continue le mois suivant ».
    score, seuil = score_persistance(d)
    score = score.reset_index(drop=True)
    for k, (tr, va) in enumerate(splits):
        s = score.iloc[va].fillna(seuil)  # valeur inconnue = la règle ne dit rien (au seuil)
        lignes.append({"cible": d.cible, "mode": d.mode, "modele": "persistance", "pli": k,
                       "auc": roc_auc_score(y.iloc[va], s), "f1": f1_score(y.iloc[va], s > seuil, zero_division=0)})
    # comme les modèles : la règle n'est notée que sur les mois de validation (le score existe dès 2016 depuis qu'il
    # est calculé sur tout l'historique ; sans ce masque, auc_par_regime la noterait aussi sur le 1er bloc de 2016)
    valide = np.zeros(len(score), dtype=bool)
    for _, va in splits:
        valide[va] = True
    oof["persistance"] = score.where(valide)
    return pd.DataFrame(lignes), oof, y


def score_persistance(d: Donnees, frame=None, historique=None):
    """Référence en une ligne, pour vérifier que les modèles font mieux qu'une règle simple.
    - y_vol_haute : « risque déjà haut » = vol_1m de ce mois / médiane expanding de vol_1m de l'actif, calculée
      sur TOUT l'historique de l'étape 3 (depuis 2015), exactement le seuil de la cible (etape8_cibles), connu en M ;
      au-dessus de 1 → on prédit « volatilité haute ». Ce sont des variables (aucune cible lue) : le seuil est
      donc le même sur le train et sur le test, sans repartir de zéro au début de chaque période.
    - y_bat_marche : « il a battu son marché ce mois-ci » = ret_vs_ref_1m ; au-dessus de 0 → « bat le marché ».
    frame : lignes à noter (d.train par défaut) ; historique : historique_marche() par défaut."""
    t = d.train if frame is None else frame
    if d.cible == "y_vol_haute":
        h = historique_marche() if historique is None else historique.sort_values(["ticker", "date"]).copy()
        h["seuil_vol"] = h.groupby("ticker")["vol_1m"].transform(lambda s: s.expanding(min_periods=12).median())
        return t["vol_1m"] / aligner(t, h, "seuil_vol"), 1.0
    return t["ret_vs_ref_1m"], 0.0


def resume(plis: pd.DataFrame) -> pd.DataFrame:
    return (plis.groupby(["cible", "mode", "modele"])[["auc", "f1"]].agg(["mean", "std"]).round(3))


def matrices_confusion(oof, y, titre, chemin):
    ok = oof["foret"].notna()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, nom in zip(axes, ["arbre", "foret", "logistique"]):
        ConfusionMatrixDisplay(confusion_matrix(y[ok], oof[nom][ok] > 0.5, normalize="true"),
                               display_labels=["0", "1"]).plot(ax=ax, colorbar=False, values_format=".2f")
        ax.set_title(nom)
    fig.suptitle(titre)
    fig.tight_layout()
    fig.savefig(chemin, dpi=130)
    plt.close(fig)


def importance_variables(d: Donnees, top=15) -> pd.DataFrame:
    """Importance (forêt, entraînée sur tout le train) et coefficients (logistique)."""
    X, y = d.X_train, d.y_train
    out = []
    for nom, cle in (("foret", "feature_importances_"), ("logistique", "coef_")):
        m = modeles(y)[nom]
        pipe = faire_pipeline(m, d.num_cols, d.cat_cols).fit(X, y)
        noms = pipe.named_steps["prep"].get_feature_names_out()
        v = getattr(pipe.named_steps["modele"], cle)
        v = np.abs(np.ravel(v)) if nom == "logistique" else v
        out.append(pd.DataFrame({"variable": noms, "importance": v, "modele": nom, "cible": d.cible, "mode": d.mode}))
    imp = pd.concat(out)
    imp["variable"] = imp["variable"].str.replace(r"^(num|cat)__", "", regex=True)
    return imp.sort_values(["modele", "importance"], ascending=[True, False]).groupby("modele").head(top)


def auc_par_regime(d, oof, y, regimes):
    """AUC de chaque modèle, calculée séparément dans chaque régime de marché (calme, reprise, crise).
    oof et y viennent de validation_croisee(d) : prédictions hors échantillon sur le train."""
    regime = d.train["date"].reset_index(drop=True).map(regimes)
    lignes = []
    for nom, p in oof.items():
        for r in ["calme", "reprise", "crise"]:
            m = (regime == r) & p.notna()
            if y[m].nunique() == 2:  # il faut des 0 et des 1 pour calculer une AUC
                lignes.append({"cible": d.cible, "mode": d.mode, "modele": nom, "regime": r,
                               "lignes": int(m.sum()), "auc": roc_auc_score(y[m], p[m])})
    return pd.DataFrame(lignes)
