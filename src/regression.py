"""Régression (rôle B · Abdellah) : y_ret_1m (rendement du mois suivant) et y_vol_1m (volatilité du mois suivant).

Même cadre que la classification de Mohamed (src/classification.py) : Pipeline de src/preprocessing
(imputation, winsorisation, standardisation apprises sur le train), validation temporelle sur le
TRAIN 2016-2021 uniquement (fenêtre extensible, gap = horizon de la cible). Le test 2023+ n'est pas
touché ici : il sert une seule fois, à la fin.

Références naïves :
- « naif » : moyenne du train (prédit toujours la même valeur) ;
- « persistance » : la valeur du mois courant (vol_1m pour y_vol_1m, ret_1m pour y_ret_1m).
Un modèle n'est utile que s'il bat ces deux références.
Référence « métier » pour y_vol_1m : le modèle HAR (Corsi, 2009), une régression linéaire sur 3 horloges
de volatilité passée (mois, trimestre, année) : le modèle simple que la finance utilise pour le risque.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor

from src.config import RANDOM_STATE
from src.preprocessing import Donnees, faire_pipeline, horizon_cible, splits_temporels

CIBLES_REG = ["y_ret_1m", "y_vol_1m"]
PERSISTANCE = {"y_ret_1m": "ret_1m", "y_vol_1m": "vol_1m"}  # y_vol_1m = vol_1m du mois M+1 (dictionnaire)


def modeles():
    return {
        "naif": DummyRegressor(strategy="mean"),
        "ridge": Ridge(alpha=10.0),
        "arbre": DecisionTreeRegressor(max_depth=5, min_samples_leaf=50, random_state=RANDOM_STATE),
        "foret": RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=30,
                                       n_jobs=-1, random_state=RANDOM_STATE),
    }


def _scores(y, p) -> dict:
    return {"mae": mean_absolute_error(y, p), "rmse": float(np.sqrt(mean_squared_error(y, p))), "r2": r2_score(y, p)}


def validation_croisee(d: Donnees, n_splits=5):
    """Prédictions hors échantillon (out-of-fold) sur le train, par modèle, + référence de persistance."""
    X, y = d.X_train.reset_index(drop=True), d.y_train.reset_index(drop=True)
    courant = d.train[PERSISTANCE[d.cible]].reset_index(drop=True)
    splits = list(splits_temporels(d.train["date"], n_splits, gap_mois=horizon_cible(d.cible)))
    lignes, oof = [], {}
    for nom, m in modeles().items():
        pred = pd.Series(np.nan, index=X.index)
        for k, (tr, va) in enumerate(splits):
            pipe = faire_pipeline(m, d.num_cols, d.cat_cols).fit(X.iloc[tr], y.iloc[tr])
            pred.iloc[va] = pipe.predict(X.iloc[va])
            lignes.append({"cible": d.cible, "mode": d.mode, "modele": nom, "pli": k, **_scores(y.iloc[va], pred.iloc[va])})
        oof[nom] = pred
    for k, (tr, va) in enumerate(splits):  # persistance : rien à apprendre (une valeur vide prend la moyenne du train)
        p = courant.iloc[va].fillna(y.iloc[tr].mean())
        lignes.append({"cible": d.cible, "mode": d.mode, "modele": "persistance", "pli": k, **_scores(y.iloc[va], p)})
    if d.cible == "y_vol_1m":  # HAR : seulement pour la volatilité
        H = horloges_har(d.train).reset_index(drop=True)
        pred = pd.Series(np.nan, index=X.index)
        for k, (tr, va) in enumerate(splits):
            med = H.iloc[tr].median()  # vides remplis par la médiane du train du pli (pas de fuite)
            m = LinearRegression().fit(H.iloc[tr].fillna(med), y.iloc[tr])
            pred.iloc[va] = m.predict(H.iloc[va].fillna(med))
            lignes.append({"cible": d.cible, "mode": d.mode, "modele": "har", "pli": k, **_scores(y.iloc[va], pred.iloc[va])})
        oof["har"] = pred
    return pd.DataFrame(lignes), oof, y


def horloges_har(train: pd.DataFrame) -> pd.DataFrame:
    """Les 3 « horloges » du modèle HAR (Corsi, 2009), version mensuelle : la volatilité du dernier mois (vol_1m),
    du dernier trimestre (vol_3m) et la moyenne des vol_1m des 12 derniers mois de l'actif (connue en M, pas de fuite).
    Le HAR d'origine utilise jour / semaine / mois ; nos données étant mensuelles, on décale d'un cran."""
    t = train[["date", "ticker", "vol_1m", "vol_3m"]].copy()
    ordre = t.sort_values(["ticker", "date"])
    t["vol_12m_moy"] = ordre.groupby("ticker")["vol_1m"].transform(lambda s: s.rolling(12, min_periods=6).mean())
    return t[["vol_1m", "vol_3m", "vol_12m_moy"]]


def coefficients_har(d: Donnees) -> pd.Series:
    """Poids du HAR appris sur tout le train : quelle horloge compte le plus ?"""
    H = horloges_har(d.train)
    m = LinearRegression().fit(H.fillna(H.median()), d.y_train)
    return pd.Series([*m.coef_, m.intercept_], index=["mois", "trimestre", "annee", "constante"]).round(3)


def resume(plis: pd.DataFrame) -> pd.DataFrame:
    return plis.groupby(["cible", "mode", "modele"])[["mae", "rmse", "r2"]].agg(["mean", "std"]).round(4)


def graphe_reel_predit(oof, y, titre, chemin):
    ok = oof["foret"].notna()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, nom in zip(axes, ["ridge", "foret"]):
        ax.scatter(y[ok], oof[nom][ok], s=4, alpha=0.3)
        lim = [np.nanquantile(y[ok], 0.005), np.nanquantile(y[ok], 0.995)]
        ax.plot(lim, lim, color="black", lw=1)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("réel"); ax.set_ylabel("prédit (hors échantillon)"); ax.set_title(nom)
    fig.suptitle(titre)
    fig.tight_layout()
    fig.savefig(chemin, dpi=130)
    plt.close(fig)


def importance_variables(d: Donnees, top=15) -> pd.DataFrame:
    """Importance (forêt) et |coefficients| (ridge, variables standardisées), entraînés sur tout le train."""
    out = []
    for nom, cle in (("foret", "feature_importances_"), ("ridge", "coef_")):
        pipe = faire_pipeline(modeles()[nom], d.num_cols, d.cat_cols).fit(d.X_train, d.y_train)
        v = np.ravel(getattr(pipe.named_steps["modele"], cle))
        out.append(pd.DataFrame({"variable": pipe.named_steps["prep"].get_feature_names_out(), "importance": np.abs(v),
                                 "signe": np.sign(v) if nom == "ridge" else np.nan,
                                 "modele": nom, "cible": d.cible, "mode": d.mode}))
    imp = pd.concat(out)
    imp["variable"] = imp["variable"].str.replace(r"^(num|cat)__", "", regex=True)
    return imp.sort_values(["modele", "importance"], ascending=[True, False]).groupby("modele").head(top)
