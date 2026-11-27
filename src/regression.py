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

from dataclasses import replace

from src.config import RANDOM_STATE
from src.preprocessing import Donnees, aligner, faire_pipeline, historique_marche, horizon_cible, splits_temporels

CIBLES_REG = ["y_ret_1m", "y_vol_1m"]
PERSISTANCE = {"y_ret_1m": "ret_1m", "y_vol_1m": "vol_1m"}  # y_vol_1m = vol_1m du mois M+1 (dictionnaire)

ALPHA_RIDGE = {"y_ret_1m": 10000.0, "y_vol_1m": 1000.0}  # choisis par recherche_alpha (validation temporelle, train)
# (le niveau brut trends est retiré dans src/preprocessing.py, NIVEAUX_BRUTS : fuite du pic 2016-2026)
# Variables de presse, pour mesurer ce qu'elles apportent (comparaison avec / sans).
PRESSE = ["gdelt_ton_ent", "gdelt_volume_ratio_ent", "nb_titres", "finbert_score", "finbert_mensuel",
          "gdelt_ton_pays", "gdelt_volume_pays"]


def alpha_de(cible) -> float:
    return ALPHA_RIDGE.get(cible, 10.0)


def retirer(d: Donnees, variables) -> Donnees:
    """Copie de d sans ces variables (ni leur indicateur manque_*)."""
    a_retirer = set(variables) | {f"manque_{v}" for v in variables}
    return replace(d, num_cols=[c for c in d.num_cols if c not in a_retirer])


def modeles(alpha=10.0):
    return {
        "naif": DummyRegressor(strategy="mean"),
        "ridge": Ridge(alpha=alpha),
        "arbre": DecisionTreeRegressor(max_depth=5, min_samples_leaf=50, random_state=RANDOM_STATE),
        "foret": RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=30,
                                       n_jobs=-1, random_state=RANDOM_STATE),
    }


def _scores(y, p) -> dict:
    return {"mae": mean_absolute_error(y, p), "rmse": float(np.sqrt(mean_squared_error(y, p))), "r2": r2_score(y, p)}


def recherche_alpha(d: Donnees, grille=(0.1, 1, 10, 100, 1000, 10000), n_splits=5) -> pd.DataFrame:
    """Réglage du frein du Ridge : même validation temporelle que les autres modèles, sur le train seulement."""
    X, y = d.X_train.reset_index(drop=True), d.y_train.reset_index(drop=True)
    splits = list(splits_temporels(d.train["date"], n_splits, gap_mois=horizon_cible(d.cible)))
    lignes = []
    for a in grille:
        for k, (tr, va) in enumerate(splits):
            p = faire_pipeline(Ridge(alpha=a), d.num_cols, d.cat_cols).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[va])
            lignes.append({"cible": d.cible, "mode": d.mode, "alpha": a, "pli": k, **_scores(y.iloc[va], p)})
    return pd.DataFrame(lignes)


def comparaison_presse(d: Donnees, n_splits=5) -> pd.DataFrame:
    """Ridge et forêt avec puis sans les variables de presse (FinBERT, GDELT) : ce qu'elles apportent."""
    presse = [c for c in d.num_cols if c in PRESSE]
    if not presse:
        return pd.DataFrame()
    out = []
    for version, dd in (("avec", d), ("sans", retirer(d, presse))):
        p, _, _ = validation_croisee(dd, n_splits, noms=("ridge", "foret"))
        out.append(p[p["modele"].isin(["ridge", "foret"])].assign(presse=version))
    return (pd.concat(out).groupby(["cible", "mode", "modele", "presse"])[["mae", "rmse", "r2"]].mean()
            .reset_index())


def validation_croisee(d: Donnees, n_splits=5, noms=None):
    """Prédictions hors échantillon (out-of-fold) sur le train, par modèle, + référence de persistance.
    noms : pour ne faire tourner que certains modèles (ex. ("ridge", "foret"))."""
    X, y = d.X_train.reset_index(drop=True), d.y_train.reset_index(drop=True)
    courant = d.train[PERSISTANCE[d.cible]].reset_index(drop=True)
    splits = list(splits_temporels(d.train["date"], n_splits, gap_mois=horizon_cible(d.cible)))
    lignes, oof = [], {}
    for nom, m in modeles(alpha_de(d.cible)).items():
        if noms is not None and nom not in noms:
            continue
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


def horloges_har(frame: pd.DataFrame, historique=None) -> pd.DataFrame:
    """Les 3 « horloges » du modèle HAR (Corsi, 2009), version mensuelle : la volatilité du dernier mois (vol_1m),
    du dernier trimestre (vol_3m) et la moyenne des vol_1m des 12 derniers mois de l'actif (connue en M, pas de fuite).
    La moyenne sur 12 mois est calculée sur TOUT l'historique de l'étape 3 (depuis 2015, historique_marche), puis
    reportée sur les lignes de frame : elle ne repart pas de zéro au début du train (2016) ni du test (2023).
    Le HAR d'origine utilise jour / semaine / mois ; nos données étant mensuelles, on décale d'un cran."""
    h = historique_marche() if historique is None else historique.sort_values(["ticker", "date"]).copy()
    h["vol_12m_moy"] = h.groupby("ticker")["vol_1m"].transform(lambda s: s.rolling(12, min_periods=6).mean())
    t = frame[["vol_1m", "vol_3m"]].copy()
    t["vol_12m_moy"] = aligner(frame, h, "vol_12m_moy")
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
        pipe = faire_pipeline(modeles(alpha_de(d.cible))[nom], d.num_cols, d.cat_cols).fit(d.X_train, d.y_train)
        v = np.ravel(getattr(pipe.named_steps["modele"], cle))
        out.append(pd.DataFrame({"variable": pipe.named_steps["prep"].get_feature_names_out(), "importance": np.abs(v),
                                 "signe": np.sign(v) if nom == "ridge" else np.nan,
                                 "modele": nom, "cible": d.cible, "mode": d.mode}))
    imp = pd.concat(out)
    imp["variable"] = imp["variable"].str.replace(r"^(num|cat)__", "", regex=True)
    return imp.sort_values(["modele", "importance"], ascending=[True, False]).groupby("modele").head(top)


def r2_par_regime(d, oof, y, regimes):
    """R² et RMSE de chaque modèle, calculés séparément dans chaque régime de marché (calme, reprise, crise).
    oof et y viennent de validation_croisee(d) : prédictions hors échantillon sur le train."""
    regime = d.train["date"].reset_index(drop=True).map(regimes)
    preds = dict(oof)
    preds["persistance"] = d.train[PERSISTANCE[d.cible]].reset_index(drop=True).fillna(y.mean())
    lignes = []
    for nom, p in preds.items():
        for r in ["calme", "reprise", "crise"]:
            m = (regime == r) & p.notna()
            lignes.append({"cible": d.cible, "mode": d.mode, "modele": nom, "regime": r,
                           "lignes": int(m.sum()), **_scores(y[m], p[m])})
    return pd.DataFrame(lignes)


# ---------------------------------------------------------------- lot 1 (27/11) : solidité des conclusions
def test_diebold_mariano(d: Donnees, oof, y, a="har", b="foret", lag=2) -> dict:
    """HAR fait-il VRAIMENT mieux que la forêt, ou est-ce le hasard des plis ?

    Test de Diebold-Mariano (1995) sur les prédictions hors échantillon du train : chaque mois t, écart moyen
    des erreurs au carré sur les actifs, d_t = moyenne(e_a²) − moyenne(e_b²). H0 : E[d] = 0. Variance de
    Newey-West (lag mois) car les écarts d'un mois à l'autre sont corrélés. d < 0 : le modèle a fait mieux.
    Complété par le décompte simple : nombre de mois et de plis où a bat b."""
    from scipy.stats import norm
    dates = d.train["date"].reset_index(drop=True)
    ok = oof[a].notna() & oof[b].notna()
    ecart = ((y - oof[a]) ** 2 - (y - oof[b]) ** 2)[ok]
    dt = ecart.groupby(dates[ok]).mean().sort_index().to_numpy()
    T, moy = len(dt), dt.mean()
    c = dt - moy
    var = c @ c / T + 2 * sum((1 - k / (lag + 1)) * (c[k:] @ c[:-k]) / T for k in range(1, lag + 1))
    stat = moy / np.sqrt(var / T)
    return {"cible": d.cible, "mode": d.mode, "a": a, "b": b, "mois": T, "ecart_moyen": moy,
            "stat_dm": stat, "p_valeur": 2 * (1 - norm.cdf(abs(stat))), "part_mois_a_gagne": float((dt < 0).mean())}


def plis_gagnes(plis: pd.DataFrame, a="har", b="foret", cible="y_vol_1m") -> pd.DataFrame:
    """Dans combien de plis (sur 5) le modèle a a-t-il un RMSE plus bas que b ?"""
    p = plis[plis["cible"] == cible].pivot_table(index=["mode", "pli"], columns="modele", values="rmse")
    g = (p[a] < p[b]).groupby("mode").agg(["sum", "count"]).rename(columns={"sum": f"plis_{a}_gagne", "count": "plis"})
    return g.reset_index().assign(cible=cible, a=a, b=b)


def classement_risque(d: Donnees, oof, y) -> pd.DataFrame:
    """Le modèle dit-il OÙ sera le risque, pas seulement QUAND ? Chaque mois, corrélation de rang (Spearman)
    entre la volatilité prévue et la volatilité réalisée des actifs. Le VIX est le même pour tous les actifs
    un mois donné : il ne peut pas classer les actifs entre eux ; HAR et la forêt utilisent la volatilité propre
    à chaque actif. Prédictions hors échantillon du train seulement."""
    dates = d.train["date"].reset_index(drop=True)
    preds = dict(oof)
    preds["persistance"] = d.train[PERSISTANCE[d.cible]].reset_index(drop=True)
    lignes = []
    for nom, p in preds.items():
        if nom == "naif":
            continue  # même valeur pour tous les actifs : aucun classement
        t = pd.DataFrame({"date": dates, "p": p, "y": y}).dropna()
        rho = t.groupby("date").apply(lambda g: g["p"].corr(g["y"], method="spearman") if len(g) >= 5 else np.nan,
                                      include_groups=False).dropna()
        # le tiers d'actifs annoncé le plus risqué l'est-il vraiment ? part des actifs du tiers prévu le plus
        # risqué qui finissent dans le tiers réalisé le plus risqué (hasard : 1/3)
        t["haut_p"] = t.groupby("date")["p"].rank(pct=True) > 2 / 3
        t["haut_y"] = t.groupby("date")["y"].rank(pct=True) > 2 / 3
        lignes.append({"cible": d.cible, "mode": d.mode, "modele": nom, "mois": len(rho),
                       "spearman_moyen": rho.mean(), "part_mois_positifs": float((rho > 0).mean()),
                       "tiers_risque_juste": float(t.loc[t["haut_p"], "haut_y"].mean())})
    return pd.DataFrame(lignes)


def effet_niveaux(d: Donnees, variables=("brent", "dollar"), n_splits=5) -> pd.DataFrame:
    """Que se passe-t-il si on retire des niveaux bruts qui dérivent dans le temps (Brent, dollar) ?
    Mesure seulement : la liste officielle NIVEAUX_BRUTS (src/preprocessing.py) n'est pas modifiée."""
    a_retirer = [v for v in variables if v in d.num_cols]
    out = []
    for version, dd in (("avec", d), ("sans", retirer(d, a_retirer))):
        p, _, _ = validation_croisee(dd, n_splits, noms=("ridge", "foret"))
        out.append(p[p["modele"].isin(["ridge", "foret"])].assign(niveaux=version))
    return (pd.concat(out).groupby(["cible", "mode", "modele", "niveaux"])[["rmse", "r2"]].mean().reset_index()
            .assign(retirees=",".join(a_retirer)))
