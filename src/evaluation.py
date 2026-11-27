"""Évaluation (rôle C · Zakaria) : les métriques demandées par le TP 5 et le KPI métier en euros (TP 6).

1. Toutes les métriques de classification, calculées examen par examen (pli par pli) puis moyennées :
   exactitude, précision, rappel, F1, AUC. On ne mélange pas les plis : chacun a sa propre période.
2. Apprentissage contre validation : un modèle très bon sur les mois appris et moyen sur les mois jamais vus
   a appris par cœur (sur-apprentissage).
3. KPI en euros : 1 million investi à parts égales dans les 40 actifs ; chaque mois, on garde 50 % seulement
   (le reste au taux sans risque) sur les actifs pour lesquels le modèle annonce un mois agité.
   Prédictions hors échantillon de la validation temporelle (le test 2023+ n'est pas touché ici).

    python -m src.evaluation
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, r2_score, recall_score, roc_auc_score

from src import classification as CL
from src import regression as RG
from src.config import FINAL, RACINE
from src.preprocessing import faire_pipeline, horizon_cible, preparer, splits_temporels

RES = RACINE / "docs" / "resultats"
def _seuil(nom, cible):
    """Les modèles disent oui au-dessus de 50 %. La règle de persistance : au-dessus de 1 pour y_vol_haute
    (volatilité au-dessus de son habitude), au-dessus de 0 pour y_bat_marche (a battu son marché ce mois-ci)."""
    if nom != "persistance":
        return 0.5
    return 1.0 if cible == "y_vol_haute" else 0.0


def _plis(d, n_splits=5):
    return list(splits_temporels(d.train["date"], n_splits, gap_mois=horizon_cible(d.cible)))


def metriques_classification(d, oof, y, n_splits=5) -> pd.DataFrame:
    """Tableau du TP 5 : une ligne par modèle, moyenne des 5 examens."""
    lignes = []
    for nom, p in oof.items():
        s = _seuil(nom, d.cible)
        for k, (_, va) in enumerate(_plis(d, n_splits)):
            yv, pv = y.iloc[va], p.iloc[va].fillna(s)
            pred = (pv > s).astype(int)
            lignes.append({"cible": d.cible, "mode": d.mode, "modele": nom, "pli": k,
                           "exactitude": accuracy_score(yv, pred), "precision": precision_score(yv, pred, zero_division=0),
                           "rappel": recall_score(yv, pred, zero_division=0), "f1": f1_score(yv, pred, zero_division=0),
                           "auc": roc_auc_score(yv, pv)})
    return pd.DataFrame(lignes).groupby(["cible", "mode", "modele"]).mean(numeric_only=True).drop(columns="pli")


def apprentissage_vs_validation(d, n_splits=5) -> pd.DataFrame:
    """Score sur les mois appris contre score sur les mois jamais vus, pour repérer le sur-apprentissage."""
    X, y = d.X_train.reset_index(drop=True), d.y_train.reset_index(drop=True)
    classif = d.cible in CL.CIBLES_CLASSIF
    modeles = CL.modeles(y) if classif else RG.modeles(RG.alpha_de(d.cible))  # Ridge avec le frein réglé par Abdellah
    score = (lambda yt, m, Xt: roc_auc_score(yt, m.predict_proba(Xt)[:, 1])) if classif else (lambda yt, m, Xt: r2_score(yt, m.predict(Xt)))
    lignes = []
    for nom, m in modeles.items():
        for k, (tr, va) in enumerate(_plis(d, n_splits)):
            pipe = faire_pipeline(m, d.num_cols, d.cat_cols).fit(X.iloc[tr], y.iloc[tr])
            lignes.append({"cible": d.cible, "mode": d.mode, "modele": nom, "mesure": "AUC" if classif else "R²",
                           "apprentissage": score(y.iloc[tr], pipe, X.iloc[tr]), "validation": score(y.iloc[va], pipe, X.iloc[va])})
    t = pd.DataFrame(lignes).groupby(["cible", "mode", "modele", "mesure"]).mean()
    t["ecart"] = t["apprentissage"] - t["validation"]
    return t


def kpi_euros(d, oof, capital=1_000_000, part_en_alerte=0.5):
    """Portefeuille à parts égales, rééquilibré chaque mois. Renvoie (tableau des KPI, valeur mois par mois)."""
    t = d.train.reset_index(drop=True)
    base = pd.DataFrame({"date": t["date"], "ret": t["y_ret_1m"], "rf": t["ff_rf"].fillna(0)})
    alertes = {"tout investi": None}
    for nom, p in oof.items():
        if nom != "naif":
            alertes[f"alerte {nom}"] = p > _seuil(nom, d.cible)
    garde = oof["foret"].notna() & base["ret"].notna()   # mois avec une prédiction hors échantillon
    kpi, valeurs = {}, {}
    for nom, a in alertes.items():
        expo = pd.Series(1.0, index=base.index) if a is None else np.where(a, part_en_alerte, 1.0)
        r = (expo * base["ret"] + (1 - expo) * base["rf"])[garde]
        m = r.groupby(base.loc[garde, "date"]).mean()
        v = capital * (1 + m).cumprod()
        valeurs[nom] = v
        kpi[nom] = {"valeur finale (€)": v.iloc[-1], "gain annuel": (1 + m).prod() ** (12 / len(m)) - 1,
                    "volatilite annuelle": m.std() * np.sqrt(12), "gain / volatilite": ((1 + m).prod() ** (12 / len(m)) - 1) / (m.std() * np.sqrt(12)),
                    "pire mois": m.min(), "pire chute": (v / v.cummax() - 1).min(),
                    "part des lignes en alerte": 0.0 if a is None else float(pd.Series(a)[garde].mean()),
                    "perte mars 2020 pour 1 M€": capital * m.get(pd.Timestamp("2020-02-29"), np.nan)}  # décision fin février
    return pd.DataFrame(kpi).T, pd.DataFrame(valeurs)


def lancer(mode="commun"):
    RES.mkdir(parents=True, exist_ok=True)
    propre = pd.read_parquet(FINAL / "mege2026_propre.parquet")
    met, avv = [], []
    for cible in CL.CIBLES_CLASSIF:
        d = preparer(propre, cible, mode)
        _, oof, y = CL.validation_croisee(d)
        met.append(metriques_classification(d, oof, y))
        avv.append(apprentissage_vs_validation(d))
        if cible == "y_vol_haute":
            kpi, valeurs = kpi_euros(d, oof)
    for cible in RG.CIBLES_REG:
        avv.append(apprentissage_vs_validation(preparer(propre, cible, mode)))
    met, avv = pd.concat(met), pd.concat(avv)
    met.round(4).to_csv(RES / "metriques_classification.csv")
    avv.round(4).to_csv(RES / "apprentissage_vs_validation.csv")
    kpi.round(4).to_csv(RES / "kpi_euros.csv")
    valeurs.round(0).to_csv(RES / "kpi_euros_valeur_mensuelle.csv")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(met, "\n\n", avv, "\n\n", kpi)
    return {"metriques": met, "apprentissage_vs_validation": avv, "kpi": kpi, "valeurs": valeurs}


if __name__ == "__main__":
    lancer()
