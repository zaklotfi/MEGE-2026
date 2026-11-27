"""Test final (rôle C · Zakaria) : le passage UNIQUE sur le test 2023+ (règle anti-fuite 5 : « le test sert une seule fois »).

Protocole pré-enregistré : docs/protocole_test_final.md. Tout est figé AVANT le lancement :
- MODELES_RETENUS (ci-dessous) reprend exactement les modèles et réglages choisis sur le train 2016-2021 ;
- chaque modèle est ajusté sur le TRAIN seulement (faire_pipeline + fonctions existantes de classification,
  regression et evaluation : aucune nouvelle logique de modèle ici) ;
- le test est lu par UN SEUL appel à d.test() par (cible, mode) ;
- le script refuse de se relancer si docs/resultats/test_final.csv existe déjà.

    python -m src.test_final                       # une seule fois, le jour J
    python -m src.test_final --chemin-donnees F --dossier-resultats D   # répétition sur un dataset FACTICE

Fichiers écrits (dans le dossier de résultats) :
    test_final.csv             une ligne par (cible, mode, modèle, métrique) : AUC, F1, précision, rappel, exactitude,
                               R², RMSE, MAE, Diebold-Mariano, stabilité des régimes
    test_final_kpi.csv         KPI en euros (même alerte, même seuil, même part allégée que sur le train)
    test_final_classement.csv  classement des placements par risque (Spearman mensuel, tiers le plus risqué)
"""
import argparse
import subprocess
from dataclasses import replace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.preprocessing import StandardScaler

from src import classification as CL
from src import evaluation as EV
from src import non_supervise as NS
from src import regression as RG
from src.config import DEBUT_TEST, FIN_TRAIN, FINAL, MEGE_BRUT, RACINE, RANDOM_STATE, VARIABLES_MARCHE
from src.preprocessing import faire_pipeline, historique_marche, preparer

RES = RACINE / "docs" / "resultats"
FICHIER_TEST = "test_final.csv"
FICHIER_KPI = "test_final_kpi.csv"
FICHIER_CLASSEMENT = "test_final_classement.csv"
PROPRE = FINAL / "mege2026_propre.parquet"   # sortie du notebook 01, comme les notebooks 03 et 05

# --------------------------------------------------------------------------------------------------------------------
# MODÈLES RETENUS · figés le 27/11/2026, AVANT tout regard sur 2023+. Ne plus rien modifier après le lancement.
# Ce sont exactement les modèles de la validation temporelle (notebooks 03 et 05, src/evaluation.py) ; les
# hyperparamètres sont recopiés ici pour mémoire et vérifiés au lancement (verifier_reglages) : si le code des
# modèles change d'ici là, le script s'arrête au lieu de tester autre chose que ce qui a été validé.
# --------------------------------------------------------------------------------------------------------------------
MODELES_RETENUS = {
    "classification": {   # src/classification.py (Mohamed), comme classification.validation_croisee
        "cibles": ["y_bat_marche", "y_vol_haute"],
        "modes": ["commun", "etf_pays", "entreprise"],
        "modeles": ["naif", "persistance", "arbre", "foret", "logistique"],
        "reglages": {
            "arbre": {"max_depth": 5, "min_samples_leaf": 50},
            "foret": {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 30},
            "logistique": {"C": 1.0, "max_iter": 2000},
            # class_weight="balanced" si la classe rare fait moins de 45 % du TRAIN (classification.modeles)
        },
        "seuil_proba": 0.5,                                        # un modèle dit « oui » au-dessus de 50 %
        "seuil_persistance": {"y_vol_haute": 1.0, "y_bat_marche": 0.0},  # vol_1m / médiane depuis 2015 ; ret_vs_ref_1m
    },
    "regression": {       # src/regression.py (Abdellah), comme regression.validation_croisee
        "cibles": ["y_ret_1m", "y_vol_1m"],
        "modes": ["commun", "etf_pays", "entreprise"],
        "modeles": ["naif", "persistance", "har", "ridge", "arbre", "foret"],   # HAR : y_vol_1m seulement
        "reglages": {
            "ridge_alpha": {"y_ret_1m": 10000.0, "y_vol_1m": 1000.0},           # ALPHA_RIDGE (recherche_alpha, train)
            "arbre": {"max_depth": 5, "min_samples_leaf": 50},
            "foret": {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 30},
        },
        "diebold_mariano": [("har", "foret"), ("har", "ridge")],                 # y_vol_1m, lag 2
    },
    "kpi_euros": {        # src/evaluation.py, kpi_euros : réglages fixés sur le train
        "cible": "y_vol_haute", "mode": "commun",
        "alertes": ["persistance", "arbre", "foret", "logistique"], "reference": "tout investi",
        "capital": 1_000_000, "part_en_alerte": 0.5,
    },
    "classement_risque": {"cible": "y_vol_1m", "modes": ["commun", "etf_pays", "entreprise"]},  # regression.classement_risque
    "regimes": {"k": 3, "variables": list(NS.VARS_REGIMES)},   # stabilité : k-means du train contre k-means refait sur 2023+
}
ENTRAINEMENT = f"train 2016-01 -> {FIN_TRAIN[:7]} (embargo 2022 non utilisé)"


def verifier_reglages():
    """Les modèles du code sont-ils encore ceux figés dans MODELES_RETENUS ?"""
    c, r = MODELES_RETENUS["classification"], MODELES_RETENUS["regression"]
    cl = CL.modeles(pd.Series([0, 1]))
    for nom, attendu in c["reglages"].items():
        vu = {k: cl[nom].get_params()[k] for k in attendu}
        assert vu == attendu, f"classification.{nom} a changé depuis le gel : {vu} au lieu de {attendu}"
    assert set(c["modeles"]) - {"persistance"} == set(cl), "liste des modèles de classification changée"
    assert dict(RG.ALPHA_RIDGE) == r["reglages"]["ridge_alpha"], f"ALPHA_RIDGE a changé : {RG.ALPHA_RIDGE}"
    rg = RG.modeles(1.0)
    for nom in ("arbre", "foret"):
        vu = {k: rg[nom].get_params()[k] for k in r["reglages"][nom]}
        assert vu == r["reglages"][nom], f"regression.{nom} a changé depuis le gel : {vu}"
    assert set(r["modeles"]) - {"persistance", "har"} == set(rg), "liste des modèles de régression changée"
    k = MODELES_RETENUS["kpi_euros"]
    assert EV.kpi_euros.__defaults__ == (k["capital"], k["part_en_alerte"]), "réglages du KPI changés"


def lire_test(d):
    """LE seul accès au test pour (cible, mode) : un appel à d.test(). Les colonnes d'identification (date, ticker)
    et celles du KPI (y_ret_1m, ff_rf) sont prises sur exactement les mêmes lignes."""
    X, y = d.test()
    lignes = d._test.loc[X.index]
    assert lignes["date"].min() >= pd.Timestamp(DEBUT_TEST), "une ligne de test date d'avant 2023"
    return X, y, lignes


def _commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=RACINE, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "inconnu"


def _scores_classif(y, p, seuil) -> dict:
    """Mêmes métriques que evaluation.metriques_classification (valeur vide = au seuil, la règle ne dit rien)."""
    p = p.fillna(seuil)
    pred = (p > seuil).astype(int)
    return {"auc": roc_auc_score(y, p), "f1": f1_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0), "rappel": recall_score(y, pred, zero_division=0),
            "exactitude": accuracy_score(y, pred)}


def _lignes(cible, mode, modele, scores, n):
    return [{"cible": cible, "mode": mode, "modele": modele, "metrique": k, "valeur": float(v), "lignes": n}
            for k, v in scores.items()]


def classification(propre, historique):
    """Ajustement sur le train, une lecture du test ; renvoie les scores et les prédictions du KPI."""
    cfg, out, kpi = MODELES_RETENUS["classification"], [], None
    for cible in cfg["cibles"]:
        for mode in cfg["modes"]:
            d = preparer(propre, cible, mode)
            ajustes = {nom: faire_pipeline(m, d.num_cols, d.cat_cols).fit(d.X_train, d.y_train)
                       for nom, m in CL.modeles(d.y_train).items()}          # tout est appris AVANT de lire le test
            X, y, lignes = lire_test(d)
            preds = {nom: pd.Series(p.predict_proba(X)[:, 1], index=X.index) for nom, p in ajustes.items()}
            preds["persistance"] = CL.score_persistance(d, frame=lignes, historique=historique)[0]
            for nom in cfg["modeles"]:
                seuil = cfg["seuil_persistance"][cible] if nom == "persistance" else cfg["seuil_proba"]
                out += _lignes(cible, mode, nom, _scores_classif(y, preds[nom], seuil), len(y))
            k = MODELES_RETENUS["kpi_euros"]
            if (cible, mode) == (k["cible"], k["mode"]):
                kpi = (d, lignes, preds)
    return out, kpi


def regression(propre, historique):
    cfg, out, classement = MODELES_RETENUS["regression"], [], []
    for cible in cfg["cibles"]:
        for mode in cfg["modes"]:
            d = preparer(propre, cible, mode)
            ajustes = {nom: faire_pipeline(m, d.num_cols, d.cat_cols).fit(d.X_train, d.y_train)
                       for nom, m in RG.modeles(RG.alpha_de(cible)).items()}
            if cible == "y_vol_1m":   # HAR : mêmes horloges et même remplissage que dans la validation (médiane du train)
                H = RG.horloges_har(d.train, historique)
                med = H.median()
                har = LinearRegression().fit(H.fillna(med), d.y_train)
            X, y, lignes = lire_test(d)
            preds = {nom: pd.Series(p.predict(X), index=X.index) for nom, p in ajustes.items()}
            preds["persistance"] = lignes[RG.PERSISTANCE[cible]].fillna(d.y_train.mean())
            if cible == "y_vol_1m":
                preds["har"] = pd.Series(har.predict(RG.horloges_har(lignes, historique).fillna(med)), index=X.index)
            for nom in cfg["modeles"]:
                if nom in preds:
                    out += _lignes(cible, mode, nom, RG._scores(y, preds[nom]), len(y))
            if cible == "y_vol_1m":
                # Même code que sur la validation, appliqué aux lignes du test (le « train » de la vue = le test)
                vue = replace(d, train=lignes.reset_index(drop=True))
                p0 = {n: s.reset_index(drop=True) for n, s in preds.items()}
                y0 = y.reset_index(drop=True)
                for a, b in cfg["diebold_mariano"]:
                    dm = RG.test_diebold_mariano(vue, p0, y0, a=a, b=b)
                    out += _lignes(cible, mode, f"{a}_contre_{b}",
                                   {"dm_stat": dm["stat_dm"], "dm_p_valeur": dm["p_valeur"],
                                    "dm_part_mois_a_gagne": dm["part_mois_a_gagne"]}, len(y))
                p0.pop("persistance")   # classement_risque la recalcule elle-même depuis vol_1m
                classement.append(RG.classement_risque(vue, p0, y0))
    return out, pd.concat(classement)


def kpi_test(kpi):
    d, lignes, preds = kpi
    vue = replace(d, train=lignes.reset_index(drop=True))
    p0 = {n: preds[n].reset_index(drop=True) for n in ["naif"] + MODELES_RETENUS["kpi_euros"]["alertes"]}
    tableau, _ = EV.kpi_euros(vue, p0)
    return tableau.drop(columns=["perte mars 2020 pour 1 M€"])   # sans objet sur 2023+


def charger_x(chemin):
    """Variables seulement (aucune colonne y_*), pour les régimes : lecture colonne par colonne."""
    cols = [c for c in pq.read_schema(chemin).names if not c.startswith("y_")]
    df = pd.read_parquet(chemin, columns=cols)
    df["date"] = pd.to_datetime(df["date"])
    return df[df["type"].isin(["etf_pays", "entreprise"])].sort_values(["ticker", "date"]).reset_index(drop=True)


def stabilite_regimes(brut_x):
    """Déplacé de non_supervise.regimes : k-means appris sur le train (les régimes du notebook 04), comparé à un
    k-means refait sur les seuls mois 2023+ (ARI : 1 = mêmes groupes, 0 = hasard). Variables X seulement."""
    k = MODELES_RETENUS["regimes"]["k"]
    r = NS.regimes(brut_x, k=k)
    m = NS.table_mensuelle(brut_x)
    tr = NS.est_train(m.index.to_series()).values
    te = m.index >= pd.Timestamp(DEBUT_TEST)
    X = StandardScaler().fit(m.loc[tr, NS.VARS_REGIMES]).transform(m[NS.VARS_REGIMES])
    km_test = KMeans(n_clusters=k, n_init=50, random_state=RANDOM_STATE).fit(X[te])
    labels = r["mois"]["groupe"].to_numpy()
    scores = {"stabilite_ari": adjusted_rand_score(labels[te], km_test.labels_)}
    parts = r["mois"].loc[te, "regime"].value_counts(normalize=True)
    scores.update({f"part_mois_{n}": float(parts.get(n, 0.0)) for n in ("calme", "reprise", "crise")})
    return _lignes("regimes", "mois", "kmeans_train", scores, int(te.sum()))


def lancer(chemin_donnees=PROPRE, dossier=RES, chemin_brut=MEGE_BRUT, chemin_historique=VARIABLES_MARCHE):
    dossier = __import__("pathlib").Path(dossier)
    cible_csv = dossier / FICHIER_TEST
    if cible_csv.exists():
        raise SystemExit(f"REFUS : {cible_csv} existe déjà. Le test final ne se lance qu'UNE fois (règle anti-fuite 5) ; "
                         "ne pas supprimer ce fichier pour relancer.")
    verifier_reglages()
    propre = pd.read_parquet(chemin_donnees)
    propre["date"] = pd.to_datetime(propre["date"])
    historique = historique_marche(chemin_historique)

    lignes_cl, kpi = classification(propre, historique)
    lignes_rg, classement = regression(propre, historique)
    lignes_ns = stabilite_regimes(charger_x(chemin_brut))
    kpi_tab = kpi_test(kpi)

    infos = {"periode": f"test {DEBUT_TEST[:7]} ->", "entrainement": ENTRAINEMENT, "commit": _commit(),
             "date_lancement": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}
    res = pd.DataFrame(lignes_cl + lignes_rg + lignes_ns).assign(**infos)
    dossier.mkdir(parents=True, exist_ok=True)
    kpi_tab.round(4).rename_axis("strategie").reset_index().assign(**infos).to_csv(dossier / FICHIER_KPI, index=False)
    classement.round(4).assign(**infos).to_csv(dossier / FICHIER_CLASSEMENT, index=False)
    res.round(4).to_csv(cible_csv, index=False)   # écrit en dernier : sa présence = test fait
    with pd.option_context("display.width", 250, "display.max_rows", 400, "display.max_columns", 20, "display.float_format", "{:.3f}".format):
        print(res.pivot_table(index=["cible", "mode", "modele"], columns="metrique", values="valeur").dropna(how="all", axis=1))
        print("\n", kpi_tab, "\n\n", classement)
    print(f"\nTest final écrit : {cible_csv}")
    return {"resultats": res, "kpi": kpi_tab, "classement": classement}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Test final 2023+, passage unique.")
    ap.add_argument("--chemin-donnees", default=PROPRE, help="mege2026_propre.parquet (ou un dataset factice)")
    ap.add_argument("--dossier-resultats", default=RES, help="dossier où écrire test_final*.csv")
    ap.add_argument("--chemin-brut", default=MEGE_BRUT, help="pour les régimes (variables X seulement)")
    ap.add_argument("--chemin-historique", default=VARIABLES_MARCHE, help="vol_1m / vol_3m depuis 2015 (X seulement)")
    a = ap.parse_args()
    lancer(a.chemin_donnees, a.dossier_resultats, a.chemin_brut, a.chemin_historique)
