"""Test final (rôle C · Zakaria) : le passage UNIQUE sur le test 2023+ (règle anti-fuite 5 : « le test sert une seule fois »).

Protocole pré-enregistré : docs/protocole_test_final.md. Tout est figé AVANT le lancement :
- MODELES_RETENUS (ci-dessous) reprend exactement les modèles et réglages choisis sur le train 2016-2021 ;
- chaque modèle est ajusté sur le TRAIN seulement (faire_pipeline + fonctions existantes de classification,
  regression et evaluation : aucune nouvelle logique de modèle ici) ;
- le test est lu par UN SEUL appel à d.test() par (cible, mode) ;
- les variables d'entrée de chaque (cible, mode) sont figées (COLONNES_ENTREE) et vérifiées au lancement.

Gardes sur les VRAIES données (mode par défaut), toutes vérifiées AVANT de lire la moindre donnée :
- HEAD doit être exactement le tag `gel-avant-test` et aucun fichier suivi ne doit être modifié (git status) ;
- les résultats vont obligatoirement dans docs/resultats ;
- refus si docs/resultats/test_final_lance.txt (témoin) ou test_final.csv existe. Le témoin est écrit AVANT le
  premier d.test() : même après un plantage, le script ne se relance pas tout seul (voir le protocole, § 4).

    python -m src.test_final                                              # une seule fois, le jour J
    python -m src.test_final --essai --chemin-donnees F --dossier-resultats D   # répétition sur un dataset FACTICE
                                                                          # (D hors de docs/, F différent du vrai)

Fichiers écrits (dans le dossier de résultats) :
    test_final_lance.txt       témoin de lancement (date, commit), écrit avant la lecture du test
    test_final.csv             une ligne par (cible, mode, modèle, métrique) : AUC, F1, précision, rappel, exactitude,
                               R², RMSE, MAE, Diebold-Mariano, stabilité des régimes ; période réelle du test
                               (debut_test, fin_test, nb_mois_test)
    test_final_kpi.csv         KPI en euros (même alerte, même seuil, même part allégée que sur le train)
    test_final_kpi_mensuel.csv valeur mois par mois des stratégies du KPI (même format que kpi_euros_valeur_mensuelle.csv)
    test_final_classement.csv  classement des placements par risque (Spearman mensuel, tiers le plus risqué)
"""
import argparse
import subprocess
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from scipy.stats import ConstantInputWarning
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
FICHIER_KPI_MENSUEL = "test_final_kpi_mensuel.csv"
FICHIER_TEMOIN = "test_final_lance.txt"
TAG_GEL = "gel-avant-test"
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

# --------------------------------------------------------------------------------------------------------------------
# VARIABLES D'ENTRÉE figées au gel (27/11/2026) : num_cols et cat_cols que preparer() produit pour chaque mode (les
# mêmes pour les 4 cibles). Si preprocessing.py, NIVEAUX_BRUTS, SEUIL_VIDE ou le dataset changent, le script s'arrête.
# --------------------------------------------------------------------------------------------------------------------
COLONNES_ENTREE = {
    "commun": {
        "num": ["ret_1m", "ret_3m", "ret_6m", "mom_12_1", "vol_1m", "vol_3m", "drawdown_6m", "dist_max_12m", "beta_12m",
                "rsi_14", "ma_ratio", "volume_ratio", "ret_vs_ref_1m", "vix", "vix_var_1m", "vix_var_3m", "dollar_var_1m",
                "dollar_var_3m", "pente_taux", "pente_taux_var_1m", "pente_taux_var_3m", "brent_var_1m", "brent_var_3m",
                "cuivre_var_1m", "cuivre_var_3m", "ff_mkt_rf", "ff_smb", "ff_hml", "ff_rmw", "ff_cma", "ff_rf", "mois",
                "janvier", "rang_ret_1m", "rang_ret_3m", "rang_mom_12_1", "rang_vol_3m"],
        "cat": ["secteur", "region"],
    },
    "etf_pays": {
        "num": ["ret_1m", "ret_3m", "ret_6m", "mom_12_1", "vol_1m", "vol_3m", "drawdown_6m", "dist_max_12m", "beta_12m",
                "rsi_14", "ma_ratio", "volume_ratio", "ret_vs_ref_1m", "vix", "vix_var_1m", "vix_var_3m", "dollar_var_1m",
                "dollar_var_3m", "pente_taux", "pente_taux_var_1m", "pente_taux_var_3m", "brent_var_1m", "brent_var_3m",
                "cuivre_var_1m", "cuivre_var_3m", "ff_mkt_rf", "ff_smb", "ff_hml", "ff_rmw", "ff_cma", "ff_rf",
                "pib_croissance", "inflation", "compte_courant_pib", "reserves_mois_import", "chomage", "stabilite_politique",
                "gpr", "gdelt_ton_pays", "gdelt_volume_pays", "election_3m", "note_credit", "note_var_12m", "mois", "janvier",
                "rang_ret_1m", "rang_ret_3m", "rang_mom_12_1", "rang_vol_3m", "manque_reserves_mois_import", "manque_chomage",
                "manque_stabilite_politique"],
        "cat": ["region"],
    },
    "entreprise": {
        "num": ["ret_1m", "ret_3m", "ret_6m", "mom_12_1", "vol_1m", "vol_3m", "drawdown_6m", "dist_max_12m", "beta_12m",
                "rsi_14", "ma_ratio", "volume_ratio", "ret_vs_ref_1m", "div_yield_12m", "log_taille", "gdelt_ton_ent",
                "gdelt_volume_ratio_ent", "nb_titres", "finbert_score", "finbert_mensuel", "trends_var_3m",
                "volume_dollar_ratio", "surprise_bpa", "vix", "vix_var_1m", "vix_var_3m", "dollar_var_1m", "dollar_var_3m",
                "pente_taux", "pente_taux_var_1m", "pente_taux_var_3m", "brent_var_1m", "brent_var_3m", "cuivre_var_1m",
                "cuivre_var_3m", "ff_mkt_rf", "ff_smb", "ff_hml", "ff_rmw", "ff_cma", "ff_rf", "mois", "janvier",
                "rang_ret_1m", "rang_ret_3m", "rang_mom_12_1", "rang_vol_3m", "manque_finbert_score",
                "manque_trends_var_3m", "manque_surprise_bpa"],
        "cat": ["secteur", "region"],
    },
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


DATES_TEST = set()   # mois effectivement lus dans le test (pour écrire la période réelle)


def lire_test(d):
    """LE seul accès au test pour (cible, mode) : un appel à d.test(). Les colonnes d'identification (date, ticker)
    et celles du KPI (y_ret_1m, ff_rf) sont prises sur exactement les mêmes lignes."""
    X, y = d.test()
    lignes = d._test.loc[X.index]
    assert lignes["date"].min() >= pd.Timestamp(DEBUT_TEST), "une ligne de test date d'avant 2023"
    DATES_TEST.update(lignes["date"].unique())
    return X, y, lignes


def _git(*args):
    """Sortie d'une commande git dans le dépôt (None si git ou le dépôt sont absents)."""
    try:
        r = subprocess.run(["git", *args], cwd=RACINE, capture_output=True, text=True)
    except OSError:
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _commit():
    """Version du code : « gel-avant-test » attendu sur les vraies données (--dirty si fichier suivi modifié)."""
    return _git("describe", "--tags", "--dirty", "--always") or "inconnu"


def verifier_git():
    """Vraies données : HEAD = tag gel-avant-test, aucun fichier SUIVI modifié (les non suivis sont ignorés)."""
    tag = _git("describe", "--tags", "--exact-match", "HEAD")
    if tag != TAG_GEL:
        raise SystemExit(f"REFUS : HEAD n'est pas le tag {TAG_GEL} (git describe --tags --exact-match HEAD -> {tag!r}). "
                         f"Faire « git checkout {TAG_GEL} » avant le test final.")
    modifies = _git("status", "--porcelain", "--untracked-files=no")
    if modifies is None or modifies:
        raise SystemExit(f"REFUS : arbre de travail non propre (fichiers suivis modifiés) :\n{modifies}")


def verifier_colonnes(propre):
    """Les variables d'entrée produites par preparer() sont-elles exactement celles du gel ?"""
    for cible in MODELES_RETENUS["classification"]["cibles"] + MODELES_RETENUS["regression"]["cibles"]:
        for mode, attendu in COLONNES_ENTREE.items():
            d = preparer(propre, cible, mode)
            if d.num_cols != attendu["num"] or d.cat_cols != attendu["cat"]:
                en_plus = sorted(set(d.num_cols + d.cat_cols) - set(attendu["num"] + attendu["cat"]))
                en_moins = sorted(set(attendu["num"] + attendu["cat"]) - set(d.num_cols + d.cat_cols))
                raise SystemExit(f"REFUS : variables d'entrée de ({cible}, {mode}) différentes du gel : "
                                 f"en plus {en_plus}, en moins {en_moins}" + ("" if en_plus or en_moins else " (ordre)"))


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
                with warnings.catch_warnings():   # mois où une prédiction est constante : Spearman vide, déjà retiré
                    warnings.simplefilter("ignore", ConstantInputWarning)
                    classement.append(RG.classement_risque(vue, p0, y0))
    return out, pd.concat(classement)


def kpi_test(kpi):
    d, lignes, preds = kpi
    vue = replace(d, train=lignes.reset_index(drop=True))
    p0 = {n: preds[n].reset_index(drop=True) for n in ["naif"] + MODELES_RETENUS["kpi_euros"]["alertes"]}
    tableau, valeurs = EV.kpi_euros(vue, p0)
    return tableau.drop(columns=["perte mars 2020 pour 1 M€"]), valeurs   # perte mars 2020 : sans objet sur 2023+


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


def _refuser_si_deja_lance(dossier):
    for f in (FICHIER_TEMOIN, FICHIER_TEST):
        if (dossier / f).exists():
            raise SystemExit(f"REFUS : {dossier / f} existe déjà. Le test final ne se lance qu'UNE fois (règle anti-fuite 5) ; "
                             "ne pas supprimer ce fichier pour relancer (procédure en cas de plantage : protocole, § 4).")


def lancer(chemin_donnees=PROPRE, dossier=RES, chemin_brut=MEGE_BRUT, chemin_historique=VARIABLES_MARCHE, essai=False):
    """essai=False : le vrai test (vraies données, docs/resultats, tag gel-avant-test, une seule fois).
    essai=True  : répétition sur un dataset FACTICE, dans un dossier hors de docs/ ; pas de contrôle git."""
    chemin_donnees, dossier = Path(chemin_donnees).resolve(), Path(dossier).resolve()
    if essai:
        if chemin_donnees == PROPRE.resolve():
            raise SystemExit("REFUS : --essai ne s'utilise qu'avec un dataset factice (--chemin-donnees), pas le vrai.")
        if dossier.is_relative_to((RACINE / "docs").resolve()):
            raise SystemExit("REFUS : --essai écrit hors de docs/ (choisir un dossier temporaire).")
    else:
        if (chemin_donnees != PROPRE.resolve() or dossier != RES.resolve()
                or Path(chemin_brut).resolve() != MEGE_BRUT.resolve()
                or Path(chemin_historique).resolve() != VARIABLES_MARCHE.resolve()):
            raise SystemExit("REFUS : le vrai test lit data/final/mege2026_propre.parquet et écrit dans docs/resultats ; "
                             "pour un dataset factice, utiliser --essai.")
        verifier_git()
    _refuser_si_deja_lance(dossier)
    verifier_reglages()
    # --- toutes les gardes sont passées : lecture des données (le test n'est pas encore lu)
    propre = pd.read_parquet(chemin_donnees)
    propre["date"] = pd.to_datetime(propre["date"])
    verifier_colonnes(propre)
    historique = historique_marche(chemin_historique)

    commit = _commit()
    lance = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    dossier.mkdir(parents=True, exist_ok=True)
    with open(dossier / FICHIER_TEMOIN, "x", encoding="utf-8") as f:   # "x" : échoue si le fichier existe déjà
        f.write(f"Test final lancé le {lance} · commit {commit} · {'ESSAI (dataset factice)' if essai else 'VRAIES DONNÉES'}\n"
                f"données : {chemin_donnees}\n")
    DATES_TEST.clear()

    lignes_cl, kpi = classification(propre, historique)
    lignes_rg, classement = regression(propre, historique)
    lignes_ns = stabilite_regimes(charger_x(chemin_brut))
    kpi_tab, kpi_mensuel = kpi_test(kpi)

    mois = sorted(DATES_TEST)
    infos = {"periode": f"test {DEBUT_TEST[:7]} ->", "entrainement": ENTRAINEMENT, "commit": commit,
             "date_lancement": lance}
    periode = {"debut_test": pd.Timestamp(mois[0]).strftime("%Y-%m-%d"), "fin_test": pd.Timestamp(mois[-1]).strftime("%Y-%m-%d"),
               "nb_mois_test": len(mois)}
    res = pd.DataFrame(lignes_cl + lignes_rg + lignes_ns).assign(**periode, **infos)
    kpi_tab.round(4).rename_axis("strategie").reset_index().assign(**infos).to_csv(dossier / FICHIER_KPI, index=False)
    kpi_mensuel.round(0).rename_axis("date").to_csv(dossier / FICHIER_KPI_MENSUEL)
    classement.round(4).assign(**infos).to_csv(dossier / FICHIER_CLASSEMENT, index=False)
    res.round(4).to_csv(dossier / FICHIER_TEST, index=False)   # écrit en dernier : sa présence = test complet
    with pd.option_context("display.width", 250, "display.max_rows", 400, "display.max_columns", 20,
                           "display.float_format", "{:.3f}".format):
        print(res.pivot_table(index=["cible", "mode", "modele"], columns="metrique", values="valeur").dropna(how="all", axis=1))
        print("\n", kpi_tab, "\n\n", classement)
    print(f"\nPériode du test : {periode['debut_test']} -> {periode['fin_test']} ({periode['nb_mois_test']} mois)")
    print(f"Test final écrit : {dossier / FICHIER_TEST}")
    return {"resultats": res, "kpi": kpi_tab, "kpi_mensuel": kpi_mensuel, "classement": classement}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Test final 2023+, passage unique.")
    ap.add_argument("--essai", action="store_true",
                    help="répétition sur un dataset FACTICE : exige --chemin-donnees et --dossier-resultats hors de docs/")
    ap.add_argument("--chemin-donnees", default=None, help="(--essai) dataset factice au format de mege2026_propre")
    ap.add_argument("--dossier-resultats", default=None, help="(--essai) dossier temporaire où écrire test_final*")
    ap.add_argument("--chemin-brut", default=MEGE_BRUT, help="pour les régimes (variables X seulement)")
    ap.add_argument("--chemin-historique", default=VARIABLES_MARCHE, help="vol_1m / vol_3m depuis 2015 (X seulement)")
    a = ap.parse_args()
    if a.essai and (a.chemin_donnees is None or a.dossier_resultats is None):
        ap.error("--essai exige --chemin-donnees et --dossier-resultats")
    if not a.essai and (a.chemin_donnees or a.dossier_resultats):
        ap.error("le vrai test n'accepte ni --chemin-donnees ni --dossier-resultats (utiliser --essai pour un dataset factice)")
    lancer(a.chemin_donnees or PROPRE, a.dossier_resultats or RES, a.chemin_brut, a.chemin_historique, essai=a.essai)
