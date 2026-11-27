"""Prétraitement MEGE-2026 (rôle A · Mohamed) : nettoyage, découpage anti-fuite, Pipeline.

Règles issues des consignes de Zakaria (19/11) :
- noms de chemins, cibles, catégorielles et dates viennent de src.config ;
- ETF pays et entreprises sont traités séparément ("etf_pays", "entreprise"), ou en mode
  "commun" avec uniquement les variables communes aux deux ;
- une case vide structurelle (PIB d'Apple) n'est JAMAIS imputée par une médiane ;
- toute statistique (médiane, quantiles, moyenne) est apprise sur 2016-2021 seulement ;
- l'embargo 2022 est verrouillé par un assert.
"""
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORIELLES, DEBUT_TEST, FIN_TRAIN, IDENTIFIANTS, MEGE_BRUT, VARIABLES_MARCHE
from src.outils import noter_probleme

FIN_TRAIN, DEBUT_TEST = pd.Timestamp(FIN_TRAIN), pd.Timestamp(DEBUT_TEST)
# Variables explicatives catégorielles du modèle (CONVENTIONS.md / planning : secteur et région).
# `type` est fixé par le mode, `pays` identifierait l'ETF lui-même : ils restent hors du modèle.
CAT_MODELE = ["secteur", "region"]
# Niveaux bruts de l'étape 2 : dépendent de l'échelle de l'actif et dérivent dans le temps, pas des variables.
NIVEAUX_BRUTS = ["prix", "prix_brut", "dividende", "volume", "trends",  # trends : note 0-100 relative au pic de 2016-2026 = fuite
                 "brent", "dollar", "cuivre"]  # niveaux qui dérivent dans le temps (le modèle « reconnaît l'époque») ; on garde leurs _var_1m / _var_3m
SEUIL_VIDE = 0.40
# Indicateurs de vide qui disent surtout l'époque (une « horloge ») : exclus des modèles, comme les niveaux bruts.
# manque_log_taille vaut 1 pour 69 % des lignes d'entreprises en 2016, 24-31 % en 2017-2018, 2-7 % ensuite
# (nombre d'actions Yahoo absent des vieilles années, et Embraer après son changement de ticker). log_taille reste.
MANQUE_EXCLUS = {"manque_log_taille"}
TYPES_MODELISES = ("etf_pays", "entreprise")

# L'embargo de 2022 ne se raccourcit jamais, même pour gagner des données.
assert DEBUT_TEST - FIN_TRAIN >= pd.Timedelta(days=360), "Embargo de 12 mois non respecté : ne pas toucher à 2022"


def charger(chemin=MEGE_BRUT) -> pd.DataFrame:
    df = pd.read_parquet(chemin)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


def colonnes_numeriques(df) -> list:
    exclues = set(IDENTIFIANTS) | set(CATEGORIELLES) | set(NIVEAUX_BRUTS)
    return [c for c in df.columns if c not in exclues and not c.startswith(("y_", "manque_"))
            and pd.api.types.is_numeric_dtype(df[c])]


def horizon_cible(cible: str) -> int:
    """Horizon en mois de la cible (y_ret_12m -> 12, y_vol_haute / y_bat_marche -> 1)."""
    m = re.search(r"_(\d+)m$", cible)
    return int(m.group(1)) if m else 1


# ------------------------------------------------------------------ applicabilité
def applicabilite(df) -> dict:
    """Colonnes applicables à chaque type : au plus 40 % de vides sur le TRAIN de ce type.

    Une colonne vide à 100 % pour les entreprises (PIB du pays) est 'non applicable' : ce n'est
    pas une donnée manquante, elle sort du modèle des entreprises au lieu d'être remplie.
    """
    feats = colonnes_numeriques(df)
    tr = df[df["date"] <= FIN_TRAIN]
    res = {t: [c for c in feats if tr.loc[tr["type"] == t, c].isna().mean() <= SEUIL_VIDE] for t in TYPES_MODELISES}
    res["commun"] = [c for c in feats if c in res["etf_pays"] and c in res["entreprise"]]
    return res


# ------------------------------------------------------------------------ nettoyage
def nettoyer(df, verbose=True) -> pd.DataFrame:
    """Table propre : colonnes inutilisables retirées, manque_*, ffill(limit=2) par ticker.

    Rien n'est imputé par une médiane ici (c'est le travail du Pipeline, sur le train).
    Les rendements extrêmes (> ±50 %) sont signalés mais conservés (vrais krachs).
    """
    df = df[df["type"].isin(TYPES_MODELISES)].sort_values(["ticker", "date"]).copy()
    appl = applicabilite(df)
    feats = colonnes_numeriques(df)
    utiles = [c for c in feats if c in appl["etf_pays"] or c in appl["entreprise"]]
    retirees = [c for c in feats if c not in utiles]
    if verbose:
        print(f"Colonnes retirées (> {SEUIL_VIDE:.0%} vides pour les deux types) : {retirees}")
    df = df.drop(columns=retirees)

    # Début de chaque source (première date observée, tous actifs confondus) : GDELT commence en 2017 (2018 pour
    # le ratio de volume, qui demande 12 mois d'historique). Un vide AVANT ce début ne dit rien sur l'actif :
    # il dirait seulement « on est en 2016-2017 », une horloge que le modèle apprendrait à tort (vu le 23/11/2026 :
    # manque_gdelt_volume_ratio_ent était la 2e variable de la forêt pour y_vol_haute). Pas de manque_* pour eux.
    debut_source = {c: df.loc[df[c].notna(), "date"].min() for c in utiles}
    for c in utiles:  # manque_* = vide ALORS QUE la colonne s'applique à ce type ET que la source existait déjà
        types_ok = [t for t in TYPES_MODELISES if c in appl[t]]
        masque = df[c].isna() & df["type"].isin(types_ok) & (df["date"] >= debut_source[c])
        if masque.any():
            df[f"manque_{c}"] = masque.astype(int)

    df[utiles] = df.groupby("ticker")[utiles].ffill(limit=2)  # jamais de bfill

    extremes = df.loc[df["ret_1m"].abs() > 0.5, ["date", "ticker", "ret_1m"]] if "ret_1m" in df else []
    if verbose and len(extremes):
        print(f"{len(extremes)} rendements mensuels au-delà de ±50 % conservés (vrais krachs ?) :")
        print(extremes.to_string(index=False))
        noter_probleme("nettoyage", f"{len(extremes)} actifs-mois", "rendement mensuel > ±50 % conservé", "À confirmer contre les sources")
    return df.reset_index(drop=True)


def rapport_vides(df) -> dict:
    feats = colonnes_numeriques(df)
    return {"par_colonne": df[feats].isna().mean().sort_values(ascending=False),
            "par_actif": df.groupby("ticker")[feats].apply(lambda g: g.isna().mean().mean()).sort_values(ascending=False)}


# ------------------------------------------------------- historique des variables (références)
def historique_marche(chemin=VARIABLES_MARCHE) -> pd.DataFrame:
    """vol_1m et vol_3m de chaque actif depuis 2015 (table de l'étape 3), toutes dates : des VARIABLES connues
    à la fin du mois M, aucune cible. Sert aux références (persistance, HAR) dont les fenêtres glissantes doivent
    voir tout l'historique de l'actif, comme le seuil de la cible y_vol_haute (étape 8), au lieu de repartir de
    zéro au début du morceau reçu (train qui commence en 2016, ou test qui commence en 2023)."""
    h = pd.read_parquet(chemin, columns=["date", "ticker", "vol_1m", "vol_3m"])
    h["date"] = pd.to_datetime(h["date"]).astype("datetime64[ns]")
    h["ticker"] = h["ticker"].astype(object)
    assert not h.duplicated(["ticker", "date"]).any(), "historique : doublon date + ticker"
    return h.sort_values(["ticker", "date"]).reset_index(drop=True)


def aligner(frame, h, colonne) -> pd.Series:
    """Valeur de `colonne` (calculée sur l'historique h) pour chaque ligne de frame (clé ticker + date)."""
    cle = frame[["ticker", "date"]].astype({"ticker": object, "date": "datetime64[ns]"})
    out = cle.merge(h[["ticker", "date", colonne]], on=["ticker", "date"], how="left", validate="many_to_one")
    assert len(out) == len(frame), "alignement sur l'historique : nombre de lignes changé"
    return pd.Series(out[colonne].to_numpy(), index=frame.index, name=colonne)


# ------------------------------------------------------------------------ découpage
def decouper(df, cible):
    """Train <= FIN_TRAIN, embargo (2022), test >= DEBUT_TEST. Lignes sans cible retirées."""
    d = df.dropna(subset=[cible]).sort_values(["date", "ticker"])
    train = d[d["date"] <= FIN_TRAIN].copy()
    test = d[d["date"] >= DEBUT_TEST].copy()
    h = horizon_cible(cible)
    assert train["date"].max() + pd.DateOffset(months=h) < DEBUT_TEST, "la cible du train déborde sur le test"
    assert test["date"].min() >= DEBUT_TEST and train.index.intersection(test.index).empty
    return train, test


def splits_temporels(dates: pd.Series, n_splits=5, gap_mois=1, min_train_mois=6):
    """Validation temporelle sur le TRAIN pour un panel (plusieurs actifs par date).

    Fenêtre extensible ; `gap_mois` mois retirés avant chaque bloc de validation pour que la
    cible du dernier mois d'entraînement ne recoupe pas la validation (gap = horizon de la cible).
    À passer à GridSearchCV(cv=list(splits_temporels(...))) le samedi.
    """
    dates = pd.Series(dates).reset_index(drop=True)
    mois = np.sort(dates.unique())
    blocs = np.array_split(np.arange(len(mois)), n_splits + 1)
    for i in range(1, n_splits + 1):
        debut_val = blocs[i][0]
        mois_train = mois[: max(debut_val - gap_mois, 0)]
        mois_val = mois[blocs[i]]
        if len(mois_train) < min_train_mois:  # avec un gap de 12 mois, les premiers plis n'ont pas assez d'historique
            continue
        yield np.flatnonzero(dates.isin(mois_train)), np.flatnonzero(dates.isin(mois_val))


# --------------------------------------------------------------------------- Pipeline
class Winsorizer(BaseEstimator, TransformerMixin):
    """Coupe aux quantiles 1 % / 99 % appris sur l'entraînement."""

    def __init__(self, bas=0.01, haut=0.99):
        self.bas, self.haut = bas, haut

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.bornes_bas_, self.bornes_haut_ = np.nanquantile(X, self.bas, axis=0), np.nanquantile(X, self.haut, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.bornes_bas_, self.bornes_haut_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def faire_pipeline(modele, num_cols, cat_cols=None) -> Pipeline:
    """ColumnTransformer + modèle dans le même Pipeline : tout est appris sur le train.

    keep_empty_features=True : dans les premiers plis de la validation (train = 2016 seulement), les variables
    GDELT sont entièrement vides (la source commence en 2017). Sans cette option, l'imputer les supprimait en
    affichant « Skipping features without any observed values » des dizaines de fois. Avec, elles valent 0 après
    imputation dans ces plis-là : une colonne constante, que les modèles ignorent. Résultats inchangés ailleurs.
    """
    cat_cols = [] if cat_cols is None else cat_cols
    num = Pipeline([("imputation", SimpleImputer(strategy="median", keep_empty_features=True)),
                    ("winsor", Winsorizer()), ("echelle", StandardScaler())])
    cat = Pipeline([("imputation", SimpleImputer(strategy="constant", fill_value="inconnu")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    blocs = [("num", num, num_cols)] + ([("cat", cat, cat_cols)] if cat_cols else [])
    return Pipeline([("prep", ColumnTransformer(blocs, remainder="drop")), ("modele", modele)])


# --------------------------------------------------------------------- jeu de données
@dataclass
class Donnees:
    cible: str
    mode: str
    num_cols: list
    cat_cols: list
    train: pd.DataFrame
    _test: pd.DataFrame
    _nb_lectures_test: int = field(default=0, init=False, repr=False)  # garde : test() ne s'appelle qu'une fois

    @property
    def X_train(self): return self.train[self.num_cols + self.cat_cols]

    @property
    def y_train(self): return self.train[self.cible].astype(int) if self.train[self.cible].isin([0, 1]).all() else self.train[self.cible]

    def test(self):
        """À n'appeler qu'UNE fois, à la fin (src/test_final.py). Retourne X_test, y_test. Un 2e appel sur le même
        objet lève une erreur (règle anti-fuite 5 : le test sert une seule fois)."""
        if self._nb_lectures_test:
            raise RuntimeError(f"Donnees.test() déjà appelé pour ({self.cible}, {self.mode}) : le test ne se lit qu'une fois")
        self._nb_lectures_test += 1
        t = self._test
        return t[self.num_cols + self.cat_cols], (t[self.cible].astype(int) if t[self.cible].isin([0, 1]).all() else t[self.cible])


def preparer(df_propre, cible, mode="commun") -> Donnees:
    """mode : 'etf_pays', 'entreprise' ou 'commun' (variables communes aux deux types)."""
    assert mode in (*TYPES_MODELISES, "commun")
    d = df_propre if mode == "commun" else df_propre[df_propre["type"] == mode]
    cols = applicabilite(df_propre)[mode]
    num = cols + [f"manque_{c}" for c in cols if f"manque_{c}" in d.columns and f"manque_{c}" not in MANQUE_EXCLUS]
    cats = [c for c in CAT_MODELE if c in d.columns and d[c].nunique(dropna=True) > 1]
    d = d.copy()
    d[cats] = d[cats].astype(object)
    train, test = decouper(d, cible)
    return Donnees(cible, mode, num, cats, train, test)
