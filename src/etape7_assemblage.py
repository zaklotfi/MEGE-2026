"""Étape 7 · Assemblage (Zakaria) -> data/interim/table_fusionnee.parquet (une ligne par date + ticker).

    python -m src.etape7_assemblage

Principe : on part de la table des prix (une ligne par actif et par mois) et on y colle chaque pièce
du puzzle, toujours en jointure « left » : la base ne gagne ni ne perd jamais de ligne. Une pièce
absente (pas encore livrée) est simplement sautée : on relancera ce script quand elle arrivera.

Ordre (schéma MEGE-2026, étape 7) :
  1. Base : prix mensuels, sans EEM ni URTH, à partir de 2016-01-31.
  2. + actifs.csv (ticker)                                    -> nom, type, pays, zone, region, secteur
  3. + variables_marche, variables_entreprises (date + ticker)
  4. + news_entreprises, finbert, trends (date + ticker)
  5. + variables_mondiales (date)
  6. + macro, GPR/EPU, news pays : merge_asof (date + pays)   -> dernière valeur CONNUE à la date
  7. + élections, notes de crédit : merge_asof ; + compléments entreprises ; + calendrier
  8. Rangs du mois par type d'actif (rank pct)
  9. Contrôles anti-fuite (5 points)
"""
import pandas as pd

from src.config import (ACTIFS, COMPLEMENTS_ENTREPRISES, COMPLEMENTS_PAYS, DEBUT_DATASET, FINBERT, INTERIM,
                        MACRO_PAYS, NEWS_ENTREPRISES, NEWS_PAYS, PRIX_MENSUELS, REFERENCES, RISQUE_PAYS,
                        TABLE_FUSIONNEE, TRENDS, VARIABLES_ENTREPRISES, VARIABLES_MARCHE, VARIABLES_MONDIALES)

# Tables par clé. Pour les tables pays : écart maximal entre la date de la ligne et la dernière valeur connue.
TABLES_TICKER = [VARIABLES_MARCHE, VARIABLES_ENTREPRISES, NEWS_ENTREPRISES, FINBERT, TRENDS, COMPLEMENTS_ENTREPRISES]
TABLES_PAYS = {
    MACRO_PAYS: pd.Timedelta(days=550),        # annuelle : une valeur reste la dernière connue ~ 1 an et demi
    RISQUE_PAYS: pd.Timedelta(days=40),        # mensuelle (GPR, EPU déjà décalés d'un mois par l'étape 6)
    NEWS_PAYS: pd.Timedelta(days=40),          # mensuelle (GDELT pays)
    COMPLEMENTS_PAYS: pd.Timedelta(days=4000),  # élections, notes : valables jusqu'à l'annonce suivante
}
RANGS = ["ret_1m", "ret_3m", "mom_12_1", "vol_3m"]  # dictionnaire, § 7 (liste de départ, à valider)
CLES = {"date", "ticker", "pays"}


def lire(chemin) -> pd.DataFrame | None:
    """Lit une table d'interim ; None si elle n'est pas encore livrée."""
    if not chemin.exists():
        print(f"  ·  {chemin.name:32s} absente : sautée (à ajouter quand elle sera livrée)")
        return None
    t = pd.read_parquet(chemin)
    t["date"] = pd.to_datetime(t["date"]).astype("datetime64[ns]")  # même précision partout (merge_asof l'exige)
    return t


def verifier(avant: pd.DataFrame, apres: pd.DataFrame, nom: str):
    """Après chaque jointure : même nombre de lignes, aucun doublon date + ticker."""
    assert len(apres) == len(avant), f"{nom} : {len(avant)} -> {len(apres)} lignes (doublons dans la table jointe ?)"
    assert not apres.duplicated(["date", "ticker"]).any(), f"{nom} : doublons date + ticker"


def sans_conflit(base: pd.DataFrame, t: pd.DataFrame, nom: str):
    """Deux tables ne doivent jamais apporter la même colonne (sinon pandas crée _x et _y en silence)."""
    communes = (set(base.columns) & set(t.columns)) - CLES
    assert not communes, f"{nom} : colonnes déjà présentes {sorted(communes)}"


def joindre(base, t, cles, nom):
    sans_conflit(base, t, nom)
    assert not t.duplicated(cles).any(), f"{nom} : doublons sur {cles}"
    out = base.merge(t, on=cles, how="left")
    verifier(base, out, nom)
    print(f"  +  {nom:32s} {t.shape[1] - len(cles):2d} colonnes")
    return out


def joindre_asof(base, t, tolerance, nom):
    """Dernière valeur connue À la date (direction="backward") : jamais une valeur future."""
    sans_conflit(base, t, nom)
    t = t.dropna(subset=["pays"]).sort_values("date")
    assert not t.duplicated(["date", "pays"]).any(), f"{nom} : doublons date + pays"
    out = pd.merge_asof(base.sort_values("date"), t, on="date", by="pays",
                        direction="backward", tolerance=tolerance)
    out = out.sort_values(["ticker", "date"]).reset_index(drop=True)
    verifier(base, out, nom)
    print(f"  +  {nom:32s} {t.shape[1] - 2:2d} colonnes (merge_asof, au plus {tolerance.days} jours en arrière)")
    return out


def construire():
    print("Assemblage MEGE-2026")
    # 1. Base : prix mensuels, sans les références (elles ne sont pas prédites)
    prix = lire(PRIX_MENSUELS)
    base = prix[~prix["ticker"].isin(REFERENCES.values()) & (prix["date"] >= DEBUT_DATASET)]
    base = base.sort_values(["ticker", "date"]).reset_index(drop=True)
    assert not base.duplicated(["date", "ticker"]).any()
    print(f"  base : {len(base)} lignes, {base['ticker'].nunique()} actifs, "
          f"{base['date'].min():%Y-%m} -> {base['date'].max():%Y-%m}")

    # 2. Identité de chaque actif
    actifs = pd.read_csv(ACTIFS)
    base = joindre(base, actifs, ["ticker"], "actifs.csv")
    assert base["type"].notna().all(), "un ticker des prix est absent de actifs.csv"

    # 3-4. Tables date + ticker
    for chemin in TABLES_TICKER:
        t = lire(chemin)
        if t is not None:
            base = joindre(base, t, ["date", "ticker"], chemin.name)

    # 5. Variables mondiales (une valeur par mois, la même pour tous les actifs)
    t = lire(VARIABLES_MONDIALES)
    if t is not None:
        base = joindre(base, t, ["date"], VARIABLES_MONDIALES.name)

    # 6-7. Tables pays : dernière valeur connue à la date
    for chemin, tolerance in TABLES_PAYS.items():
        t = lire(chemin)
        if t is not None:
            base = joindre_asof(base, t, tolerance, chemin.name)

    # 7. Calendrier
    base["mois"] = base["date"].dt.month
    base["janvier"] = (base["mois"] == 1).astype(int)

    # 8. Rangs du mois parmi les actifs du même type (0 = le plus bas, 1 = le plus haut)
    for v in RANGS:
        if v in base:
            base[f"rang_{v}"] = base.groupby(["date", "type"])[v].rank(pct=True)

    controles_anti_fuite(base)
    base = base.sort_values(["ticker", "date"]).reset_index(drop=True)
    INTERIM.mkdir(parents=True, exist_ok=True)
    base.to_parquet(TABLE_FUSIONNEE)
    print(f"table_fusionnee : {base.shape[0]} lignes x {base.shape[1]} colonnes -> {TABLE_FUSIONNEE.name}")
    return base


def controles_anti_fuite(t: pd.DataFrame):
    """Les 5 points de CONVENTIONS.md. Ceux qu'un programme peut vérifier sont vérifiés ; les autres sont rappelés."""
    print("Liste anti-fuite :")
    # 1. Disponibilité : toutes les dates en fin de mois, et aucune date au-delà du dernier mois complet
    assert (t["date"] == t["date"] + pd.offsets.MonthEnd(0)).all(), "date hors fin de mois"
    dernier_complet = pd.Timestamp.today().normalize() - pd.offsets.MonthEnd(1)
    assert t["date"].max() <= dernier_complet, "mois en cours (incomplet) présent"
    print("  [x] 1. dates en fin de mois, pas de mois incomplet")
    # 2. Décalages des sources : appliqués dans les étapes 5 et 6 (juillet A+1, GPR/EPU/cuivre +1 mois)
    print("  [x] 2. décalages : faits à la source (étapes 5, 6) ; jointures pays en merge_asof backward")
    # 3. Aucune cible à ce stade (elles sont créées à l'étape 8)
    assert not [c for c in t.columns if c.startswith("y_")], "une colonne y_* existe avant l'étape 8"
    print("  [x] 3. aucune colonne y_* avant l'étape 8")
    # 4. Jointures : left + assert (vérifié après chaque jointure) ; une ligne par date + ticker
    assert not t.duplicated(["date", "ticker"]).any()
    print("  [x] 4. jointures left, nombre de lignes constant, aucun doublon date + ticker")
    # 5. Ajustements (imputation, échelle, ACP…) : seulement dans le Pipeline, sur le train
    print("  [x] 5. aucune valeur remplie ici : imputation et échelle dans le Pipeline (train seulement)")


if __name__ == "__main__":
    construire()
