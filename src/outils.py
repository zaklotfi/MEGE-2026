"""Petites fonctions partagées par les scripts du rôle A (Mohamed).

Chemins, dates et listes viennent de src/config.py ; les noms de colonnes de docs/dictionnaire_variables.md.
"""
import pandas as pd

from src.config import ACTIFS, MANUEL, RACINE

PROBLEMES = RACINE / "problemes.md"
COLONNES_ACTIFS = ["ticker", "nom", "type", "pays", "zone", "region", "secteur"]


def noter_probleme(etape, actif, probleme, decision="À décider en équipe"):
    """Ajoute une ligne au tableau de problemes.md (Date | Qui | Étape | Actif | Problème | Décision)."""
    nettoyer = lambda t: str(t).replace("|", "/").replace("\n", " ")
    ligne = f"| {pd.Timestamp.today():%Y-%m-%d} | Mohamed | {etape} | {nettoyer(actif)} | {nettoyer(probleme)} | {nettoyer(decision)} |\n"
    existant = PROBLEMES.read_text(encoding="utf-8") if PROBLEMES.exists() else ""
    # Même problème déjà noté (quelle que soit la date) : on ne le réécrit pas à chaque relance d'un script/notebook
    if f"| {etape} | {nettoyer(actif)} | {nettoyer(probleme)} |" in existant:
        return
    with open(PROBLEMES, "a", encoding="utf-8") as f:
        if existant and not existant.endswith("\n"):
            f.write("\n")
        f.write(ligne)


def lire_actifs() -> pd.DataFrame:
    a = pd.read_csv(ACTIFS)
    absentes = set(COLONNES_ACTIFS) - set(a.columns)
    assert not absentes, f"data/actifs.csv : colonnes absentes {sorted(absentes)}"
    assert set(a["type"]) <= {"etf_pays", "entreprise", "reference"}, "valeur inattendue dans la colonne type"
    assert a["ticker"].is_unique, "ticker en double dans actifs.csv"
    return a


def lire_mots_cles() -> pd.DataFrame:
    """data/raw/manuel/mots_cles.csv (ticker, mot_cle, source). Créé à partir de `nom` s'il n'existe pas :
    à relire et corriger à la main (le nom d'une entreprise est parfois ambigu : « Apple », « Visa »...)."""
    chemin = MANUEL / "mots_cles.csv"
    if not chemin.exists():
        a = lire_actifs()
        e = a[a["type"] == "entreprise"]
        MANUEL.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"ticker": e["ticker"], "mot_cle": e["nom"], "source": "nom de l'entreprise (à vérifier)"}
                     ).to_csv(chemin, index=False)
        print(f"{chemin} créé à partir des noms : relis-le avant de lancer GDELT et Trends.")
    mk = pd.read_csv(chemin).dropna(subset=["mot_cle"])
    return mk[mk["mot_cle"].astype(str).str.strip() != ""].reset_index(drop=True)


def fin_de_mois(x: pd.DataFrame | pd.Series):
    """Dernière observation de chaque mois (dernier jour de bourse), datée du dernier jour calendaire."""
    dernier = x.groupby(x.index.to_period("M")).tail(1).copy()
    dernier.index = (dernier.index + pd.offsets.MonthEnd(0)).normalize()
    return dernier
