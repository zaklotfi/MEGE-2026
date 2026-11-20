"""
Étape 5 · Variables mondiales (rôle B, Abdellah)

    python -m src.etape5_mondial

Sources :
  - FRED (clé FRED_API_KEY dans .env) : VIX, indice du dollar, pente des taux US (10 ans - 2 ans),
    pétrole Brent, cuivre.
  - Fama-French (bibliothèque de Kenneth French) : facteurs mensuels, divisés par 100.

Ce que fait le script :
  1. Télécharge chaque série et la sauve TELLE QUELLE dans data/raw/fred/ et data/raw/fama_french/.
  2. Relit le brut, prend la dernière valeur de chaque mois (datée du dernier jour du mois).
  3. Décale le cuivre d'un mois (publié avec retard) : la valeur de mars est placée en avril.
  4. Calcule les variations sur 1 et 3 mois (en décimal ; en différence pour pente_taux).
  5. Retire le mois en cours (incomplet). Aucune valeur vide n'est remplie.
  6. Contrôles : VIX de fin mars 2020 (environ 53,5) et dernier mois disponible de chaque variable.

Livrable : VARIABLES_MONDIALES (data/interim/variables_mondiales.parquet), clé = date.
Colonnes : vix, dollar, pente_taux, brent, cuivre, leurs _var_1m et _var_3m,
           ff_mkt_rf, ff_smb, ff_hml, ff_rmw, ff_cma, ff_rf.
"""
from __future__ import annotations

import io
import zipfile

import pandas as pd

from src.config import DEBUT, FRED_API_KEY, VARIABLES_MONDIALES
from src.outils_b import dernier_mois_complet, dossier_raw, en_fin_de_mois, noter_probleme, sauver, telecharger

ETAPE = "5"
URL_FRED = "https://api.stlouisfed.org/fred/series/observations"

# colonne -> (série FRED, type de variation, décalage en mois)
SERIES_FRED = {
    "vix":        ("VIXCLS",       "pct",  0),  # volatilité implicite du S&P 500, journalière
    "dollar":     ("DTWEXBGS",     "pct",  0),  # indice large du dollar, journalier
    "pente_taux": ("T10Y2Y",       "diff", 0),  # taux 10 ans - taux 2 ans US (points de %), journalier
    "brent":      ("DCOILBRENTEU", "pct",  0),  # Brent ($/baril), journalier
    "cuivre":     ("PCOPPUSDM",    "pct",  1),  # cuivre ($/t), moyenne mensuelle FMI, publiée en retard
}

# Fichier Fama-French (5 facteurs, mensuel). Le dictionnaire indique « jeu de facteurs à valider » :
# on prend les facteurs des marchés ÉMERGENTS (le cœur du projet). Pour les marchés développés, remplacer
# Emerging par Developed dans l'adresse ci-dessous (décision d'équipe, notée dans problemes.md).
URL_FAMA_FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Emerging_5_Factors_CSV.zip"


# ======================================================== téléchargement (brut gardé tel quel)
def telecharger_fred(serie: str) -> None:
    r = telecharger(URL_FRED, params={"series_id": serie, "api_key": FRED_API_KEY,
                                      "file_type": "json", "observation_start": DEBUT})
    obs = pd.DataFrame(r.json()["observations"])[["date", "value"]]
    obs.to_csv(dossier_raw("fred") / f"{serie}.csv", index=False)


def telecharger_fama_french() -> None:
    r = telecharger(URL_FAMA_FRENCH)
    (dossier_raw("fama_french") / URL_FAMA_FRENCH.rsplit("/", 1)[-1]).write_bytes(r.content)


# ======================================================== lecture du brut et transformation
def lire_fred(serie: str) -> pd.Series:
    """FRED écrit « . » pour une valeur manquante : on la lit comme vide (NaN)."""
    brut = pd.read_csv(dossier_raw("fred") / f"{serie}.csv", dtype=str)
    s = pd.Series(pd.to_numeric(brut["value"], errors="coerce").values, index=pd.to_datetime(brut["date"]))
    return s.sort_index()


def passer_en_mensuel(s: pd.Series, decalage: int = 0) -> pd.Series:
    """Dernière valeur disponible du mois, datée du dernier jour du mois ; décalage éventuel."""
    s = s.dropna()
    mensuel = s.groupby(en_fin_de_mois(s.index)).last()
    if decalage:
        mensuel.index = en_fin_de_mois(mensuel.index + pd.offsets.MonthEnd(decalage))
    return mensuel


def ajouter_variations(df: pd.DataFrame, col: str, type_var: str) -> None:
    """col_var_1m et col_var_3m : en décimal (0,05 = +5 %), ou en différence pour pente_taux."""
    for k in (1, 3):
        precedent = df[col].shift(k)
        df[f"{col}_var_{k}m"] = df[col] / precedent - 1 if type_var == "pct" else df[col] - precedent


def lire_fama_french(texte: str) -> pd.DataFrame:
    """
    Le CSV Fama-French a un en-tête de texte, puis le bloc MENSUEL (lignes AAAAMM), puis un bloc
    annuel. On garde le bloc mensuel et on divise par 100 (les fichiers sont en %).
    """
    lignes = texte.splitlines()
    debut = next(i for i, l in enumerate(lignes) if "Mkt-RF" in l)
    colonnes = [c.strip() for c in lignes[debut].split(",")][1:]
    donnees = []
    for l in lignes[debut + 1:]:
        champs = [c.strip() for c in l.split(",")]
        if len(champs[0]) != 6 or not champs[0].isdigit():
            break
        donnees.append(champs)
    df = pd.DataFrame(donnees, columns=["mois"] + colonnes)
    df.index = en_fin_de_mois(pd.to_datetime(df.pop("mois"), format="%Y%m"))
    df = df.apply(pd.to_numeric, errors="coerce") / 100
    df.columns = ["ff_" + c.lower().replace("-", "_") for c in df.columns]
    return df


def lire_fama_french_brut() -> pd.DataFrame:
    chemin = dossier_raw("fama_french") / URL_FAMA_FRENCH.rsplit("/", 1)[-1]
    with zipfile.ZipFile(io.BytesIO(chemin.read_bytes())) as z:
        nom = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        return lire_fama_french(z.read(nom).decode("latin-1"))


def construire_table(series: dict[str, pd.Series], ff: pd.DataFrame | None) -> pd.DataFrame:
    df = pd.DataFrame(index=pd.date_range(DEBUT, dernier_mois_complet(), freq="ME"))
    for col, (_, type_var, decalage) in SERIES_FRED.items():
        if col in series:
            df[col] = passer_en_mensuel(series[col], decalage)
            ajouter_variations(df, col, type_var)
    if ff is not None:
        df = df.join(ff[[c for c in ff.columns if c in ("ff_mkt_rf", "ff_smb", "ff_hml", "ff_rmw", "ff_cma", "ff_rf")]])
    df.index.name = "date"
    return df.reset_index()


# ======================================================== contrôles
def controler(df: pd.DataFrame) -> None:
    t = df.set_index("date")
    if "vix" in t and pd.Timestamp("2020-03-31") in t.index:
        v = t.loc["2020-03-31", "vix"]
        print(f"\nContrôle : VIX fin mars 2020 = {v:.2f} (attendu environ 53,5) -> {'OK' if abs(v - 53.5) < 1 else 'À VÉRIFIER'}")
        if abs(v - 53.5) >= 1:
            noter_probleme(ETAPE, "vix", f"VIX fin mars 2020 = {v:.2f}, attendu environ 53,5")
    attendu = dernier_mois_complet()
    print(f"Dernier mois attendu : {attendu.date()}")
    for col in [c for c in t.columns if not c.endswith(("_var_1m", "_var_3m"))]:
        dernier = t[col].last_valid_index()
        etat = "OK" if dernier == attendu else "en retard"
        print(f"  {col:<12} dernier mois rempli : {dernier.date() if dernier is not None else '-'}  {etat}")
        if etat != "OK":
            noter_probleme(ETAPE, col, f"dernier mois disponible {dernier.date() if dernier is not None else 'aucun'} "
                                       f"(attendu {attendu.date()}) : laissé vide, pas de remplissage",
                           "Normal pour Fama-French (publié avec 1-2 mois de retard) ; sinon à vérifier")


def main() -> None:
    if not FRED_API_KEY:
        raise SystemExit("Clé FRED absente : écrire FRED_API_KEY=... dans .env (voir les consignes, partie 2).")
    series = {}
    for col, (serie, _, _) in SERIES_FRED.items():
        print(f"FRED : {serie} ({col})")
        try:
            telecharger_fred(serie)
            series[col] = lire_fred(serie)
        except Exception as e:
            noter_probleme(ETAPE, col, f"FRED {serie} non téléchargée : {e}")
    ff = None
    print("Fama-French")
    try:
        telecharger_fama_french()
        ff = lire_fama_french_brut()
    except Exception as e:
        noter_probleme(ETAPE, "ff_*", f"Fama-French non téléchargé : {e}")

    table = construire_table(series, ff)
    noter_probleme(ETAPE, "ff_*", "jeu Fama-French « à valider » dans le dictionnaire : facteurs des marchés émergents utilisés",
                   "À valider en réunion (émergents ou développés)")
    controler(table)
    sauver(table, VARIABLES_MONDIALES, ["date"])
    print(table.tail(3).T)


if __name__ == "__main__":
    main()
