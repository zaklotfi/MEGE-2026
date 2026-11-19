"""Chemins, période et clés partagés par tous les scripts du projet.

Usage dans un script ou un notebook :
    from src.config import RAW, INTERIM, FINAL, DEBUT, FRED_API_KEY
"""
from pathlib import Path
import os

from dotenv import load_dotenv

RACINE = Path(__file__).resolve().parents[1]
load_dotenv(RACINE / ".env")

# Dossiers de données
DATA = RACINE / "data"
RAW = DATA / "raw"            # téléchargements bruts, jamais modifiés
MANUEL = RAW / "manuel"       # fichiers saisis à la main (élections, notes)
INTERIM = DATA / "interim"    # une table par étape, clé date + ticker / pays
FINAL = DATA / "final"        # dataset assemblé et cibles

ACTIFS = DATA / "actifs.csv"  # périmètre validé à l'étape 1

# Période
DEBUT = "2015-01-01"          # 2015 sert d'historique pour les fenêtres 12 mois
DEBUT_DATASET = "2016-01-31"  # première date gardée dans le dataset final

# Paramètres communs
RANDOM_STATE = 42

# Clés
FRED_API_KEY = os.getenv("FRED_API_KEY", "")


# Découpage anti-fuite (voir CONVENTIONS.md, point 5)
FIN_TRAIN = "2021-12-31"
EMBARGO = ("2022-01-31", "2022-12-31")
DEBUT_TEST = "2023-01-31"

# Tables produites par chaque étape (noms définis dans docs/dictionnaire_variables.md)
PRIX_MENSUELS = INTERIM / "prix_mensuels.parquet"                    # étape 2
VARIABLES_MARCHE = INTERIM / "variables_marche.parquet"              # étape 3
VARIABLES_ENTREPRISES = INTERIM / "variables_entreprises.parquet"    # étape 4
VARIABLES_MONDIALES = INTERIM / "variables_mondiales.parquet"        # étape 5
MACRO_PAYS = INTERIM / "macro_pays.parquet"                          # étape 6
RISQUE_PAYS = INTERIM / "risque_pays.parquet"                        # étape 6 (GPR, EPU)
NEWS_PAYS = INTERIM / "news_pays.parquet"                            # étape 6 (GDELT pays)
NEWS_ENTREPRISES = INTERIM / "news_entreprises.parquet"              # étape 6 bis (GDELT)
FINBERT = INTERIM / "finbert.parquet"                                # étape 6 bis
TRENDS = INTERIM / "trends.parquet"                                  # étape 6 bis
ELECTIONS = MANUEL / "elections.csv"                                 # étape 6 ter (saisie)
NOTES_CREDIT = MANUEL / "notes_credit.csv"                           # étape 6 ter (saisie)
COMPLEMENTS_PAYS = INTERIM / "complements_pays.parquet"              # étape 6 ter
COMPLEMENTS_ENTREPRISES = INTERIM / "complements_entreprises.parquet"  # étape 6 ter
TABLE_FUSIONNEE = INTERIM / "table_fusionnee.parquet"                # étape 7
MEGE_BRUT = FINAL / "mege2026_brut.parquet"                          # étapes 8-9
MEGE_BRUT_CSV = FINAL / "mege2026_brut.csv"                          # étape 9
A_PREDIRE = FINAL / "a_predire.parquet"                              # étape 8

# Colonnes communes
IDENTIFIANTS = ["date", "ticker", "nom", "type", "pays", "zone", "region", "secteur"]
CATEGORIELLES = ["type", "pays", "zone", "region", "secteur"]
CIBLES = ["y_ret_1m", "y_exces_1m", "y_bat_marche", "y_ret_3m", "y_ret_6m",
          "y_ret_12m", "y_vol_1m", "y_vol_haute"]
REFERENCES = {"etf_pays": "EEM", "entreprise": "URTH"}  # référence de marché par type
