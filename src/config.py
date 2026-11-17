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
