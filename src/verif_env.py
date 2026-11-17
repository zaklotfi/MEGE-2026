"""Vérifie que l'environnement du projet est prêt.

Lancer depuis la racine du projet :
    .venv/bin/python -m src.verif_env
"""
import importlib
import sys

from src.config import DATA, FRED_API_KEY, FINAL, INTERIM, RAW

BIBLIOTHEQUES = [
    "pandas", "numpy", "pyarrow", "scipy", "statsmodels", "sklearn",
    "mlxtend", "matplotlib", "seaborn", "yfinance", "fredapi",
    "pandas_datareader", "wbgapi", "pytrends", "requests", "dotenv",
]


def main() -> int:
    ok = True
    print(f"Python {sys.version.split()[0]}")

    for nom in BIBLIOTHEQUES:
        try:
            module = importlib.import_module(nom)
            print(f"  ok   {nom} {getattr(module, '__version__', '')}")
        except Exception as erreur:  # noqa: BLE001
            ok = False
            print(f"  ERREUR {nom} : {erreur}")

    for dossier in (DATA, RAW, INTERIM, FINAL):
        if not dossier.is_dir():
            ok = False
            print(f"  ERREUR dossier manquant : {dossier}")

    if not FRED_API_KEY:
        # La clé n'est indispensable que pour l'étape 5 (variables mondiales).
        print("  info  clé FRED absente : seulement nécessaire pour l'étape 5 (variables mondiales)")
    else:
        try:
            from fredapi import Fred
            vix = Fred(api_key=FRED_API_KEY).get_series("VIXCLS", observation_start="2020-03-01",
                                                         observation_end="2020-03-31")
            print(f"  ok   FRED répond (VIX max mars 2020 = {vix.max():.1f})")
        except Exception as erreur:  # noqa: BLE001
            ok = False
            print(f"  ERREUR FRED : {erreur}")

    print("\nEnvironnement prêt." if ok else "\nÀ corriger avant de continuer.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
