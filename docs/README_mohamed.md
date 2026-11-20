# Code du rôle A (Mohamed) · jusqu'au point des 70 %

Fichiers ajoutés (aucun fichier de Zakaria ou d'Abdellah n'est modifié) :
`src/outils.py`, `src/etape2_prix.py`, `src/etape3_marche.py`, `src/etape4_entreprises.py`,
`src/etape6bis_news.py`, `src/etape6bis_trends.py`, `src/etape8_cibles.py` (cibles de rendement),
`src/preprocessing.py`, `src/classification.py`, `notebooks/01_nettoyage`, `notebooks/03_classification`,
`tests/` (faux dataset + tests).

## Ordre d'exécution (depuis la racine du dépôt)
    python -m src.etape2_prix telecharger && python -m src.etape2_prix construire
    python -m src.etape3_marche        # puis : from src.etape3_marche import controle_ewz_mars_2020
    python -m src.etape4_entreprises
    python -m src.etape6bis_news test  &&  python -m src.etape6bis_trends test   # mardi, tâche de fond
    # étape 7 (Zakaria), puis ajouter_cibles_rendement(table) de src/etape8_cibles.py
    # jeudi : notebooks/01_nettoyage ; vendredi : notebooks/03_classification

## Tests sans vraies données (sans risque : copie temporaire)
    bash tests/test_chaine.sh
