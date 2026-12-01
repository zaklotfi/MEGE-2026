# MEGE-2026

Marchés Émergents et Grandes Entreprises : dataset mensuel 2016 à 2026 et projet de data mining (13 pays émergents, 27 grandes entreprises).

## Pour le correcteur

**Le livrable est le notebook [`notebooks/MEGE2026_notebook_final.ipynb`](notebooks/MEGE2026_notebook_final.ipynb)** : tout le projet, dans l'ordre de la méthode CRISP-DM (métier, données, préparation, modélisation, évaluation, recommandations), avec le nom de la personne responsable de chaque section. Il se lance tel quel sur Colab (sa première cellule télécharge le projet et installe les bibliothèques) ou en local après l'installation ci-dessous.

**La question :** peut-on prévoir, chaque mois, le rendement et le risque (volatilité) de 40 placements avec des données gratuites ?
**La réponse :** le rendement, non (AUC 0,50, comme pile ou face) ; le risque, oui en partie (test final 2023-2026 : AUC 0,68, R² 0,33 pour le modèle HAR), et la peur des marchés (VIX) est la variable clé.

| Dossier | Contenu |
|---|---|
| `notebooks/` | le notebook final, et le détail de chaque partie : `01_nettoyage`, `02_eda`, `03_classification`, `04_acp_clustering`, `05_regression`, `06_anomalies` |
| `src/` | le code : collecte (`etape2` à `etape9`), préparation (`preprocessing`), modèles (`classification`, `regression`, `non_supervise`, `anomalies`), évaluation et test final |
| `data/final/` | le dataset (5 160 lignes = 40 actifs × 129 mois) : brut, nettoyé, régimes, items Apriori |
| `docs/` | dictionnaire des variables, protocole et résultats du test final, tables (`resultats/`) et figures (`figures/`) |
| `problemes.md` | chaque problème de données rencontré et la décision prise |
| `tests/` | test de toute la chaîne sur un faux dataset (`bash tests/test_chaine.sh`) |

Le test final (2023-2026) a été lancé **une seule fois**, depuis le tag `gel-avant-test`, avec des règles de lecture écrites avant : [`docs/protocole_test_final.md`](docs/protocole_test_final.md) et [`docs/resultats_test_final.md`](docs/resultats_test_final.md).

**Équipe :** Mohamed Saad El Hadaoui (nettoyage, classification, anomalies) · Abdellah Elmir (exploration, régression, presse et FinBERT) · Zakaria Lotfi (chef de projet : dataset, ACP, régimes, Apriori, évaluation et KPI, test final, assemblage).

Conventions et règles anti-fuite : voir [CONVENTIONS.md](CONVENTIONS.md).

## Installation (une fois, sur chaque ordinateur)

Prérequis : Python 3.12 et git.

```bash
git clone <adresse-du-depot>
cd MEGE-2026
python3.12 -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # puis coller votre clé FRED dans .env
python -m src.verif_env
```

La dernière commande doit afficher « Environnement prêt. ».

La clé FRED n'est indispensable que pour l'étape 5 (variables mondiales, Abdellah). Elle est gratuite : créer un compte sur https://fredaccount.stlouisfed.org puis demander une clé dans « API Keys ». Chacun utilise sa propre clé ; le fichier `.env` n'est jamais envoyé sur GitHub. Sans clé, la vérification affiche une simple information.

## VS Code

1. Ouvrir le dossier `MEGE-2026` lui-même (Fichier > Ouvrir le dossier), pas un dossier parent.
2. Accepter les extensions recommandées (Python, Pylance, Jupyter, Data Wrangler).
3. Choisir l'interpréteur : `Cmd/Ctrl + Maj + P` > « Python: Select Interpreter » > `.venv`.
4. Dans un notebook, choisir le noyau `.venv` en haut à droite.

Les réglages communs sont dans `.vscode/settings.json` : les scripts et notebooks s'exécutent depuis la racine du projet, donc `from src.config import RAW` marche partout. Pour lancer un script dans le terminal : `python -m src.etape2_prix`.

## Au quotidien

```bash
git pull                           # avant de commencer
source .venv/bin/activate
# ... travailler ...
git add src/etape2_prix.py data/interim/prix_mensuels.parquet
git commit -m "etape2: prix mensuels des 42 actifs"
git push
```

Si vous installez une nouvelle bibliothèque, prévenez l'équipe et ajoutez-la à `requirements.txt` avec sa version.
