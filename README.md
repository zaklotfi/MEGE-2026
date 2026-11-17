# MEGE-2026

Marchés Émergents et Grandes Entreprises : dataset mensuel 2016 à 2026 et projet de data mining (13 pays émergents, 27 grandes entreprises).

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
