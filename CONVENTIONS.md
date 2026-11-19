# MEGE-2026 · conventions du projet

Projet de data mining : **où placer l'argent le mois suivant**, entre 13 ETF de pays émergents et 27 grandes entreprises, pour un investisseur institutionnel. Dataset mensuel 2016 à 2026, une ligne par `date + ticker`. Méthode CRISP-DM.

Équipe : Mohamed Saad (rôle A, marchés), Abdellah Elmir (rôle B, macro et news), Zakaria Lotfi (rôle C, chef de projet, assemblage).

Chaque membre de l'équipe respecte les règles ci-dessous.

## Organisation des fichiers

```
data/actifs.csv     périmètre validé à l'étape 1 (ticker, nom, type, pays, zone, region, secteur)
data/raw/           téléchargements bruts, jamais modifiés, non versionnés
data/raw/manuel/    fichiers saisis à la main (elections.csv, notes_credit.csv), versionnés
data/interim/       une table par étape, en .parquet
data/final/         dataset assemblé et cibles
src/                scripts Python, un par étape
notebooks/          analyse (phase data mining)
docs/               dictionnaire des variables, documents d'équipe
problemes.md        tout problème de données
```

Chemins, période et clé FRED : toujours importer depuis `src/config.py`, jamais de chemin en dur.

**Noms des tables et des colonnes : `docs/dictionnaire_variables.md` fait foi.** Chaque script produit exactement les colonnes listées pour son étape, sous ces noms. Ne jamais inventer un nom de fichier ou de colonne : s'il manque, l'ajouter d'abord au dictionnaire et prévenir l'équipe. Chemins des tables : `from src.config import PRIX_MENSUELS, MEGE_BRUT, ...` ; listes utiles : `IDENTIFIANTS`, `CATEGORIELLES`, `CIBLES`, `REFERENCES`.

## Conventions de données

- **Dates** : dernier jour calendaire du mois (`pd.Timestamp`, fréquence `"ME"`), colonne `date`.
- **Clés** : `date + ticker` pour les actifs, `date + pays` pour les tables pays, `date` seule pour le mondial.
- **Noms de pays** : en minuscules sans accent (`bresil`, `coree_du_sud`, `etats_unis`), exactement ceux de `data/actifs.csv`.
- **Variables qui ne s'appliquent pas** (macro pays pour Apple, secteur pour un ETF) : laissées vides, jamais remplies par une médiane commune aux ETF et aux entreprises.
- **Colonnes** : `snake_case`, sans accent. Rendements en décimal (0,05 = 5 %), pas en pourcentage.
- **Format** : tables de `data/interim` en `.parquet`, au format long, triées par `ticker, date`.
- **Fichiers de scripts** : `src/etapeN_nom.py` (ex. `src/etape2_prix.py`). Chaque script lit dans `data/raw` et écrit **une seule** table dans `data/interim`.
- **Aucune valeur remplie ni corrigée** avant la phase de prétraitement. Un vide reste vide ; une anomalie va dans `problemes.md`.
- Fenêtres glissantes : toujours avec `min_periods`.

## Règles anti-fuite (les 5 points de l'étape 7)

1. **Disponibilité** : une variable datée du mois M n'utilise que des informations connues à la fin du mois M.
2. **Décalages des sources** : macro annuelle disponible en juillet de l'année A+1 ; GPR, EPU et cuivre décalés d'un mois ; notes de crédit et élections à leur date d'annonce.
3. **Cibles** : construites uniquement à l'étape 8 avec `shift(-1)` par ticker ; aucune colonne `y_*` ne sert de variable explicative.
4. **Jointures** : toujours `how="left"` sur la table des prix ; tables pays et annonces avec `merge_asof(direction="backward")` ; `assert` sur le nombre de lignes et l'absence de doublons après chaque jointure.
5. **Ajustements** : imputation, winsorisation, standardisation, ACP, quantiles et médianes calculés **sur l'entraînement seulement** (dans un Pipeline). Découpage : entraînement 2016-2021, embargo 2022, test 2023 à aujourd'hui. Le test sert une seule fois.

## Règles d'équipe

- Lire dans `data/raw`, écrire une table dans `data/interim`.
- Prévenir dans le groupe avant de modifier le script ou la table d'un autre.
- Un commit par étape qui fonctionne, message clair : `etape2: prix mensuels des 42 actifs`.
- Tester sur la version minimale (5 pays, 5 entreprises, 5 variables) avant d'élargir.
- `random_state = 42` partout (`RANDOM_STATE` dans `src/config.py`).

## Règles de travail

- Une étape à la fois, en suivant le schéma MEGE-2026.
- Ne jamais inventer une donnée : toute valeur saisie à la main a une source notée (colonne `source`).
- Ne jamais écrire la clé FRED ailleurs que dans `.env`.
- Ne pas modifier les fichiers d'une autre étape sans le dire.
