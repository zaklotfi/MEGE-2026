# Dictionnaire des variables · MEGE-2026

Version 1 (19/11/2026), à valider en réunion. Ces noms font foi : chaque script doit produire **exactement** ces colonnes.
Les noms suivent le schéma MEGE-2026. Les définitions précises (fenêtres, unités) sont des propositions, marquées *(à valider)* quand elles ne viennent pas du schéma.

Règles de nommage : `snake_case`, sans accent, rendements en décimal (0,05 = 5 %), une colonne = une variable.
Préfixes réservés : `y_` = cible (jamais en entrée d'un modèle) ; `rang_` = rang du mois ; `manque_` = indicateur de valeur manquante (créé au prétraitement seulement).

---

## Fichiers

| Étape | Script | Table produite | Clé |
|---|---|---|---|
| 1 | (à la main) | `data/actifs.csv` | `ticker` |
| 2 | `src/etape2_prix.py` | `data/interim/prix_mensuels.parquet` | `date + ticker` |
| 3 | `src/etape3_marche.py` | `data/interim/variables_marche.parquet` | `date + ticker` |
| 4 | `src/etape4_entreprises.py` | `data/interim/variables_entreprises.parquet` | `date + ticker` |
| 5 | `src/etape5_mondial.py` | `data/interim/variables_mondiales.parquet` | `date` |
| 6 | `src/etape6_pays.py` | `data/interim/macro_pays.parquet` | `date + pays` |
| 6 | `src/etape6_pays.py` | `data/interim/risque_pays.parquet` (GPR, EPU) | `date + pays` |
| 6 | `src/etape6_pays.py` | `data/interim/news_pays.parquet` (GDELT pays) | `date + pays` |
| 6 bis | `src/etape6bis_news.py` | `data/interim/news_entreprises.parquet` (GDELT entreprise) | `date + ticker` |
| 6 bis | `src/etape6bis_finbert.py` | `data/interim/finbert.parquet` | `date + ticker` |
| 6 bis | `src/etape6bis_trends.py` | `data/interim/trends.parquet` | `date + ticker` |
| 6 ter | (à la main) | `data/raw/manuel/elections.csv`, `data/raw/manuel/notes_credit.csv` | `date + pays` |
| 6 ter | `src/etape6ter_complements.py` | `data/interim/complements_pays.parquet` | `date + pays` |
| 6 ter | `src/etape6ter_complements.py` | `data/interim/complements_entreprises.parquet` | `date + ticker` |
| 7 | `src/etape7_assemblage.py` | `data/interim/table_fusionnee.parquet` | `date + ticker` |
| 8-9 | `src/etape8_cibles.py`, `src/etape9_controles.py` | `data/final/mege2026_brut.parquet` (+ `.csv`) | `date + ticker` |
| 8 | `src/etape8_cibles.py` | `data/final/a_predire.parquet` (mois sans cible) | `date + ticker` |
| DM 3 | `src/non_supervise.py` | `data/final/table_items.parquet` (terciles 0/1 + cibles en items, pour Apriori) | `date + ticker` |
| DM 4 | `src/non_supervise.py` | `data/final/regimes.parquet` (régime de marché : calme, reprise, crise) | `date` |
| Test final | `src/test_final.py` | `docs/resultats/test_final.csv` (scores 2023+, format long : cible, mode, modele, metrique, valeur), `test_final_kpi.csv`, `test_final_classement.csv` · écrits une seule fois | `cible + mode + modele + metrique` |

Tous les chemins sont dans `src/config.py` : `from src.config import PRIX_MENSUELS, MEGE_BRUT, ...`

---

## 1. Identifiants (étape 1, `actifs.csv`) · toute l'équipe

| Variable | Type | Description | Valeurs |
|---|---|---|---|
| `date` | date | Dernier jour du mois | 2016-01-31 … |
| `ticker` | texte | Symbole Yahoo Finance | `EWZ`, `AAPL`… |
| `nom` | texte | Nom lisible | `Brésil`, `Apple`… |
| `type` | catégorie | Nature de l'actif | `etf_pays`, `entreprise`, `reference` |
| `pays` | catégorie | Pays de l'ETF, ou pays du siège de l'entreprise | `bresil`, `inde`, `chine`, `mexique`, `afrique_du_sud`, `indonesie`, `turquie`, `coree_du_sud`, `taiwan`, `thailande`, `pologne`, `chili`, `philippines`, `etats_unis`, `france`, `pays_bas`, `royaume_uni`, `danemark`, `suisse`, `allemagne`, `japon`, `uruguay` |
| `zone` | catégorie | Développé ou émergent | `developpe`, `emergent` |
| `region` | catégorie | Région géographique *(à valider)* | `amerique_nord`, `amerique_latine`, `europe`, `asie`, `afrique` |
| `secteur` | catégorie | Secteur (vide pour les ETF) | `technologie`, `commerce_internet`, `finance`, `energie_matieres`, `sante`, `consommation`, `industrie_auto` |

EEM et URTH ont `type = reference` : ils servent au calcul de `ret_vs_ref_1m`, `beta_12m` et des cibles, puis sont retirés à l'étape 7.

## 2. Prix (étape 2) · Mohamed (A)

| Variable | Unité | Description |
|---|---|---|
| `prix` | $ | Prix ajusté (dividendes, splits) du dernier jour de bourse du mois |
| `prix_brut` | $ | Prix non ajusté du même jour |
| `dividende` | $ | Somme des dividendes versés dans le mois |
| `volume` | titres | Volume total échangé dans le mois |
| `ret_1m` | décimal | Rendement du mois : `prix / prix du mois précédent − 1` |

## 3. Variables de marché (étape 3) · Mohamed (A)

Toutes calculées par `ticker`, avec `min_periods`. Référence : EEM pour les ETF, URTH pour les entreprises.

| Variable | Unité | Description |
|---|---|---|
| `ret_3m` | décimal | Rendement sur 3 mois |
| `ret_6m` | décimal | Rendement sur 6 mois |
| `mom_12_1` | décimal | Momentum : rendement de M−12 à M−1 (le dernier mois est exclu) |
| `vol_1m` | décimal annualisé | Écart-type des rendements journaliers du mois × √252 |
| `vol_3m` | décimal annualisé | Même chose sur 3 mois |
| `drawdown_6m` | décimal ≤ 0 | Pire baisse d'un sommet à un creux sur 6 mois |
| `dist_max_12m` | décimal ≤ 0 | `prix / plus haut des 12 derniers mois − 1` |
| `beta_12m` | sans unité | Bêta face à la référence, rendements journaliers sur 12 mois *(à valider)* |
| `rsi_14` | 0 à 100 | RSI 14 jours au dernier jour du mois |
| `ma_ratio` | sans unité | `prix / moyenne mobile 200 jours` *(à valider)* |
| `volume_ratio` | sans unité | Volume du mois / volume moyen des 12 mois précédents |
| `ret_vs_ref_1m` | décimal | `ret_1m − ret_1m de la référence` |

## 4. Variables entreprises (étape 4) · Mohamed (A) · vides pour les ETF

| Variable | Unité | Description |
|---|---|---|
| `div_yield_12m` | décimal | Dividendes des 12 derniers mois / prix brut |
| `log_taille` | log($) | Logarithme de la capitalisation (prix brut × nombre d'actions) |

Pas de PER (limite listée pour le rapport). ADR LVMUY, NSRGY, SIEGY : voir `problemes.md`.

## 5. Variables mondiales (étape 5) · Abdellah (B) · clé `date`

| Variable | Unité | Source | Description |
|---|---|---|---|
| `vix` | points | FRED `VIXCLS` | VIX, dernier jour du mois |
| `dollar` | indice | FRED `DTWEXBGS` | Indice dollar large, dernier jour du mois |
| `pente_taux` | points de % | FRED `T10Y2Y` | Écart taux 10 ans − 2 ans américains |
| `brent` | $/baril | FRED `DCOILBRENTEU` | Pétrole Brent |
| `cuivre` | $/tonne | FRED `PCOPPUSDM` | Cuivre, **décalé d'un mois** |
| `vix_var_1m`, `vix_var_3m` | décimal | calcul | Variation relative sur 1 et 3 mois |
| `dollar_var_1m`, `dollar_var_3m` | décimal | calcul | idem |
| `brent_var_1m`, `brent_var_3m` | décimal | calcul | idem |
| `cuivre_var_1m`, `cuivre_var_3m` | décimal | calcul | idem (déjà décalé) |
| `pente_taux_var_1m`, `pente_taux_var_3m` | points de % | calcul | Différence (pas un pourcentage) sur 1 et 3 mois |
| `ff_mkt_rf`, `ff_smb`, `ff_hml`, `ff_rmw`, `ff_cma`, `ff_rf` | décimal | Kenneth French (÷ 100) | Facteurs Fama-French du mois *(jeu de facteurs à valider)* |

## 6. Variables pays (étape 6) · Abdellah (B) · clé `date + pays`

Macro annuelle : la valeur de l'année A n'est disponible qu'à partir de **juillet A+1** (règle anti-fuite).

| Variable | Unité | Source | Description |
|---|---|---|---|
| `pib_croissance` | % | Banque mondiale (Taïwan : FMI) | Croissance du PIB réel |
| `inflation` | % | Banque mondiale (Taïwan : FMI) | Inflation des prix à la consommation |
| `compte_courant_pib` | % du PIB | Banque mondiale (Taïwan : FMI) | Solde du compte courant |
| `reserves_mois_import` | mois | Banque mondiale (Taïwan : FMI) | Réserves de change en mois d'importations |
| `chomage` | % | Banque mondiale (Taïwan : FMI) | Taux de chômage |
| `stabilite_politique` | −2,5 à 2,5 | Banque mondiale (WGI) | Stabilité politique et absence de violence |
| `gpr` | indice | Caldara-Iacoviello | Risque géopolitique du pays, **décalé d'un mois** |
| `epu` | indice | policyuncertainty.com | Incertitude économique du pays, **décalé d'un mois** |
| `gdelt_ton_pays` | score | GDELT | Ton moyen des articles sur le pays dans le mois |
| `gdelt_volume_pays` | nombre | GDELT | Nombre d'articles sur le pays dans le mois |

Ces colonnes arrivent par `merge_asof` sur `pays`. Elles sont vides pour les entreprises dont le pays n'est pas parmi les 13 (ex. Apple, `etats_unis`) : la variable **ne s'applique pas**, ce n'est pas une donnée manquante.

## 6 bis. News et sentiment des entreprises · vides pour les ETF

| Variable | Responsable | Unité | Description |
|---|---|---|---|
| `gdelt_ton_ent` | Mohamed (A) | score | Ton moyen des articles sur l'entreprise dans le mois |
| `gdelt_volume_ratio_ent` | Mohamed (A) | sans unité | Nombre d'articles du mois / moyenne des 12 mois précédents |
| `trends` | Mohamed (A) | 0 à 100 | Indice Google Trends du mot-clé de l'entreprise |
| `trends_var_3m` | Mohamed (A) | décimal | Variation de `trends` sur 3 mois |
| `nb_titres` | Abdellah (B) | nombre | Nombre de titres publiés dans le mois (après nettoyage ; plafonné par les 250 titres de chaque requête trimestrielle : ce n'est pas un volume de presse, voir `gdelt_volume_ratio_ent`) |
| `finbert_score` | Abdellah (B) | −1 à 1 | Moyenne de (probabilité positive − probabilité négative) FinBERT : sur les titres du mois s'il en a au moins 20, sinon sur les titres du dernier trimestre terminé (gardé au plus 3 mois) |
| `finbert_mensuel` | Abdellah (B) | 0/1 | 1 si `finbert_score` vient des titres du mois lui-même, 0 s'il vient du dernier trimestre terminé |

## 6 ter. Compléments · Zakaria (C)

| Variable | Clé | Unité | Description |
|---|---|---|---|
| `mois` | `date` | 1 à 12 | Mois de l'année |
| `janvier` | `date` | 0/1 | 1 si janvier |
| `election_3m` | `date + pays` | 0/1 | 1 si une élection nationale est prévue dans les 3 mois suivants (dates connues à l'avance) |
| `note_credit` | `date + pays` | 1 à 21 | Note souveraine S&P convertie (21 = AAA), à sa date d'annonce |
| `note_var_12m` | `date + pays` | crans | Variation de la note sur 12 mois |
| `surprise_bpa` | `date + ticker` | décimal | (BPA publié − BPA attendu) / \|BPA attendu\|, à partir du mois de publication |
| `esg_score` | `ticker` | score | **Non produit** : aucune source gratuite (limite listée pour le rapport) |
| `volume_dollar_ratio` | `date + ticker` | sans unité | (prix × volume) du mois / moyenne des 12 mois précédents |

## 7. Assemblage · Zakaria (C)

| Variable | Unité | Description |
|---|---|---|
| `rang_<variable>` | 0 à 1 | Rang du mois parmi les actifs du même `type` (`rank(pct=True)` par `date + type`) |

Liste de départ *(à valider)* : `rang_ret_1m`, `rang_ret_3m`, `rang_mom_12_1`, `rang_vol_3m`.

## 8. Cibles · Mohamed (A) et Zakaria (C) · **jamais en entrée d'un modèle**

Toutes avec `shift(−1)` (ou plus) par `ticker`, après tri `ticker, date`. Référence : EEM pour les ETF, URTH pour les entreprises.

| Variable | Type | Description |
|---|---|---|
| `y_ret_1m` | décimal | Rendement du mois suivant (M+1) |
| `y_exces_1m` | décimal | `y_ret_1m − rendement M+1 de la référence` |
| `y_bat_marche` | 0/1 | 1 si `y_exces_1m > 0` (équilibre attendu ~50 %) |
| `y_ret_3m` | décimal | Rendement de M+1 à M+3 |
| `y_ret_6m` | décimal | Rendement de M+1 à M+6 |
| `y_ret_12m` | décimal | Rendement de M+1 à M+12 |
| `y_vol_1m` | décimal annualisé | `vol_1m` du mois M+1 |
| `y_vol_haute` | 0/1 | 1 si `y_vol_1m` > médiane expanding de `vol_1m` de l'actif, décalée d'un mois |

Les derniers mois, sans cible connue, vont dans `data/final/a_predire.parquet`.

## Prétraitement (phase data mining, pas dans le dataset brut)

| Variable | Description |
|---|---|
| `manque_<variable>` | 0/1, 1 si la valeur était vide avant imputation |
