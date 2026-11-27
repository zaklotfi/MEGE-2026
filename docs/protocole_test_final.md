# Protocole du test final · MEGE-2026 (pré-enregistrement)

Écrit et commité le **27/11/2026**, **avant** tout calcul sur 2023+. Test prévu le **28/11/2026** (Zakaria), gel du projet le 29/11.

## 1. Ce qui est figé

- **Commit gelé** : le tag git local `gel-avant-test` (pointe sur le commit qui contient ce fichier). Le test est lancé depuis ce commit, sans aucune modification de `src/`.
- **Données** : `data/final/mege2026_propre.parquet` tel quel ; apprentissage sur le **train 2016-01 → 2021-12** seulement, embargo 2022 non utilisé, test **2023-01 → dernier mois avec cible**.
- **Modèles et réglages** : exactement ceux de `MODELES_RETENUS` en tête de `src/test_final.py` (les mêmes que la validation temporelle des notebooks 03 et 05 et de `src/evaluation.py`). Le script vérifie au lancement que le code des modèles n'a pas changé (`verifier_reglages`) :
  - classification (`y_bat_marche`, `y_vol_haute`) : naïf, persistance, arbre, forêt, logistique, dans les 3 modes (commun, ETF pays, entreprises), seuil 0,5 (persistance : 1 pour `y_vol_haute`, 0 pour `y_bat_marche`) ;
  - régression (`y_ret_1m`, `y_vol_1m`) : naïf, persistance, HAR (volatilité seulement), Ridge (alpha 10 000 / 1 000), arbre, forêt, dans les 3 modes ;
  - KPI en euros : `y_vol_haute`, mode commun, mêmes alertes (persistance, arbre, forêt, logistique), même seuil, même part gardée en alerte (50 %), 1 M€.
- **Persistance et HAR** sont calculés sur tout l'historique des variables (depuis 2015) puis découpés : aucun vide sur 2023+.

## 2. Chiffres qui seront rapportés (tous, même s'ils sont mauvais)

Fichiers écrits une seule fois par `python -m src.test_final` dans `docs/resultats/` :

| Fichier | Contenu |
|---|---|
| `test_final.csv` | AUC, F1, précision, rappel, exactitude par cible × mode × modèle ; R², RMSE, MAE par cible × mode × modèle ; Diebold-Mariano HAR contre forêt et HAR contre Ridge (`y_vol_1m`) ; stabilité des régimes (ARI du k-means du train contre un k-means refait sur 2023+) et part des mois de test dans chaque régime |
| `test_final_kpi.csv` | KPI en euros sur 2023+ : valeur finale, gain annuel, volatilité, gain / volatilité, pire mois, pire chute, part des lignes en alerte ; référence **« tout investi »** |
| `test_final_classement.csv` | classement des placements par risque (`y_vol_1m`) : Spearman mensuel moyen, part des mois positifs, part du tiers annoncé le plus risqué qui l'est vraiment (hasard : 1/3) |

Les références « règle VIX », « alertes au hasard », les frais de transaction et les intervalles de confiance par bootstrap **ne sont pas codés** dans `src/` à la date du gel : ils ne seront **pas** ajoutés au test. Toute comparaison faite après coup sera marquée « analyse a posteriori ».

Références de la validation (train 2016-2021, moyenne des 5 plis, mode commun), pour comparer :

| Cible (mode commun) | Mesure | naïf | persistance | HAR | Ridge | arbre | forêt | logistique |
|---|---|---|---|---|---|---|---|---|
| `y_bat_marche` | AUC | 0,500 | 0,513 | – | – | 0,493 | 0,481 | 0,519 |
| `y_vol_haute` | AUC | 0,500 | 0,617 | – | – | 0,536 | 0,581 | 0,583 |
| `y_ret_1m` | R² | −0,028 | −1,057 | – | −0,030 | −0,310 | −0,082 | – |
| `y_vol_1m` | R² | −0,233 | −0,032 | 0,273 | 0,188 | 0,057 | 0,185 | – |

KPI sur la validation (prédictions hors échantillon 2016-2021) : « tout investi » gain / volatilité 0,86 et pire chute −27,5 % ; alerte logistique 1,15 et −17,6 %. Classement par risque : Spearman moyen 0,74 (HAR), 0,72 (Ridge), 0,71 (forêt), tiers le plus risqué juste à 73 % (HAR). Diebold-Mariano HAR contre forêt : p = 0,38 (non significatif). Sources : `docs/classification_cv.csv`, `docs/regression_cv.csv`, `docs/resultats/kpi_euros.csv`, `docs/classement_risque.csv`, `docs/tests_significativite.csv`, régénérés le 27/11/2026.

## 3. Règles de lecture écrites à l'avance

Mode commun = résultat principal ; ETF pays et entreprises = secondaires.

1. **Le sens ne se prévoit pas** (`y_bat_marche`, `y_ret_1m`) : confirmé si aucun modèle appris (arbre, forêt, logistique) ne dépasse une AUC de 0,55 et si aucun modèle de régression n'a un R² > 0 sur `y_ret_1m`. Sinon, on écrit que 2023+ montre un signal absent du train, sans changer de modèle.
2. **Le risque se prévoit** : confirmé si le R² du HAR sur `y_vol_1m` est > 0 **et** si l'AUC de la persistance sur `y_vol_haute` est > 0,55. Sinon : « le risque de 2023+ s'est moins bien prévu que celui de 2016-2021 ».
3. **HAR contre forêt** : si le HAR reste devant la forêt sur 2023+ (R² plus haut, mode commun), la conclusion « la volatilité passée contient presque toute l'information » est **confirmée**. Si la forêt passe devant, on regarde le test de Diebold-Mariano : p < 0,05 → « nos variables supplémentaires apportent sur 2023+ » ; p ≥ 0,05 → « écart non significatif, la conclusion tient mais reste fragile ».
4. **KPI = une assurance** : l'alerte logistique « vaut une assurance » si sa **pire chute** est moins profonde que celle de « tout investi » **et** si son ratio gain / volatilité est plus haut. Si 2023+ est calme, l'alerte peut coûter du rendement sans krach à éviter : phrase écrite dès maintenant, « une assurance coûte en période calme ; on la juge sur la pire chute et le ratio, comme prévu au protocole ». La valeur finale en euros est secondaire.
5. **OÙ sera le risque** : confirmé si le Spearman moyen du HAR, du Ridge et de la forêt reste > 0,5 et si le tiers annoncé le plus risqué l'est vraiment dans plus de 50 % des cas (hasard 33 %).
6. **Régimes** : l'ARI de stabilité et la part de mois par régime sont **descriptifs** (45 mois seulement) ; aucune conclusion forte.
7. Tout autre chiffre ou comparaison est **exploratoire**.

## 4. Engagement

- Le test est lancé **une seule fois**, depuis le commit `gel-avant-test`, par `python -m src.test_final`. Le script refuse de se relancer si `docs/resultats/test_final.csv` existe ; personne ne supprime ce fichier.
- **Aucun changement** de variable, de modèle, de réglage, de seuil ou de période après avoir vu les résultats.
- Les résultats sont publiés tels quels dans le notebook final (§ 7.2), même mauvais. Une analyse supplémentaire n'est possible que marquée « a posteriori », à côté des chiffres du protocole, sans les remplacer.
