# Test final 2023-2026 : résultats lus selon le protocole

Lancé **une seule fois** le **27/11/2026 à 19 h 41**, depuis le tag `gel-avant-test`, sur les vraies données. Le protocole (`docs/protocole_test_final.md`) prévoyait le 28/11 ; tout était gelé, seule la date change.
Période testée : **2023-01 à 2026-09 (45 mois)**, jamais vue par les modèles (apprentissage 2016-2021, 2022 en tampon).
Fichiers : `docs/resultats/test_final.csv`, `test_final_kpi.csv`, `test_final_kpi_mensuel.csv`, `test_final_classement.csv`, `test_final_lance.txt`.

Mode commun = résultat principal ; ETF pays et entreprises = secondaires. Chaque règle est appliquée telle qu'elle était écrite **avant** le test.

## Règle 1 · Le sens ne se prévoit pas : confirmé, avec une réserve de forme
- `y_bat_marche` (AUC, commun) : arbre 0,492 · forêt 0,527 · logistique 0,516. Aucun modèle appris ne dépasse 0,55 (entreprises : 0,545 au mieux ; ETF : 0,532). **Confirmé.**
- `y_ret_1m` (R², commun) : Ridge **+0,003**, forêt −0,012, arbre −0,138, naïf −0,001. La règle demandait « aucun R² > 0 » : le Ridge la dépasse de 0,003 (+0,002 entreprises, +0,008 ETF). **Au sens strict, la règle n'est pas remplie** : on écrit donc, comme prévu, que 2023+ montre un signal absent du train. Ce signal est minuscule (0,3 % de la variance), au niveau de la moyenne : le Ridge, très freiné (alpha 10 000), prédit presque la moyenne. Aucun modèle n'est changé.

## Règle 2 · Le risque se prévoit : confirmé, et mieux qu'en validation
- HAR, R² de `y_vol_1m` (commun) : **0,334** > 0 (validation : 0,258).
- Persistance, AUC de `y_vol_haute` (commun) : **0,684** > 0,55 (validation : 0,606). ETF 0,702, entreprises 0,673.

## Règle 3 · HAR contre forêt : confirmé en mode commun
- Commun : HAR **0,334** devant la forêt 0,323 (Ridge 0,310) → « la volatilité passée contient presque toute l'information » est **confirmée**. Diebold-Mariano HAR/forêt : p = 0,41.
- Secondaire : entreprises, forêt 0,302 et HAR 0,300 (p = 0,89, écart non significatif) ; ETF, HAR 0,306 loin devant la forêt 0,081 (p = 0,06).

## Règle 4 · KPI = une assurance : NON confirmé pour la logistique
1 M€ en janvier 2023, moitié retirée sur les placements annoncés agités :

| Stratégie | Valeur fin 2026-09 | Gain / an | Volatilité | Gain / volatilité | Pire chute |
|---|---|---|---|---|---|
| Tout investi | 1,70 M€ | 15,2 % | 11,7 % | **1,30** | −9,2 % |
| **Alerte logistique (retenue)** | 1,53 M€ | 12,0 % | 9,4 % | **1,27** | **−7,5 %** |

La pire chute est moins profonde (−7,5 % contre −9,2 %), **mais le ratio gain / volatilité est plus bas (1,27 contre 1,30)**. Les deux conditions étaient exigées : **la règle n'est pas remplie**. Phrase écrite avant le test : « une assurance coûte en période calme ; on la juge sur la pire chute et le ratio ». 2023-2026 a été calme : 71 % de mois « calme », pire chute du marché −9,2 % seulement, aucun krach comparable à mars 2020.
*Exploratoire (règle 7, choix non retenus avant le test)* : l'alerte de l'arbre (ratio 1,59, 1,74 M€) et celle de la forêt (1,44) auraient fait mieux. Ce n'est pas une conclusion : choisir après coup serait de la triche.

## Règle 5 · OÙ sera le risque : confirmé
Commun, sur 45 mois : Spearman moyen HAR **0,663**, Ridge 0,665, forêt 0,658 (tous > 0,5, positifs **tous les mois**) ; le tiers annoncé le plus risqué l'est vraiment dans **65 %** (HAR), 66 % (Ridge), 65 % (forêt) des cas, contre 33 % par hasard.

## Règle 6 · Régimes (descriptif)
Mois 2023-2026 : 71 % calme · 18 % reprise · 11 % crise. Stabilité (ARI modèle du train contre K-means refait sur le test) : 0,12, faible. Aucune conclusion forte (45 mois).

## En une phrase pour l'oral
Sur 45 mois jamais vus, **le sens ne se devine toujours pas (≈ 0,50), le risque se devine encore mieux qu'avant (HAR 0,33, règle 0,68) et on sait où il sera (65 % contre 33 %)** ; l'alerte retenue réduit la pire chute, mais en période calme elle coûte un peu plus qu'elle ne protège : c'est une assurance, utile surtout en crise.
