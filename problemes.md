# Problèmes de données

Un problème par ligne. Ne jamais corriger une valeur en silence : on la note ici, et la décision est prise en équipe.

| Date | Qui | Étape | Actif / variable | Problème | Décision |
|---|---|---|---|---|---|
| 2026-11-17 | Zakaria | 1 | LVMUY, NSRGY, SIEGY | ADR cotés hors des grandes bourses : volumes peu fiables | À vérifier à l'étape 2 |
| 2026-11-20 | Abdellah | 5 | ff_* | jeu Fama-French « à valider » dans le dictionnaire : facteurs des marchés émergents utilisés | À valider en réunion (émergents ou développés) |
| 2026-11-20 | Abdellah | 5 | ff_mkt_rf, ff_smb, ff_hml, ff_rmw, ff_cma, ff_rf | dernier mois disponible 2026-09-30 (attendu 2026-10-31) : laissé vide, pas de remplissage | Normal pour Fama-French (publié avec 1-2 mois de retard) ; sinon à vérifier |
| 2026-11-20 | Abdellah | 5 | ff_mkt_rf | dernier mois disponible 2026-09-30 (attendu 2026-10-31) : laissé vide, pas de remplissage | Normal pour Fama-French (publié avec 1-2 mois de retard) ; sinon à vérifier |
| 2026-11-20 | Abdellah | 5 | ff_smb | dernier mois disponible 2026-09-30 (attendu 2026-10-31) : laissé vide, pas de remplissage | Normal pour Fama-French (publié avec 1-2 mois de retard) ; sinon à vérifier |
| 2026-11-20 | Abdellah | 5 | ff_hml | dernier mois disponible 2026-09-30 (attendu 2026-10-31) : laissé vide, pas de remplissage | Normal pour Fama-French (publié avec 1-2 mois de retard) ; sinon à vérifier |
| 2026-11-20 | Abdellah | 5 | ff_rmw | dernier mois disponible 2026-09-30 (attendu 2026-10-31) : laissé vide, pas de remplissage | Normal pour Fama-French (publié avec 1-2 mois de retard) ; sinon à vérifier |
| 2026-11-20 | Abdellah | 5 | ff_cma | dernier mois disponible 2026-09-30 (attendu 2026-10-31) : laissé vide, pas de remplissage | Normal pour Fama-French (publié avec 1-2 mois de retard) ; sinon à vérifier |
| 2026-11-20 | Abdellah | 5 | ff_rf | dernier mois disponible 2026-09-30 (attendu 2026-10-31) : laissé vide, pas de remplissage | Normal pour Fama-French (publié avec 1-2 mois de retard) ; sinon à vérifier |
| 2026-11-20 | Zakaria | 1 | Embraer (ERJ → EMBJ) | Le symbole ERJ ne répond plus sur Yahoo : l'ADR d'Embraer cote désormais sous EMBJ (historique complet depuis 2015) | EMBJ utilisé dans actifs.csv ; à citer dans le rapport |
| 2026-11-20 | Zakaria | 1 | AMX (América Móvil) | Télécoms : pas de secteur télécom dans le schéma, rangé en consommation | À valider en réunion |
| 2026-11-20 | Zakaria | 2 | EMBJ (Embraer) | Division de l'action par 4 le 2026-11-16 : Yahoo l'a enregistrée mais n'a pas encore ajusté les prix passés (saut de −76 % le 17/11) | Retélécharger les prix avant la version finale et vérifier que le saut a disparu |
| 2026-11-20 | Zakaria | 6 bis | trends | Google normalise la série de 0 à 100 sur toute la période (maximum futur inclus) : le niveau contient une information du futur | Proposition : utiliser seulement trends_var_3m dans les modèles ; à valider |
| 2026-11-20 | Zakaria | 4 | log_taille (ADR) | Nombre d'actions Yahoo à comparer à l'unité de l'ADR (TSM 1 ADR = 5 actions, BABA = 8, HDB = 3, LVMUY = 0,2, SIEGY = 0,5…) | À vérifier par Mohamed à l'étape 4 |
