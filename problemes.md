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
| 2026-11-20 | Mohamed | 2 | BABA | saut de prix +37% le 2022-03-16 | À vérifier : krach réel ou split ? |
| 2026-11-20 | Mohamed | 2 | EMBJ | saut de prix -76% le 2026-11-17 | À vérifier : krach réel ou split ? |
| 2026-11-20 | Mohamed | 2 | PBR | saut de prix -31% le 2020-03-09 | À vérifier : krach réel ou split ? |
| 2026-11-20 | Mohamed | 6 bis | AAPL | GDELT timelinetone 2025 : HTTPError après 4 essais | Relancer cette année plus tard |
| 2026-11-20 | Zakaria | 4 | HDB, SIEGY, TM | Yahoo n'a aucun dividende enregistré après début 2025 pour ces ADR : div_yield_12m tombe à 0 | Donnée manquante chez Yahoo, ne pas inventer ; limite à citer |
| 2026-11-20 | Zakaria | 4 | log_taille | Nombre d'actions Yahoo seulement à partir d'avril 2017 (EMBJ depuis 2025, TTE depuis 2021) : environ 15 % de vides en 2016-2026 | Laissé vide ; prétraitement |
| 2026-11-20 | Zakaria | 6 bis | GDELT | API très lente le 20/11 (12-15 s par requête, 1 requête sur 3 refusée) ; aucune donnée avant 2017 | Collecte lancée la nuit ; les mois de 2016 restent vides |
| 2026-11-20 | Mohamed | 6 bis | MSFT | GDELT timelinetone 2026 : HTTPError après 4 essais | Relancer cette année plus tard |
| 2026-11-20 | Mohamed | 6 bis | HDB | Trends « HDFC Bank » : TooManyRequestsError | Relancé le 2026-11-20 (mode manquants) : OK |
| 2026-11-20 | Mohamed | 6 bis | ITUB | Trends « Itau Unibanco » : TooManyRequestsError | Relancé le 2026-11-20 (mode manquants) : OK |
| 2026-11-20 | Mohamed | 6 bis | ASML | GDELT timelinevolraw 2026 : HTTPError après 4 essais | Relancer cette année plus tard |
| 2026-11-20 | Mohamed | 6 bis | PBR | Trends « Petrobras » : TooManyRequestsError | Relancé le 2026-11-20 (mode manquants) : OK |
| 2026-11-20 | Mohamed | 6 bis | VALE | Trends « Vale » : TooManyRequestsError | Relancé le 2026-11-20 (mode manquants) : OK |
| 2026-11-20 | Mohamed | 6 bis | RDY | Trends « Dr Reddy's » : TooManyRequestsError | Relancé le 2026-11-20 (mode manquants) : OK |
| 2026-11-20 | Mohamed | 6 bis | AMX | Trends « America Movil » : TooManyRequestsError | Relancé le 2026-11-20 (mode manquants) : OK |
| 2026-11-20 | Mohamed | 6 bis | ABEV | Trends « Ambev » : TooManyRequestsError | Relancé le 2026-11-20 (mode manquants) : OK |
| 2026-11-20 | Mohamed | 6 bis | EMBJ | Trends « Embraer » : ConnectionError | Relancer plus tard |
