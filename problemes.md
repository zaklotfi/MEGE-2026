# Problèmes de données

Un problème par ligne. Ne jamais corriger une valeur en silence : on la note ici, et la décision est prise en équipe.

| Date | Qui | Étape | Actif / variable | Problème | Décision |
|---|---|---|---|---|---|
| 2026-11-17 | Zakaria | 1 | LVMUY, NSRGY, SIEGY | ADR cotés hors des grandes bourses : volumes peu fiables | À vérifier à l'étape 2 |
| 2026-11-20 | Abdellah | 5 | ff_* | jeu Fama-French « à valider » dans le dictionnaire : facteurs des marchés émergents utilisés | À valider en réunion (émergents ou développés) |
| 2026-11-20 | Abdellah | 5 | ff_mkt_rf, ff_smb, ff_hml, ff_rmw, ff_cma, ff_rf | dernier mois disponible 2026-09-30 (attendu 2026-10-31) : laissé vide, pas de remplissage | Normal pour Fama-French (publié avec 1-2 mois de retard) ; sinon à vérifier |
| 2026-11-20 | Zakaria | 1 | Embraer (ERJ → EMBJ) | Le symbole ERJ ne répond plus sur Yahoo : l'ADR d'Embraer cote désormais sous EMBJ (historique complet depuis 2015) | EMBJ utilisé dans actifs.csv ; à citer dans le rapport |
| 2026-11-20 | Zakaria | 1 | AMX (América Móvil) | Télécoms : pas de secteur télécom dans le schéma, rangé en consommation | À valider en réunion |
| 2026-11-20 | Zakaria | 2 | EMBJ (Embraer) | Division de l'action par 4 le 2026-11-16 : Yahoo l'a enregistrée mais n'a pas encore ajusté les prix passés (saut de −76 % le 17/11) | Retélécharger les prix avant la version finale et vérifier que le saut a disparu |
| 2026-11-20 | Zakaria | 6 bis | trends | Google normalise la série de 0 à 100 sur toute la période (maximum futur inclus) : le niveau contient une information du futur | Proposition : utiliser seulement trends_var_3m dans les modèles ; à valider |
| 2026-11-20 | Zakaria | 4 | log_taille (ADR) | Nombre d'actions Yahoo à comparer à l'unité de l'ADR (TSM 1 ADR = 5 actions, BABA = 8, HDB = 3, LVMUY = 0,2, SIEGY = 0,5…) | À vérifier par Mohamed à l'étape 4 |
| 2026-11-20 | Mohamed | 2 | BABA | saut de prix +37% le 2022-03-16 | À vérifier : krach réel ou split ? |
| 2026-11-20 | Mohamed | 2 | EMBJ | saut de prix -76% le 2026-11-17 | À vérifier : krach réel ou split ? |
| 2026-11-20 | Mohamed | 2 | PBR | saut de prix -31% le 2020-03-09 | À vérifier : krach réel ou split ? |
| 2026-11-20 | Zakaria | 4 | HDB, SIEGY, TM | Yahoo n'a aucun dividende enregistré après début 2025 pour ces ADR : div_yield_12m tombe à 0 | Donnée manquante chez Yahoo, ne pas inventer ; limite à citer |
| 2026-11-20 | Zakaria | 4 | log_taille | Nombre d'actions Yahoo seulement à partir d'avril 2017 (EMBJ depuis 2025, TTE depuis 2021) : environ 15 % de vides en 2016-2026 | Laissé vide ; prétraitement |
| 2026-11-20 | Zakaria | 6 bis | GDELT | API très lente le 20/11 (12-15 s par requête, 1 requête sur 3 refusée) ; aucune donnée avant 2017 | Collecte lancée la nuit ; les mois de 2016 restent vides |
| 2026-11-20 | Mohamed | 6 bis | HDB | Trends « HDFC Bank » : TooManyRequestsError | Relancé le 2026-11-20 (mode manquants) : OK |
| 2026-11-20 | Mohamed | 6 bis | ITUB | Trends « Itau Unibanco » : TooManyRequestsError | Relancé le 2026-11-20 (mode manquants) : OK |
| 2026-11-20 | Mohamed | 6 bis | PBR | Trends « Petrobras » : TooManyRequestsError | Relancé le 2026-11-20 (mode manquants) : OK |
| 2026-11-20 | Mohamed | 6 bis | VALE | Trends « Vale » : TooManyRequestsError | Relancé le 2026-11-20 (mode manquants) : OK |
| 2026-11-20 | Mohamed | 6 bis | RDY | Trends « Dr Reddy's » : TooManyRequestsError | Relancé le 2026-11-20 (mode manquants) : OK |
| 2026-11-20 | Mohamed | 6 bis | AMX | Trends « America Movil » : TooManyRequestsError | Relancé le 2026-11-20 (mode manquants) : OK |
| 2026-11-20 | Mohamed | 6 bis | ABEV | Trends « Ambev » : TooManyRequestsError | Relancé le 2026-11-20 (mode manquants) : OK |
| 2026-11-20 | Mohamed | 6 bis | EMBJ | Trends « Embraer » : ConnectionError | Relancer plus tard |
| 2026-11-20 | Abdellah | 6 | taiwan / pib_croissance | FMI inaccessible : série FRED TWNNGDPRPCPPPT « National Accounts: Real Gross Domestic Product for Taiwan Province of China » (Percent Change) utilisée (même source FMI, republiée par FRED) | À vérifier : bonne série ? |
| 2026-11-20 | Abdellah | 6 | taiwan / inflation | FMI inaccessible : série FRED TWNPCPIPCPPPT « Prices: Consumer Price Index for Taiwan Province of China » (Percent Change) utilisée (même source FMI, republiée par FRED) | À vérifier : bonne série ? |
| 2026-11-20 | Abdellah | 6 | taiwan / compte_courant_pib | FMI inaccessible : série FRED TWNBCAGDPBP6PT « Balance of Payments: Total Net Current Account for Taiwan Province of China » (Percent of GDP) utilisée (même source FMI, republiée par FRED) | À vérifier : bonne série ? |
| 2026-11-20 | Abdellah | 6 | taiwan / chomage | ni FMI ni FRED : aucune série FRED trouvée pour « Unemployment Rate Taiwan » : colonne vide | À décider en équipe |
| 2026-11-20 | Abdellah | 6 | taiwan / reserves_mois_import, stabilite_politique | absents de la Banque mondiale et pas d'équivalent dans le FMI (WEO) : colonnes vides ; les 4 autres variables de Taïwan viennent du FMI WEO (ou de FRED si le FMI est inaccessible) | À décider en équipe |
| 2026-11-20 | Abdellah | 6 | epu | pas d'indice EPU publié pour ['afrique_du_sud', 'indonesie', 'turquie', 'taiwan', 'thailande', 'pologne', 'philippines'] : epu vide pour ces pays (la variable n'existe pas) | À décider en équipe |
| 2026-11-20 | Abdellah | 6 | taiwan / inflation | la série FRED TWNPCPIPCPPPT semble être l'inflation de fin d'année (décembre sur décembre : 1,7 % en 2016, 0,0 % en 2020, 2,7 % en 2023) alors que la Banque mondiale donne la moyenne annuelle pour les 12 autres pays : pas tout à fait comparable | À décider en équipe (garder, ou laisser vide pour Taïwan) |
| 2026-11-21 | Abdellah | 6 | gdelt_ton_pays, gdelt_volume_pays | Collecte GDELT pays terminée le 21/11 après deux jours de blocages (erreurs 429) : 13 pays, une requête par pays et par mesure, réponses brutes dans data/raw/gdelt_pays/ ; vide avant 2017 (GDELT commence en 2017) | Fait |
| 2026-11-21 | Abdellah | 6 | gdelt_volume_pays | 45 jours sans aucune donnée GDELT (les mêmes pour les 13 pays : pannes de GDELT), dont 13 jours en octobre 2026 : le nombre d'articles de ces mois est sous-estimé (octobre 2026 surtout). Le volume baisse aussi nettement depuis 2024 pour tous les pays (GDELT suit moins de sources) : le niveau n'est pas comparable dans le temps | À décider en équipe (utiliser un ratio ou un rang plutôt que le niveau ; ne pas utiliser octobre 2026) |
| 2026-11-20 | Zakaria | 6 bis | GDELT entreprises | Collecte terminée le 2026-11-22 à 14 h 11 : 54 séries sur 54 (27 entreprises x volume et ton, 2017-2026) ; vides après 2018 : ton 0 %, ratio de volume 1,3 % (TotalEnergies 35 % : nom adopté en 2021) | Fait |
| 2026-11-21 | Zakaria | 6 bis | GDELT entreprises | Passage d'une requête par année à une requête sur 2017-2026 entier. Vérifié sur ASML : 3 546 jours identiques à 100 % (volume et ton), écart 0 | Aucun impact sur les données ; méthode à citer dans le rapport |
| 2026-11-22 | Zakaria | 6 bis | JNJ, KO, RDY | Seules entreprises encore refusées par GDELT : leur nom contient & - ou ' | Requête nettoyée : "Johnson Johnson", "Coca Cola", "Dr Reddys" (expression exacte ; « Dr » seul est refusé par GDELT : keyword too short, vu par Abdellah) ; "Coca Cola" testé OK le 22/11 ; à citer dans le rapport |
| 2026-11-22 | Zakaria | 6 ter | esg_score | Aucune source gratuite : Yahoo ne renvoie plus de score ESG | Colonne non produite ; limite à citer dans le rapport |
| 2026-11-22 | Zakaria | 6 ter | surprise_bpa | Yahoo : environ 48 publications 2015-2026 pour 21 entreprises ; peu ou pas pour LVMUY, NSRGY, HSBC, TM (ADR hors cotation US principale) ; 18 % de vides en 2016-2026 | Laissé vide ; prétraitement |
| 2026-11-22 | Zakaria | 6 ter | elections.csv, notes_credit.csv | Vérifiées le 2026-11-22 : 52 élections confirmées sur Wikipédia (+ 3 ajoutées : Brésil 2e tour 2026, Mexique judiciaires 2025, Thaïlande 2026) ; 44 notes recoupées avec Trading Economics, 1 erreur corrigée (Thaïlande BBB+ et non A-), Corée 2016 au 08/08 | Fait |
| 2026-11-22 | Zakaria | 6 ter | surprise_bpa (HSBC, TM, SIEGY, RDY) | Peu de BPA sur les ADR : lus sur la cotation d'origine (HSBA.L, 7203.T, SIE.DE, DRREDDY.NS), 48 publications chacune ; vides 2016-2026 : 18 % -> 7,8 % (restent LVMH et Nestlé, publication semestrielle sans consensus gratuit) | Fait (v1.1) |
| 2026-11-22 | Zakaria | 6 bis | GDELT TTE | Requête « TotalEnergies OR "Total SA" OR "French oil major Total" » (nom avant mai 2021) : 2017-2020 de 0 à 4 000-8 000 articles par an ; vides après 2018 : 35 % -> 0 % | Fait (v1.1) |
| 2026-11-23 | Mohamed | nettoyage | 3 actifs-mois | rendement mensuel > ±50 % conservé | À confirmer contre les sources |
| 2026-11-23 | Mohamed | 4 | AMX | saut du nombre d'actions x0.70 au 2018-04-30 non corrigé (pas un ratio entier) | À décider en équipe |
| 2026-11-23 | Mohamed | 4 | ITUB | saut du nombre d'actions x1.47 au 2018-12-31 non corrigé (pas un ratio entier) | À décider en équipe |
| 2026-11-23 | Mohamed | nettoyage | 3 actifs-mois | rendement mensuel > ±50 % conservé | À confirmer contre les sources |
| 2026-11-23 | Zakaria | 4 | log_taille | Nombre d'actions Yahoo non corrigé des divisions d'actions (prix brut, lui, corrigé) : capitalisation sous-estimée avant chaque division (Apple x4 avant 2020, Amazon x20 avant 2022, HDFC Bank, Infosys, Novo Nordisk, Dr Reddy's, Embraer ; relevé aberrant de Toyota en 09/2021). Correction automatique : sauts arrondis à un ratio entier, contrôlés contre l'historique des divisions Yahoo (8 sur 8 confirmés). Apple 03/2020 : 280 -> 1 113 milliards $ | Fait (v1.1.1) |
