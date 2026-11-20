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
| 2026-11-20 | Abdellah | 6 | taiwan / pib_croissance | FMI inaccessible : série FRED TWNNGDPRPCPPPT « National Accounts: Real Gross Domestic Product for Taiwan Province of China » (Percent Change) utilisée (même source FMI, republiée par FRED) | À vérifier : bonne série ? |
| 2026-11-20 | Abdellah | 6 | taiwan / inflation | FMI inaccessible : série FRED TWNPCPIPCPPPT « Prices: Consumer Price Index for Taiwan Province of China » (Percent Change) utilisée (même source FMI, republiée par FRED) | À vérifier : bonne série ? |
| 2026-11-20 | Abdellah | 6 | taiwan / compte_courant_pib | FMI inaccessible : série FRED TWNBCAGDPBP6PT « Balance of Payments: Total Net Current Account for Taiwan Province of China » (Percent of GDP) utilisée (même source FMI, republiée par FRED) | À vérifier : bonne série ? |
| 2026-11-20 | Abdellah | 6 | taiwan / chomage | ni FMI ni FRED : aucune série FRED trouvée pour « Unemployment Rate Taiwan » : colonne vide | À décider en équipe |
| 2026-11-20 | Abdellah | 6 | taiwan / reserves_mois_import, stabilite_politique | absents de la Banque mondiale et pas d'équivalent dans le FMI (WEO) : colonnes vides ; les 4 autres variables de Taïwan viennent du FMI WEO (ou de FRED si le FMI est inaccessible) | À décider en équipe |
| 2026-11-20 | Abdellah | 6 | epu | pas d'indice EPU publié pour ['afrique_du_sud', 'indonesie', 'turquie', 'taiwan', 'thailande', 'pologne', 'philippines'] : epu vide pour ces pays (la variable n'existe pas) | À décider en équipe |
| 2026-11-20 | Abdellah | 6 | taiwan / inflation | la série FRED TWNPCPIPCPPPT semble être l'inflation de fin d'année (décembre sur décembre : 1,7 % en 2016, 0,0 % en 2020, 2,7 % en 2023) alors que la Banque mondiale donne la moyenne annuelle pour les 12 autres pays : pas tout à fait comparable | À décider en équipe (garder, ou laisser vide pour Taïwan) |
| 2026-11-20 | Abdellah | 6 | gdelt_ton_pays, gdelt_volume_pays | GDELT bloque les requêtes (limite dépassée ou site saturé) : collecte arrêtée, les réponses déjà reçues sont gardées dans data/raw/gdelt_pays/ | Relancer « python -m src.etape6_pays news » plus tard |
