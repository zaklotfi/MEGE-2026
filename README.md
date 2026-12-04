# MEGE-2026 · Peut-on prévoir les marchés avec des données gratuites ?

**M**archés **É**mergents et **G**randes **E**ntreprises : un dataset mensuel 2016-2026 construit de zéro, puis un projet complet de data mining (méthode CRISP-DM) sur 40 placements : 13 ETF de pays émergents et 27 grandes entreprises mondiales.

[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zaklotfi/MEGE-2026/blob/main/notebooks/MEGE2026_notebook_final.ipynb)

> **Pour le correcteur.** Le livrable est le notebook [`notebooks/MEGE2026_notebook_final.ipynb`](notebooks/MEGE2026_notebook_final.ipynb) : tout le projet, dans l'ordre CRISP-DM, avec le nom du responsable de chaque section. Le bouton ci-dessus l'ouvre dans Colab ; **Exécution › Tout exécuter** suffit (la première cellule télécharge le projet et installe les bibliothèques).

---

## Carte du projet : où trouver quoi

**Astuce Colab.** L'icône **☰ Sommaire** (barre de gauche) affiche la liste des sections : un clic y emmène directement. **Ctrl+F** cherche un mot dans tout le notebook.

**Dans le notebook final**

| Section | Ce qu'on y trouve | Qui | Code d'origine |
|---|---|---|---|
| Début | résumé en 3 phrases, sommaire, comment exécuter | | |
| 1. Métier | la question de l'investisseur, les 4 cibles, le critère de réussite | Zakaria | |
| 2.1 Dataset | 40 placements × 129 mois, les sources, la construction | Zakaria | [`src/etape2…9_*.py`](src/) |
| 2.2 Exploration (EDA) | graphiques, corrélations | Abdellah | [`notebooks/02_eda.ipynb`](notebooks/02_eda.ipynb) |
| 3. Préparation | découpage dans le temps, nettoyage, anti-fuite | Mohamed | [`src/preprocessing.py`](src/preprocessing.py) |
| 4.1 Classification | battre le marché ? mois agité ? et résultats par régime | Mohamed | [`src/classification.py`](src/classification.py) |
| 4.2 Régression | rendement et volatilité du mois suivant, Ridge | Abdellah | [`src/regression.py`](src/regression.py) |
| 5.1 à 5.4 Non supervisé | ACP, régimes de marché, familles de placements, Apriori | Zakaria | [`src/non_supervise.py`](src/non_supervise.py) |
| 5.5 Anomalies | forêt d'isolement : les cas « bizarres » (un placement, un mois) | Mohamed | [`src/anomalies.py`](src/anomalies.py) |
| 6. Presse | les articles de presse et FinBERT | Abdellah | [`src/etape6bis_*.py`](src/) |
| 7.1 à 7.5 Évaluation | métriques, sur-apprentissage, KPI en euros, modèle retenu | Zakaria | [`src/evaluation.py`](src/evaluation.py) |
| 7.6 Test final | 2023-2026, ouvert une seule fois | Zakaria | [`src/test_final.py`](src/test_final.py) |
| 8 à 10 | recommandations, limites, conclusion, travail d'équipe | tous | |

**Je cherche… → j'ouvre**

| Je cherche | J'ouvre |
|---|---|
| le sens d'une variable | [`docs/dictionnaire_variables.md`](docs/dictionnaire_variables.md) |
| les règles du test final | [`docs/protocole_test_final.md`](docs/protocole_test_final.md) |
| les résultats du test final | [`docs/resultats_test_final.md`](docs/resultats_test_final.md) |
| les graphiques | [`docs/figures/`](docs/figures/) |
| les scores de classification | [`docs/classification_cv.csv`](docs/classification_cv.csv) |
| les scores de régression | [`docs/regression_cv.csv`](docs/regression_cv.csv) |
| les données | [`data/final/`](data/final/) |
| le code figé avant le test | le tag [`gel-avant-test`](https://github.com/zaklotfi/MEGE-2026/tree/gel-avant-test) |

**Les dossiers du dépôt**

| Dossier | Contenu |
|---|---|
| [`notebooks/`](notebooks/) | le notebook final, et le détail de chaque partie : `01_nettoyage`, `02_eda`, `03_classification`, `04_acp_clustering`, `05_regression`, `06_anomalies` |
| [`src/`](src/) | le code : collecte (`etape2` à `etape9`), préparation (`preprocessing`), modèles (`classification`, `regression`, `non_supervise`, `anomalies`), évaluation et test final |
| [`data/final/`](data/final/) | le dataset : brut, nettoyé, régimes de marché, items Apriori |
| [`docs/`](docs/) | dictionnaire des variables, protocole et résultats du test final, tables (`resultats/`) et figures (`figures/`) |
| [`problemes.md`](problemes.md) | chaque problème de données et la décision prise |
| [`CONVENTIONS.md`](CONVENTIONS.md) | conventions de nommage et règles anti-fuite de l'équipe |
| [`tests/`](tests/) | test de toute la chaîne sur un faux dataset |

---

## En trois phrases

1. **Le sens du marché ne se devine pas** : savoir si un placement va monter ou battre son marché le mois suivant, aucun modèle n'y arrive mieux que pile ou face (AUC ≈ 0,50).
2. **Le risque, lui, se devine en partie** : on prévoit quand un placement va être agité (AUC 0,68) et à quel point (R² 0,33), sur 45 mois jamais vus.
3. **La peur des marchés (l'indice VIX) est la variable clé**, et des outils simples font aussi bien que des modèles complexes.

---

## 1. Le problème (compréhension du métier)

Un investisseur institutionnel décide chaque mois où placer son argent entre des pays émergents et des grandes entreprises. À la fin de chaque mois, avec seulement ce qu'il sait à ce moment-là, il se pose quatre questions sur **le mois suivant** :

| Question | Cible | Tâche |
|---|---|---|
| Ce placement va-t-il **battre son marché** ? | `y_bat_marche` (oui / non) | classification |
| Va-t-il être **plus agité que d'habitude** ? | `y_vol_haute` (oui / non) | classification |
| Quel sera son **rendement** (gain en %) ? | `y_ret_1m` | régression |
| Quelle sera sa **volatilité** (ampleur des secousses) ? | `y_vol_1m` | régression |

Et sans question précise (non supervisé) : existe-t-il des **types de mois** (calme, crise…) et des **familles de placements** qui se ressemblent ?

**Petit lexique.** *Rendement* : ce qu'on a gagné ou perdu dans le mois (100 € → 105 €, c'est +5 %). *Volatilité* : l'ampleur des secousses du prix, jour après jour. *VIX* : « l'indice de la peur », l'agitation que les investisseurs attendent sur la Bourse américaine. *ETF* : un panier qui copie toute une Bourse (EWZ = le Brésil).

**Critère de réussite.** Un modèle n'est utile que s'il bat une **référence simple** : toujours répondre la moyenne, ou dire « le mois prochain ressemblera à ce mois-ci » (persistance), ou, pour le risque, le modèle HAR classique en finance.

---

## 2. Les données

**5 160 lignes = 40 placements × 129 mois (janvier 2016 à septembre 2026)**, 84 colonnes. Une ligne = un placement à la fin d'un mois. Deux indices servent de référence : MSCI Emerging Markets (EEM) et MSCI World (URTH).

| Famille de variables | Exemples | Sources (toutes gratuites) |
|---|---|---|
| Marché du placement | rendements, volatilité, bêta, chute depuis le sommet | Yahoo Finance |
| Entreprises | taille, dividende, surprise des bénéfices | Yahoo Finance |
| Monde | VIX, pétrole, dollar, cuivre, taux, facteurs Fama-French | FRED, Kenneth French |
| Pays | croissance, inflation, chômage, risque géopolitique et politique | Banque mondiale, FMI, indices GPR (Caldara-Iacoviello) et EPU |
| Presse | ton et volume des articles, score FinBERT de 465 000 titres | GDELT, Google BigQuery |
| Attention du public | recherches Google | Google Trends |
| Événements | élections, notes de crédit des pays | relevés à la main, sources notées |

Chaque colonne est décrite dans [`docs/dictionnaire_variables.md`](docs/dictionnaire_variables.md). Chaque problème de données rencontré (actions divisées, séries manquantes, pannes de sources) est noté avec la décision prise dans [`problemes.md`](problemes.md). Rien n'est inventé : une valeur absente reste absente.

---

## 3. La règle d'or : ne jamais utiliser le futur

C'est le cœur de la préparation. Un modèle qui « voit » le futur pendant son entraînement obtient un score magnifique… et ne sert à rien.

- Une ligne ne contient que ce qui est **connu à la fin du mois** ; les cibles sont celles du **mois suivant**.
- **Apprentissage 2016-2021**, **2022 en tampon** (jamais utilisé), **test final 2023-2026** (45 mois).
- Tout ce qui s'apprend (remplissage des vides, mise à l'échelle, modèles, groupes) s'apprend **sur 2016-2021 seulement**.
- **Validation dans le temps** : 5 « examens » successifs, on apprend sur le passé et on vérifie sur l'année suivante, avec un mois d'écart. On ne mélange jamais les mois.
- La preuve que c'est indispensable : en mélangeant les mois au hasard, la même forêt passe d'une AUC de **0,58 à 0,82**. Le score « trop beau » vient d'une fuite d'information ([`src/demo_melanger_mois.py`](src/demo_melanger_mois.py)).
- Les variables qui trahissent l'époque (niveau des recherches Google, prix bruts du pétrole ou du dollar) sont retirées des modèles.

---

## 4. Les méthodes

| Étape | Ce qu'on a fait | Notebook |
|---|---|---|
| Préparation | colonnes trop vides retirées, prolongation de 2 mois au plus, colonnes témoins des vides, médiane, bornage des extrêmes, mise à l'échelle, encodage 0/1 des catégories (tout appris sur le train) | `01_nettoyage` |
| Exploration | statistiques par type, corrélations avec les cibles, comportement en crise | `02_eda` |
| Classification | arbre de décision, forêt aléatoire (300 arbres), régression logistique, contre « toujours la même réponse » et la persistance | `03_classification` |
| Régression | Ridge, arbre, forêt, modèle HAR (volatilité du dernier mois, trimestre et année) | `05_regression` |
| Non supervisé | ACP, K-means sur les mois (régimes de marché) et sur les placements (familles), règles d'association Apriori | `04_acp_clustering` |
| Anomalies | forêt d'isolement | `06_anomalies` |
| Presse | FinBERT (modèle de langage spécialisé en finance) sur 465 000 titres, comparaison avec et sans presse | notebook final, section 6 |
| Évaluation | toutes les métriques (exactitude, précision, rappel, F1, AUC, MAE, R²), apprentissage contre validation (sur-apprentissage), KPI en euros, test final unique | notebook final, section 7 |

---

## 5. Les résultats

### Supervisé : validation (2016-2021) puis test final (2023-2026)

| Question | Meilleur modèle | Validation | Test final |
|---|---|---|---|
| Battre son marché ? | aucun | AUC ≈ 0,50 | AUC ≤ 0,55 |
| Rendement du mois suivant | aucun | R² ≤ 0 | R² ≈ 0 (+0,003 au mieux) |
| Mois agité ? | règle de persistance | AUC 0,62 | **AUC 0,68** |
| Volatilité du mois suivant | HAR (3 nombres) | R² 0,27 | **R² 0,33** (forêt 0,32) |
| Où sera le risque ? | classement HAR | – | le tiers annoncé le plus risqué l'est vraiment **65 %** du temps (33 % au hasard) |

Le test final a été lancé **une seule fois**, depuis le tag `gel-avant-test`, avec des règles de lecture écrites **avant** : [`docs/protocole_test_final.md`](docs/protocole_test_final.md) et [`docs/resultats_test_final.md`](docs/resultats_test_final.md).

### Non supervisé

- **ACP** : 22 variables communes résumées en 9 axes (85 % de l'information) ; les deux grandes idées sont la **tendance** et l'**agitation**.
- **Régimes de marché** (K-means, k = 3) : **calme** (37 mois), **reprise** (15), **crise** (20). Le Covid et la guerre en Ukraine sont retrouvés sans donner les dates.
- **Familles de placements** (K-means, k = 4) : les placements se regroupent par comportement plus que par pays.
- **Apriori** : la meilleure règle, « peur haute (VIX) et dollar stable → mois agité », est vraie **86 %** du temps contre 48 % en moyenne (lift 1,79). Toutes les meilleures règles contiennent « VIX haut ».
- **Anomalies** : sur 29 lignes jugées les plus bizarres, **25 sont en mars 2020**. Le Covid est trouvé seul.

### Presse (FinBERT)

Ajouter la presse ne change presque rien (au mieux +0,006 de R²) : quand un article paraît, l'information est déjà dans les prix.

### Le KPI en euros

1 M€ placé à parts égales ; quand le modèle annonce un mois agité, on retire la moitié de la somme sur ces placements.

| 2017-2021 (avec le Covid) | Tout investi | Avec l'alerte |
|---|---|---|
| Valeur finale | 2,00 M€ | 1,92 M€ |
| Pire chute | −27,5 % | **−17,6 %** |
| Perte de mars 2020 | −181 k€ | **−90 k€** |

Un peu moins de gain, beaucoup moins de risque : l'alerte fonctionne comme une **assurance**. Sur 2023-2026, période calme (71 % de mois calmes), elle a réduit la pire chute (−7,5 % contre −9,2 %) mais coûté un peu de gain : une assurance coûte les années sans accident.

---

## 6. Recommandations

1. **Utiliser les alertes de volatilité comme une assurance**, pas pour gagner plus : elles divisent par deux les pertes en crise.
2. **Surveiller la peur des marchés (VIX) en priorité** : c'est la variable la plus utile des modèles et des règles.
3. **Préférer les outils simples pour mesurer le risque** : HAR et la règle de persistance font aussi bien que les forêts, et ils sont transparents.
4. **Répartir le risque avec le classement**, et diversifier par comportement (les familles), pas seulement par pays.
5. **Ne pas chercher à deviner le sens du marché** avec des données publiques, et se méfier des prévisions en pleine crise.

## 7. Limites

Biais du survivant (les 27 entreprises sont les géants d'aujourd'hui) ; une seule grande crise pour apprendre et une période de test calme ; données gratuites, parfois annuelles ; presse seulement depuis 2017 ; un seul horizon (un mois) ; coûts de transaction non comptés. Le détail est dans la section 9 du notebook final.

---

## 8. Organisation du dépôt

Voir la [carte du projet](#carte-du-projet--où-trouver-quoi) en haut de cette page : les sections du notebook, les dossiers et où trouver chaque résultat.

## 9. Équipe

| Membre | Rôle |
|---|---|
| **Mohamed Saad El Hadaoui** | marchés et entreprises, nettoyage, classification, détection d'anomalies |
| **Abdellah Elmir** | variables mondiales et pays, presse, exploration (EDA), régression, FinBERT |
| **Zakaria Lotfi** | chef de projet : assemblage du dataset, ACP, régimes, familles, Apriori, évaluation et KPI, test final, notebook final |

---

## 10. Refaire tourner le projet

**Sur Colab** : le bouton en haut de cette page, puis **Exécution › Tout exécuter**.

**Sur son ordinateur** (Python 3.12 et git) :

```bash
git clone https://github.com/zaklotfi/MEGE-2026.git
cd MEGE-2026
python3.12 -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
python -m src.verif_env            # doit afficher « Environnement prêt. »
```

Puis ouvrir `notebooks/MEGE2026_notebook_final.ipynb` (ou les notebooks `01` à `06`). Le dataset final est déjà dans le dépôt : **aucune clé n'est nécessaire pour les notebooks**.

Vérifier toute la chaîne sur un faux dataset : `bash tests/test_chaine.sh` (doit finir par « CHAINE OK »).

Recollecter les données depuis les sources (facultatif, long) : copier `.env.example` en `.env`, y mettre une clé FRED gratuite (https://fredaccount.stlouisfed.org, rubrique « API Keys »), puis lancer les étapes dans l'ordre (`python -m src.etape2_prix`, …, `python -m src.etape9_controles`). Le fichier `.env` n'est jamais envoyé sur GitHub.

---

## Pour l'équipe

**VS Code** : ouvrir le dossier `MEGE-2026` lui-même ; accepter les extensions recommandées (Python, Pylance, Jupyter, Data Wrangler) ; choisir l'interpréteur `.venv` (`Cmd/Ctrl + Maj + P` › « Python: Select Interpreter ») et le noyau `.venv` dans les notebooks. Les réglages communs (`.vscode/settings.json`) font tourner scripts et notebooks depuis la racine du projet.

**Au quotidien** :

```bash
git pull                           # avant de commencer
source .venv/bin/activate
# ... travailler ...
git add <fichiers modifiés>
git commit -m "etape: ce qui a été fait"
git push
```

Une nouvelle bibliothèque : prévenir l'équipe et l'ajouter à `requirements.txt` avec sa version.
