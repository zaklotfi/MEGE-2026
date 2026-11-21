"""
Étape 6 · Variables des 13 pays (rôle B, Abdellah)

    python -m src.etape6_pays                  # les trois tables, 13 pays
    python -m src.etape6_pays macro            # une seule partie : macro, risque ou news
    python -m src.etape6_pays news --petit     # version courte : 5 pays (pour tester de bout en bout)

Trois tables, clé = date + pays (pays en minuscules sans accent, comme dans actifs.csv) :

  MACRO_PAYS   pib_croissance, inflation, compte_courant_pib, reserves_mois_import, chomage,
               stabilite_politique
               Source : Banque mondiale (API v2 ; stabilité politique = base WGI).
               Taïwan, absent de la Banque mondiale : FMI (WEO) ; pas de réserves ni de stabilité (vides).
               Règle juillet A+1 : la valeur de l'année A n'apparaît qu'à partir du 31 juillet A+1
               (le PIB 2019 apparaît le 2020-07-31). De juillet A+1 à juin A+2, la ligne porte la valeur
               de l'année A ; si cette valeur n'existe pas, la ligne reste VIDE (on ne reprend pas l'année d'avant).

  RISQUE_PAYS  gpr (Caldara et Iacoviello, indice pays GPRC_<ISO3>), epu (Baker, Bloom et Davis)
               Décalés d'un mois : la valeur de mars est placée en avril.
               EPU n'existe que pour certains pays : vide pour les autres.

  NEWS_PAYS    gdelt_ton_pays (ton moyen des articles qui citent le pays dans le mois),
               gdelt_volume_pays (nombre d'articles qui citent le pays dans le mois)
               Source : API GDELT DOC 2.0, une requête par pays et par mesure (26 en tout, pause de 10 s),
               ou année par année si GDELT regroupe les jours. GDELT commence en 2017 : 2015-2016 restent vides.
               Si GDELT bloque, le script s'arrête proprement : relancer plus tard, il reprend où il en était
               (une réponse par fichier dans data/raw/gdelt_pays/).

Le brut est toujours gardé dans data/raw/ ; aucune valeur vide n'est remplie ; les anomalies vont
dans problemes.md ; le mois en cours (incomplet) est retiré.
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from src.config import MACRO_PAYS, NEWS_PAYS, RISQUE_PAYS
from src.outils_b import (ENTETES_NAVIGATEUR, GdeltIndisponible, dernier_mois_complet, dossier_raw,
                          en_fin_de_mois, grille_mois, noter_probleme, requete_gdelt, sauver, telecharger)

ETAPE = "6"

# pays (actifs.csv) -> code ISO3, nom anglais (fichier EPU), requête GDELT
PAYS = pd.DataFrame([
    ("bresil",         "BRA", ["Brazil"],                   '"Brazil"'),
    ("inde",           "IND", ["India"],                    '"India"'),
    ("chine",          "CHN", ["China", "Mainland China"],  '"China"'),
    ("mexique",        "MEX", ["Mexico"],                   '"Mexico"'),
    ("afrique_du_sud", "ZAF", ["South Africa"],             '"South Africa"'),
    ("indonesie",      "IDN", ["Indonesia"],                '"Indonesia"'),
    ("turquie",        "TUR", ["Turkey"],                   '("Turkey" OR "Turkiye")'),
    ("coree_du_sud",   "KOR", ["Korea", "South Korea"],     '"South Korea"'),
    ("taiwan",         "TWN", ["Taiwan"],                   '"Taiwan"'),
    ("thailande",      "THA", ["Thailand"],                 '"Thailand"'),
    ("pologne",        "POL", ["Poland"],                   '"Poland"'),
    ("chili",          "CHL", ["Chile"],                    '"Chile"'),
    ("philippines",    "PHL", ["Philippines"],              '"Philippines"'),
], columns=["pays", "iso3", "noms_epu", "requete_gdelt"])
PAYS_PETIT = ["bresil", "inde", "chine", "mexique", "afrique_du_sud"]

# ---------------------------------------------------------------- macro
URL_BM = "https://api.worldbank.org/v2/country/{pays}/indicator/{indicateur}"
URL_FMI = "https://www.imf.org/external/datamapper/api/v1/{indicateur}/TWN"
# colonne -> codes possibles, essayés dans l'ordre. La base (source) de chaque code est demandée
# à l'API de la Banque mondiale elle-même : les indicateurs de gouvernance (WGI) ont changé de code
# et de base avec la révision 2025 (PV.EST -> GOV_WGI_PV_EST).
INDICATEURS_BM = {
    "pib_croissance":       ["NY.GDP.MKTP.KD.ZG"],   # croissance du PIB réel, %
    "inflation":            ["FP.CPI.TOTL.ZG"],      # inflation (prix à la consommation), %
    "compte_courant_pib":   ["BN.CAB.XOKA.GD.ZS"],   # solde courant, % du PIB
    "reserves_mois_import": ["FI.RES.TOTL.MO"],      # réserves de change, mois d'importations
    "chomage":              ["SL.UEM.TOTL.ZS"],      # chômage, % de la population active (OIT)
    "stabilite_politique":  ["GOV_WGI_PV_EST", "GOV_WGI_PV.EST", "PV.EST"],  # -2,5 à +2,5
}
URL_BM_INDICATEUR = "https://api.worldbank.org/v2/indicator/{indicateur}"

# Taïwan si le FMI refuse la connexion : séries du FMI republiées par FRED (même clé que l'étape 5).
# On cherche la série par son titre ; l'identifiant choisi est affiché et noté dans problemes.md.
URL_FRED_SERIE = "https://api.stlouisfed.org/fred/series"
URL_FRED_RECHERCHE = "https://api.stlouisfed.org/fred/series/search"
# Identifiants FRED connus (FMI, Asia and Pacific Regional Economic Outlook) ; None = on cherche par le titre
SERIES_FRED_TAIWAN = {
    "pib_croissance":     "TWNNGDPRPCPPPT",   # National Accounts: Real GDP, Percent Change
    "inflation":          "TWNPCPIPCPPPT",    # Prices: Consumer Price Index, Percent Change
    "compte_courant_pib": "TWNBCAGDPBP6PT",   # Balance of Payments: Total Net Current Account, % du PIB
    "chomage":            None,
}
URL_FRED_OBS = "https://api.stlouisfed.org/fred/series/observations"
RECHERCHE_FRED_TAIWAN = {   # colonne -> (texte cherché, mots obligatoires dans le titre (tuple = l'un ou l'autre), unité)
    "pib_croissance":     ("Real Gross Domestic Product Taiwan", ["Real Gross Domestic Product", "Taiwan"], "Percent Change"),
    "inflation":          ("Consumer Prices Taiwan inflation", ["Taiwan", ("Consumer Price", "Inflation")], "Percent Change"),
    "compte_courant_pib": ("Current Account Balance Taiwan percent of GDP", ["Current Account", "Taiwan"], "Percent of GDP"),
    "chomage":            ("Unemployment Rate Taiwan", ["Unemployment", "Taiwan"], "Percent"),
}
INDICATEURS_FMI_TAIWAN = {"pib_croissance": "NGDP_RPCH", "inflation": "PCPIPCH",
                          "compte_courant_pib": "BCA_NGDPD", "chomage": "LUR"}
COLONNES_MACRO = list(INDICATEURS_BM)

URL_GPR = "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls"
URL_EPU = "https://www.policyuncertainty.com/media/All_Country_Data.xlsx"


def selection_pays(petit: bool) -> pd.DataFrame:
    return PAYS[PAYS["pays"].isin(PAYS_PETIT)] if petit else PAYS


# ======================================================== MACRO
def base_de_l_indicateur(indicateur: str) -> str:
    """Demande à la Banque mondiale dans quelle base (source) se trouve un indicateur (ex. 2 = WDI, 3 = WGI)."""
    r = telecharger(URL_BM_INDICATEUR.format(indicateur=indicateur), params={"format": "json"}, essais=3)
    contenu = r.json()
    if len(contenu) < 2 or not contenu[1]:
        raise ValueError(f"code inconnu de la Banque mondiale ({str(contenu)[:120]})")
    return str(contenu[1][0]["source"]["id"])


def telecharger_banque_mondiale(pays: pd.DataFrame) -> None:
    codes = ";".join(pays.loc[pays["iso3"] != "TWN", "iso3"])
    for col, candidats in INDICATEURS_BM.items():
        reussi, erreurs = False, []
        for indicateur in candidats:
            try:
                source = base_de_l_indicateur(indicateur)
                print(f"Banque mondiale : {indicateur} (base {source}) -> {col}")
                r = telecharger(URL_BM.format(pays=codes, indicateur=indicateur), essais=3,
                                params={"format": "json", "per_page": 20000, "source": source,
                                        "date": f"2012:{pd.Timestamp.today().year}"})
                contenu = r.json()
                if len(contenu) >= 2 and contenu[1]:
                    (dossier_raw("banque_mondiale") / f"{col}.json").write_text(r.text, encoding="utf-8")
                    reussi = True
                    break
                erreurs.append(f"{indicateur} : aucune donnée")
            except Exception as e:
                erreurs.append(f"{indicateur} : {str(e)[:150]}")
        if not reussi:
            noter_probleme(ETAPE, col, f"Banque mondiale non téléchargée ({' ; '.join(erreurs)})")


def telecharger_fmi_taiwan() -> list[str]:
    """Taïwan depuis le FMI (DataMapper). Renvoie les colonnes qui n'ont pas pu être téléchargées."""
    manquantes = []
    for col, indicateur in INDICATEURS_FMI_TAIWAN.items():
        print(f"FMI Taïwan : {indicateur} ({col})")
        try:
            r = telecharger(URL_FMI.format(indicateur=indicateur), essais=2, pause=5, entetes=ENTETES_NAVIGATEUR)
            (dossier_raw("fmi") / f"{indicateur}_TWN.json").write_text(r.text, encoding="utf-8")
        except Exception as e:
            print(f"  FMI refuse ou ne répond pas ({str(e)[:80]}) : on essaiera FRED")
            manquantes.append(col)
    return manquantes


def telecharger_fred_taiwan(colonnes: list[str]) -> None:
    """Plan B pour Taïwan : les mêmes séries du FMI, republiées par FRED (accessible depuis ton PC)."""
    from src.config import FRED_API_KEY
    if not FRED_API_KEY:
        noter_probleme(ETAPE, "taiwan", "FMI inaccessible et pas de clé FRED : macro de Taïwan vide")
        return
    for col in colonnes:
        texte, mots, unite = RECHERCHE_FRED_TAIWAN[col]
        try:
            if SERIES_FRED_TAIWAN.get(col):
                r = telecharger(URL_FRED_SERIE, essais=3, params={"series_id": SERIES_FRED_TAIWAN[col],
                                                                 "api_key": FRED_API_KEY, "file_type": "json"})
                serie = r.json()["seriess"][0]
            else:
                r = telecharger(URL_FRED_RECHERCHE, essais=3, params={
                    "search_text": texte, "api_key": FRED_API_KEY, "file_type": "json", "limit": 50,
                    "filter_variable": "frequency", "filter_value": "Annual"})

                def titre_ok(titre: str) -> bool:
                    t = titre.lower()
                    return all(any(a.lower() in t for a in (m if isinstance(m, tuple) else (m,))) for m in mots)

                choix = [x for x in r.json().get("seriess", [])
                         if titre_ok(x["title"]) and x.get("units", "").startswith(unite)]
                if not choix:
                    raise ValueError(f"aucune série FRED trouvée pour « {texte} »")
                serie = choix[0]
            obs = telecharger(URL_FRED_OBS, essais=3, params={"series_id": serie["id"], "api_key": FRED_API_KEY,
                                                             "file_type": "json"}).json()
            (dossier_raw("fred_taiwan") / f"{col}.json").write_text(json.dumps({"serie": serie, **obs}), encoding="utf-8")
            print(f"  FRED Taïwan : {col} <- {serie['id']} « {serie['title']} » ({serie.get('units')})")
            noter_probleme(ETAPE, f"taiwan / {col}", f"FMI inaccessible : série FRED {serie['id']} "
                                                     f"« {serie['title']} » ({serie.get('units')}) utilisée "
                                                     f"(même source FMI, republiée par FRED)",
                           "À vérifier : bonne série ?")
        except Exception as e:
            noter_probleme(ETAPE, f"taiwan / {col}", f"ni FMI ni FRED : {str(e)[:150]} : colonne vide")


def telecharger_macro(pays: pd.DataFrame) -> None:
    """Brut gardé tel quel dans data/raw/ (banque_mondiale/, fmi/, fred_taiwan/)."""
    telecharger_banque_mondiale(pays)
    if "TWN" in set(pays["iso3"]):
        manquantes = telecharger_fmi_taiwan()
        if manquantes:
            telecharger_fred_taiwan(manquantes)


def lire_macro_annuelle() -> pd.DataFrame:
    """Relit le brut -> une ligne par iso3 et année, une colonne par indicateur."""
    lignes = []
    for col in INDICATEURS_BM:
        chemin = dossier_raw("banque_mondiale") / f"{col}.json"
        if not chemin.exists():
            continue
        contenu = json.loads(chemin.read_text(encoding="utf-8"))
        for l in contenu[1]:
            lignes.append({"iso3": l["countryiso3code"], "annee": int(l["date"]), "variable": col, "valeur": l["value"]})
    for col, indicateur in INDICATEURS_FMI_TAIWAN.items():
        chemin = dossier_raw("fmi") / f"{indicateur}_TWN.json"
        chemin_fred = dossier_raw("fred_taiwan") / f"{col}.json"
        if chemin.exists():
            valeurs = json.loads(chemin.read_text(encoding="utf-8")).get("values", {}).get(indicateur, {}).get("TWN", {})
            for annee, v in valeurs.items():
                lignes.append({"iso3": "TWN", "annee": int(annee), "variable": col, "valeur": v})
        elif chemin_fred.exists():   # plan B : même série du FMI, republiée par FRED (date = 1er janvier de l'année)
            for o in json.loads(chemin_fred.read_text(encoding="utf-8")).get("observations", []):
                lignes.append({"iso3": "TWN", "annee": int(o["date"][:4]), "variable": col,
                               "valeur": None if o["value"] == "." else o["value"]})
    if not lignes:
        return pd.DataFrame(columns=["iso3", "annee", *COLONNES_MACRO])
    t = pd.DataFrame(lignes)
    t["valeur"] = pd.to_numeric(t["valeur"], errors="coerce")
    # pivot (et non pivot_table) : une valeur vide reste une ligne vide, elle n'est pas supprimée
    t = t.drop_duplicates(["iso3", "annee", "variable"])
    return t.pivot(index=["iso3", "annee"], columns="variable", values="valeur").reset_index()


def annee_disponible(dates: pd.Series) -> pd.Series:
    """Règle juillet A+1 : à la date d, la dernière année publiée est d.year-1 à partir de juillet, sinon d.year-2."""
    return dates.dt.year - 1 - (dates.dt.month < 7).astype(int)


def construire_macro(annuel: pd.DataFrame, pays: pd.DataFrame) -> pd.DataFrame:
    grille = pd.MultiIndex.from_product([grille_mois(), pays["pays"]], names=["date", "pays"]).to_frame(index=False)
    grille = grille.merge(pays[["pays", "iso3"]], on="pays")
    grille["annee"] = annee_disponible(grille["date"])
    # merge exact sur l'année : une année manquante reste vide (pas de reprise de l'année précédente)
    t = grille.merge(annuel, on=["iso3", "annee"], how="left")
    t = t.reindex(columns=["date", "pays", *COLONNES_MACRO])
    return t.reset_index(drop=True)


# ======================================================== GPR / EPU
def fichier_brut(url: str, sous_dossier: str):
    chemin = dossier_raw(sous_dossier) / url.rsplit("/", 1)[-1]
    if not chemin.exists():
        print(f"Téléchargement : {url}")
        chemin.write_bytes(telecharger(url).content)
    else:
        print(f"Fichier brut déjà présent, réutilisé : {chemin}")
    return chemin


def lire_gpr(brut: pd.DataFrame, pays: pd.DataFrame) -> pd.DataFrame:
    col_mois = next(c for c in brut.columns if str(c).lower() == "month")
    dates = en_fin_de_mois(pd.to_datetime(brut[col_mois]))
    morceaux = []
    for _, p in pays.iterrows():
        col = f"GPRC_{p.iso3}"
        if col in brut.columns:
            morceaux.append(pd.DataFrame({"date": dates, "pays": p.pays, "gpr": pd.to_numeric(brut[col], errors="coerce").values}))
        else:
            noter_probleme(ETAPE, f"{p.pays} / gpr", f"pas d'indice pays dans le fichier GPR ({col} absent) : gpr vide")
    return pd.concat(morceaux, ignore_index=True) if morceaux else pd.DataFrame(columns=["date", "pays", "gpr"])


def lire_epu(brut: pd.DataFrame, pays: pd.DataFrame) -> pd.DataFrame:
    brut = brut.copy()
    brut.columns = [str(c).strip() for c in brut.columns]
    annee, mois = pd.to_numeric(brut["Year"], errors="coerce"), pd.to_numeric(brut["Month"], errors="coerce")
    ok = annee.notna() & mois.notna()           # les dernières lignes du fichier sont des notes
    dates = en_fin_de_mois(pd.to_datetime(dict(year=annee[ok].astype(int), month=mois[ok].astype(int), day=1)))
    morceaux, absents = [], []
    for _, p in pays.iterrows():
        col = next((c for c in p.noms_epu if c in brut.columns), None)
        if col:
            morceaux.append(pd.DataFrame({"date": dates, "pays": p.pays, "epu": pd.to_numeric(brut.loc[ok, col], errors="coerce").values}))
        else:
            absents.append(p.pays)
    if absents:
        noter_probleme(ETAPE, "epu", f"pas d'indice EPU publié pour {absents} : epu vide pour ces pays (la variable n'existe pas)")
    return pd.concat(morceaux, ignore_index=True) if morceaux else pd.DataFrame(columns=["date", "pays", "epu"])


def decaler_un_mois(df: pd.DataFrame) -> pd.DataFrame:
    """La valeur du mois M est placée à la fin du mois M+1."""
    return df.assign(date=en_fin_de_mois(df["date"] + pd.offsets.MonthEnd(1)))


def construire_risque(gpr: pd.DataFrame | None, epu: pd.DataFrame | None, pays: pd.DataFrame) -> pd.DataFrame:
    t = pd.MultiIndex.from_product([grille_mois(), pays["pays"]], names=["date", "pays"]).to_frame(index=False)
    for source in (gpr, epu):
        if source is not None:
            t = t.merge(decaler_un_mois(source), on=["date", "pays"], how="left")
    return t.reindex(columns=["date", "pays", "gpr", "epu"]).reset_index(drop=True)


# ======================================================== GDELT (news pays)
# mode GDELT -> (colonne, agrégation du mois) : ton = moyenne des jours, volume = somme des articles
MODES_GDELT = {"timelinetone": ("gdelt_ton_pays", "mean"), "timelinevolraw": ("gdelt_volume_pays", "sum")}
DEBUT_GDELT = 2017


def telecharger_gdelt_annee(iso3: str, requete: str, mode: str, annee: int) -> dict:
    """Une année pour un pays et une mesure ; lit le brut déjà téléchargé s'il existe (reprise)."""
    chemin = dossier_raw("gdelt_pays") / f"{iso3}_{mode}_{annee}.json"
    if chemin.exists():
        return json.loads(chemin.read_text(encoding="utf-8"))
    fin = min(pd.Timestamp(f"{annee}-12-31 23:59:59"), pd.Timestamp.today())
    contenu = requete_gdelt({"query": requete, "mode": mode, "startdatetime": f"{annee}0101000000",
                             "enddatetime": fin.strftime("%Y%m%d%H%M%S")})
    chemin.write_text(json.dumps(contenu), encoding="utf-8")
    return contenu


def telecharger_gdelt_periode(iso3: str, requete: str, mode: str) -> dict:
    """
    Toute la période (2017 -> dernier mois complet) en UNE requête : 26 requêtes au total au lieu de 260,
    donc beaucoup moins de risques d'être bloqué par GDELT. Brut gardé dans data/raw/gdelt_pays/.
    """
    fin = dernier_mois_complet()
    chemin = dossier_raw("gdelt_pays") / f"{iso3}_{mode}_{DEBUT_GDELT}-01_{fin:%Y-%m}.json"
    if chemin.exists():
        return json.loads(chemin.read_text(encoding="utf-8"))
    contenu = requete_gdelt({"query": requete, "mode": mode, "startdatetime": f"{DEBUT_GDELT}0101000000",
                             "enddatetime": f"{fin:%Y%m%d}235959"})
    chemin.write_text(json.dumps(contenu), encoding="utf-8")
    return contenu


def est_journaliere(s: pd.Series) -> bool:
    """Vrai si la série a au moins une valeur par jour (sinon GDELT a regroupé les jours : on passe par année)."""
    return len(s) > 30 and pd.Series(s.index).diff().median() <= pd.Timedelta(days=1)


def serie_gdelt(iso3: str, requete: str, mode: str) -> pd.Series:
    """Série journalière d'un pays pour une mesure : d'abord en une requête, sinon année par année."""
    s = lire_timeline(telecharger_gdelt_periode(iso3, requete, mode))
    if est_journaliere(s):
        return s
    print("  (GDELT a regroupé les jours sur une longue période : téléchargement année par année)")
    morceaux = [lire_timeline(telecharger_gdelt_annee(iso3, requete, mode, a))
                for a in range(DEBUT_GDELT, pd.Timestamp.today().year + 1)]
    pleins = [m for m in morceaux if len(m)]
    s = pd.concat(pleins) if pleins else pd.Series(dtype=float)
    return s[~s.index.duplicated()].sort_index()


def lire_timeline(contenu: dict) -> pd.Series:
    timeline = contenu.get("timeline") or []
    points = timeline[0].get("data", []) if timeline else []
    if not points:
        return pd.Series(dtype=float)
    dates = pd.to_datetime([p["date"] for p in points], format="%Y%m%dT%H%M%SZ")
    return pd.Series([float(p["value"]) for p in points], index=dates)


def agreger_mois(s: pd.Series, methode: str) -> pd.Series:
    """Valeurs journalières -> une valeur par mois (moyenne pour le ton, somme pour le nombre d'articles)."""
    return s.groupby(en_fin_de_mois(s.index)).agg(methode) if len(s) else s


def construire_news(series: dict[tuple[str, str], pd.Series], pays: pd.DataFrame) -> pd.DataFrame:
    t = pd.MultiIndex.from_product([grille_mois(), pays["pays"]], names=["date", "pays"]).to_frame(index=False)
    morceaux = []
    for p in pays["pays"]:
        m = pd.DataFrame({col: series.get((p, col), pd.Series(dtype=float)) for col, _ in MODES_GDELT.values()})
        if len(m):
            m.index.name = "date"
            morceaux.append(m.reset_index().assign(pays=p))
    if morceaux:
        t = t.merge(pd.concat(morceaux, ignore_index=True), on=["date", "pays"], how="left")
    return t.reindex(columns=["date", "pays", *[c for c, _ in MODES_GDELT.values()]]).reset_index(drop=True)


# ======================================================== programmes
def faire_macro(pays: pd.DataFrame) -> None:
    telecharger_macro(pays)
    t = construire_macro(lire_macro_annuelle(), pays)
    if "taiwan" in set(pays["pays"]):
        noter_probleme(ETAPE, "taiwan / reserves_mois_import, stabilite_politique",
                       "absents de la Banque mondiale et pas d'équivalent dans le FMI (WEO) : colonnes vides ; "
                       "les 4 autres variables de Taïwan viennent du FMI WEO (ou de FRED si le FMI est inaccessible)")
    print("\nPart de valeurs remplies par pays (depuis 2016) :")
    print(t[t["date"] >= "2016-01-31"].groupby("pays")[COLONNES_MACRO].agg(lambda s: s.notna().mean()).round(2).to_string())
    print("\nÀ vérifier à la main sur data.worldbank.org (3 valeurs) :")
    print(t[(t["date"] == "2020-07-31") & t["pays"].isin(["bresil", "inde", "mexique"])][["date", "pays", "pib_croissance", "inflation"]]
          .to_string(index=False), "\n  (= valeurs de l'année 2019)")
    sauver(t, MACRO_PAYS, ["date", "pays"])


def faire_risque(pays: pd.DataFrame) -> None:
    gpr = epu = None
    try:
        gpr = lire_gpr(pd.read_excel(fichier_brut(URL_GPR, "gpr")), pays)   # fichier .xls : lu par python-calamine
    except Exception as e:
        noter_probleme(ETAPE, "gpr", f"fichier GPR non lu : {e} (sinon le télécharger à la main dans data/raw/gpr/)")
    try:
        epu = lire_epu(pd.read_excel(fichier_brut(URL_EPU, "epu"), engine="openpyxl"), pays)
    except Exception as e:
        noter_probleme(ETAPE, "epu", f"fichier EPU non lu : {e} (sinon le télécharger à la main dans data/raw/epu/)")
    t = construire_risque(gpr, epu, pays)
    print("\nPart de valeurs remplies par pays (depuis 2016) :")
    print(t[t["date"] >= "2016-01-31"].groupby("pays")[["gpr", "epu"]].agg(lambda s: s.notna().mean()).round(2).to_string())
    sauver(t, RISQUE_PAYS, ["date", "pays"])


def faire_news(pays: pd.DataFrame, patient: bool = False) -> None:
    """
    patient=False : s'arrête dès que GDELT bloque deux séries d'affilée (on relance plus tard).
    patient=True  : quand GDELT bloque, attend 10 minutes et réessaie la même série (jusqu'à 6 fois) ;
                    à lancer dans un terminal à part et à laisser tourner (1 à 3 heures).
    """
    series, echecs, d_affilee = {}, [], 0
    total = len(pays) * len(MODES_GDELT)
    print(f"GDELT : {total} séries à récupérer (pause de 10 s entre deux requêtes ; déjà téléchargé = sauté)"
          + (" ; mode patient : 10 min d'attente quand GDELT bloque" if patient else ""))
    n = 0
    for _, p in pays.iterrows():
        for mode, (col, methode) in MODES_GDELT.items():
            n += 1
            print(f"[{n}/{total}] {p.pays} · {col}")
            for tentative in range(1, 8):
                try:
                    series[(p.pays, col)] = agreger_mois(serie_gdelt(p.iso3, p.requete_gdelt, mode), methode)
                    d_affilee = 0
                    break
                except GdeltIndisponible:
                    if patient and tentative <= 6:
                        print(f"  GDELT bloque : nouvel essai de cette série dans 10 minutes ({tentative}/6)")
                        time.sleep(600)
                        continue
                    echecs.append(f"{p.pays}/{col}")
                    d_affilee += 1
                    break
            if not patient and d_affilee >= 2:
                noter_probleme(ETAPE, "gdelt_ton_pays, gdelt_volume_pays",
                               "GDELT bloque les requêtes (limite dépassée ou site saturé) : collecte arrêtée, "
                               "les réponses déjà reçues sont gardées dans data/raw/gdelt_pays/",
                               "Relancer « python -m src.etape6_pays news --patient »")
                print("\nGDELT bloque en ce moment. Rien n'est perdu : relance avec"
                      " « python -m src.etape6_pays news --patient » et laisse tourner."
                      " news_pays.parquet n'a pas été écrit.")
                return
    if echecs:
        noter_probleme(ETAPE, ", ".join(echecs), "GDELT n'a pas répondu pour ces séries : laissées vides",
                       "Relancer « python -m src.etape6_pays news --patient » pour les compléter")
    t = construire_news(series, pays)
    print("\nPremier mois avec des données GDELT par pays :")
    print(t.dropna(subset=["gdelt_ton_pays"]).groupby("pays")["date"].min().dt.date.to_string())
    sauver(t, NEWS_PAYS, ["date", "pays"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("partie", nargs="?", default="tout", choices=["tout", "macro", "risque", "news"])
    parser.add_argument("--petit", action="store_true", help="5 pays seulement (test de bout en bout)")
    parser.add_argument("--patient", action="store_true", help="GDELT : attendre 10 min et réessayer au lieu de s'arrêter")
    args = parser.parse_args()
    pays = selection_pays(args.petit)
    if args.partie in ("tout", "macro"):
        faire_macro(pays)
    if args.partie in ("tout", "risque"):
        faire_risque(pays)
    if args.partie in ("tout", "news"):
        faire_news(pays, patient=args.patient)


if __name__ == "__main__":
    main()
