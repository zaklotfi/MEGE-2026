"""Étape 6 bis · Titres de presse par entreprise depuis Google BigQuery (GDELT GKG), d'octobre 2019 à la fin.

Pourquoi : l'API GDELT DOC ne rend que 250 titres par requête et bloque sans arrêt (429). GDELT met toute sa base
dans BigQuery (table publique gdelt-bq.gdeltv2.gkg_partitioned) : une requête SQL par an suffit, sans blocage.
Limite : la GKG ne garde le titre des articles (balise <PAGE_TITLE> de la colonne Extras) que depuis fin
septembre 2019 (vérifié le 23/11/2026 : 0 titre le 15/09/2019, 100 % le 15/10/2019). Avant, on garde l'API.

    python -m src.etape6bis_bigquery estimer      # test à blanc : Go lus par année (gratuit, rien n'est lancé)
    python -m src.etape6bis_bigquery telecharger  # -> data/raw/gdelt_titres/bq_<AAAA>.csv (un fichier par an)
    python -m src.etape6bis_bigquery avant2019    # -> bq_url_<AAAA>.csv : 2017 à septembre 2019, titre tiré de l'URL

Avant octobre 2019 (pas de <PAGE_TITLE>) : le titre est lu dans l'adresse de l'article, qui le contient presque
toujours (« .../apple-widens-global-patent-war-files-lawsuit-against-qualcomm » ; 99 % des URL testées le 23/11/2026).
FinBERT (ProsusAI/finbert, basé sur bert-base-uncased) met de toute façon tout en minuscules : perdre la casse et la
ponctuation change peu. Le nom de l'entreprise est cherché dans l'URL (MOTIFS_URL).

Connexion : compte Google de Zakaria, projet BigQuery « mege-2026 » (mode gratuit, 1 To lu par mois).
Une fenêtre Google s'ouvre la première fois ; le jeton reste sur l'ordinateur (jamais dans le dépôt).

Règles :
  - articles en anglais (TranslationInfo vide) dont le TITRE cite l'entreprise (MOTIFS ci-dessous) ;
  - un article (même URL) n'est compté qu'une fois par entreprise ;
  - au plus TITRES_PAR_MOIS titres par entreprise et par mois, tirés au hasard dans le mois (FARM_FINGERPRINT
    de l'URL : tirage reproductible) ; nb_total = nombre total d'articles du mois qui citent l'entreprise.
"""
from __future__ import annotations

import html
import sys

import pandas as pd

from src.config import RAW

PROJET = "mege-2026"
DEBUT_BQ = "2019-10-01"        # premiers titres dans la GKG
TITRES_PAR_MOIS = 300
DOSSIER = RAW / "gdelt_titres"

# Nom de l'entreprise dans le TITRE (expressions RE2, sensibles à la casse : « apple » le fruit est écarté).
# Les accents peuvent arriver codés en HTML (&#xE9;) : [^;]+; les accepte.
MOTIFS = {
    "AAPL": r"\bApple\b",
    "MSFT": r"\bMicrosoft\b",
    "ASML": r"\bASML\b",
    "AMZN": r"\bAmazon\b",
    "LVMUY": r"\bLVMH\b",
    "JPM": r"\bJPMorgan\b|\bJP Morgan\b|\bJ\.P\. Morgan\b",
    "HSBC": r"\bHSBC\b",
    "XOM": r"\bExxon",
    "TTE": r"\bTotalEnergies\b|\bTotal SA\b|\bTotal S\.A\.|(?:oil|energy) (?:major|giant|group|company) Total\b",
    "JNJ": r"Johnson (?:&|&amp;|and) Johnson|\bJ&J\b|\bJ&amp;J\b",
    "NVO": r"\bNovo Nordisk\b",
    "NSRGY": r"\bNestl(?:e|é|&#[^;]+;)",
    "KO": r"\bCoca[- ]Cola\b",
    "TM": r"\bToyota\b",
    "SIEGY": r"\bSiemens\b",
    "TSM": r"\bTSMC\b|\bTaiwan Semiconductor\b",
    "INFY": r"\bInfosys\b",
    "BABA": r"\bAlibaba\b",
    "MELI": r"\bMercadoLibre\b|\bMercado Libre\b",
    "HDB": r"\bHDFC Bank\b",
    "ITUB": r"\bIta(?:u|ú|&#[^;]+;) Unibanco\b|\bIta(?:u|ú|&#[^;]+;)\b",
    "PBR": r"\bPetrobras\b",
    # Vale : nom ambigu (vallée, Port Vale...) -> seulement avec un indice minier ou boursier dans le titre
    "VALE": r"\bVale\b.*(?i:mining|miner|iron|\bore\b|nickel|brazil|copper|\bdam\b|tailings|shares|stock|profit)"
            r"|(?i:mining|miner|iron|\bore\b|nickel|brazil|copper|\bdam\b|tailings)\b.*\bVale\b|\bVale S\.?A\b|NYSE: ?VALE",
    "RDY": r"\bDr\.? Reddy",
    "AMX": r"\bAm(?:e|é|&#[^;]+;)rica M(?:o|ó|&#[^;]+;)vil\b",
    "ABEV": r"\bAmbev\b|\bAmBev\b",
    "EMBJ": r"\bEmbraer\b",
}


# Nom de l'entreprise dans l'URL (en minuscules, mots séparés par - / _ ou .)
B = r"[/_.-]"
MOTIFS_URL = {
    "AAPL": rf"{B}apple{B}", "MSFT": rf"{B}microsoft{B}", "ASML": rf"{B}asml{B}", "AMZN": rf"{B}amazon{B}",
    "LVMUY": rf"{B}lvmh{B}", "JPM": rf"{B}(?:jpmorgan|jp{B}morgan){B}", "HSBC": rf"{B}hsbc{B}",
    "XOM": rf"{B}exxon(?:mobil)?{B}", "TTE": rf"{B}(?:totalenergies|total{B}sa|total{B}s{B}a){B}",
    "JNJ": rf"{B}johnson{B}(?:and{B})?johnson{B}", "NVO": rf"{B}novo{B}nordisk{B}", "NSRGY": rf"{B}nestle{B}",
    "KO": rf"{B}coca{B}cola{B}", "TM": rf"{B}toyota{B}", "SIEGY": rf"{B}siemens{B}",
    "TSM": rf"{B}(?:tsmc|taiwan{B}semiconductor){B}", "INFY": rf"{B}infosys{B}", "BABA": rf"{B}alibaba{B}",
    "MELI": rf"{B}(?:mercadolibre|mercado{B}libre){B}", "HDB": rf"{B}hdfc{B}bank{B}",
    "ITUB": rf"{B}itau{B}", "PBR": rf"{B}petrobras{B}",
    "VALE": rf"{B}vale{B}.*(?:mining|miner|iron|{B}ore{B}|nickel|brazil|copper|{B}dam{B}|tailings|shares|stock|profit)"
            rf"|(?:mining|miner|iron|{B}ore{B}|nickel|brazil|copper|{B}dam{B}|tailings).*{B}vale{B}",
    "RDY": rf"{B}dr{B}reddy", "AMX": rf"{B}america{B}movil{B}", "ABEV": rf"{B}ambev{B}", "EMBJ": rf"{B}embraer{B}",
}


def requete_url(debut: str, fin: str) -> str:
    regles = ",\n    ".join(f"STRUCT('{t}' AS ticker, r'{m}' AS motif)" for t, m in MOTIFS_URL.items())
    return f"""
WITH regles AS (SELECT * FROM UNNEST([
    {regles}])),
art AS (
  SELECT DATE, DocumentIdentifier AS url, LOWER(DocumentIdentifier) AS u
  FROM `gdelt-bq.gdeltv2.gkg_partitioned`
  WHERE _PARTITIONTIME >= TIMESTAMP('{debut}') AND _PARTITIONTIME < TIMESTAMP('{fin}')
    AND TranslationInfo IS NULL),
m AS (SELECT r.ticker, a.DATE, a.url FROM art a JOIN regles r ON REGEXP_CONTAINS(a.u, r.motif)),
u AS (SELECT * EXCEPT(k) FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY ticker, url ORDER BY DATE) AS k FROM m)
      WHERE k = 1),
s AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY ticker, DIV(DATE, 100000000) ORDER BY FARM_FINGERPRINT(url)) AS rang,
             COUNT(*) OVER (PARTITION BY ticker, DIV(DATE, 100000000)) AS nb_total FROM u)
SELECT ticker, DATE, url, nb_total FROM s WHERE rang <= {TITRES_PAR_MOIS * 2}
"""


def titre_depuis_url(url: str) -> str | None:
    """« https://site.com/2017/03/02/apple-widens-patent-war-123456.html » -> « apple widens patent war »."""
    import re
    morceaux = [m for m in re.split(r"[/?#=&]", url) if m.count("-") + m.count("_") >= 3]
    if not morceaux:
        return None
    s = max(morceaux, key=len)
    s = re.sub(r"\.(s?html?|php|aspx?|cms|ece)$", "", s, flags=re.I)
    s = re.sub(r"[-_+]+", " ", s)
    s = re.sub(r"\b(?=\w*\d)\w{6,}\b", " ", s)        # identifiants (58b5ce29e4b0..., 12345678)
    s = " ".join(s.split())
    return s if len(s.split()) >= 4 else None


def avant2019() -> None:
    """2017-01 à 2019-09 : articles dont l'URL cite l'entreprise ; titre tiré de l'URL ; 300 par mois au plus."""
    c = client()
    for annee in (2017, 2018, 2019):
        fichier = DOSSIER / f"bq_url_{annee}.csv"
        if fichier.exists():
            print(f"{annee} : déjà reçu ({fichier.name})")
            continue
        fin = "2019-10-01" if annee == 2019 else f"{annee + 1}-01-01"
        df = c.query(requete_url(f"{annee}-01-01", fin)).to_dataframe()
        df["titre"] = df["url"].map(titre_depuis_url)
        df = df.dropna(subset=["titre"])
        df["mois"] = df["DATE"] // 100000000          # 600 URL demandées par mois : on garde 300 titres utilisables
        df = df.groupby(["ticker", "mois"], group_keys=False).head(TITRES_PAR_MOIS).drop(columns="mois")
        df[["ticker", "DATE", "url", "titre", "nb_total"]].to_csv(fichier, index=False)
        print(f"{annee} : {len(df)} titres, {df['ticker'].nunique()} entreprises -> {fichier.name}", flush=True)


def requete(debut: str, fin: str) -> str:
    regles = ",\n    ".join(f"STRUCT('{t}' AS ticker, r'''{m}''' AS motif)" for t, m in MOTIFS.items())
    return f"""
WITH regles AS (SELECT * FROM UNNEST([
    {regles}])),
art AS (
  SELECT DATE, DocumentIdentifier AS url,
         REGEXP_EXTRACT(Extras, r'<PAGE_TITLE>(.*?)</PAGE_TITLE>') AS titre
  FROM `gdelt-bq.gdeltv2.gkg_partitioned`
  WHERE _PARTITIONTIME >= TIMESTAMP('{debut}') AND _PARTITIONTIME < TIMESTAMP('{fin}')
    AND TranslationInfo IS NULL),
m AS (SELECT r.ticker, a.DATE, a.url, a.titre FROM art a JOIN regles r ON REGEXP_CONTAINS(a.titre, r.motif)),
u AS (SELECT * EXCEPT(k) FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY ticker, url ORDER BY DATE) AS k FROM m)
      WHERE k = 1),
s AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY ticker, DIV(DATE, 100000000) ORDER BY FARM_FINGERPRINT(url)) AS rang,
             COUNT(*) OVER (PARTITION BY ticker, DIV(DATE, 100000000)) AS nb_total FROM u)
SELECT ticker, DATE, url, titre, nb_total FROM s WHERE rang <= {TITRES_PAR_MOIS}
"""


def periodes(fin_max: pd.Timestamp) -> list[tuple[int, str, str]]:
    """(année, début inclus, fin exclue) de DEBUT_BQ au dernier mois complet."""
    out, d = [], pd.Timestamp(DEBUT_BQ)
    fin = fin_max + pd.Timedelta(days=1)
    while d < fin:
        f = min(pd.Timestamp(d.year + 1, 1, 1), fin)
        out.append((d.year, f"{d:%Y-%m-%d}", f"{f:%Y-%m-%d}"))
        d = f
    return out


def client():
    import pydata_google_auth
    from google.cloud import bigquery
    creds = pydata_google_auth.get_user_credentials(["https://www.googleapis.com/auth/bigquery"],
                                                    use_local_webserver=True)
    return bigquery.Client(project=PROJET, credentials=creds)


def estimer() -> float:
    from google.cloud import bigquery
    from src.outils_b import dernier_mois_complet
    c, total = client(), 0
    for annee, d, f in periodes(dernier_mois_complet().normalize()):
        j = c.query(requete(d, f), job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
        total += j.total_bytes_processed
        print(f"{annee} ({d} -> {f}) : {j.total_bytes_processed / 1e9:.0f} Go", flush=True)
    print(f"TOTAL : {total / 1e9:.0f} Go (gratuit jusqu'à 1 000 Go par mois)")
    return total


def telecharger() -> None:
    from src.outils_b import dernier_mois_complet
    c = client()
    DOSSIER.mkdir(parents=True, exist_ok=True)
    for annee, d, f in periodes(dernier_mois_complet().normalize()):
        fichier = DOSSIER / f"bq_{annee}.csv"
        if fichier.exists():
            print(f"{annee} : déjà reçu ({fichier.name})")
            continue
        df = c.query(requete(d, f)).to_dataframe()
        df["titre"] = df["titre"].map(lambda s: html.unescape(s) if isinstance(s, str) else s)
        df.to_csv(fichier, index=False)
        print(f"{annee} : {len(df)} titres, {df['ticker'].nunique()} entreprises -> {fichier.name}", flush=True)


def lire_bq() -> pd.DataFrame:
    """Tous les bq_<AAAA>.csv -> colonnes de lire_articles (date fin de mois, ticker, titre, publie, url) + nb_total."""
    fichiers = sorted(DOSSIER.glob("bq_20[12][0-9].csv")) + sorted(DOSSIER.glob("bq_url_20[12][0-9].csv"))
    morceaux = [pd.read_csv(f, dtype={"DATE": "int64"}) for f in fichiers]
    if not morceaux:
        return pd.DataFrame(columns=["date", "ticker", "titre", "publie", "url", "nb_total"])
    x = pd.concat(morceaux, ignore_index=True)
    x["publie"] = pd.to_datetime(x["DATE"].astype(str), format="%Y%m%d%H%M%S")
    x["date"] = x["publie"].dt.to_period("M").dt.to_timestamp(how="end").dt.normalize()
    return x[["date", "ticker", "titre", "publie", "url", "nb_total"]]


if __name__ == "__main__":
    {"estimer": estimer, "telecharger": telecharger, "avant2019": avant2019}[sys.argv[1] if len(sys.argv) > 1 else "estimer"]()
