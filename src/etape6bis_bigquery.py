"""Étape 6 bis · Titres de presse par entreprise depuis Google BigQuery (GDELT GKG), d'octobre 2019 à la fin.

Pourquoi : l'API GDELT DOC ne rend que 250 titres par requête et bloque sans arrêt (429). GDELT met toute sa base
dans BigQuery (table publique gdelt-bq.gdeltv2.gkg_partitioned) : une requête SQL par an suffit, sans blocage.
Limite : la GKG ne garde le titre des articles (balise <PAGE_TITLE> de la colonne Extras) que depuis fin
septembre 2019 (vérifié le 23/11/2026 : 0 titre le 15/09/2019, 100 % le 15/10/2019). Avant, on garde l'API.

    python -m src.etape6bis_bigquery estimer      # test à blanc : Go lus par année (gratuit, rien n'est lancé)
    python -m src.etape6bis_bigquery telecharger  # -> data/raw/gdelt_titres/bq_<AAAA>.csv (un fichier par an)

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
    morceaux = [pd.read_csv(f, dtype={"DATE": "int64"}) for f in sorted(DOSSIER.glob("bq_20[12][0-9].csv"))]
    if not morceaux:
        return pd.DataFrame(columns=["date", "ticker", "titre", "publie", "url", "nb_total"])
    x = pd.concat(morceaux, ignore_index=True)
    x["publie"] = pd.to_datetime(x["DATE"].astype(str), format="%Y%m%d%H%M%S")
    x["date"] = x["publie"].dt.to_period("M").dt.to_timestamp(how="end").dt.normalize()
    return x[["date", "ticker", "titre", "publie", "url", "nb_total"]]


if __name__ == "__main__":
    {"estimer": estimer, "telecharger": telecharger}[sys.argv[1] if len(sys.argv) > 1 else "estimer"]()
