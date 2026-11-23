"""
Étape 6 bis · Titres de presse et sentiment FinBERT par entreprise (rôle B, Abdellah)

VERSION TRIMESTRIELLE (décidée le 23/11/2026 : la version annuelle n'avait des titres qu'en octobre-décembre) :
       python -m src.etape6bis_finbert titres --trimestre --part 1/3   # Zakaria (2/3 Abdellah, 3/3 Mohamed)
     -> titres_propres_trim.parquet ; puis « scorer titres_propres_trim.parquet » ; puis « agreger --trimestre ».
     Le score final est MENSUEL (titres du mois s'il en a au moins 20, sinon le dernier trimestre) : voir agreger_trimestre.

Trois commandes, dans l'ordre :

  1) Récupérer les titres (sur ton PC) :
       python -m src.etape6bis_finbert titres --test     # test : 3 entreprises, 1 an (3 requêtes)
       python -m src.etape6bis_finbert titres            # tout : 27 entreprises x 10 ans (~270 requêtes)
       python -m src.etape6bis_finbert titres --inverse  # même chose en partant de la fin (2e ordinateur)
     Source : API GDELT DOC 2.0 (mode artlist, format csv), UNE requête par entreprise et par an,
     250 titres au plus, en anglais, mots-clés de data/raw/manuel/mots_cles.csv. Chaque réponse est
     gardée telle quelle dans data/raw/gdelt_titres/<TICKER>_<AAAA>.csv (jamais redemandée).
     Refus 429 : réessais à 30, 60, 90 s ; 3 échecs d'affilée -> arrêt « GdeltBloque » : attendre
     30 min et relancer la même commande. Puis : sans doublons
     -> data/raw/gdelt_titres/titres_propres.parquet (ou titres_propres_test.parquet).

  2) Scorer avec FinBERT (sur Google Colab, GPU gratuit) :
       notebooks/etape6bis_finbert_colab.ipynb : envoie titres_propres.parquet et ce fichier,
       lance « python etape6bis_finbert.py scorer titres_propres.parquet », récupère
       titres_scores.parquet et pose-le dans data/raw/gdelt_titres/.
     (Possible aussi sur le PC, sans GPU, beaucoup plus lent.)

  3) Construire la table (sur ton PC) :
       python -m src.etape6bis_finbert agreger           # ou : agreger --test
     -> FINBERT (data/interim/finbert.parquet), clé date + ticker :
        nb_titres     : nombre de titres du mois
        finbert_score : moyenne sur les titres du mois de (probabilité positive - probabilité négative),
                        entre -1 et +1 ; vide si aucun titre ce mois-là.

Anti-fuite : les titres publiés pendant le mois M sont datés de la fin du mois M (connus à la fin de M).
Les 13 ETF pays n'ont pas de ligne dans cette table (seulement les 27 entreprises).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

MODELE = "ProsusAI/finbert"

# Mot-clé GDELT par entreprise. Les noms ambigus (Apple, Amazon, Vale…) sont précisés pour ne pas
# récupérer d'articles sur le fruit, la forêt ou une vallée. Vérifier les exemples affichés par le test.
MOTS_CLES = {
    "AAPL":  '("Apple Inc" OR "Apple shares" OR "iPhone maker")',
    "MSFT":  '"Microsoft"',
    "ASML":  '"ASML"',
    "TSM":   '("TSMC" OR "Taiwan Semiconductor")',
    "INFY":  '"Infosys"',
    "AMZN":  '("Amazon.com" OR "Amazon shares" OR "Amazon Inc")',
    "LVMUY": '"LVMH"',
    "BABA":  '"Alibaba"',
    "MELI":  '"MercadoLibre"',
    "JPM":   '("JPMorgan" OR "JP Morgan")',
    "HSBC":  '"HSBC"',
    "HDB":   '"HDFC Bank"',
    "ITUB":  '("Itau Unibanco" OR "Itaú Unibanco")',
    "XOM":   '("ExxonMobil" OR "Exxon Mobil")',
    "TTE":   '("TotalEnergies" OR "Total SA")',
    "PBR":   '"Petrobras"',
    "VALE":  '("Vale SA" OR "Vale S.A." OR "miner Vale")',
    "JNJ":   '"Johnson & Johnson"',
    "NVO":   '"Novo Nordisk"',
    "RDY":   '"Dr. Reddy\'s"',
    "NSRGY": '"Nestle"',
    "KO":    '"Coca-Cola"',
    "AMX":   '("America Movil" OR "América Móvil")',
    "ABEV":  '"Ambev"',
    "TM":    '"Toyota"',
    "SIEGY": '"Siemens"',
    "EMBJ":  '"Embraer"',   # ex-ERJ : nouveau symbole de l'ADR Embraer (voir problemes.md)
}
TICKERS_TEST, ANNEE_TEST = ["AAPL", "PBR", "TSM"], 2023


def requetes_gdelt() -> dict[str, str]:
    """
    Requête GDELT par entreprise. On utilise la liste COMMUNE de l'équipe (data/raw/manuel/mots_cles.csv,
    la même que pour GDELT entreprises et Google Trends) ; MOTS_CLES ci-dessus ne sert que si elle manque.
    """
    try:
        from src.outils import lire_mots_cles
        mk = lire_mots_cles()
        return {r.ticker: f"{r.mot_cle} sourcelang:english" for r in mk.itertuples()}
    except Exception:
        return {t: f"{q} sourcelang:english" for t, q in MOTS_CLES.items()}
DEBUT_GDELT, MAX_TITRES = "2017-01", 250


# ======================================================== 1) titres
def normaliser(titre: str) -> str:
    """Titre simplifié, utilisé seulement pour repérer les doublons repris par plusieurs sites."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", titre.lower())).strip()


URL_TITRES = ("https://api.gdeltproject.org/api/v2/doc/doc?query={q}%20sourcelang:english&mode=artlist"
              "&maxrecords=250&format=csv&sort=hybridrel"
              "&startdatetime={d:%Y%m%d}000000&enddatetime={f:%Y%m%d}235959")
PAUSE, ESSAIS, ECHECS_MAX = 6, 4, 3   # 6 s entre deux requêtes ; réessais à 30, 60, 90 s ; arrêt après 3 échecs
_echecs_suite = 0


class GdeltBloque(RuntimeError):
    """GDELT refuse tout : arrêter, attendre ~30 min et relancer (les réponses reçues sont gardées)."""


def dossier_titres() -> Path:
    from src.config import RAW
    d = RAW / "gdelt_titres"
    d.mkdir(parents=True, exist_ok=True)
    return d


def periode_annee(annee: int, fin_max: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    return pd.Timestamp(annee, 1, 1), min(pd.Timestamp(annee, 12, 31), fin_max)


def telecharger_annee(ticker: str, mot_cle: str, annee: int, fin_max: pd.Timestamp) -> str | None:
    """Réponse brute (CSV URL, MobileURL, Date, Title) d'une entreprise sur une année.
    Sauvée dans data/raw/gdelt_titres/<TICKER>_<AAAA>.csv ; jamais redemandée si le fichier existe.
    Renvoie None si GDELT n'a pas répondu après tous les essais (on passera à la relance suivante)."""
    d, f = periode_annee(annee, fin_max)
    return telecharger_periode(ticker, mot_cle, d, f, f"{ticker}_{annee}")


def telecharger_periode(ticker: str, mot_cle: str, d: pd.Timestamp, f: pd.Timestamp, nom: str,
                        attente: int = 30) -> str | None:
    """Comme telecharger_annee, pour n'importe quelle période (fichier data/raw/gdelt_titres/<nom>.csv).
    attente : secondes avant le 1er réessai (puis x2, x3) ; plus long = moins de risque de prolonger un blocage."""
    import time

    import requests

    global _echecs_suite
    annee = nom.split("_", 1)[1]
    fichier = dossier_titres() / f"{nom}.csv"
    if fichier.exists():
        return fichier.read_text(encoding="utf-8")
    url = URL_TITRES.format(q=requests.utils.quote(mot_cle), d=d, f=f)
    for essai in range(1, ESSAIS + 1):
        try:
            r = requests.get(url, timeout=180)
            r.raise_for_status()
            texte = r.content.decode("utf-8-sig", errors="replace")
            if texte.strip() and not texte.lstrip().startswith("URL"):
                raise ValueError(f"réponse inattendue : {texte[:120]!r}")
            fichier.write_text(texte, encoding="utf-8")
            _echecs_suite = 0
            time.sleep(PAUSE)
            return texte
        except Exception as e:  # noqa: BLE001  (429, délai dépassé, réponse bizarre)
            if essai < ESSAIS:
                print(f"    {ticker} {annee} : {type(e).__name__}, nouvel essai dans {attente * essai} s")
                time.sleep(attente * essai)
                continue
            _echecs_suite += 1
            with open(dossier_titres() / "echecs.log", "a", encoding="utf-8") as j:
                j.write(f"{pd.Timestamp.now():%Y-%m-%d %H:%M} {ticker} {annee} {type(e).__name__}: {e}\n")
            if _echecs_suite >= ECHECS_MAX:
                raise GdeltBloque(f"{ECHECS_MAX} requêtes d'affilée refusées : GDELT bloque, relancer dans 30 min")
    time.sleep(PAUSE)
    return None


def lire_articles(texte: str, ticker: str) -> pd.DataFrame:
    """CSV brut -> titres datés ; date = fin du mois de publication (anti-fuite)."""
    from io import StringIO
    if not texte.strip():
        return pd.DataFrame(columns=["date", "ticker", "titre", "publie", "url"])
    x = pd.read_csv(StringIO(texte), dtype=str)
    x.columns = [c.strip() for c in x.columns]
    publie = pd.to_datetime(x["Date"].str.strip(), format="%Y%m%dT%H%M%SZ", errors="coerce")
    if publie.isna().all():
        publie = pd.to_datetime(x["Date"], errors="coerce")
    df = pd.DataFrame({"publie": publie, "titre": x["Title"], "url": x["URL"], "ticker": ticker})
    df = df.dropna(subset=["publie"])
    df["date"] = df["publie"].dt.to_period("M").dt.to_timestamp(how="end").dt.normalize()
    return df[["date", "ticker", "titre", "publie", "url"]]


# Noms ambigus (vérifié le 23/11/2026 sur les 270 réponses) :
# - « Vale » est aussi un mot courant (vallée), un club (Port Vale), des lieux et des personnes : 70 % des titres
#   VALE ne parlaient pas de l'entreprise. On ne garde que ceux qui ont un indice minier / boursier.
# - Amazon (forêt) et Apple (fruit) : moins de 2 % des titres, retirés par quelques mots exclus.
GARDER_SI = {"VALE": r"(?:iron ore|\bore\b|mining|miner|brazil|brumadinho|mariana|nickel|samarco|sudbury|copper|tailings"
                     r"|\bdam\b|vale\s*s\s*\.?\s*a\b|NYSE\s*:\s*VALE|\(\s*VALE\s*\)|VALE3|vale base metals|vale canada"
                     r"|vale indonesia|PT vale|vale'?s? (?:share|stock|profit|output|production|earnings|ceo|chief))"}
EXCLURE_SI = {"AMZN": r"rainforest|deforest|amazon river|amazon basin|amazonia|indigenous",
              "AAPL": r"apple pie|\bapples\b|orchard|cider|big apple"}


# Requêtes de titres écrites à la main : avec « Vale » seul, 70 % des 250 titres annuels étaient hors sujet
# (seulement 32 mois sur 118 avec un titre sur l'entreprise). Les anciennes réponses sont dans ancien_vale/.
REQUETES_TITRES = {"VALE": 'Vale (mining OR miner OR "iron ore" OR nickel OR Brazil)'}  # GDELT : parenthèses seulement autour des OR


# Pour toutes les entreprises : « études de marché » automatiques qui citent 20 entreprises en vrac
# (« Global Lighting Management System Market 2017 ... Siemens ») : elles ne disent rien de l'entreprise.
EXCLURE_TOUS = r"\bglobal\b.*\bmarket\b|market (?:report|research|size|forecast|analysis|outlook|survey|professional|20\\d\\d)"


def filtrer_pertinence(df: pd.DataFrame) -> pd.DataFrame:
    """Retire les titres qui ne parlent pas de l'entreprise (noms ambigus, voir GARDER_SI / EXCLURE_SI)."""
    garder = ~df["titre"].str.contains(EXCLURE_TOUS, case=False, regex=True)
    for t, motif in GARDER_SI.items():
        m = df["ticker"] == t
        garder &= ~m | df["titre"].str.contains(motif, case=False, regex=True)
    for t, motif in EXCLURE_SI.items():
        m = df["ticker"] == t
        garder &= ~(m & df["titre"].str.contains(motif, case=False, regex=True))
    retires = (~garder).groupby(df["ticker"]).sum()
    print(f"Pertinence : {int((~garder).sum())} titres hors sujet retirés {retires[retires > 0].to_dict()}")
    return df[garder]


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    """Titres non vides, sur l'entreprise, sans doublons (même titre, même entreprise, même mois)."""
    avant = len(df)
    df["titre"] = df["titre"].fillna("").str.strip()
    df = filtrer_pertinence(df[df["titre"].str.len() >= 15].copy())
    df["cle"] = df["titre"].map(normaliser)
    df = df.drop_duplicates(["ticker", "url"])  # même article renvoyé par deux requêtes (ex. 1er jour du trimestre suivant)
    df = df.drop_duplicates(["ticker", "date", "cle"]).drop(columns="cle")
    print(f"Nettoyage : {avant} titres bruts -> {len(df)} gardés")
    return df.sort_values(["ticker", "publie"]).reset_index(drop=True)


def commande_titres(test: bool, inverse: bool = False) -> None:
    from src.outils import lire_mots_cles
    from src.outils_b import dernier_mois_complet, noter_probleme
    from src.etape6bis_news import REQUETES_SPECIALES, requete_gdelt   # nettoyage commun : & - ' bloquaient GDELT
    fin_max = dernier_mois_complet().normalize()
    mk = lire_mots_cles()
    if test:
        mk, annees = mk[mk["ticker"].isin(TICKERS_TEST)], [ANNEE_TEST]
    else:
        annees = list(range(int(DEBUT_GDELT[:4]), fin_max.year + 1))
    if inverse:  # 2e ordinateur : part de la fin de la liste (les réponses sont partagées par GitHub)
        mk, annees = mk.iloc[::-1].reset_index(drop=True), annees[::-1]
    total = len(mk) * len(annees)
    deja = sum((dossier_titres() / f"{t}_{a}.csv").exists() for t in mk["ticker"] for a in annees)
    print(f"{total} requêtes en tout, {deja} déjà reçues ; pause de {PAUSE} s entre deux requêtes")
    n, morceaux, mois_ok, manquants = 0, [], [], []
    try:
        for r in mk.itertuples():
            for a in annees:
                n += 1
                texte = telecharger_annee(r.ticker, REQUETES_TITRES.get(r.ticker) or REQUETES_SPECIALES.get(r.ticker)
                                         or requete_gdelt(r.mot_cle), a, fin_max)
                if texte is None:
                    manquants.append(f"{r.ticker} {a}")
                    print(f"[{n}/{total}] {r.ticker} {a} : pas de réponse (relancer plus tard)")
                    continue
                art = lire_articles(texte, r.ticker)
                morceaux.append(art)
                d, f = periode_annee(a, fin_max)
                mois_ok += [{"date": m.to_timestamp(how="end").normalize(), "ticker": r.ticker}
                            for m in pd.period_range(d, f, freq="M")]
                print(f"[{n}/{total}] {r.ticker} {a} : {len(art)} articles")
    except GdeltBloque as e:
        print(f"\nGdeltBloque : {e}\nAttends 30 minutes et relance la même commande : rien n'est perdu.")
        raise SystemExit(2)
    if manquants:
        noter_probleme("6 bis", "nb_titres, finbert_score", f"titres GDELT non reçus pour {len(manquants)} années "
                                                            f"(ex. {', '.join(manquants[:3])}) : relancer la collecte",
                       "Relancer « python -m src.etape6bis_finbert titres »")
    if not morceaux:
        print("Aucun titre reçu : rien n'est sauvé. Relance la même commande plus tard.")
        return
    tous = pd.concat(morceaux, ignore_index=True)
    propres = nettoyer(tous[tous["date"] <= fin_max])
    suffixe = "_test" if test else ""
    propres.to_parquet(dossier_titres() / f"titres_propres{suffixe}.parquet", index=False)
    pd.DataFrame(mois_ok).to_parquet(dossier_titres() / f"mois_telecharges{suffixe}.parquet", index=False)
    print(f"Sauvé : data/raw/gdelt_titres/titres_propres{suffixe}.parquet ({len(propres)} titres)")
    print("\nTitres par mois (médiane, min, max) :")
    print(propres.groupby(["ticker", "date"]).size().groupby("ticker").agg(["median", "min", "max"]).to_string())
    print("\nExemples (vérifier qu'ils parlent bien de l'entreprise) :")
    print(propres.groupby("ticker").head(3)[["ticker", "date", "titre"]].to_string(index=False))


# ======================================================== 1 bis) titres par trimestre
# Problème (vu par Abdellah le 23/11/2026) : une requête par an plafonnée à 250 titres, et GDELT les prend presque
# tous en fin d'année -> titres seulement d'octobre à décembre (71 % des mois vides). Solution : une requête par
# trimestre. Le 4e trimestre est déjà dans les fichiers annuels (leurs titres sont en octobre-décembre) : on ne
# demande que T1, T2, T3 (environ 810 requêtes). Fichiers : <TICKER>_<AAAA>T<q>.csv.
ATTENTE_TRIM = 60   # GDELT bloque plus longtemps si on réessaie vite : 60, 120, 180 s


# Depuis le 23/11/2026, tous les titres viennent de BigQuery (src/etape6bis_bigquery.py) : vrais titres depuis
# octobre 2019, titres tirés de l'URL de 2017 à septembre 2019. L'API n'est plus utilisée (code gardé pour mémoire).
FIN_API = pd.Timestamp("2016-12-31")   # BigQuery couvre tout depuis 2017 : plus aucune requête API


def trimestres(annee: int, fin_max: pd.Timestamp) -> list[tuple[int, pd.Timestamp, pd.Timestamp]]:
    """(q, début, fin) des trimestres 1 à 3 de l'année déjà terminés à fin_max, jusqu'à FIN_API."""
    out = []
    for q in (1, 2, 3):
        d = pd.Timestamp(annee, 3 * q - 2, 1)
        f = d + pd.offsets.QuarterEnd(0)
        if f <= min(fin_max, FIN_API):
            out.append((q, d, f))
    return out


def ma_part(tickers: list[str], part: str | None) -> set[str]:
    """--part 2/3 : 2e tiers des entreprises (une sur trois, pour équilibrer). Sans --part : toutes."""
    if not part:
        return set(tickers)
    k, n = (int(x) for x in part.split("/"))
    return {t for i, t in enumerate(tickers) if i % n == k - 1}


def commande_titres_trimestre(part: str | None = None, inverse: bool = False) -> None:
    """Télécharge les trimestres de SA part (les autres arrivent par GitHub), puis construit, avec tout ce qui est
    là : titres_propres_trim.parquet (titres datés du mois, + colonne trimestre) et trimestres_telecharges.parquet."""
    from src.outils import lire_mots_cles
    from src.outils_b import dernier_mois_complet
    from src.etape6bis_news import REQUETES_SPECIALES, requete_gdelt
    fin_max = dernier_mois_complet().normalize()
    mk = lire_mots_cles()
    miens = ma_part(list(mk["ticker"]), part)
    annees = list(range(int(DEBUT_GDELT[:4]), fin_max.year + 1))
    taches = [(r.ticker, r.mot_cle, a, q, d, f) for r in mk.itertuples() for a in annees
              for q, d, f in trimestres(a, fin_max)]
    a_faire = [t for t in taches if t[0] in miens and not (dossier_titres() / f"{t[0]}_{t[2]}T{t[3]}.csv").exists()]
    if inverse:
        a_faire = a_faire[::-1]
    print(f"{len(taches)} trimestres T1-T3 en tout ; ma part ({part or 'tout'}) : {len(a_faire)} à demander")
    try:
        for n, (t, mot, a, q, d, f) in enumerate(a_faire, 1):
            requete = REQUETES_TITRES.get(t) or REQUETES_SPECIALES.get(t) or requete_gdelt(mot)
            texte = telecharger_periode(t, requete, d, f, f"{t}_{a}T{q}", attente=ATTENTE_TRIM)
            print(f"[{n}/{len(a_faire)}] {t} {a}T{q} : "
                  + ("pas de réponse (relancer plus tard)" if texte is None else f"{len(lire_articles(texte, t))} articles"))
    except GdeltBloque as e:
        print(f"\nGdeltBloque : {e}\nAttends 30 minutes et relance la même commande : rien n'est perdu.")
        raise SystemExit(2)

    # Construction avec tout ce qui est reçu (les deux ou trois ordinateurs)
    morceaux, recus = [], []
    for t in mk["ticker"]:
        for a in annees:
            for q, d, f in trimestres(a, fin_max):
                fichier = dossier_titres() / f"{t}_{a}T{q}.csv"
                if fichier.exists():
                    morceaux.append(lire_articles(fichier.read_text(encoding="utf-8"), t))
                    recus.append({"trimestre": f, "ticker": t})
            fichier = dossier_titres() / f"{t}_{a}.csv"          # T4 = titres d'octobre-décembre du fichier annuel
            if fichier.exists() and a < FIN_API.year:             # T4 2019 et après : BigQuery
                art = lire_articles(fichier.read_text(encoding="utf-8"), t)
                morceaux.append(art[art["publie"].dt.month >= 10])
                recus.append({"trimestre": min(pd.Timestamp(a, 12, 31), fin_max), "ticker": t})
    from src.etape6bis_bigquery import lire_bq
    bq = lire_bq()
    debut_bq = bq["publie"].min().normalize() if len(bq) else FIN_API + pd.Timedelta(days=1)
    api = pd.concat(morceaux, ignore_index=True) if morceaux else bq.iloc[:0].drop(columns="nb_total")
    api = api[api["publie"] < min(debut_bq, FIN_API + pd.Timedelta(days=1))]   # BigQuery prioritaire quand il existe
    recus = [r for r in recus if r["trimestre"] < debut_bq]
    for t in bq["ticker"].unique():
        recus += [{"trimestre": min(q, fin_max), "ticker": t}
                  for q in pd.date_range(debut_bq, fin_max + pd.offsets.QuarterEnd(0), freq="QE")]
    print(f"Titres : API {len(api)} (avant {debut_bq:%Y-%m}) + BigQuery {len(bq)} (depuis {debut_bq:%Y-%m})")
    tous = pd.concat([api, bq.drop(columns="nb_total")], ignore_index=True)
    propres = nettoyer(tous[tous["date"] <= fin_max])
    propres["trimestre"] = (propres["date"] + pd.offsets.QuarterEnd(0)).clip(upper=fin_max)
    propres.to_parquet(dossier_titres() / "titres_propres_trim.parquet", index=False)
    pd.DataFrame(recus).to_parquet(dossier_titres() / "trimestres_telecharges.parquet", index=False)
    recus_api = sum((dossier_titres() / f"{t[0]}_{t[2]}T{t[3]}.csv").exists() for t in taches)
    print(f"Sauvé : titres_propres_trim.parquet ({len(propres)} titres) ; trimestres API reçus : {recus_api} / {len(taches)}")
    print("Part des mois avec au moins un titre :",
          round(propres.groupby(["ticker", "date"]).size().size / (len(mk) * len(pd.period_range(DEBUT_GDELT, fin_max, freq="M"))), 2))


def entreprises_du_projet() -> list[str]:
    """Les 27 entreprises de la liste commune des mots-clés (data/raw/manuel/mots_cles.csv)."""
    return list(requetes_gdelt())


# ======================================================== 2) FinBERT (autonome : marche sur Colab)
def scorer(titres: list[str], taille_lot: int = 64) -> pd.DataFrame:
    import torch
    from transformers import pipeline
    appareil = 0 if torch.cuda.is_available() else -1
    print(f"FinBERT sur {'GPU' if appareil == 0 else 'CPU'} : {len(titres)} titres")
    clf = pipeline("text-classification", model=MODELE, top_k=None, truncation=True, max_length=64, device=appareil)
    lignes = []
    for i in range(0, len(titres), taille_lot):
        for sortie in clf(titres[i:i + taille_lot], batch_size=taille_lot):
            lignes.append({f"p_{d['label'].lower()}": d["score"] for d in sortie})
        if (i // taille_lot) % 50 == 0:
            print(f"  {min(i + taille_lot, len(titres))}/{len(titres)}")
    return pd.DataFrame(lignes)


def commande_scorer(entree: str) -> None:
    entree = Path(entree)
    titres = pd.read_parquet(entree)
    scores = pd.concat([titres.reset_index(drop=True), scorer(titres["titre"].tolist())], axis=1)
    sortie = entree.with_name(entree.name.replace("titres_propres", "titres_scores"))
    scores.to_parquet(sortie, index=False)
    print(f"Sauvé : {sortie}")
    print("\nContrôle de bon sens : titres les plus positifs puis les plus négatifs")
    print(scores.nlargest(5, "p_positive")[["ticker", "titre"]].to_string(index=False))
    print(scores.nlargest(5, "p_negative")[["ticker", "titre"]].to_string(index=False))


# ======================================================== 3) table finale
def agreger(scores: pd.DataFrame, mois_telecharges: pd.DataFrame) -> pd.DataFrame:
    """
    Une ligne par entreprise et par mois téléchargé : nb_titres, finbert_score.
    Un mois téléchargé sans titre -> nb_titres = 0 et finbert_score vide.
    Un mois qui n'a pas pu être téléchargé n'a pas de ligne (il reste vide à l'assemblage).
    """
    s = scores.assign(diff=scores["p_positive"] - scores["p_negative"])
    m = s.groupby(["date", "ticker"]).agg(nb_titres=("titre", "size"), finbert_score=("diff", "mean")).reset_index()
    t = mois_telecharges.merge(m, on=["date", "ticker"], how="left")
    t["nb_titres"] = t["nb_titres"].fillna(0).astype(int)   # 0 titre est une vraie valeur, pas un vide
    return t[["date", "ticker", "nb_titres", "finbert_score"]].sort_values(["date", "ticker"]).reset_index(drop=True)


SEUIL_MOIS = 20   # titres au moins dans le mois pour lui donner son propre score (82 % des mois, vérifié le 23/11)


def agreger_trimestre(scores: pd.DataFrame, recus: pd.DataFrame, fin_max: pd.Timestamp) -> pd.DataFrame:
    """
    Score MENSUEL calculé à partir des requêtes trimestrielles (aucune requête en plus) :
    - chaque titre a sa date de publication : un mois qui a au moins SEUIL_MOIS titres reçoit la moyenne de
      (p_positive - p_negative) sur SES titres (connue à la fin du mois) ;
    - sinon, le mois garde le score du dernier trimestre terminé (moyenne sur ~200 titres, connue à la fin du
      trimestre, merge_asof backward, au plus 3 mois).
    nb_titres = titres publiés dans le mois. finbert_mensuel = 1 si le score vient du mois lui-même, 0 s'il vient
    du trimestre. Trimestre reçu sans titre -> score vide ; mois sans trimestre connu -> pas de ligne (vide à l'assemblage).
    """
    s = scores.assign(diff=scores["p_positive"] - scores["p_negative"])
    q = s.groupby(["trimestre", "ticker"]).agg(score_trim=("diff", "mean")).reset_index()
    q = recus.merge(q, on=["trimestre", "ticker"], how="left").assign(connu=1)
    m = s.groupby(["date", "ticker"]).agg(nb_titres=("titre", "size"), score_mois=("diff", "mean")).reset_index()
    mois = pd.date_range(DEBUT_GDELT, fin_max, freq="ME")
    grille = pd.MultiIndex.from_product([mois, sorted(recus["ticker"].unique())], names=["date", "ticker"]).to_frame(index=False)
    q = q.rename(columns={"trimestre": "date"}).sort_values("date")
    for d in (q, grille, m):
        d["date"] = d["date"].astype("datetime64[ns]")
    t = pd.merge_asof(grille.sort_values("date"), q, on="date", by="ticker", direction="backward",
                      tolerance=pd.Timedelta(days=92))
    t = t.merge(m, on=["date", "ticker"], how="left")
    t = t[t["connu"].notna() | t["nb_titres"].notna()].copy()
    t["nb_titres"] = t["nb_titres"].fillna(0).astype(int)
    propre = t["nb_titres"] >= SEUIL_MOIS
    t["finbert_score"] = t["score_mois"].where(propre, t["score_trim"])
    t["finbert_mensuel"] = propre.astype(int)
    return (t[["date", "ticker", "nb_titres", "finbert_score", "finbert_mensuel"]]
            .sort_values(["date", "ticker"]).reset_index(drop=True))


def commande_agreger(test: bool, trimestre: bool = False) -> None:
    if trimestre:
        from src.config import FINBERT
        from src.outils_b import dernier_mois_complet, sauver
        scores = pd.read_parquet(dossier_titres() / "titres_scores_trim.parquet")
        recus = pd.read_parquet(dossier_titres() / "trimestres_telecharges.parquet")
        for d, c in ((scores, "trimestre"), (recus, "trimestre")):
            d[c] = pd.to_datetime(d[c])
        t = agreger_trimestre(scores, recus, dernier_mois_complet().normalize())
        sauver(t, Path(FINBERT), ["date", "ticker"])
        print(t.groupby("ticker")[["nb_titres", "finbert_score"]].mean().round(3).to_string())
        print("Part des mois avec un score :", round(t["finbert_score"].notna().mean(), 2),
              "| dont score du mois lui-même :", round(t["finbert_mensuel"].mean(), 2))
        return
    from src.config import FINBERT
    from src.outils_b import sauver
    suffixe = "_test" if test else ""
    scores = pd.read_parquet(dossier_titres() / f"titres_scores{suffixe}.parquet")
    mois = pd.read_parquet(dossier_titres() / f"mois_telecharges{suffixe}.parquet")
    for d in (scores, mois):
        d["date"] = pd.to_datetime(d["date"])
    t = agreger(scores, mois)
    chemin = Path(FINBERT)
    if test:
        chemin = chemin.with_name(chemin.stem + "_test.parquet")
    sauver(t, chemin, ["date", "ticker"])
    print(t.groupby("ticker")[["nb_titres", "finbert_score"]].mean().round(3).to_string())


def main() -> None:
    p = argparse.ArgumentParser()
    sous = p.add_subparsers(dest="commande", required=True)
    a = sous.add_parser("titres")
    a.add_argument("--test", action="store_true")
    a.add_argument("--inverse", action="store_true", help="partir de la fin de la liste (2e ordinateur)")
    a.add_argument("--trimestre", action="store_true", help="une requête par trimestre (T1-T3 ; T4 = fichier annuel)")
    a.add_argument("--part", help="avec --trimestre : 1/3, 2/3 ou 3/3 (une part des entreprises par ordinateur)")
    b = sous.add_parser("scorer")
    b.add_argument("fichier")
    c = sous.add_parser("agreger")
    c.add_argument("--test", action="store_true")
    c.add_argument("--trimestre", action="store_true")
    args = p.parse_args()
    if args.commande == "titres":
        if args.trimestre:
            commande_titres_trimestre(args.part, args.inverse)
        else:
            commande_titres(args.test, args.inverse)
    elif args.commande == "scorer":
        commande_scorer(args.fichier)
    else:
        commande_agreger(args.test, args.trimestre)


if __name__ == "__main__":
    # sur Colab, le fichier est lancé seul (sans le dossier src) : seul « scorer » est alors utilisé
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
