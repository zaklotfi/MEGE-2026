"""
Étape 6 bis · Titres de presse et sentiment FinBERT par entreprise (rôle B, Abdellah)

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
    import time

    import requests

    global _echecs_suite
    fichier = dossier_titres() / f"{ticker}_{annee}.csv"
    if fichier.exists():
        return fichier.read_text(encoding="utf-8")
    d, f = periode_annee(annee, fin_max)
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
                print(f"    {ticker} {annee} : {type(e).__name__}, nouvel essai dans {30 * essai} s")
                time.sleep(30 * essai)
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


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    """Titres non vides, sans doublons (même titre, même entreprise, même mois)."""
    avant = len(df)
    df["titre"] = df["titre"].fillna("").str.strip()
    df = df[df["titre"].str.len() >= 15].copy()
    df["cle"] = df["titre"].map(normaliser)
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
                texte = telecharger_annee(r.ticker, REQUETES_SPECIALES.get(r.ticker) or requete_gdelt(r.mot_cle), a, fin_max)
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


def commande_agreger(test: bool) -> None:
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
    b = sous.add_parser("scorer")
    b.add_argument("fichier")
    c = sous.add_parser("agreger")
    c.add_argument("--test", action="store_true")
    args = p.parse_args()
    if args.commande == "titres":
        commande_titres(args.test, args.inverse)
    elif args.commande == "scorer":
        commande_scorer(args.fichier)
    else:
        commande_agreger(args.test)


if __name__ == "__main__":
    # sur Colab, le fichier est lancé seul (sans le dossier src) : seul « scorer » est alors utilisé
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
