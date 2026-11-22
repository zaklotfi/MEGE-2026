"""Étape 6 bis (partie A) · GDELT par entreprise (Mohamed) -> data/interim/news_entreprises.parquet.

Colonnes (dictionnaire) : date, ticker, gdelt_ton_ent, gdelt_volume_ratio_ent. Vides pour les ETF.

    python -m src.etape6bis_news test      # 3 entreprises, 1 an : à lancer mardi, en tâche de fond
    python -m src.etape6bis_news complet   # toutes les entreprises (mots-clés : data/raw/manuel/mots_cles.csv)
    python -m src.etape6bis_news complet inverse   # même chose en partant de la fin (2e ordinateur)

ATTENTION · À CONFIRMER PAR LE TEST : l'API GDELT DOC 2.0 ne garde qu'une fenêtre glissante récente
(environ 3 mois). Si le test sur 1 an rend des séries vides ou tronquées, prévenir Zakaria : l'historique
demanderait les fichiers GDELT (GKG/Events) ou BigQuery, ou le retrait de la source (décision du chef de projet).
"""
import re
import sys
import time
from io import StringIO

import pandas as pd

from src.config import INTERIM, NEWS_ENTREPRISES, RAW
from src.outils import lire_mots_cles, noter_probleme

PAUSE = 6  # secondes entre deux requêtes (limitation du service)
ESSAIS = 4  # tentatives par requête en cas de refus (429) ou de délai dépassé
DEBUT_GDELT = "2017-01-01"  # l'API DOC 2.0 n'a pas de données avant 2017 (vérifié le 20/11/2026)
URL = ("https://api.gdeltproject.org/api/v2/doc/doc?query={q}%20sourcelang:english&mode={mode}&format=csv"
       "&startdatetime={d:%Y%m%d}000000&enddatetime={f:%Y%m%d}235959")


# Requêtes écrites à la main quand le mot-clé seul ne suffit pas. TotalEnergies s'appelait « Total » avant
# mai 2021 : sans l'ancien nom, 0 article en 2017-2020 ; avec, 4 000 à 8 000 par an, et 2021-2026 presque
# inchangé (vérifié le 22/11/2026).
REQUETES_SPECIALES = {"TTE": '(TotalEnergies OR "Total SA" OR "French oil major Total")'}


def requete_gdelt(mot_cle: str) -> str:
    """Mot-clé -> requête GDELT. Les noms avec ponctuation (& - ') bloquaient les requêtes : la ponctuation est
    retirée et le nom devient une expression exacte entre guillemets ("Johnson Johnson" trouve « Johnson & Johnson »,
    car GDELT ignore la ponctuation des articles). Les autres noms restent tels quels (comme lors de leur collecte)."""
    if not re.search(r"[&'’\-]", mot_cle):
        return mot_cle
    propre = re.sub(r"['’]", "", mot_cle)                     # Dr Reddy's -> Dr Reddys (forme testée par Abdellah)
    propre = " ".join(re.sub(r"[&\-]", " ", propre).split())
    return f'"{propre}"'


def lire_serie(texte: str) -> pd.Series:
    """CSV de l'API (colonnes Date, Series, Value) -> série journalière."""
    x = pd.read_csv(StringIO(texte))
    x.columns = [c.strip() for c in x.columns]
    if not {"Date", "Value"} <= set(x.columns) or x.empty:
        return pd.Series(dtype=float)
    # timelinevolraw renvoie deux séries par jour : "Article Count" (articles sur le mot-clé) et
    # "Total Monitored Articles" (tous les articles suivis par GDELT). On ne garde que la première.
    if "Series" in x.columns and (x["Series"] == "Article Count").any():
        x = x[x["Series"] == "Article Count"]
    x["Date"] = pd.to_datetime(x["Date"])
    return x.groupby("Date")["Value"].mean()


class GdeltBloque(RuntimeError):
    """GDELT refuse toutes les requêtes : arrêter et relancer plus tard (les réponses déjà reçues sont gardées)."""


ECHECS_MAX = 3   # requêtes d'affilée en échec (après tous les essais) avant d'arrêter
_echecs_suite = 0
BRUT_GDELT = RAW / "gdelt_entreprises"  # une réponse brute par (ticker, mode, période) : reprise possible
MODES = ("timelinevolraw", "timelinetone")


def _fin_par_defaut():
    return pd.Timestamp.today().normalize() + pd.offsets.MonthEnd(0) - pd.offsets.MonthEnd(1)  # dernier mois complet


def _fichiers_annuels(ticker, mode, debut, fin) -> list:
    out = []
    for annee in range(debut.year, fin.year + 1):
        d, f = max(debut, pd.Timestamp(annee, 1, 1)), min(fin, pd.Timestamp(annee, 12, 31))
        out.append(BRUT_GDELT / f"{ticker}_{mode}_{d:%Y%m%d}_{f:%Y%m%d}.csv")
    return out


def _fichier_periode(ticker, mode, debut, fin):
    return BRUT_GDELT / f"{ticker}_{mode}_{debut:%Y%m%d}_{fin:%Y%m%d}.csv"


def deja_recu(ticker, mode, debut=None, fin=None) -> bool:
    """Vrai si la série complète est là : soit le fichier de toute la période, soit les 10 fichiers annuels."""
    debut, fin = debut or pd.Timestamp(DEBUT_GDELT), fin or _fin_par_defaut()
    return _fichier_periode(ticker, mode, debut, fin).exists() or all(
        f.exists() for f in _fichiers_annuels(ticker, mode, debut, fin))


def periodes_manquantes() -> list:
    """Séries encore à demander (au plus 27 entreprises x 2 modes = 54)."""
    return [f"{t}_{m}" for t in lire_mots_cles()["ticker"] for m in MODES if not deja_recu(t, m)]


def telecharger(mot_cle, mode, debut, fin, ticker):
    """Série journalière d'une entreprise. mode : timelinevolraw (nombre d'articles) ou timelinetone.

    1. Si les 10 réponses annuelles sont déjà dans data/raw/gdelt_entreprises/, on les relit.
    2. Sinon, UNE seule requête couvre toute la période 2017-2026 (testé le 21/11 : GDELT renvoie bien
       une valeur par jour sur 10 ans). Une requête au lieu de 10 : c'est ce qui rend la collecte faisable,
       car GDELT n'accepte qu'une requête toutes les 5 secondes et en refuse beaucoup.
    Chaque réponse est sauvée telle quelle : une relance ne redemande jamais ce qui est déjà reçu.
    """
    import requests

    global _echecs_suite
    BRUT_GDELT.mkdir(parents=True, exist_ok=True)
    annuels = _fichiers_annuels(ticker, mode, debut, fin)
    if all(f.exists() for f in annuels):
        return pd.concat([lire_serie(f.read_text(encoding="utf-8")) for f in annuels])
    fichier = _fichier_periode(ticker, mode, debut, fin)
    if fichier.exists():
        return lire_serie(fichier.read_text(encoding="utf-8"))
    for essai in range(1, ESSAIS + 1):  # GDELT refuse souvent (429) : on attend et on réessaie
        try:
            r = requests.get(URL.format(q=requests.utils.quote(REQUETES_SPECIALES.get(ticker) or requete_gdelt(mot_cle)), mode=mode, d=debut, f=fin), timeout=180)
            r.raise_for_status()
            serie = lire_serie(r.text)
            if serie.empty:
                raise ValueError("réponse vide")
            fichier.write_text(r.text, encoding="utf-8")
            _echecs_suite = 0
            time.sleep(PAUSE)
            return serie
        except Exception as e:  # noqa: BLE001
            if essai < ESSAIS:
                time.sleep(30 * essai)
                continue
            _echecs_suite += 1
            with open(BRUT_GDELT / "echecs.log", "a", encoding="utf-8") as j:  # journal technique
                j.write(f"{pd.Timestamp.now():%Y-%m-%d %H:%M} {ticker} {mode} 2017-2026 {type(e).__name__}\n")
            if _echecs_suite >= ECHECS_MAX:
                raise GdeltBloque(f"{ECHECS_MAX} requêtes d'affilée refusées : GDELT bloque, relancer plus tard")
    time.sleep(PAUSE)
    return pd.Series(dtype=float)


def mensuel(volume: pd.Series, ton: pd.Series) -> pd.DataFrame:
    vol_m = volume.resample("ME").sum(min_count=1)
    ton_m = ton.resample("ME").mean()
    df = pd.DataFrame({"volume": vol_m, "gdelt_ton_ent": ton_m})
    # nombre d'articles du mois / moyenne des 12 mois PRÉCÉDENTS
    df["gdelt_volume_ratio_ent"] = df["volume"] / df["volume"].shift(1).rolling(12, min_periods=12).mean()
    return df[["gdelt_ton_ent", "gdelt_volume_ratio_ent"]]


def construire(mode="complet", ordre="normal"):
    """ordre="inverse" : commence par la fin de la liste (pour partager la collecte entre deux ordinateurs)."""
    mk = lire_mots_cles()
    if ordre == "inverse":
        mk = mk.iloc[::-1].reset_index(drop=True)
    fin = pd.Timestamp.today().normalize() + pd.offsets.MonthEnd(0) - pd.offsets.MonthEnd(1)  # dernier mois complet
    debut = pd.Timestamp(DEBUT_GDELT)
    if mode == "test":
        mk, debut = mk.head(3), fin - pd.DateOffset(years=1)
    morceaux = []
    for r in mk.itertuples():
        vol = telecharger(r.mot_cle, "timelinevolraw", debut, fin, r.ticker)
        ton = telecharger(r.mot_cle, "timelinetone", debut, fin, r.ticker)
        if vol.empty or ton.empty:  # refusé par GDELT : on passe à la suivante, redemandée au prochain passage
            print(f"{r.ticker}: pas encore reçu (GDELT a refusé), redemandé au prochain passage")
            continue
        m = mensuel(vol, ton).rename_axis("date").reset_index().assign(ticker=r.ticker)
        morceaux.append(m)
        print(f"{r.ticker}: {m['gdelt_ton_ent'].notna().sum()} mois avec un ton, {vol.size} jours de volume")
    if not morceaux:
        print("Aucune entreprise reçue pour l'instant : rien à écrire.")
        return None
    out = pd.concat(morceaux)[["date", "ticker", "gdelt_ton_ent", "gdelt_volume_ratio_ent"]]
    out = out.sort_values(["ticker", "date"]).reset_index(drop=True)
    INTERIM.mkdir(parents=True, exist_ok=True)
    out.to_parquet(INTERIM / ("news_entreprises_TEST.parquet" if mode == "test" else NEWS_ENTREPRISES.name))
    return out


if __name__ == "__main__":
    construire(sys.argv[1] if len(sys.argv) > 1 else "complet", sys.argv[2] if len(sys.argv) > 2 else "normal")
