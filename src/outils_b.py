"""
Outils partagés par les scripts du rôle B (étapes 5, 6 et 6 bis, Abdellah) :
dates de fin de mois, journal problemes.md, téléchargements avec plusieurs essais,
requêtes GDELT avec pauses, sauvegarde contrôlée des tables.

Tous les chemins viennent de src/config.py (jamais écrits à la main).
"""
from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from src import config

PROBLEMES = config.RACINE / "problemes.md"
ENTETES = {"User-Agent": "MEGE-2026 academic data mining project"}
# Certains sites (FMI) refusent (erreur 403) les programmes qui ne se présentent pas comme un navigateur.
ENTETES_NAVIGATEUR = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/131.0 Safari/537.36",
    "Accept": "application/json,text/plain,*/*",
}
URL_GDELT_DOC = "https://api.gdeltproject.org/api/v2/doc/doc"
PAUSE_GDELT = 10.0  # secondes entre deux requêtes GDELT (le site en exige au moins 5 et bloque vite)


class GdeltIndisponible(RuntimeError):
    """GDELT ne répond plus (limite dépassée ou site saturé) : il faut relancer plus tard."""


# ---------------------------------------------------------------- dates
def dernier_mois_complet() -> pd.Timestamp:
    """Dernière fin de mois passée : le mois en cours est incomplet et n'est jamais gardé."""
    return pd.Timestamp.today().normalize() - pd.offsets.MonthEnd(1)


def en_fin_de_mois(dates) -> pd.DatetimeIndex:
    """2020-03-01 ou 2020-03-17 -> 2020-03-31 (dernier jour calendaire du mois)."""
    return pd.DatetimeIndex(pd.to_datetime(dates)).to_period("M").to_timestamp(how="end").normalize()


def grille_mois() -> pd.DatetimeIndex:
    """Toutes les fins de mois de config.DEBUT au dernier mois complet."""
    return pd.date_range(config.DEBUT, dernier_mois_complet(), freq="ME")


# ---------------------------------------------------------------- journal
def noter_probleme(etape: str, variable: str, probleme: str, decision: str = "À décider en équipe") -> None:
    """
    Ajoute une ligne au tableau de problemes.md (Date | Qui | Étape | Actif / variable | Problème | Décision).
    Une ligne déjà présente (même étape, variable et problème) n'est pas répétée à chaque lancement.
    """
    probleme = probleme.replace("|", "/").replace("\n", " ")
    fin = f"| Abdellah | {etape} | {variable} | {probleme} | {decision} |"
    texte = PROBLEMES.read_text(encoding="utf-8") if PROBLEMES.exists() else ""
    if fin not in texte:
        with open(PROBLEMES, "a", encoding="utf-8") as f:
            if texte and not texte.endswith("\n"):
                f.write("\n")
            f.write(f"| {date.today().isoformat()} {fin}\n")
    print(f"[problemes.md] étape {etape} · {variable} : {probleme}")


# ---------------------------------------------------------------- téléchargements
def telecharger(url: str, params: dict | None = None, essais: int = 4, pause: float = 10.0,
                entetes: dict | None = None) -> requests.Response:
    """GET avec plusieurs essais (les sites publics coupent parfois)."""
    erreur = None
    for i in range(1, essais + 1):
        try:
            r = requests.get(url, params=params, headers=entetes or ENTETES, timeout=60)
            if r.status_code == 429:
                raise requests.HTTPError("429 : trop de requêtes")
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            erreur = e
            print(f"  essai {i}/{essais} échoué ({e}) ; nouvel essai dans {pause * i:.0f} s")
            time.sleep(pause * i)
    raise RuntimeError(f"téléchargement impossible : {url} ({erreur})")


def dossier_raw(nom: str) -> Path:
    """Sous-dossier de data/raw (créé si besoin) : les téléchargements y sont gardés tels quels."""
    d = Path(config.RAW) / nom
    d.mkdir(parents=True, exist_ok=True)
    return d


def requete_gdelt(params: dict, essais: int = 4) -> dict:
    """
    Une requête à l'API GDELT DOC 2.0, avec une pause de 10 s avant chaque appel.
      - « 429 Please limit requests » : GDELT trouve qu'on va trop vite -> on attend 1, 2, puis 3 minutes ;
      - erreur réseau ou délai dépassé : on attend un peu et on réessaie.
    Après `essais` échecs, lève GdeltIndisponible (le script s'arrête proprement : relancer plus tard).
    """
    params = {**params, "format": "json"}
    for i in range(1, essais + 1):
        time.sleep(PAUSE_GDELT)
        try:
            r = requests.get(URL_GDELT_DOC, params=params, headers=ENTETES, timeout=30)
        except requests.RequestException as e:
            print(f"  GDELT : erreur réseau ({type(e).__name__}), essai {i}/{essais} ; nouvel essai dans {20 * i} s")
            time.sleep(20 * i)
            continue
        texte = r.text.strip()
        if r.status_code == 200 and texte.startswith("{"):
            try:
                return json.loads(texte)
            except json.JSONDecodeError:
                pass
        elif r.status_code == 200 and texte == "":
            return {}
        attente = 60 * i if r.status_code == 429 else 20 * i
        print(f"  GDELT : réponse {r.status_code} (« {texte[:60]} »), essai {i}/{essais} ; nouvel essai dans {attente} s")
        time.sleep(attente)
    raise GdeltIndisponible(f"GDELT ne répond pas pour {params.get('query')} après {essais} essais")


# ---------------------------------------------------------------- sauvegarde
def sauver(df: pd.DataFrame, chemin, cle: list[str]) -> None:
    """Vérifie la clé (aucun doublon), trie (ticker ou pays, puis date) et sauve en parquet."""
    chemin = Path(chemin)
    doublons = int(df.duplicated(cle).sum())
    assert doublons == 0, f"{doublons} doublons sur la clé {cle}"
    ordre = [c for c in ("ticker", "pays") if c in cle] + ["date"]
    df = df.sort_values(ordre).reset_index(drop=True)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(chemin, index=False)
    print(f"Sauvé : {chemin}  ({len(df)} lignes, {df.shape[1]} colonnes)")
