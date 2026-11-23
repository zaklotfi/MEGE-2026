"""Étape 4 · Variables des entreprises (Mohamed) -> data/interim/variables_entreprises.parquet.

Colonnes (dictionnaire) : date, ticker, div_yield_12m, log_taille. Vides pour les ETF et les références.
Pas de PER. secteur/region/pays viennent de actifs.csv et sont ajoutés à l'étape 7.
Limite à noter : prix_brut est ajusté des splits mais pas des dividendes ; le nombre d'actions
historique de Yahoo peut ne pas l'être : à contrôler autour des splits (AAPL 2020, TSLA 2020/2022, ...).
"""
import numpy as np
import pandas as pd

from src.config import DEBUT, INTERIM, PRIX_MENSUELS, RAW, VARIABLES_ENTREPRISES
from src.outils import lire_actifs, noter_probleme

NB_ACTIONS = RAW / "nb_actions.parquet"  # date (NaT = valeur actuelle), ticker, nb_actions


def telecharger_actions():
    """Nombre d'actions via yfinance -> data/raw. Historique si disponible, sinon valeur actuelle (noté)."""
    import yfinance as yf

    a = lire_actifs()
    res = []
    for t in a.loc[a["type"] == "entreprise", "ticker"]:
        courant = None
        try:
            s = yf.Ticker(t).get_shares_full(start=DEBUT)
            if s is not None and len(s) > 12:
                s.index = pd.to_datetime(s.index).tz_localize(None)
                m = s.groupby(s.index).last().resample("ME").last()
                res.append(m.rename("nb_actions").rename_axis("date").reset_index().assign(ticker=t))
                continue
            courant = yf.Ticker(t).info.get("sharesOutstanding")
        except Exception as e:  # noqa: BLE001
            noter_probleme(4, t, f"échec du nombre d'actions ({type(e).__name__})")
        if courant:
            noter_probleme(4, t, "historique du nombre d'actions indisponible : valeur ACTUELLE utilisée (log_taille approximatif)")
            res.append(pd.DataFrame({"date": [pd.NaT], "ticker": t, "nb_actions": [float(courant)]}))
        else:
            noter_probleme(4, t, "aucun nombre d'actions : log_taille vide")
    RAW.mkdir(parents=True, exist_ok=True)
    pd.concat(res).to_parquet(NB_ACTIONS)


SPLITS = RAW / "divisions_actions.parquet"  # date, ticker, ratio (ex. 4.0 = 1 action devient 4)
SAUT = 1.4          # variation du nombre d'actions d'un relevé au suivant au-delà de laquelle on parle de saut
TOLERANCE_RATIO = 0.15


def telecharger_divisions():
    """Historique des divisions d'actions (splits) de Yahoo -> data/raw, pour contrôler les corrections."""
    import yfinance as yf

    res = []
    for t in lire_actifs().query("type == 'entreprise'")["ticker"]:
        s = yf.Ticker(t).splits
        if s is not None and len(s):
            s.index = pd.to_datetime(s.index).tz_localize(None)
            res.append(s.rename("ratio").rename_axis("date").reset_index().assign(ticker=t))
    pd.concat(res, ignore_index=True).to_parquet(SPLITS)


def corriger_divisions(hist: pd.DataFrame, splits: pd.DataFrame | None = None) -> pd.DataFrame:
    """Met tout l'historique du nombre d'actions dans l'unité d'aujourd'hui.

    Problème (trouvé le 23/11/2026) : le prix brut de Yahoo est corrigé des divisions d'actions, mais pas le nombre
    d'actions. Avant une division, la capitalisation était donc sous-estimée (Apple x4 avant 2020, Amazon x20 avant
    2022, Toyota, Novo Nordisk, Dr Reddy's, HDFC Bank, Infosys).
    Correction, entreprise par entreprise :
      1. un relevé isolé qui saute puis revient (Toyota, septembre 2021) est une erreur de Yahoo : retiré ;
      2. à chaque saut restant (x1,4 ou plus, ou /1,4), le ratio est arrondi à l'entier le plus proche (x2, x4, x5,
         x20…) et tous les relevés ANTÉRIEURS sont multipliés par ce ratio. Le ratio doit être à 15 % d'un entier,
         sinon le saut est laissé tel quel et noté dans problemes.md.
    Chaque correction est comparée à l'historique des divisions de Yahoo (SPLITS) et affichée.
    Pas de fuite : on ne fait que changer d'unité (comme le prix ajusté), aucune valeur future n'entre dans le passé.
    """
    morceaux = []
    for t, h in hist.sort_values("date").groupby("ticker"):
        s = h.set_index("date")["nb_actions"].dropna()
        av, ap = s / s.shift(1), s / s.shift(-1)
        pic = ((av > SAUT) & (ap > SAUT)) | ((av < 1 / SAUT) & (ap < 1 / SAUT))
        if pic.any():
            print(f"  {t} : relevé(s) aberrant(s) retiré(s) {[str(d.date()) for d in s.index[pic]]}")
        s = s[~pic]
        ratio = s / s.shift(1)
        for d, r in ratio[(ratio > SAUT) | (ratio < 1 / SAUT)].items():
            n = round(r) if r > 1 else 1 / round(1 / r)
            entier = r if r > 1 else 1 / r
            if abs(entier / round(entier) - 1) > TOLERANCE_RATIO:
                noter_probleme(4, t, f"saut du nombre d'actions x{r:.2f} au {d.date()} non corrigé (pas un ratio entier)")
                continue
            connu = ""
            if splits is not None:
                sp = splits[(splits["ticker"] == t) & ((splits["date"] - d).abs() <= pd.Timedelta(days=150))]
                connu = f" (division Yahoo : {', '.join(f'{x:g} le {y.date()}' for x, y in zip(sp['ratio'], sp['date']))})" \
                    if len(sp) else " (aucune division Yahoo à moins de 150 jours)"
            s.loc[s.index < d] *= n
            print(f"  {t} : x{n:g} appliqué avant le {d.date()}{connu}")
        morceaux.append(s.rename("nb_actions").reset_index().assign(ticker=t))
    return pd.concat(morceaux, ignore_index=True)


def construire():
    actifs = lire_actifs().set_index("ticker")["type"]
    pm = pd.read_parquet(PRIX_MENSUELS).sort_values(["ticker", "date"])
    df = pm[["date", "ticker", "prix_brut", "dividende"]].copy()

    # dividendes des 12 derniers mois / prix brut (min_periods=12 : pas de calcul sur un historique court)
    div12 = df.groupby("ticker")["dividende"].transform(lambda s: s.rolling(12, min_periods=12).sum())
    df["div_yield_12m"] = div12 / df["prix_brut"]

    df["nb_actions"] = np.nan
    if NB_ACTIONS.exists():
        a = pd.read_parquet(NB_ACTIONS)
        hist, const = a.dropna(subset=["date"]), a[a["date"].isna()].set_index("ticker")["nb_actions"]
        # Le nombre d'actions n'est publié que certains mois (environ une fois par trimestre) :
        # on prend le dernier nombre CONNU à la date (passé seulement, pas de fuite), au plus 6 mois avant.
        hist = hist.dropna(subset=["nb_actions"]).sort_values("date")
        hist = corriger_divisions(hist, pd.read_parquet(SPLITS) if SPLITS.exists() else None).sort_values("date")
        df = pd.merge_asof(df.drop(columns="nb_actions").sort_values("date"), hist, on="date", by="ticker",
                           direction="backward", tolerance=pd.Timedelta(days=190))
        df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
        manque = df["nb_actions"].isna() & df["ticker"].isin(const.index)
        if manque.any():  # pandas 3 : une affectation vide de type texte dans une colonne float plante
            df.loc[manque, "nb_actions"] = df.loc[manque, "ticker"].map(const).astype(float)
    df["log_taille"] = np.log(df["nb_actions"] * df["prix_brut"])  # log de la capitalisation ($)

    hors_entreprise = df["ticker"].map(actifs) != "entreprise"  # vides pour les ETF et les références
    df.loc[hors_entreprise, ["div_yield_12m", "log_taille"]] = np.nan

    out = df[["date", "ticker", "div_yield_12m", "log_taille"]].reset_index(drop=True)
    assert not out.duplicated(["date", "ticker"]).any() and len(out) == len(pm)
    INTERIM.mkdir(parents=True, exist_ok=True)
    out.to_parquet(VARIABLES_ENTREPRISES)
    print("variables_entreprises :", out.shape)
    return out


if __name__ == "__main__":
    import sys
    if "construire" not in sys.argv[1:]:   # « python -m src.etape4_entreprises construire » : sans retélécharger
        telecharger_actions()
        telecharger_divisions()
    construire()
