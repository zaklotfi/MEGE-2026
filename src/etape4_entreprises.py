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
PIC = 1.3           # relevé isolé aberrant : écart de plus de 30 % avec ses deux voisins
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
    2022, Itaú x1,5 avant 2018…).
    Correction, entreprise par entreprise :
      1. un relevé isolé qui s'écarte de plus de 30 % de ses deux voisins dans le même sens est une erreur de Yahoo :
         retiré (Toyota 09/2021, América Móvil 04/2018) ;
      2. chaque division connue de Yahoo (SPLITS) : si le saut correspondant (même ratio à 15 % près, ou à 0,05 près
         pour les petites divisions < x1,3 ; à moins de
         150 jours) est visible dans les relevés, tous les relevés d'AVANT ce saut sont multipliés par le ratio ;
         sinon (petites divisions noyées dans le bruit, ex. x1,1), ceux d'avant la date de la division ;
      3. un grand saut restant (x1,4 ou /1,4) sans division connue : ratio arrondi à l'entier s'il en est à 15 %
         près, sinon laissé tel quel et noté dans problemes.md.
    Pas de fuite : on ne fait que changer d'unité (comme le prix ajusté), aucune valeur future n'entre dans le passé.
    """
    morceaux = []
    for t, h in hist.sort_values("date").groupby("ticker"):
        s = h.set_index("date")["nb_actions"].dropna().astype(float)
        av, ap = s / s.shift(1), s / s.shift(-1)
        pic = ((av > PIC) & (ap > PIC)) | ((av < 1 / PIC) & (ap < 1 / PIC))
        if pic.any():
            print(f"  {t} : relevé(s) aberrant(s) retiré(s) {[str(d.date()) for d in s.index[pic]]}")
        s = s[~pic]
        # Faux palier : le nombre saute puis revient à son niveau en moins de 6 relevés (América Móvil 06-08/2020,
        # +32 % sans aucune émission d'actions) : relevés du palier retirés (le relevé précédent est réutilisé).
        ratio = (s / s.shift(1)).to_numpy()
        i = 1
        while i < len(s):
            if ratio[i] > PIC or ratio[i] < 1 / PIC:
                for j in range(i + 1, min(i + 7, len(s))):
                    if abs(ratio[i] * ratio[j] - 1) <= TOLERANCE_RATIO / 3:
                        print(f"  {t} : faux palier retiré ({s.index[i].date()} -> {s.index[j - 1].date()}, x{ratio[i]:.2f})")
                        s = s.drop(s.index[i:j])
                        ratio = (s / s.shift(1)).to_numpy()
                        break
            i += 1

        if splits is not None:
            sp = splits[(splits["ticker"] == t) & (splits["date"] > s.index.min())
                        & (splits["date"] <= s.index.max() + pd.Timedelta(days=150))].sort_values("date")
            for ds, r in zip(sp["date"].dt.normalize(), sp["ratio"]):
                ratio = s / s.shift(1)
                fenetre = ratio[(ratio.index - ds).to_series(index=ratio.index).abs() <= pd.Timedelta(days=150)]
                if r >= PIC:
                    cand = fenetre[(fenetre / r - 1).abs() <= TOLERANCE_RATIO]
                else:  # petite division (x1,1…) : le saut doit être visible et précis, sinon ce n'en est pas une
                    cand = fenetre[(fenetre - r).abs() <= 0.05]
                    if not len(cand):  # ex. Itaú x1,213 en 2021 = scission de XP Inc., pas de nouvelles actions
                        print(f"  {t} : « division » x{r:g} du {ds.date()} ignorée (nombre d'actions inchangé : "
                              f"probablement une scission, pas une division)")
                        continue
                if len(cand):
                    d = min(cand.index, key=lambda x: abs(x - ds))
                    comment = f"saut visible au {d.date()}"
                else:
                    apres = s.index[s.index >= ds]
                    if not len(apres):
                        continue
                    d = apres[0]
                    comment = "saut noyé dans le bruit : appliqué à la date de la division"
                s.loc[s.index < d] *= r
                print(f"  {t} : division x{r:g} du {ds.date()} ({comment})")

        ratio = s / s.shift(1)
        for d, r in ratio[(ratio > SAUT) | (ratio < 1 / SAUT)].items():
            entier = r if r > 1 else 1 / r
            if abs(entier / round(entier) - 1) > TOLERANCE_RATIO:
                noter_probleme(4, t, f"saut du nombre d'actions x{r:.2f} au {d.date()} non corrigé (ni division connue, ni ratio entier)")
                print(f"  {t} : saut x{r:.2f} au {d.date()} NON corrigé")
                continue
            n = round(r) if r > 1 else 1 / round(1 / r)
            s.loc[s.index < d] *= n
            print(f"  {t} : x{n:g} appliqué avant le {d.date()} (aucune division Yahoo correspondante)")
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
