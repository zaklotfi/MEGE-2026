"""Détection d'anomalies (rôle A · Mohamed) : forêt d'isolement (Isolation Forest).

Question : quelles lignes (un actif, un mois) sont les plus « bizarres », sans rien dire à l'ordinateur ?
Règle anti-fuite : l'imputation, l'échelle et la forêt sont apprises sur le TRAIN 2016-2021 seulement,
puis appliquées à toutes les lignes. On demande le 1 % de lignes les plus isolées du train.

    python -m src.anomalies
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FIN_TRAIN, FINAL, RACINE, RANDOM_STATE

FIG = RACINE / "docs" / "figures"
RES = RACINE / "docs" / "resultats"
# Ce qui se passe sur l'actif (rendement, volatilité, chute, volume, écart au marché) et dans le monde (peur, pétrole, dollar)
VARS_ANOMALIES = ["ret_1m", "vol_1m", "drawdown_6m", "volume_ratio", "ret_vs_ref_1m", "vix", "brent_var_1m", "dollar_var_1m"]


def detecter(propre: pd.DataFrame, contamination=0.01) -> pd.DataFrame:
    """Une ligne par actif-mois : score d'anomalie (plus grand = plus bizarre) et anomalie = True/False."""
    train = propre["date"] <= pd.Timestamp(FIN_TRAIN)
    pipe = Pipeline([
        ("imputation", SimpleImputer(strategy="median")),
        ("echelle", StandardScaler()),
        ("foret", IsolationForest(n_estimators=300, contamination=contamination, random_state=RANDOM_STATE)),
    ]).fit(propre.loc[train, VARS_ANOMALIES])
    res = propre[["date", "ticker", "nom", "type"] + VARS_ANOMALIES].copy()
    res["score"] = -pipe.score_samples(propre[VARS_ANOMALIES])
    res["anomalie"] = pipe.predict(propre[VARS_ANOMALIES]) == -1
    res["periode"] = train.map({True: "train", False: "apres_2021"})
    return res.sort_values("score", ascending=False).reset_index(drop=True)


def par_mois(res: pd.DataFrame) -> pd.Series:
    """Combien d'anomalies chaque mois (les mois sans anomalie sont absents)."""
    a = res[res["anomalie"]]
    return a.groupby(a["date"].dt.strftime("%Y-%m")).size().sort_values(ascending=False)


def figure(res: pd.DataFrame, chemin=None):
    chemin = chemin or FIG / "anomalies.png"
    fig, ax = plt.subplots(figsize=(7, 4.5))
    n = res[~res["anomalie"]]
    a = res[res["anomalie"]]
    ax.scatter(n["vol_1m"], n["ret_1m"], s=5, alpha=0.25, color="grey", label="normal")
    ax.scatter(a["vol_1m"], a["ret_1m"], s=25, color="red", label=f"anomalie ({len(a)})")
    for _, r in a.head(5).iterrows():
        ax.annotate(f"{r['nom']} {r['date']:%m/%Y}", (r["vol_1m"], r["ret_1m"]), fontsize=7,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("volatilité du mois (vol_1m)")
    ax.set_ylabel("rendement du mois (ret_1m)")
    ax.set_title("Forêt d'isolement : le 1 % de lignes les plus isolées (appris sur 2016-2021)")
    ax.legend()
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, dpi=130)
    plt.close(fig)


def lancer():
    propre = pd.read_parquet(FINAL / "mege2026_propre.parquet")
    res = detecter(propre)
    RES.mkdir(parents=True, exist_ok=True)
    res[res["anomalie"]].round({c: 4 for c in VARS_ANOMALIES + ["score"]}).to_csv(RES / "anomalies.csv", index=False)
    figure(res)
    print(f"{res['anomalie'].sum()} anomalies sur {len(res)} lignes")
    print(par_mois(res).head(8).to_string())
    return res


if __name__ == "__main__":
    lancer()
