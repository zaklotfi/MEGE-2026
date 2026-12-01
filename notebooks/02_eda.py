# %% [markdown]
# # 02 · Exploration (Abdellah) : variables mondiales, pays, news et cibles
# Entrée : `mege2026_brut.parquet`. **Tout ce qui touche aux cibles `y_*`, aux rendements et aux volatilités est
# calculé sur le train 2016-2021 seulement** : le `ret_1m` / `vol_1m` d'un mois de 2023+ est la cible du mois
# d'avant, donc le test 2023+ ne doit être ni décrit ni tracé avant le test final. Seuls la taille du panel et la
# part de vides (aucune valeur) sont calculés sur tout l'historique.
# Figures dans `docs/figures/eda_*.png`, chiffres dans `docs/eda_*.csv`.

# %%
# Cellule de démarrage : on travaille depuis la racine du projet (Jupyter, Colab ou VS Code)
import os, sys
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, os.getcwd())

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.config import FIN_TRAIN, MEGE_BRUT, RACINE

brut = pd.read_parquet(MEGE_BRUT)
brut["date"] = pd.to_datetime(brut["date"])
brut.loc[brut["date"] > pd.Timestamp(FIN_TRAIN), [c for c in brut.columns if c.startswith("y_")]] = np.nan  # cibles hors train jamais lues
FIG = RACINE / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
train = brut[brut["date"] <= pd.Timestamp(FIN_TRAIN)]
print(brut.shape, "·", brut["ticker"].nunique(), "actifs ·", brut["date"].min().date(), "->", brut["date"].max().date())
print(brut["type"].value_counts().to_dict())

# Variables de ma partie (étapes 5, 6, 6bis) + marché et cibles pour comparer
MONDIAL = ["vix", "dollar_var_1m", "pente_taux", "brent_var_1m", "cuivre_var_1m", "ff_mkt_rf", "gpr", "epu"]
PAYS = ["pib_croissance", "inflation", "compte_courant_pib", "reserves_mois_import", "chomage",
        "stabilite_politique", "gdelt_ton_pays", "gdelt_volume_pays", "note_credit"]
NEWS_ENT = ["gdelt_ton_ent", "gdelt_volume_ratio_ent", "trends", "trends_var_3m"]
MARCHE = ["ret_1m", "vol_1m", "mom_12_1", "drawdown_6m", "beta_12m", "rsi_14"]
CIBLES_REG = ["y_ret_1m", "y_vol_1m"]

# %% [markdown]
# ## 1. Statistiques descriptives par type d'actif

# %%
desc = (train.groupby("type")[MARCHE + CIBLES_REG].describe(percentiles=[0.01, 0.5, 0.99])
        .stack(0, future_stack=True).round(3))
desc.to_csv(RACINE / "docs" / "eda_describe.csv")
print(desc)
vides = brut.groupby("type")[MONDIAL + PAYS + NEWS_ENT].apply(lambda g: g.isna().mean()).T.round(2)
print("\nPart de vides (une variable pays est vide pour une entreprise : normal, non applicable)\n", vides)

# %% [markdown]
# ## 2. Distributions des cibles : queues épaisses, volatilité asymétrique

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, c in zip(axes, CIBLES_REG):
    for t, g in train.groupby("type"):
        ax.hist(g[c].clip(g[c].quantile(0.005), g[c].quantile(0.995)), bins=60, alpha=0.5, density=True, label=t)
    ax.set_title(f"{c} (train 2016-2021)"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "eda_distributions_cibles.png", dpi=130); plt.close(fig)
asym = train.groupby("type")[CIBLES_REG].agg(["skew", lambda s: s.kurt()]).round(2)
asym.columns = [f"{a}_{'aplat' if b == '<lambda_0>' else b}" for a, b in asym.columns]
print(asym)

# %% [markdown]
# ## 3. Corrélations avec les cibles (train 2016-2021, Spearman, par type)

# %%
lignes = []
for t, g in train.groupby("type"):
    for v in MONDIAL + PAYS + NEWS_ENT + MARCHE:
        if g[v].notna().mean() < 0.6:
            continue  # variable non applicable à ce type
        for c in CIBLES_REG:
            lignes.append({"type": t, "variable": v, "cible": c,
                           "spearman": g[[v, c]].corr(method="spearman").iloc[0, 1]})
corr = pd.DataFrame(lignes)
corr.to_csv(RACINE / "docs" / "eda_correlations_train.csv", index=False)
tab = corr.pivot_table(index="variable", columns=["cible", "type"], values="spearman").round(3)
print(tab.reindex(tab.abs().max(axis=1).sort_values(ascending=False).index))

fig, axes = plt.subplots(1, 2, figsize=(11, 6))
for ax, c in zip(axes, CIBLES_REG):
    m = tab[c]
    im = ax.imshow(m.values, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    ax.set_yticks(range(len(m))); ax.set_yticklabels(m.index, fontsize=7)
    ax.set_xticks(range(m.shape[1])); ax.set_xticklabels(m.columns, fontsize=8)
    ax.set_title(f"Spearman avec {c} (train)")
fig.colorbar(im, ax=axes, shrink=0.6)
fig.savefig(FIG / "eda_correlations_cibles.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# %% [markdown]
# ## 4. Crises (train 2016-2021) : rendement moyen et volatilité moyenne par mois, VIX et GPR

# %%
mens = train.groupby(["date", "type"])[["ret_1m", "vol_1m"]].mean().unstack("type")
mondial = train.groupby("date")[["vix", "gpr", "epu"]].first()
fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
mens["ret_1m"].plot(ax=axes[0]); axes[0].axhline(0, color="black", lw=0.6); axes[0].set_title("Rendement moyen du mois (train 2016-2021)")
mens["vol_1m"].plot(ax=axes[1]); axes[1].set_title("Volatilité moyenne du mois (annualisée)")
mondial[["vix", "gpr"]].plot(ax=axes[2], secondary_y="gpr"); axes[2].set_title("VIX et GPR")
for ax in axes:
    for d, n in (("2018-12-31", "fin 2018"), ("2020-03-31", "Covid")):
        ax.axvline(pd.Timestamp(d), color="grey", ls="--", lw=0.8)
fig.tight_layout(); fig.savefig(FIG / "eda_crises.png", dpi=130); plt.close(fig)

pires = train.groupby("date")["ret_1m"].mean().nsmallest(5).round(3)
print("5 pires mois (rendement moyen de tous les actifs) :\n", pires)
stress = mondial["vix"] > mondial["vix"].quantile(0.8)
ret_stress = train.assign(stress=train["date"].map(stress)).groupby(["type", "stress"])[["ret_1m", "vol_1m"]].mean().round(4)
print("\nMois de VIX élevé (20 % les plus hauts) vs autres :\n", ret_stress)

# %% [markdown]
# ## 5. Persistance (train 2016-2021) : la volatilité se prévoit, le rendement presque pas

# %%
auto = (train.sort_values(["ticker", "date"]).groupby("type")
        .apply(lambda g: pd.Series({"ret_1m -> y_ret_1m": g[["ret_1m", "y_ret_1m"]].corr().iloc[0, 1],
                                    "vol_1m -> y_vol_1m": g[["vol_1m", "y_vol_1m"]].corr().iloc[0, 1]}),
               include_groups=False).round(3))
print(auto)

# %% [markdown]
# ## 6. Observations clés (chiffres calculés ci-dessus)

# %%
def top(cible, t, k=3):
    s = corr[(corr["cible"] == cible) & (corr["type"] == t)].set_index("variable")["spearman"]
    s = s.reindex(s.abs().sort_values(ascending=False).index).head(k).round(2)
    return ", ".join(f"{v} ({x:+.2f})" for v, x in s.items())

obs = [
    f"Panel de {brut['ticker'].nunique()} actifs × {brut['date'].nunique()} mois = {len(brut)} lignes "
    f"({(brut['type'] == 'entreprise').sum()} entreprises-mois, {(brut['type'] == 'etf_pays').sum()} ETF-mois).",
    f"Train 2016-2021 : rendement mensuel moyen {train['ret_1m'].mean():+.2%} (médiane {train['ret_1m'].median():+.2%}), écart-type "
    f"{train['ret_1m'].std():.2%} : le bruit domine le signal ; aplatissement {train['y_ret_1m'].kurt():.1f} (queues épaisses).",
    f"Volatilité annualisée médiane (train) : ETF {train.loc[train.type == 'etf_pays', 'vol_1m'].median():.1%}, "
    f"entreprises {train.loc[train.type == 'entreprise', 'vol_1m'].median():.1%}.",
    f"Persistance (train) : corr(vol_1m, y_vol_1m) = {auto['vol_1m -> y_vol_1m'].mean():.2f} contre "
    f"corr(ret_1m, y_ret_1m) = {auto['ret_1m -> y_ret_1m'].mean():+.2f} : la volatilité est prévisible, le rendement très peu.",
    f"Pire mois du train : {pires.index[0]:%m/%Y} (rendement moyen {pires.iloc[0]:+.1%}) ; mois de VIX élevé : volatilité moyenne "
    f"{ret_stress.xs(True, level='stress')['vol_1m'].mean():.1%} contre {ret_stress.xs(False, level='stress')['vol_1m'].mean():.1%}.",
    f"y_vol_1m, ETF pays (train) : {top('y_vol_1m', 'etf_pays')}.",
    f"y_vol_1m, entreprises (train) : {top('y_vol_1m', 'entreprise')}.",
    f"y_ret_1m, ETF pays (train) : {top('y_ret_1m', 'etf_pays')} : corrélations faibles.",
    f"y_ret_1m, entreprises (train) : {top('y_ret_1m', 'entreprise')}.",
]
for i, o in enumerate(obs, 1):
    print(f"{i}. {o}")
pd.Series(obs, name="observation").to_csv(RACINE / "docs" / "eda_observations.csv", index=False)
