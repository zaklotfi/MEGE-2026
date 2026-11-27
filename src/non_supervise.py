"""Data mining non supervisé (rôle C · Zakaria) : ACP, discrétisation, règles d'association (Apriori),
régimes de marché, groupes d'actifs.

Schéma MEGE-2026, data mining 3 et 4. Règle anti-fuite : tout ce qui s'apprend (médianes, échelle, ACP,
terciles, centres des clusters) est appris sur l'ENTRAÎNEMENT (2016-2021), puis appliqué aux autres années.

    python -m src.non_supervise          # tout recalculer : figures dans docs/figures, tables dans docs/resultats
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FIN_TRAIN, FINAL, MEGE_BRUT, RACINE, RANDOM_STATE
from src.preprocessing import Winsorizer

FIG = RACINE / "docs" / "figures"
RES = RACINE / "docs" / "resultats"
ITEMS = FINAL / "table_items.parquet"
REGIMES = FINAL / "regimes.parquet"

# Variables numériques communes aux ETF et aux entreprises, complètes sur le train (pas de niveaux bruts)
VARS_ACP = ["ret_1m", "ret_3m", "ret_6m", "mom_12_1", "vol_1m", "vol_3m", "drawdown_6m", "dist_max_12m",
            "beta_12m", "rsi_14", "ma_ratio", "volume_ratio", "ret_vs_ref_1m",
            "vix", "vix_var_1m", "dollar_var_1m", "pente_taux", "brent_var_1m", "cuivre_var_1m",
            "ff_mkt_rf", "ff_smb", "ff_hml"]
# Une ligne par mois : l'état du monde (identique pour tous les actifs).
# Choix (comparaison du 20/11, voir docs/resultats) : pente des taux en VARIATION et VIX en log. Avec la pente en
# niveau, les régimes suivaient surtout les années (courbe inversée 2022-2024) et la « crise » ne comptait que 2 mois.
VARS_REGIMES = ["log_vix", "vix_var_3m", "dollar_var_3m", "pente_taux_var_3m", "brent_var_3m", "cuivre_var_3m", "ff_mkt_rf"]
# Variables discrétisées en terciles pour les règles d'association
VARS_ITEMS = ["vix", "dollar_var_1m", "pente_taux", "brent_var_3m", "mom_12_1", "vol_3m",
              "ret_vs_ref_1m", "volume_ratio", "drawdown_6m"]
COULEURS = {"calme": "#4c9a2a", "reprise": "#2f6db3", "crise": "#c0392b"}


def charger() -> pd.DataFrame:
    df = pd.read_parquet(MEGE_BRUT)
    df["date"] = pd.to_datetime(df["date"])
    # les cibles après le train ne servent à rien ici : elles sont effacées dès la lecture (règle anti-fuite 5)
    df.loc[~est_train(df), [c for c in df.columns if c.startswith("y_")]] = np.nan
    return df[df["type"].isin(["etf_pays", "entreprise"])].sort_values(["ticker", "date"]).reset_index(drop=True)


def est_train(x) -> pd.Series:
    dates = x["date"] if isinstance(x, pd.DataFrame) else pd.Series(x)
    return dates <= pd.Timestamp(FIN_TRAIN)


def _enregistrer(fig, nom):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / nom, dpi=130)
    plt.close(fig)


# =============================================================================================== ACP
def acp(df, variables=VARS_ACP, seuil=0.85) -> dict:
    """ACP ajustée sur le train. Garde le nombre de composantes qui explique `seuil` de la variance."""
    tr = df[est_train(df)]
    prep = Pipeline([("imputation", SimpleImputer(strategy="median")), ("winsor", Winsorizer()),
                     ("echelle", StandardScaler())]).fit(tr[variables])
    Xtr = prep.transform(tr[variables])
    complete = PCA(random_state=RANDOM_STATE).fit(Xtr)
    cumul = np.cumsum(complete.explained_variance_ratio_)
    k = int(np.searchsorted(cumul, seuil) + 1)
    pca = PCA(n_components=k, random_state=RANDOM_STATE).fit(Xtr)
    noms = [f"PC{i + 1}" for i in range(k)]
    composantes = pd.DataFrame(pca.transform(prep.transform(df[variables])), columns=noms, index=df.index)
    # variables centrées-réduites : charge x sqrt(valeur propre) = corrélation variable / composante
    correlations = pd.DataFrame(pca.components_.T * np.sqrt(pca.explained_variance_), index=variables, columns=noms)
    variance = pd.DataFrame({"composante": [f"PC{i + 1}" for i in range(len(cumul))],
                             "variance_expliquee": complete.explained_variance_ratio_, "cumul": cumul})
    return {"prep": prep, "pca": pca, "k": k, "composantes": composantes, "correlations": correlations,
            "variance": variance, "variables": variables}


def figures_acp(df, res):
    v = res["variance"].head(15)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(range(1, len(v) + 1), v["variance_expliquee"], color="#2f6db3", label="par composante")
    ax.plot(range(1, len(v) + 1), v["cumul"], "o-", color="#c0392b", label="cumul")
    ax.axhline(0.85, ls="--", color="grey", lw=1)
    ax.axvline(res["k"], ls=":", color="grey", lw=1)
    ax.set(xlabel="composante", ylabel="part de variance", title=f"Éboulis (train 2016-2021) : {res['k']} composantes pour 85 %")
    ax.legend()
    _enregistrer(fig, "acp_eboulis.png")

    c = res["correlations"]
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="grey"))
    for var, (x, y) in c[["PC1", "PC2"]].iterrows():
        ax.arrow(0, 0, x, y, head_width=0.02, color="#2f6db3", alpha=0.8, length_includes_head=True)
        ax.text(x * 1.08, y * 1.08, var, fontsize=7, ha="center", va="center")
    ev = res["variance"]["variance_expliquee"]
    ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), aspect="equal", title="Cercle des corrélations",
           xlabel=f"PC1 ({ev[0]:.0%})", ylabel=f"PC2 ({ev[1]:.0%})")
    ax.axhline(0, color="grey", lw=0.5)
    ax.axvline(0, color="grey", lw=0.5)
    _enregistrer(fig, "acp_cercle_correlations.png")

    p = df[["ticker", "type"]].join(res["composantes"][["PC1", "PC2"]])[est_train(df)]
    m = p.groupby(["ticker", "type"])[["PC1", "PC2"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for typ, couleur in (("etf_pays", "#e67e22"), ("entreprise", "#2f6db3")):
        x = m[m["type"] == typ]
        ax.scatter(x["PC1"], x["PC2"], c=couleur, label=typ, s=40)
        for r in x.itertuples():
            ax.annotate(r.ticker, (r.PC1, r.PC2), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set(xlabel="PC1", ylabel="PC2", title="Projection des actifs (position moyenne 2016-2021)")
    ax.legend()
    _enregistrer(fig, "acp_projection_actifs.png")


# ================================================================================== discrétisation
def discretiser(df, variables=VARS_ITEMS):
    """Terciles calculés sur le train -> items 0/1 « variable=bas|moyen|haut » + cibles en items.

    Une valeur vide donne 0 sur les trois items (aucun item n'est inventé)."""
    tr = df[est_train(df)]
    seuils = {v: tuple(tr[v].quantile([1 / 3, 2 / 3])) for v in variables}
    items = df[["date", "ticker", "type"]].copy()
    for v in variables:
        bas, haut = seuils[v]
        x = df[v]
        items[f"{v}=bas"] = (x <= bas).astype(int)
        items[f"{v}=moyen"] = ((x > bas) & (x <= haut)).astype(int)
        items[f"{v}=haut"] = (x > haut).astype(int)
    items["type=etf_pays"] = (df["type"] == "etf_pays").astype(int)
    items["type=entreprise"] = (df["type"] == "entreprise").astype(int)
    # cibles : seulement à droite des règles, et seulement sur le train (vides après 2021 : jamais lues avant le test)
    tr_ = est_train(df)
    items["y_bat_marche=1"] = (df["y_bat_marche"] == 1).astype(int).where(tr_).astype("Int64")
    items["y_bat_marche=0"] = (df["y_bat_marche"] == 0).astype(int).where(tr_).astype("Int64")
    items["y_vol_haute=1"] = (df["y_vol_haute"] == 1).astype(int).where(tr_).astype("Int64")
    tab = pd.DataFrame(seuils, index=["seuil_bas", "seuil_haut"]).T
    return items, tab


# ======================================================================= règles d'association (Apriori)
CIBLES_ITEMS = {"y_vol_haute": "y_vol_haute=1", "y_bat_marche": "y_bat_marche=1"}


def regles_apriori(df, items, support_min=0.03, longueur_max=3) -> pd.DataFrame:
    """Règles « SI items ALORS cible », apprises sur le train seulement (2016-2021).

    Pour chaque cible, on garde les lignes du train où la cible est CONNUE (la volatilité « haute » demande
    12 mois d'historique : les premiers mois de chaque actif n'ont pas de cible). Les items de cible ne sont
    jamais à gauche d'une règle. Mesures :
    - support   = part des lignes qui ont à la fois la condition et la conséquence ;
    - confiance = parmi les lignes qui ont la condition, part qui ont la conséquence ;
    - lift      = confiance / fréquence normale de la conséquence (1 = la condition n'apporte rien)."""
    from mlxtend.frequent_patterns import apriori, association_rules
    gauche = [c for c in items.columns if "=" in c and not c.startswith(("y_", "type="))]
    sorties = []
    for cible, item in CIBLES_ITEMS.items():
        ok = est_train(df) & df[cible].notna()
        X = items.loc[ok, gauche + [item]].astype(bool)
        freq = apriori(X, min_support=support_min, use_colnames=True, max_len=longueur_max)
        r = association_rules(freq, metric="confidence", min_threshold=0.0)
        r = r[r["consequents"].apply(lambda s: s == frozenset([item])) & r["antecedents"].apply(lambda s: item not in s)]
        sorties.append(pd.DataFrame({
            "cible": cible, "si": r["antecedents"].apply(lambda s: " ET ".join(sorted(s))),
            "nb_items": r["antecedents"].apply(len), "support": r["support"], "confiance": r["confidence"],
            "lift": r["lift"], "frequence_cible": X[item].mean(), "lignes": len(X)}))
    return pd.concat(sorties).sort_values(["cible", "lift"], ascending=[True, False]).reset_index(drop=True)


def figure_apriori(regles):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (cible, g) in zip(axes, regles.groupby("cible")):
        sc = ax.scatter(g["support"], g["confiance"], c=g["lift"], cmap="viridis", s=14, vmin=0.6, vmax=1.8)
        ax.axhline(g["frequence_cible"].iloc[0], color="black", lw=1, ls="--", label="fréquence normale")
        ax.set_title(cible); ax.set_xlabel("support"); ax.legend(loc="lower right")
    axes[0].set_ylabel("confiance")
    fig.colorbar(sc, ax=axes[1], label="lift")
    _enregistrer(fig, "apriori_regles.png")


# ================================================================================ régimes de marché
def table_mensuelle(df) -> pd.DataFrame:
    """Une ligne par mois : les variables mondiales (les mêmes pour tous les actifs)."""
    bases = sorted({v for v in VARS_REGIMES if v != "log_vix"} | {"vix"})
    m = df.groupby("date")[bases].first().sort_index()
    m["log_vix"] = np.log(m["vix"])
    assert m[VARS_REGIMES].notna().all().all(), "variable mondiale vide : le clustering demande des mois complets"
    return m


def courbe_k(X, k_max=10) -> pd.DataFrame:
    lignes = []
    for k in range(2, k_max + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X)
        lignes.append({"k": k, "inertie": km.inertia_, "silhouette": silhouette_score(X, km.labels_),
                       "davies_bouldin": davies_bouldin_score(X, km.labels_)})
    return pd.DataFrame(lignes)


def regimes(df, k=3) -> dict:
    m = table_mensuelle(df)
    tr = est_train(m.index.to_series()).values
    echelle = StandardScaler().fit(m.loc[tr, VARS_REGIMES])
    X, Xtr = echelle.transform(m[VARS_REGIMES]), echelle.transform(m.loc[tr, VARS_REGIMES])
    courbe = courbe_k(Xtr)
    km = KMeans(n_clusters=k, n_init=50, random_state=RANDOM_STATE).fit(Xtr)
    labels = km.predict(X)
    # Nommer les régimes d'après leurs centres (unités d'origine) :
    #   calme   = VIX le plus bas ;
    #   crise   = parmi les deux autres, le VIX qui MONTE le plus (et le marché qui baisse) ;
    #   reprise = le dernier : VIX encore élevé mais en baisse, marché et matières premières qui rebondissent.
    c = pd.DataFrame(echelle.inverse_transform(km.cluster_centers_), columns=VARS_REGIMES)
    calme = int(c["log_vix"].idxmin())
    autres = c.drop(index=calme)
    crise = int(autres["vix_var_3m"].idxmax())
    reprise = int(autres.drop(index=crise).index[0])
    nom = {calme: "calme", reprise: "reprise", crise: "crise"}
    m = m.assign(regime=[nom[label] for label in labels], groupe=labels)

    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xtr)
    # La stabilité sur le test (k-means refait sur les mois 2023+) n'est PAS calculée ici : elle fait partie du
    # passage unique du test final (src/test_final.py, stabilite_regimes), pour ne rien ajuster sur 2023+ avant.
    mesures = {
        "silhouette_train": silhouette_score(Xtr, km.labels_),
        "davies_bouldin_train": davies_bouldin_score(Xtr, km.labels_),
        "accord_kmeans_ward_train (ARI)": adjusted_rand_score(km.labels_, ward),
    }
    centres = pd.DataFrame(echelle.inverse_transform(km.cluster_centers_), columns=VARS_REGIMES)
    centres.insert(0, "vix", np.exp(centres.pop("log_vix")))
    centres.index = [nom[i] for i in range(k)]
    centres["mois_train"] = pd.Series(km.labels_).map(nom).value_counts()
    return {"mois": m, "courbe": courbe, "mesures": mesures, "centres": centres.loc[["calme", "reprise", "crise"]]}


def performances_par_regime(df, mois) -> pd.DataFrame:
    """Ce qui se passe le mois SUIVANT selon le régime du mois : rendement, % qui battent le marché, % vol haute.
    TRAIN 2016-2021 seulement : les cibles 2023+ ne sont lues qu'une fois, au test final (règle anti-fuite 5)."""
    d = df[est_train(df)].merge(mois[["regime"]], left_on="date", right_index=True, how="left")
    assert d["date"].max() <= pd.Timestamp(FIN_TRAIN), "performances_par_regime ne doit pas lire l'embargo ni le test"
    d["periode"] = "train 2016-2021"
    return (d.groupby(["periode", "regime", "type"])
              .agg(mois=("date", "nunique"), y_ret_1m_moyen=("y_ret_1m", "mean"),
                   part_bat_marche=("y_bat_marche", "mean"), part_vol_haute=("y_vol_haute", "mean"))
              .round(4).reset_index())


def figures_regimes(res):
    c = res["courbe"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
    a1.plot(c["k"], c["inertie"], "o-")
    a1.set(xlabel="k", ylabel="inertie", title="Coude (train)")
    a2.plot(c["k"], c["silhouette"], "o-", color="#c0392b")
    a2.set(xlabel="k", ylabel="silhouette", title="Silhouette (train)")
    _enregistrer(fig, "regimes_coude_silhouette.png")

    m = res["mois"]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for date, r in m.iterrows():
        ax.axvspan(date - pd.offsets.MonthBegin(1), date, color=COULEURS[r["regime"]], alpha=0.35, lw=0)
    ax.plot(m.index, m["vix"], color="black", lw=1.2)
    ax.axvspan(pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31"), fill=False, hatch="//", lw=0)
    from matplotlib.patches import Patch
    ax.set(ylabel="VIX", title="Frise des régimes de marché (k-means appris sur 2016-2021 ; 2022 = embargo)",
           xlim=(m.index.min() - pd.offsets.MonthBegin(1), m.index.max()))
    ax.legend(handles=[Patch(color=c, alpha=0.35, label=n) for n, c in COULEURS.items()], loc="upper left", ncol=3)
    _enregistrer(fig, "regimes_frise.png")


# ================================================================================= groupes d'actifs
def profils(df) -> pd.DataFrame:
    """Profil moyen de chaque actif sur le train (une ligne par actif)."""
    tr = df[est_train(df)]
    g = tr.groupby("ticker")
    p = pd.DataFrame({
        "ret_annuel": g["ret_1m"].mean() * 12,
        "vol_moyenne": g["vol_1m"].mean(),
        "beta_moyen": g["beta_12m"].mean(),
        "drawdown_moyen": g["drawdown_6m"].mean(),
        "sensib_vix": g[["ret_1m", "vix_var_1m"]].apply(lambda x: x["ret_1m"].corr(x["vix_var_1m"])),
        "sensib_dollar": g[["ret_1m", "dollar_var_1m"]].apply(lambda x: x["ret_1m"].corr(x["dollar_var_1m"])),
        "sensib_petrole": g[["ret_1m", "brent_var_1m"]].apply(lambda x: x["ret_1m"].corr(x["brent_var_1m"])),
    })
    infos = df.drop_duplicates("ticker").set_index("ticker")[["nom", "type", "zone", "secteur", "pays"]]
    return p.join(infos)


def groupes_actifs(p, k=4, k_max=8) -> dict:
    """k = 4 : coude de l'inertie ; la silhouette est presque égale de 3 à 8 (0,23 à 0,27). La meilleure
    silhouette (k = 2) sépare seulement les actifs brésiliens du reste : on la garde comme constat."""
    var = ["ret_annuel", "vol_moyenne", "beta_moyen", "drawdown_moyen", "sensib_vix", "sensib_dollar", "sensib_petrole"]
    X = StandardScaler().fit_transform(p[var])
    courbe = courbe_k(X, k_max)
    k2 = KMeans(n_clusters=2, n_init=50, random_state=RANDOM_STATE).fit_predict(X)
    km = KMeans(n_clusters=k, n_init=50, random_state=RANDOM_STATE).fit(X)
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    plan = PCA(n_components=2, random_state=RANDOM_STATE).fit(X)
    X2 = plan.transform(X)
    d4 = np.sort(NearestNeighbors(n_neighbors=4).fit(X2).kneighbors(X2)[0][:, -1])
    db = DBSCAN(eps=float(np.quantile(d4, 0.8)), min_samples=3).fit_predict(X2)
    out = p.assign(groupe_kmeans=km.labels_, groupe_k2=k2, groupe_ward=ward, groupe_dbscan=db,
                   x_plan=X2[:, 0], y_plan=X2[:, 1])
    mesures = {"k retenu (coude)": k,
               "silhouette": silhouette_score(X, km.labels_),
               "davies_bouldin": davies_bouldin_score(X, km.labels_),
               "accord k-means / Ward (ARI)": adjusted_rand_score(km.labels_, ward),
               "DBSCAN : groupes trouvés": int(len(set(db)) - (1 if -1 in db else 0)),
               "DBSCAN : actifs isolés (bruit)": int((db == -1).sum())}
    return {"actifs": out, "courbe": courbe, "mesures": mesures, "X": X, "variables": var}


def figures_groupes(res):
    a = res["actifs"]
    fig, ax = plt.subplots(figsize=(8, 5.6))
    for g, x in a.groupby("groupe_kmeans"):
        ax.scatter(x["x_plan"], x["y_plan"], s=50, label=f"groupe {g}",
                   marker="o" if (x["type"] == "entreprise").all() else None)
        for r in x.itertuples():
            ax.annotate(r.Index, (r.x_plan, r.y_plan), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set(xlabel="axe 1 (ACP des profils)", ylabel="axe 2", title="Groupes d'actifs (k-means sur les profils 2016-2021)")
    ax.legend()
    _enregistrer(fig, "groupes_actifs.png")

    fig, ax = plt.subplots(figsize=(10, 4))
    dendrogram(linkage(res["X"], method="ward"), labels=a.index.tolist(), leaf_rotation=90, leaf_font_size=7, ax=ax)
    ax.set(title="Classification hiérarchique (Ward) des 40 actifs")
    _enregistrer(fig, "groupes_dendrogramme.png")


# ====================================================================================== tout lancer
def lancer():
    RES.mkdir(parents=True, exist_ok=True)
    df = charger()
    print(f"Données : {len(df)} lignes, dont {est_train(df).sum()} d'entraînement (2016-2021)")

    a = acp(df)
    figures_acp(df, a)
    a["variance"].round(4).to_csv(RES / "acp_variance.csv", index=False)
    a["correlations"].round(3).to_csv(RES / "acp_correlations.csv")
    print(f"ACP : {a['k']} composantes pour 85 % de la variance (PC1 {a['variance'].iloc[0, 1]:.0%}, "
          f"PC2 {a['variance'].iloc[1, 1]:.0%})")

    items, seuils = discretiser(df)
    items.to_parquet(ITEMS)
    seuils.round(4).to_csv(RES / "terciles_seuils.csv")
    print(f"Table d'items : {items.shape[0]} lignes x {items.shape[1] - 3} items -> {ITEMS.name}")
    regles = regles_apriori(df, items)
    figure_apriori(regles)
    regles.round(4).to_csv(RES / "apriori_regles.csv", index=False)
    for c, g in regles.groupby("cible"):
        b = g.iloc[0]
        print(f"Apriori {c} : {len(g)} règles ; meilleure lift {b['lift']:.2f} ({b['si']}), confiance {b['confiance']:.0%} "
              f"contre {b['frequence_cible']:.0%} d'habitude")

    r = regimes(df)
    figures_regimes(r)
    r["mois"][["regime"]].to_parquet(REGIMES)
    r["centres"].round(3).to_csv(RES / "regimes_centres.csv")
    r["courbe"].round(4).to_csv(RES / "regimes_courbe_k.csv", index=False)
    perf = performances_par_regime(df, r["mois"])
    perf.to_csv(RES / "regimes_performances.csv", index=False)
    print("Régimes : mois par régime", r["mois"]["regime"].value_counts().to_dict())
    for k_, v in r["mesures"].items():
        print(f"   {k_} = {v:.3f}")

    g = groupes_actifs(profils(df))
    figures_groupes(g)
    g["actifs"].round(4).to_csv(RES / "groupes_actifs.csv")
    print("Groupes d'actifs :", {k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in g["mesures"].items()})
    return {"acp": a, "items": items, "apriori": regles, "regimes": r, "performances": perf, "groupes": g}


if __name__ == "__main__":
    lancer()
