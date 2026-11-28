"""Sleep Efficiency analysis: cleaning, EDA tables, statistical tests, models and figures.

Run `python src/analysis.py` to regenerate every figure in figures/. The Streamlit app (src/app.py) imports build_all().
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, RepeatedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG = ROOT / "data" / "Sleep_Efficiency.csv", ROOT / "figures"
SEED, TARGET = 42, "Sleep efficiency"
MISSING_COLS = ["Awakenings", "Caffeine consumption", "Alcohol consumption", "Exercise frequency"]

# Primary model: lifestyle, demographic and timing variables only (not measured on the night itself).
PRIMARY = ["Age", "Male", "Smoker", "Caffeine consumption", "Alcohol consumption", "Exercise frequency", "Bedtime hour"]
# Secondary model adds same-night measurements; Light sleep % is omitted because REM + Deep + Light = 100.
SECONDARY = PRIMARY + ["Sleep duration", "REM sleep percentage", "Deep sleep percentage", "Awakenings"]
FEATURE_SETS = {"Primary (lifestyle)": PRIMARY, "Secondary (+ same-night)": SECONDARY}
COLORS = {"Primary (lifestyle)": "#2a6f97", "Secondary (+ same-night)": "#e07a1f"}
OUTLIER_COLS = ["Age", "Sleep duration", "Awakenings", "Caffeine consumption", "Alcohol consumption", "Exercise frequency", "Bedtime hour"]


# ---------- Loading and cleaning ----------
def load_clean():
    """Return the raw data and a copy with Bedtime hour (after-midnight times continue past 24) and 0/1 encodings."""
    raw = pd.read_csv(DATA)
    df = raw.copy()
    bed = pd.to_datetime(df["Bedtime"])
    hour = bed.dt.hour + bed.dt.minute / 60
    df["Bedtime hour"] = np.where(hour < 12, hour + 24, hour)
    df["Male"] = (df["Gender"] == "Male").astype(int)
    df["Smoker"] = (df["Smoking status"] == "Yes").astype(int)
    return raw, df


def iqr_flags(df, cols):
    q1, q3 = df[cols].quantile(0.25), df[cols].quantile(0.75)
    iqr = q3 - q1
    return (df[cols] < q1 - 1.5 * iqr) | (df[cols] > q3 + 1.5 * iqr)


def missing_table(raw):
    m = raw.isna().sum()
    return pd.DataFrame({"missing": m, "percent": (100 * m / len(raw)).round(1)})[m > 0]


def outlier_table(df):
    flags = iqr_flags(df, OUTLIER_COLS)
    z = (df[OUTLIER_COLS] - df[OUTLIER_COLS].mean()) / df[OUTLIER_COLS].std()
    return pd.DataFrame({"min": df[OUTLIER_COLS].min(), "max": df[OUTLIER_COLS].max(),
                         "IQR outliers": flags.sum(), "|z| > 3": (z.abs() > 3).sum()})


def group_tables(df):
    """Group-by / aggregation summaries of sleep efficiency."""
    d = df.assign(**{
        "Age group": pd.cut(df["Age"], [0, 17, 29, 44, 59, 100], labels=["<18", "18-29", "30-44", "45-59", "60+"]),
        "Caffeine (mg)": pd.cut(df["Caffeine consumption"], [-1, 0, 50, 200], labels=["0", "25-50", "75+"]),
        "Alcohol (oz)": pd.cut(df["Alcohol consumption"], [-1, 0, 2, 5], labels=["0", "1-2", "3-5"]),
    })
    out = {}
    for col in ["Smoking status", "Gender", "Exercise frequency", "Age group", "Caffeine (mg)", "Alcohol (oz)"]:
        g = d.groupby(col, observed=True)[TARGET].agg(["count", "mean", "median", "std"]).round(3)
        out[col] = g
    return out


# ---------- Statistical tests ----------
def holm(p):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p)
    adj, running = np.empty(len(p)), 0.0
    for rank, idx in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def run_tests(df):
    out = {}
    # Welch t-test: smokers vs non-smokers (Mann-Whitney U as a robustness check)
    a, b = df.loc[df["Smoker"] == 1, TARGET], df.loc[df["Smoker"] == 0, TARGET]
    t = stats.ttest_ind(a, b, equal_var=False)
    ci = t.confidence_interval()
    out["welch"] = dict(n_smoker=len(a), n_non=len(b), mean_smoker=a.mean(), mean_non=b.mean(), t=t.statistic, df=t.df,
                        p=t.pvalue, ci=(ci.low, ci.high), d=(a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2),
                        mw_p=stats.mannwhitneyu(a, b).pvalue)
    # One-way ANOVA across exercise frequency levels, with assumption checks, Kruskal-Wallis and Tukey post-hoc
    d2 = df.dropna(subset=["Exercise frequency"])
    levels = sorted(d2["Exercise frequency"].unique())
    groups = [d2.loc[d2["Exercise frequency"] == k, TARGET].values for k in levels]
    f = stats.f_oneway(*groups)
    grand = d2[TARGET].mean()
    eta2 = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / ((d2[TARGET] - grand) ** 2).sum()
    tukey = stats.tukey_hsd(*groups)
    pairs = [dict(pair=f"{int(levels[i])} vs {int(levels[j])}", mean_diff=groups[j].mean() - groups[i].mean(),
                  p=tukey.pvalue[i, j]) for i in range(len(levels)) for j in range(i + 1, len(levels))]
    out["anova"] = dict(n=len(d2), k=len(levels), F=f.statistic, p=f.pvalue, eta2=eta2,
                        levene_p=stats.levene(*groups).pvalue,
                        shapiro_p=stats.shapiro(np.concatenate([g - g.mean() for g in groups])).pvalue,
                        kruskal_p=stats.kruskal(*groups).pvalue,
                        tukey=pd.DataFrame(pairs).query("p < 0.05").round(4).reset_index(drop=True))
    # Pearson and Spearman correlations with Holm adjustment across the three predictors
    rows = []
    for var in ["Caffeine consumption", "Alcohol consumption", "Age"]:
        s = df[[TARGET, var]].dropna()
        pr, sr = stats.pearsonr(s[var], s[TARGET]), stats.spearmanr(s[var], s[TARGET])
        rows.append(dict(variable=var, n=len(s), pearson_r=pr.statistic, pearson_p=pr.pvalue,
                         spearman_rho=sr.statistic, spearman_p=sr.pvalue))
    c = pd.DataFrame(rows)
    c["pearson_p_holm"], c["spearman_p_holm"] = holm(c["pearson_p"]), holm(c["spearman_p"])
    out["corr"] = c
    out["regression"] = regression(df)
    return out


def regression(df):
    """Multiple linear regression (OLS) of sleep efficiency on the lifestyle features, on complete rows.
    Reports heteroscedasticity-robust (HC3) standard errors, Benjamini-Hochberg FDR across coefficients, VIF and a Huber check."""
    d = df.dropna(subset=PRIMARY)
    X, y = d[PRIMARY].to_numpy(float), d[TARGET].to_numpy(float)
    Xc = np.column_stack([np.ones(len(X)), X])
    n, k = Xc.shape
    inv = np.linalg.inv(Xc.T @ Xc)
    beta = inv @ Xc.T @ y
    resid = y - Xc @ beta
    h = np.einsum("ij,jk,ik->i", Xc, inv, Xc)  # leverage
    meat = Xc.T @ (Xc * ((resid / (1 - h)) ** 2)[:, None])  # HC3 sandwich covariance
    se = np.sqrt(np.diag(inv @ meat @ inv))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), n - k)
    crit = stats.t.ppf(0.975, n - k)
    # FDR (Benjamini-Hochberg) across the seven predictors
    pv = p[1:]
    order = np.argsort(pv)
    adj = np.minimum.accumulate((pv[order] * len(pv) / np.arange(1, len(pv) + 1))[::-1])[::-1]
    fdr = np.empty(len(pv))
    fdr[order] = np.minimum(adj, 1)
    r2 = 1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum()
    vif = []
    for j in range(X.shape[1]):
        o = np.delete(X, j, axis=1)
        oc = np.column_stack([np.ones(len(o)), o])
        fit = oc @ np.linalg.lstsq(oc, X[:, j], rcond=None)[0]
        vif.append(1 / (((X[:, j] - fit) ** 2).sum() / ((X[:, j] - X[:, j].mean()) ** 2).sum()))
    from sklearn.linear_model import HuberRegressor
    hub = HuberRegressor(max_iter=1000).fit(StandardScaler().fit_transform(X), y)
    table = pd.DataFrame({
        "predictor": PRIMARY, "coef": beta[1:], "robust SE": se[1:], "t": t[1:], "p": pv,
        "p (FDR)": fdr, "95% CI low": beta[1:] - crit * se[1:], "95% CI high": beta[1:] + crit * se[1:],
        "standardized beta": beta[1:] * X.std(axis=0, ddof=1) / y.std(ddof=1), "VIF": vif,
        "OLS effect per 1 SD": beta[1:] * X.std(axis=0), "Huber effect per 1 SD": hub.coef_})
    return dict(n=n, r2=r2, adj_r2=1 - (1 - r2) * (n - 1) / (n - k), shapiro_p=stats.shapiro(resid).pvalue, table=table)


# ---------- Machine learning ----------
def make_models(add_indicator=False):
    imp = lambda: SimpleImputer(strategy="median", add_indicator=add_indicator)  # fitted on training folds only, inside the pipeline
    return {
        "Linear Regression": make_pipeline(imp(), StandardScaler(), LinearRegression()),
        "Ridge": make_pipeline(imp(), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
        "Random Forest": make_pipeline(imp(), RandomForestRegressor(n_estimators=300, random_state=SEED)),
        "Gradient Boosting": make_pipeline(imp(), GradientBoostingRegressor(random_state=SEED)),
    }


GRIDS = {
    "Random Forest": {"randomforestregressor__max_depth": [3, 5, None], "randomforestregressor__min_samples_leaf": [1, 5, 10]},
    "Gradient Boosting": {"gradientboostingregressor__n_estimators": [100, 300],
                          "gradientboostingregressor__learning_rate": [0.03, 0.1],
                          "gradientboostingregressor__max_depth": [2, 3]},
}
CV = RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED)
SCORING = ("neg_root_mean_squared_error", "r2")


def run_models(df):
    """80/20 split; tune RF and GB on the training set; report repeated 5-fold CV (train) and held-out test metrics."""
    train, test = train_test_split(df, test_size=0.2, random_state=SEED)
    rows, fitted, preds = [], {}, {}
    for set_name, feats in FEATURE_SETS.items():
        for name, model in make_models().items():
            if name in GRIDS:
                model = GridSearchCV(model, GRIDS[name], cv=5, scoring=SCORING[0], n_jobs=-1).fit(train[feats], train[TARGET]).best_estimator_
            cv = cross_validate(model, train[feats], train[TARGET], cv=CV, scoring=SCORING)
            model.fit(train[feats], train[TARGET])
            p = model.predict(test[feats])
            rows.append({"feature set": set_name, "model": name,
                         "CV RMSE": -cv["test_neg_root_mean_squared_error"].mean(), "CV RMSE sd": cv["test_neg_root_mean_squared_error"].std(),
                         "CV R2": cv["test_r2"].mean(), "Test RMSE": np.sqrt(mean_squared_error(test[TARGET], p)),
                         "Test MAE": mean_absolute_error(test[TARGET], p), "Test R2": r2_score(test[TARGET], p)})
            fitted[(set_name, name)], preds[(set_name, name)] = model, p
    return pd.DataFrame(rows), fitted, preds, train, test


def sensitivity(df):
    """Does the missing-value or outlier decision change model performance? (default hyperparameters)"""
    out_rows = iqr_flags(df, OUTLIER_COLS).any(axis=1)
    scenarios = {"Median-imputed, all rows": df, "Complete cases only": df.dropna(subset=PRIMARY),
                 "Imputed, IQR-outlier rows removed": df[~out_rows],
                 "Median-imputed + missing indicators": df}
    rows = []
    for scen, d in scenarios.items():
        for name in ["Linear Regression", "Random Forest"]:
            models = make_models(add_indicator="indicators" in scen)  # option (c): add 0/1 "was missing" columns
            cv = cross_validate(models[name], d[PRIMARY], d[TARGET], cv=CV, scoring=SCORING[0])
            rows.append({"scenario": scen, "rows": len(d), "model": name, "CV RMSE": -cv["test_score"].mean()})
    return pd.DataFrame(rows)


# ---------- Figures ----------
def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)


def make_figures(raw, df, R):
    sns.set_theme(style="whitegrid", context="notebook")
    FIG.mkdir(exist_ok=True)
    blue = COLORS["Primary (lifestyle)"]

    m = R["missing"]
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.barh(m.index, m["missing"], color=blue)
    for y, (n, pct) in enumerate(zip(m["missing"], m["percent"])):
        ax.text(n + 0.4, y, f"{n} ({pct}%)", va="center")
    ax.set(xlabel="Missing values (of 452 rows)", title="Missing values by column", xlim=(0, m["missing"].max() * 1.25))
    save(fig, "fig1_missing.png")

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    sns.histplot(df[TARGET], bins=20, kde=True, color=blue, ax=ax)
    ax.axvline(df[TARGET].median(), color="black", ls="--", label=f"median = {df[TARGET].median():.2f}")
    ax.set(xlabel="Sleep efficiency (share of time in bed asleep)", ylabel="Participants", title="Distribution of sleep efficiency")
    ax.legend()
    save(fig, "fig2_target.png")

    fig, axes = plt.subplots(2, 4, figsize=(11, 5.2))
    for ax, col in zip(axes.flat, OUTLIER_COLS + [TARGET]):
        sns.boxplot(y=df[col], color="#9ec5de", ax=ax, flierprops=dict(marker="o", markerfacecolor="#e07a1f", markeredgecolor="none"))
        ax.set(ylabel="", title=col)
    save(fig, "fig3_outliers.png")

    d = df.assign(**{"Alcohol (oz)": pd.cut(df["Alcohol consumption"], [-1, 0, 2, 5], labels=["0", "1-2", "3-5"])})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    sns.boxplot(data=df, x="Smoking status", y=TARGET, color="#9ec5de", ax=axes[0])
    sns.boxplot(data=df.dropna(subset=["Exercise frequency"]), x="Exercise frequency", y=TARGET, color="#9ec5de", ax=axes[1])
    axes[1].set_xticks(range(6), [f"{int(k)}" for k in range(6)])
    sns.boxplot(data=d.dropna(subset=["Alcohol consumption"]), x="Alcohol (oz)", y=TARGET, color="#9ec5de", ax=axes[2])
    axes[0].set(xlabel="Smoker?"); axes[1].set(xlabel="Exercise sessions per week"); axes[2].set(xlabel="Alcohol consumption (oz)")
    for ax in axes[1:]:
        ax.set_ylabel("")
    fig.suptitle("Sleep efficiency by lifestyle group")
    save(fig, "fig4_groups.png")

    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for ax, (col, jit) in zip(axes.flat, [("Caffeine consumption", 4), ("Alcohol consumption", 0.15), ("Age", 0), ("Bedtime hour", 0.1)]):
        sns.regplot(data=df, x=col, y=TARGET, x_jitter=jit, scatter_kws=dict(alpha=0.35, s=14, color=blue),
                    line_kws=dict(color="#e07a1f"), ci=None, ax=ax)
    axes[1, 1].set_xlabel("Bedtime hour (24 = midnight)")
    for ax in axes[:, 1]:
        ax.set_ylabel("")
    fig.suptitle("Sleep efficiency vs continuous predictors (with linear trend)")
    save(fig, "fig5_scatter.png")

    cols = [TARGET, "Age", "Caffeine consumption", "Alcohol consumption", "Exercise frequency", "Bedtime hour",
            "Sleep duration", "REM sleep percentage", "Deep sleep percentage", "Light sleep percentage", "Awakenings"]
    corr = df[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9, 7.2))
    sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool), 1), annot=True, fmt=".2f", cmap="vlag", center=0,
                vmin=-1, vmax=1, square=True, cbar_kws=dict(label="Spearman correlation"), ax=ax)
    ax.set_title("Spearman correlation matrix")
    save(fig, "fig6_corr.png")

    res, best = R["models"], R["best"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.barplot(data=res, x="model", y="CV RMSE", hue="feature set", palette=COLORS, ax=axes[0])
    sns.barplot(data=res, x="model", y="Test RMSE", hue="feature set", palette=COLORS, ax=axes[1])
    for ax, t in zip(axes, ["Repeated 5-fold CV (training set)", "Held-out test set"]):
        ax.set(xlabel="", title=t, ylabel="RMSE (sleep efficiency units)", ylim=(0, 0.15))
        ax.tick_params(axis="x", rotation=15)
    axes[0].legend_.remove()
    axes[1].legend(title="")
    save(fig, "fig7_models.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, (s, name) in zip(axes, best.items()):
        p, y = R["preds"][(s, name)], R["test"][TARGET]
        ax.scatter(y, p, s=18, alpha=0.6, color=COLORS[s])
        ax.plot([0.45, 1], [0.45, 1], color="black", ls="--", lw=1)
        ax.set(xlabel="Actual sleep efficiency", ylabel="Predicted", title=f"{s}\n{name} (test R² = {r2_score(y, p):.2f})")
    save(fig, "fig8_pred_actual.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (s, name) in zip(axes, best.items()):
        p = R["preds"][(s, name)]
        ax.scatter(p, R["test"][TARGET] - p, s=18, alpha=0.6, color=COLORS[s])
        ax.axhline(0, color="black", ls="--", lw=1)
        ax.set(xlabel="Predicted sleep efficiency", ylabel="Residual (actual - predicted)", title=f"{s}\n{name}")
    save(fig, "fig9_residuals.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (s, imp) in zip(axes, R["importance"].items()):
        imp = imp.sort_values("mean")
        ax.barh(imp.index, imp["mean"], xerr=imp["std"], color=COLORS[s])
        ax.set(xlabel="Drop in test R² when feature is shuffled", title=f"{s}\n{best[s]}")
    save(fig, "fig10_importance.png")

    s = "Primary (lifestyle)"
    top3 = R["importance"][s].sort_values("mean", ascending=False).index[:3].tolist()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    PartialDependenceDisplay.from_estimator(R["fitted"][(s, best[s])], R["train"][PRIMARY].astype(float), top3, ax=ax, line_kw=dict(color=COLORS[s]))
    fig.suptitle(f"Partial dependence of predicted sleep efficiency ({best[s]}, primary features)")
    save(fig, "fig11_pdp.png")


def build_all():
    """Run the full pipeline, save figures and return every result the report needs."""
    raw, df = load_clean()
    models, fitted, preds, train, test = run_models(df)
    best = {s: models[models["feature set"] == s].sort_values("CV RMSE").iloc[0]["model"] for s in FEATURE_SETS}
    importance = {}
    for s, feats in FEATURE_SETS.items():
        pi = permutation_importance(fitted[(s, best[s])], test[feats], test[TARGET], n_repeats=30, random_state=SEED, scoring="r2")
        importance[s] = pd.DataFrame({"mean": pi.importances_mean, "std": pi.importances_std}, index=feats)
    R = dict(raw=raw, df=df, missing=missing_table(raw), outliers=outlier_table(df), groups=group_tables(df),
             tests=run_tests(df), models=models, fitted=fitted, preds=preds, train=train, test=test, best=best,
             importance=importance, sensitivity=sensitivity(df), complete_rows=int(df.dropna(subset=PRIMARY).shape[0]))
    make_figures(raw, df, R)
    return R


if __name__ == "__main__":
    R = build_all()
    print(R["models"].round(3).to_string())
    print(f"Figures saved to {FIG}")
