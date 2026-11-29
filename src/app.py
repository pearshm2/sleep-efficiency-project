"""Streamlit report: Lifestyle factors and sleep efficiency. Run with `streamlit run src/app.py`."""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
import analysis as A
import llm

AUTHOR = "Halie Pearson"  # edit before exporting the PDF
REPO_URL = "https://github.com/pearshm2/sleep-efficiency-project"  # edit before exporting the PDF
KAGGLE = "https://www.kaggle.com/datasets/equilibriumm/sleep-efficiency"
LOG = A.ROOT / "report" / "ai_log.json"
P, S = "Primary (lifestyle)", "Secondary (+ same-night)"

st.set_page_config(page_title="Sleep Efficiency Report", layout="wide")
st.markdown('<style>[data-testid="stImage"] {break-inside: avoid; page-break-inside: avoid;}</style>', unsafe_allow_html=True)


@st.cache_resource(show_spinner="Running the full analysis (about a minute the first time)...")
def get_results():
    return A.build_all()


R = get_results()
df, raw, T, M = R["df"], R["raw"], R["tests"], R["models"].set_index(["feature set", "model"])
best, TARGET = R["best"], A.TARGET
if "log" not in st.session_state:
    st.session_state.log = json.loads(LOG.read_text()) if LOG.exists() else []


def pfmt(p):
    return "< 0.0001" if p < 1e-4 else f"= {p:.4f}"


def figure(name, caption, interpretation):
    st.image(str(A.FIG / name), caption=caption)
    st.markdown(f"**Interpretation.** {interpretation}")


P_COLS = ["Pearson p", "Spearman p", "Pearson p (Holm)", "Spearman p (Holm)", "adjusted p", "p", "p (FDR)"]


def fmt_p(t):
    """Display-only: p-values below 0.0001 as "<0.0001", others with 4 decimals."""
    t = t.copy()
    for col in [c for c in P_COLS if c in t.columns]:
        t[col] = t[col].map(lambda v: "" if pd.isna(v) else "<0.0001" if v < 0.0001 else f"{v:.4f}")
    return t


# Numbers reused in the text below
rho = df[[TARGET, "Age", "Caffeine consumption", "Alcohol consumption", "Exercise frequency", "Bedtime hour",
          "Deep sleep percentage", "Light sleep percentage", "Awakenings"]].corr(method="spearman")[TARGET]
g = R["groups"]
n_missing_rows = int(raw[A.MISSING_COLS].isna().any(axis=1).sum())
n_young = int((df["Age"] < 18).sum())
q1, q3 = df[TARGET].quantile([0.25, 0.75])
sens = R["sensitivity"].pivot(index="scenario", columns="model", values="CV RMSE")
lin_p, lin_s = M.loc[(P, "Linear Regression")], M.loc[(S, "Linear Regression")]
bp, bs = M.loc[(P, best[P])], M.loc[(S, best[S])]
adv_p = M.loc[(P, "Random Forest")]

# ---------- Sidebar: LLM settings ----------
st.sidebar.header("AI assistant settings")
provider = st.sidebar.selectbox("LLM provider", list(llm.DEFAULT_MODELS))
model = st.sidebar.text_input("Model name", llm.DEFAULT_MODELS[provider], key=f"model_{provider}")
api_key = st.sidebar.text_input("API key", type="password", help=f"Or set the {llm.KEY_ENV[provider]} environment variable.")
api_key = api_key or os.environ.get(llm.KEY_ENV[provider], "")
st.sidebar.caption("Your key is used only for this session and is never saved to the repository.")

# ---------- Title and summary ----------
st.title("Lifestyle Factors and Sleep Efficiency")
st.caption(f"CSC 405/605/705 Data Science, Fall 2026 · {AUTHOR} · Code: {REPO_URL}")
st.markdown(
    "**Research question.** Which lifestyle and behavioral factors (caffeine and alcohol consumption, exercise frequency, "
    "smoking status, age, gender and bedtime) are associated with sleep efficiency, and how accurately can sleep "
    "efficiency be predicted from them?")
w, a = T["welch"], T["anova"]
st.info(
    f"**Key results.** Smokers have lower mean sleep efficiency ({w['mean_smoker']:.3f} vs {w['mean_non']:.3f}, p {pfmt(w['p'])}). "
    f"Efficiency rises with exercise frequency (ANOVA p {pfmt(a['p'])}) and falls with alcohol (Spearman rho = {rho['Alcohol consumption']:.2f}). "
    f"Using lifestyle variables only, the best model ({best[P]}) reaches test R² = {bp['Test R2']:.2f} "
    f"(linear baseline: {lin_p['Test R2']:.2f}). Adding same-night sleep measurements raises test R² to {bs['Test R2']:.2f}, "
    "but those variables are part of the sleep outcome itself, so they are analysed separately.")

# ---------- 1. Dataset overview ----------
st.header("1. Dataset overview")
st.markdown(
    f"**Source:** the Kaggle *Sleep Efficiency* dataset ([link]({KAGGLE})). Each of the **{len(raw)} rows** is one participant's "
    f"sleep record and there are **{raw.shape[1]} columns**. The label is **Sleep efficiency**, the proportion of time in bed "
    "actually spent asleep (a continuous value between 0.50 and 0.99), so this is a regression problem. The Kaggle description calls the participants \"test subjects\" but does not say "
    "how they were recruited or whether the records are real or simulated, so results are treated as associations within this sample, not causal effects. "
    "Caffeine and alcohol are recorded for the 24 hours before bedtime, so they describe that night's intake rather than long-term habits.")
st.table(pd.DataFrame([
    ("ID", "identifier", "Participant ID (dropped before analysis)"),
    ("Age", "integer", "Age in years"),
    ("Gender", "categorical", "Male or Female"),
    ("Bedtime / Wakeup time", "timestamp", "Time the participant went to bed / woke up"),
    ("Sleep duration", "numeric", "Sleep duration in hours (the Kaggle description calls it time slept; in this data it equals Wakeup time minus Bedtime in all 452 rows)"),
    ("Sleep efficiency", "numeric", "Proportion of time in bed spent asleep (label)"),
    ("REM / Deep / Light sleep percentage", "integer", "Share of sleep spent in each stage (always sums to 100)"),
    ("Awakenings", "count", "Number of awakenings"),
    ("Caffeine consumption", "numeric", "Caffeine in the 24 hours before bedtime, in mg"),
    ("Alcohol consumption", "numeric", "Alcohol in the 24 hours before bedtime, in oz"),
    ("Smoking status", "categorical", "Yes or No"),
    ("Exercise frequency", "count", "Exercise sessions per week"),
], columns=["Column", "Type", "Description"]), hide_index=True)
st.markdown("**First 5 rows of the raw data (transposed)**")
st.table(raw.head(5).round(3).T.astype(str))

# ---------- 2. Cleaning and preprocessing ----------
st.header("2. Data cleaning and preprocessing")
st.subheader("2.1 Missing values")
st.dataframe(R["missing"], width="stretch")
figure("fig1_missing.png", "Figure 1. Missing values by column.",
       f"Four columns have missing values, at most {R['missing']['percent'].max()}% each, but {n_missing_rows} rows "
       f"({100 * n_missing_rows / len(raw):.1f}%) have at least one gap. All gaps are in lifestyle or count variables; "
       "every sleep measurement and the label are complete.")
st.markdown(
    "**Decision: median imputation inside the modeling pipeline, not row deletion.** "
    f"Dropping every incomplete row would discard {n_missing_rows} of {len(raw)} participants (a large share of a small dataset), and "
    "there is no way to tell whether a blank caffeine or alcohol cell means *none* or *not recorded*. The median is learned from the "
    "training folds only, so no information leaks from the test set. For descriptive statistics and hypothesis tests, each analysis "
    "uses every row that has values for the variables involved, and the sample size is reported with each result.")
st.markdown("**Sensitivity check:** model error (repeated 5-fold CV RMSE, primary features, default hyperparameters) under each choice.")
st.dataframe(R["sensitivity"].round(4), hide_index=True, width="stretch")
st.markdown(
    f"**Interpretation.** Imputing versus using only complete cases changes RMSE by about 0.001 for both models "
    f"(linear {sens.loc['Median-imputed, all rows', 'Linear Regression']:.4f} vs {sens.loc['Complete cases only', 'Linear Regression']:.4f}), "
    "and the two runs use different rows, so a difference this small is not meaningful. The imputation choice does not drive the "
    "conclusions, and imputing keeps all participants.")

st.subheader("2.2 Feature preparation")
st.markdown(
    f"- **Duplicates:** {int(raw.duplicated().sum())} duplicate rows and {int(raw['ID'].duplicated().sum())} duplicate IDs.\n"
    "- **Bedtime hour:** Bedtime timestamps were converted to an hour of the day, with after-midnight times continuing past 24 "
    "(1:00 am = 25), so late bedtimes are not split across the 0/24 boundary.\n"
    "- **Encoding:** Gender and Smoking status became 0/1 columns (`Male`, `Smoker`).\n"
    "- **Dropped:** `ID` (identifier). **Wake-up time** is left out of the models because, together with bedtime, it fixes the time in bed "
    "(in this data, Sleep duration equals Wakeup time minus Bedtime for every row), which is part of the efficiency calculation. **Light sleep %** is left out of the secondary model because REM + Deep + Light = 100 "
    "for every participant, which would make the predictors perfectly collinear.\n"
    "- **Two feature sets:** the **primary** set uses only lifestyle, demographic and timing variables. The **secondary** set adds "
    "same-night measurements (Sleep duration, REM %, Deep %, Awakenings), which are measured on the same night as the outcome and so "
    "risk circular prediction. They are reported separately to show how much they add.")

st.subheader("2.3 Outliers and anomalies")
st.dataframe(R["outliers"].round(2), width="stretch")
figure("fig3_outliers.png", "Figure 2. Boxplots of the numeric variables (flagged points in orange).",
       "Only two variables have points beyond the 1.5 x IQR whiskers: caffeine (four participants at 200 mg, where most are at 100 mg or "
       "less) and sleep duration (extreme but plausible values of 5 and 10 hours). The other variables are bounded counts "
       "(awakenings 0-4, alcohol 0-5, exercise 0-5) with no flagged points.")
st.markdown(
    "**Decision: keep all rows.** The flagged values are plausible measurements, not data-entry errors, and removing the flagged rows does "
    f"not improve model error (see the sensitivity table above). {n_young} participants are under 18 (youngest: {int(df['Age'].min())}); "
    f"they are not statistical outliers on age, but their sleep efficiency is much lower than the adults' (mean {g['Age group']['mean'].iloc[0]:.3f}), "
    "so they are kept and discussed as a small-sample caveat.")

# ---------- 3. EDA ----------
st.header("3. Exploratory data analysis")
st.subheader("3.1 Descriptive statistics")
st.dataframe(df[["Age", "Sleep duration", TARGET, "Awakenings", "Caffeine consumption", "Alcohol consumption",
                 "Exercise frequency", "Bedtime hour"]].describe().T.round(3), width="stretch")
st.subheader("3.2 Group-by summaries of sleep efficiency")
cols = st.columns(2)
for i, (name, table) in enumerate(g.items()):
    cols[i % 2].markdown(f"**By {name}**")
    cols[i % 2].table(table.round(3).rename(index=lambda v: int(v) if isinstance(v, float) and v.is_integer() else v))
st.markdown(
    f"**Interpretation.** Mean efficiency is {g['Smoking status'].loc['Yes', 'mean']:.3f} for smokers and {g['Smoking status'].loc['No', 'mean']:.3f} for non-smokers, "
    f"and {g['Gender'].loc['Female', 'mean']:.3f} vs {g['Gender'].loc['Male', 'mean']:.3f} for women and men (almost no gender difference). "
    f"It climbs with exercise, from {g['Exercise frequency']['mean'].iloc[0]:.3f} at 0 sessions per week to {g['Exercise frequency']['mean'].iloc[4]:.3f} at 4, "
    f"and drops with alcohol, from {g['Alcohol (oz)']['mean'].iloc[0]:.3f} (none) to {g['Alcohol (oz)']['mean'].iloc[2]:.3f} (3-5 oz). "
    f"The under-18 group (n = {int(g['Age group']['count'].iloc[0])}) has the lowest mean, {g['Age group']['mean'].iloc[0]:.3f}. "
    "The 75+ mg caffeine group looks higher but has only 30 participants and its difference is not significant (section 4).")
st.subheader("3.3 Visualizations")
figure("fig2_target.png", "Figure 3. Distribution of the label.",
       f"Sleep efficiency is left-skewed: the median is {df[TARGET].median():.2f}, half of participants fall between {q1:.2f} and {q3:.2f}, "
       "and a long tail reaches down to 0.50. It is not normally distributed, which is why the analysis adds non-parametric checks and "
       "tree-based models.")
figure("fig4_groups.png", "Figure 4. Sleep efficiency by smoking status, exercise frequency and alcohol consumption.",
       f"Smokers have a lower median ({g['Smoking status'].loc['Yes', 'median']:.2f} vs {g['Smoking status'].loc['No', 'median']:.2f}) and a much wider spread. "
       f"The median rises from {g['Exercise frequency']['median'].iloc[0]:.2f} with no exercise to {g['Exercise frequency']['median'].iloc[4]:.2f} at four sessions "
       "(the five-session group has only 8 people). Alcohol shows the clearest separation: the median is "
       f"{g['Alcohol (oz)']['median'].iloc[0]:.2f} with none, {g['Alcohol (oz)']['median'].iloc[1]:.2f} at 1-2 oz and {g['Alcohol (oz)']['median'].iloc[2]:.2f} at 3-5 oz.")
figure("fig5_scatter.png", "Figure 5. Sleep efficiency against caffeine, alcohol, age and bedtime hour (points jittered; linear trend in orange).",
       "Alcohol has a clear downward trend, and later bedtimes are slightly lower. The caffeine slope is slightly positive but rests on a few "
       "200 mg points and is weak. Age shows a gentle rise, but the youngest participants (under 20) sit at low efficiency, a "
       "non-linear pattern that a straight line understates and that tree-based models can capture.")
figure("fig6_corr.png", "Figure 6. Spearman correlation matrix (lower triangle).",
       f"The strongest links with the label are same-night measures: awakenings (rho = {rho['Awakenings']:.2f}), light sleep % ({rho['Light sleep percentage']:.2f}) and deep sleep % "
       f"(+{rho['Deep sleep percentage']:.2f}). Among lifestyle variables, alcohol is strongest ({rho['Alcohol consumption']:.2f}), then exercise (+{rho['Exercise frequency']:.2f}) and bedtime "
       f"({rho['Bedtime hour']:.2f}); caffeine ({rho['Caffeine consumption']:.2f}) and age ({rho['Age']:.2f}) are near zero. Deep and light sleep percentages are almost mirror images "
       "(rho = -0.88), which confirms they cannot both enter a linear model. Later bedtime goes with less exercise (rho = -0.30), so part of the bedtime "
       "association may really be an exercise association.")

# ---------- 4. Statistical analysis ----------
st.header("4. Statistical analysis and hypothesis testing")
st.subheader("4.1 Smokers vs non-smokers: Welch's two-sample t-test")
st.markdown(
    "- **H0:** mean sleep efficiency is the same for smokers and non-smokers. **H1:** the means differ.\n"
    "- **Why this test:** the label is continuous and the two groups are independent. Welch's version does not assume equal variances, which matters "
    "because smokers' efficiency is far more spread out. Because the label is skewed, a Mann-Whitney U test is reported as a robustness check.")
st.dataframe(pd.DataFrame({"group": ["Smoker", "Non-smoker"], "n": [w["n_smoker"], w["n_non"]],
                           "mean efficiency": [w["mean_smoker"], w["mean_non"]]}).round(3), hide_index=True, width="stretch")
st.markdown(
    f"**Result:** t({w['df']:.1f}) = {w['t']:.2f}, p {pfmt(w['p'])}; difference in means (smoker - non-smoker) = {w['mean_smoker'] - w['mean_non']:.3f}, 95% CI "
    f"[{w['ci'][0]:.3f}, {w['ci'][1]:.3f}]; Cohen's d = {w['d']:.2f}; Mann-Whitney p {pfmt(w['mw_p'])}.\n\n"
    "**Interpretation.** We reject H0. Smokers sleep less efficiently, by about 0.08 on average, a medium-sized effect, and the non-parametric test agrees. "
    "This is an association: smokers may also differ in age, alcohol use or exercise, which the models in section 5 account for jointly.")

st.subheader("4.2 Exercise frequency: one-way ANOVA")
st.markdown(
    "- **H0:** mean sleep efficiency is equal across all exercise-frequency levels (0-5 sessions per week). **H1:** at least one level differs.\n"
    "- **Why this test:** one continuous outcome compared across more than two independent groups. Assumptions are checked below; because they are "
    "violated, Kruskal-Wallis is reported as the robust confirmation.")
st.markdown(
    f"**Result (n = {a['n']}, 6 levels):** F(5, {a['n'] - a['k']}) = {a['F']:.2f}, p {pfmt(a['p'])}; eta² = {a['eta2']:.3f}. "
    f"Levene's test for equal variances p {pfmt(a['levene_p'])} and Shapiro-Wilk on residuals p {pfmt(a['shapiro_p'])}, so both assumptions are violated. "
    f"Kruskal-Wallis p {pfmt(a['kruskal_p'])}. Tukey post-hoc comparisons with p < 0.05:")
st.table(fmt_p(a["tukey"].rename(columns={"pair": "exercise levels", "mean_diff": "mean difference", "p": "adjusted p"})).style.hide(axis="index").format(precision=4))
st.markdown(
    "**Interpretation.** We reject H0, and the rank-based test agrees, so the conclusion does not rest on the violated assumptions. Exercise explains about "
    f"{100 * a['eta2']:.0f}% of the variance in efficiency. The significant pairs show that people who never exercise sleep less efficiently than people who exercise "
    f"2-4 times a week, and the four-session group is also higher than the one- and three-session groups. The other {15 - len(a['tukey'])} of the 15 pairs are not significant, "
    "so the data do not show a clean step at every level, and the five-session group (n = 8) is too small to say much.")

st.subheader("4.3 Caffeine, alcohol and age: correlation analysis")
c = T["corr"]
st.markdown(
    "- **H0 (for each variable):** the population correlation with sleep efficiency is 0. **H1:** it is not 0.\n"
    "- **Why these tests:** Pearson measures linear association; Spearman measures monotonic association and tolerates the skewed label and the discrete "
    "alcohol and caffeine values. p-values are Holm-adjusted across the three variables to control the chance of false positives.")
st.table(fmt_p(c.rename(columns={"pearson_r": "Pearson r", "pearson_p": "Pearson p", "spearman_rho": "Spearman rho", "spearman_p": "Spearman p",
                                 "pearson_p_holm": "Pearson p (Holm)", "spearman_p_holm": "Spearman p (Holm)"})).round(4).style.hide(axis="index").format(precision=4))
st.markdown(
    f"**Interpretation.** Alcohol has a clear negative association with sleep efficiency (Spearman rho = {c.loc[1, 'spearman_rho']:.2f}, adjusted p {pfmt(c.loc[1, 'spearman_p_holm'])}); we reject H0. "
    f"For caffeine (adjusted p = {c.loc[0, 'spearman_p_holm']:.2f}) and age (adjusted p = {c.loc[2, 'spearman_p_holm']:.2f}) we fail to reject H0: no reliable linear or monotonic association in this sample. "
    "For age this does not mean age is irrelevant: the pattern is non-linear, with low efficiency among the youngest participants, which a correlation coefficient cannot capture. "
    "These tests look at one variable at a time, so section 4.4 repeats the question with a regression that holds the other variables fixed.")

st.subheader("4.4 Multiple linear regression (all lifestyle features together)")
rg = T["regression"]
rt = rg["table"].set_index("predictor")
sig = rt[rt["p (FDR)"] < 0.05].index.tolist()
st.markdown(
    "- **H0 (for each predictor):** its coefficient is 0 once the other six predictors are held fixed. **H1:** it is not 0.\n"
    "- **Why this test:** the correlations above test one variable at a time, so they can be distorted by the others (for example, smokers also differ in "
    "alcohol use and exercise). Ordinary least squares adjusts for all seven predictors at once. Because the label is skewed and the residuals are not normal, "
    "heteroscedasticity-robust (HC3) standard errors are used, a Huber robust regression is shown as a check, and p-values are adjusted across the seven "
    "coefficients with the Benjamini-Hochberg false discovery rate (FDR). Only participants with all seven predictors are used, "
    f"so n = {rg['n']}, not 452.")
st.table(fmt_p(rg["table"].rename(columns={"coef": "coefficient"})).round(4), hide_index=True)
st.markdown(
    f"**Result:** R² = {rg['r2']:.2f} (adjusted {rg['adj_r2']:.2f}). Shapiro-Wilk on the residuals p {pfmt(rg['shapiro_p'])}, so residual normality is violated, which is why robust "
    f"standard errors are reported. The largest variance inflation factor is {rt['VIF'].max():.2f}, so multicollinearity is not a problem. "
    f"Predictors significant after FDR adjustment (q < 0.05): {', '.join(sig)}.\n\n"
    f"**Interpretation.** Holding the other variables fixed, each extra ounce of alcohol is associated with {abs(rt.loc['Alcohol consumption', 'coef']):.3f} lower sleep efficiency "
    f"(standardized beta {rt.loc['Alcohol consumption', 'standardized beta']:.2f}), smoking with {abs(rt.loc['Smoker', 'coef']):.3f} lower, and each extra weekly exercise "
    f"session with {rt.loc['Exercise frequency', 'coef']:.3f} higher; we reject H0 for all three. Age also has a small positive coefficient "
    f"({rt.loc['Age', 'coef']:.4f} per year, FDR p = {rt.loc['Age', 'p (FDR)']:.3f}), even though its correlation in 4.3 was not significant: once smoking, alcohol and exercise are "
    f"accounted for, older participants sleep slightly more efficiently. Caffeine (FDR p = {rt.loc['Caffeine consumption', 'p (FDR)']:.2f}), bedtime hour "
    f"(FDR p = {rt.loc['Bedtime hour', 'p (FDR)']:.2f}) and gender (FDR p = {rt.loc['Male', 'p (FDR)']:.2f}) are not significant, so we fail to reject H0 for them. "
    "The Huber regression gives very similar effects, so the conclusions do not depend on outliers. A straight-line model cannot capture the low efficiency of the "
    f"youngest participants (only {n_young} are under 18), and only {100 * rg['r2']:.0f}% of the variance is explained, so these are associations within this sample, not causal effects.")

# ---------- 5. Machine learning ----------
st.header("5. Machine learning and model evaluation")
st.markdown(
    f"**Setup.** Regression on `Sleep efficiency`. The data are split 80/20 (training n = {len(R['train'])}, test n = {len(R['test'])}, seed {A.SEED}). "
    "Median imputation and scaling are part of each scikit-learn pipeline, so they are fitted on training data only. The **baseline** is Linear Regression "
    "(with Ridge as a check on multicollinearity). The **advanced** models are Random Forest and Gradient Boosting (scikit-learn's implementation, used instead of "
    "XGBoost/LightGBM to keep the install light), each tuned with a small 5-fold grid search on the training set. Every model is scored with repeated 5-fold cross-validation "
    "(3 repeats) on the training set and once on the held-out test set. Metrics: RMSE, MAE and R². The best model in each feature set is chosen by CV RMSE, never by test results.")
st.dataframe(R["models"].round(3), hide_index=True, width="stretch")
figure("fig7_models.png", "Figure 7. Model error (RMSE, lower is better) by model and feature set.",
       f"With lifestyle features only, Random Forest and Gradient Boosting beat the linear baseline: test RMSE falls from {lin_p['Test RMSE']:.3f} to {adv_p['Test RMSE']:.3f} "
       f"({100 * (1 - adv_p['Test RMSE'] / lin_p['Test RMSE']):.0f}% lower) and test R² rises from {lin_p['Test R2']:.2f} to {bp['Test R2']:.2f}. The same ordering appears in cross-validation "
       f"(RMSE {lin_p['CV RMSE']:.3f} vs {bp['CV RMSE']:.3f}), though that gap is only about {(lin_p['CV RMSE'] - bp['CV RMSE']) / bp['CV RMSE sd']:.1f} times the fold-to-fold standard deviation ({bp['CV RMSE sd']:.3f}). Ridge is no better "
       f"than plain linear regression, so multicollinearity is not a problem. Random Forest and Gradient Boosting are nearly tied ({best[P]} wins on CV RMSE by a hair). "
       f"Adding same-night measures roughly halves the error (linear {lin_s['Test RMSE']:.3f}, {best[S]} {bs['Test RMSE']:.3f}). "
       f"The test set has only {len(R['test'])} participants, so test numbers are noisy; the cross-validation figures are the more stable comparison.")
figure("fig8_pred_actual.png", "Figure 8. Predicted vs actual sleep efficiency on the test set (dashed line = perfect prediction).",
       "The lifestyle-only model compresses its predictions into a narrow band (roughly 0.58-0.89): it overpredicts several participants whose true efficiency is "
       "0.50-0.65 and cannot reach the highest values. The model with same-night measures follows the diagonal closely across the whole range.")
figure("fig9_residuals.png", "Figure 9. Residuals (actual minus predicted) against predicted values.",
       "Lifestyle-only residuals are wide (roughly -0.28 to +0.20). The model overpredicts at the low end (negative residuals) and underpredicts many high-efficiency "
       "participants, which matches Figure 8: the lifestyle variables simply do not contain enough information. Residuals of the model with same-night measures are much "
       "tighter (mostly within ±0.1) with a few large misses.")
figure("fig10_importance.png", "Figure 10. Permutation importance on the test set (drop in R² when a feature is shuffled; bars show ±1 sd).",
       "In the lifestyle model, alcohol, smoking, age and exercise carry nearly all the importance, while caffeine, bedtime hour and gender are close to zero. This agrees "
       "with the tests in section 4. In the model with same-night measures, deep sleep percentage dominates (a drop above 1 means predictions become worse than simply "
       "predicting the average), followed by awakenings; lifestyle variables matter little once these are known.")
figure("fig11_pdp.png", "Figure 11. Partial dependence of predicted sleep efficiency for the three most important lifestyle features.",
       "Holding the other features fixed, predicted efficiency falls from about 0.82 with no alcohol to about 0.72 at 2 oz or more, then flattens. Smokers are predicted about "
       "0.06 lower. Predicted efficiency is lowest (about 0.69) for the youngest participants and about 0.79 from the early twenties on; that rise rests on only "
       f"{n_young} participants under 18, so it should be treated cautiously.")
st.markdown(
    f"**Circular prediction.** Same-night measures lift test R² from {bp['Test R2']:.2f} to {bs['Test R2']:.2f}, but almost all of that comes from deep sleep percentage and awakenings. "
    "More deep sleep and fewer awakenings *are* what efficient sleep looks like, so predicting efficiency from them is close to restating the outcome. "
    "The primary, lifestyle-only model is therefore the one that answers the research question, and its modest accuracy is the honest answer to \"how well do habits "
    "predict sleep efficiency?\".")

# ---------- 6. AI-assisted decisions ----------
st.header("6. AI-assisted interpretation and decisions")
st.markdown(
    "The major data-preparation and analysis decisions in sections 2 to 5 are put to an LLM through **LangChain** (prompt template, chat model, output parser) using the "
    "provider and model chosen in the sidebar. Every prompt below is built from this analysis's real numbers and can be edited. After the model answers, I "
    "record whether I **accepted, modified or rejected** its recommendation and why. Each saved entry (exact prompt, response, decision and "
    "justification) is written to `report/ai_log.json` and appears in the log at the end of this section.")

PROMPTS = {
    "Missing values": (
        f"I am analysing the Kaggle Sleep Efficiency dataset ({len(raw)} participants). The label is Sleep efficiency (a continuous proportion, 0.50-0.99). "
        f"Four columns have missing values: " + ", ".join(f"{k} ({v} missing)" for k, v in R["missing"]["missing"].items()) +
        f". {n_missing_rows} rows ({100 * n_missing_rows / len(raw):.1f}%) have at least one gap. Caffeine and alcohol are intake in the 24 hours before bedtime, exercise is sessions per week, and awakenings is a count. "
        "I will fit linear regression, random forest and gradient boosting and compare them with repeated 5-fold cross-validation.\n\n"
        "Options: (a) drop incomplete rows, (b) median imputation inside the CV pipeline, (c) imputation plus a missing-indicator column, (d) KNN or iterative imputation.\n"
        "Recommend one option and justify it. Name its main risk and tell me how to check that my conclusions do not depend on this choice. Answer in under 200 words."),
    "Outliers": (
        "In the Sleep Efficiency dataset (452 participants), the IQR rule flags 4 caffeine values at 200 mg (most participants report 0-100 mg) and 16 sleep-duration values "
        "(5 and 10 hours). No variable has |z| > 3 except caffeine. There are also 9 participants under 18 (youngest: 9), whose sleep efficiency is much lower than adults'. "
        "These look plausible rather than like data-entry errors.\n\n"
        "Should I keep, cap or remove them before modeling and hypothesis testing? Give a recommendation for each group (caffeine, sleep duration, under-18s), "
        "explain the risk of each choice, and suggest one sensitivity check. Answer in under 200 words."),
    "Statistical tests": (
        "I want to test three questions on sleep efficiency (continuous, left-skewed, bounded 0.50-0.99): (1) smokers (n=154) vs non-smokers (n=298); "
        f"(2) efficiency across exercise frequency 0-5 sessions per week (n={a['n']}; group sizes range from 8 to 130); "
        "(3) association of efficiency with caffeine, alcohol and age (alcohol and caffeine take only a few discrete values).\n\n"
        "For each question recommend a primary test and a robust alternative, list the assumptions I should check and how, say whether I need a multiple-comparison "
        "correction and which one, and name the effect size to report. Answer in under 250 words."),
    "Features and circular prediction": (
        "I am predicting Sleep efficiency (time asleep / time in bed). Candidate features: Age, Gender, Smoker, Caffeine, Alcohol, Exercise frequency, Bedtime hour (all 'lifestyle' "
        "variables), and same-night measurements: Sleep duration, REM %, Deep %, Light %, Awakenings, plus Wake-up time. REM + Deep + Light = 100 for every row.\n\n"
        "Is it valid to use the same-night measurements to predict efficiency? How should I treat Wake-up time and the three stage percentages? Propose feature sets and "
        "say how I should report results so the research question (do lifestyle factors predict sleep efficiency?) is answered honestly. Answer in under 250 words."),
    "Interpreting the results": (
        f"Results for predicting Sleep efficiency from lifestyle features only (test n={len(R['test'])}, repeated 5-fold CV on training data): Linear Regression CV RMSE {lin_p['CV RMSE']:.3f}, "
        f"test R² {lin_p['Test R2']:.2f}; {best[P]} CV RMSE {bp['CV RMSE']:.3f} (sd {bp['CV RMSE sd']:.3f} across folds), test R² {bp['Test R2']:.2f}. "
        "Permutation importance ranks alcohol, smoking, age and exercise highest; caffeine, bedtime and gender are about zero. "
        f"Welch t-test (smokers vs non-smokers): d = {w['d']:.2f}, p {pfmt(w['p'])}. Spearman correlation of alcohol with efficiency: {rho['Alcohol consumption']:.2f}.\n\n"
        "Interpret these results for a non-technical reader. Say what the evidence supports and what it does not (association vs causation, small test set, "
        "limited documentation of how the data were collected), and flag any claim you think I might over-state. Answer in under 250 words."),
}

stage = st.selectbox("Decision point", list(PROMPTS))
prompt = st.text_area("Prompt (editable)", PROMPTS[stage], height=260, key=f"prompt_{stage}")
if st.button("Ask the AI assistant", key=f"ask_{stage}"):
    if not api_key:
        st.error(f"Add an API key in the sidebar (or set {llm.KEY_ENV[provider]}).")
    else:
        try:
            with st.spinner("Waiting for the model..."):
                reply = llm.ask(provider, model, api_key, prompt)
            st.session_state[f"resp_{stage}"] = dict(text=reply, provider=provider, model=model, prompt=prompt)
        except Exception as e:
            st.error(f"The API call failed: {e}")
resp = st.session_state.get(f"resp_{stage}")
if resp:
    st.markdown(f"**AI response** ({resp['provider']}, {resp['model']})")
    st.markdown(resp["text"])
    decision = st.radio("My decision", ["Accepted", "Modified", "Rejected"], horizontal=True, key=f"dec_{stage}")
    why = st.text_area("My critical evaluation: what was useful, what was wrong or missing, and what I actually did", key=f"why_{stage}")
    if st.button("Save to AI log", key=f"save_{stage}"):
        if not why.strip():
            st.warning("Write your evaluation before saving.")
        else:
            st.session_state.log.append(dict(time=datetime.now().isoformat(timespec="seconds"), stage=stage, provider=resp["provider"],
                                             model=resp["model"], prompt=resp["prompt"], response=resp["text"], decision=decision, justification=why))
            LOG.parent.mkdir(exist_ok=True)
            LOG.write_text(json.dumps(st.session_state.log, indent=2))
            st.success("Saved.")

st.subheader("AI interaction log")
if not st.session_state.log:
    st.caption("No interactions saved yet.")
for e in st.session_state.log:
    with st.expander(f"{e['stage']}: {e['decision']} ({e['time']}, {e['provider']} {e['model']})", expanded=True):
        st.markdown("**Prompt**\n\n> " + e["prompt"].replace("\n", "\n> "))
        st.markdown("**AI response**\n\n" + e["response"])
        st.markdown(f"**Decision: {e['decision']}.** {e['justification']}")

# ---------- 7. Conclusions ----------
st.header("7. Conclusions and limitations")
st.markdown(
    f"- **Answer to the research question.** Alcohol, smoking and exercise are the lifestyle factors most clearly associated with sleep efficiency; younger age (under about 20) is "
    "also associated with lower efficiency. Caffeine, gender and bedtime hour add little once these are known.\n"
    f"- **Predictive accuracy.** Lifestyle variables alone explain roughly {100 * bp['CV R2']:.0f}-{100 * bp['Test R2']:.0f}% of the variance with the best non-linear model "
    f"(linear baseline: {100 * lin_p['CV R2']:.0f}-{100 * lin_p['Test R2']:.0f}%), so habits help but leave most of the variation unexplained.\n"
    "- **Circular predictors.** Same-night measures make prediction much easier (R² near 0.87) only because they are components of the outcome.\n"
    "- **Limitations.** Only 452 participants (91 in the test set); observational data, so associations are not causal; caffeine and alcohol cover only the 24 hours before bedtime "
    "on one night, so they reflect that night's intake rather than habits; few participants under 18 or exercising five times a week; the dataset description does not say how "
    "subjects were recruited or whether the records are real or simulated; Sleep duration equals the gap between bedtime and wake-up in every row, so it measures time in bed rather than time actually asleep; "
    "imputation involves judgment (though the sensitivity check shows little effect).\n"
    "- **Next steps.** Repeat the analysis on a larger dataset with repeated nights per person, and test interactions such as alcohol x smoking.")
st.caption(f"Data: [Kaggle Sleep Efficiency]({KAGGLE}). Code and reproduction steps: {REPO_URL}")
