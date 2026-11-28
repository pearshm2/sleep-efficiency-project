# Lifestyle Factors and Sleep Efficiency

An AI-assisted data science project for CSC 405/605/705 Data Science (Fall 2026), presented as an interactive Streamlit report.

## Project objective

Which lifestyle and behavioral factors (caffeine and alcohol consumption, exercise frequency, smoking status, age, gender and bedtime) are associated with **sleep efficiency**, and how accurately can sleep efficiency be predicted from them?

Sleep efficiency is the proportion of time in bed that a person actually spends asleep. Because sleep duration, sleep-stage percentages and awakenings are measured on the same night as the outcome, they are analysed separately from the lifestyle variables to avoid circular prediction.

## Dataset

- **Name:** Sleep Efficiency Dataset (Kaggle, published by Equilibriumm)
- **Source:** https://www.kaggle.com/datasets/equilibriumm/sleep-efficiency
- **Size:** 452 rows, 15 columns; label: `Sleep efficiency`
- **File in this repo:** `data/Sleep_Efficiency.csv`

## What the report covers

1. Dataset overview
2. Data cleaning and preprocessing (missing values, outliers, feature preparation, sensitivity checks)
3. Exploratory data analysis (descriptive statistics, group-by summaries, figures)
4. Statistical analysis (Welch t-test, one-way ANOVA with Kruskal-Wallis and Tukey, Pearson/Spearman correlations with Holm correction)
5. Machine learning and evaluation (Linear Regression baseline and Ridge; Random Forest and Gradient Boosting; repeated cross-validation and a held-out test set; permutation importance and partial dependence)
6. AI-assisted decisions through LangChain and an LLM API, with a saved log of prompts, responses and decisions
7. Conclusions and limitations

## Project structure

```
data/          # dataset (Sleep_Efficiency.csv)
src/app.py     # Streamlit report
src/analysis.py# cleaning, statistics, models and figures
src/llm.py     # LangChain wrapper for OpenAI / Google Gemini
figures/       # generated figures (PNG)
report/        # AI interaction log (ai_log.json) and exported PDF report
```

## How to run

1. Create an environment and install the requirements (Python 3.10 or newer):

   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Provide an LLM API key for the AI assistant section. Either set an environment variable before starting the app
   (`OPENAI_API_KEY` for OpenAI or `GOOGLE_API_KEY` for Google Gemini), or paste the key into the app's sidebar. Keys are never stored in the repository.

3. Start the report:

   ```bash
   streamlit run src/app.py
   ```

   The first load runs the whole analysis (about a minute) and is cached afterwards. Model names in the sidebar can be edited if your provider has renamed them.

4. Optional: regenerate only the figures and print the model table with `python src/analysis.py`.

All random steps use seed 42, so the results are reproducible.

## Exporting the PDF report

With the app open in Chrome and the analysis finished, collapse the sidebar, press Ctrl/Cmd+P, choose **Save as PDF**, turn on **Background graphics**, and save the file in `report/`.
