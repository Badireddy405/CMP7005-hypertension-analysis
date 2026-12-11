# Hypertension Risk Analytics and Decision-Support Application

CMP7005 Programming for Data Analysis – PRAC1 (st20368075)

Exploratory analysis of 5,000 anonymised primary-care patients to understand what drives hypertension, plus an interactive Streamlit app for GPs and practice nurses.

> The app is an **educational, population-level tool**. It does not diagnose or predict hypertension for individual patients.

## Repository contents

| File | Purpose |
|---|---|
| `st20368075_CMP7005_PRAC1.ipynb` | Full analysis: research questions, data understanding, preprocessing, EDA, conclusion |
| `app.py` | Streamlit dashboard: audience & decisions page, population overview, interactive risk-factor explorer, key findings & priority groups – with dynamic explanations under every chart |
| `hypertension_dataset_5000.csv` | Raw dataset |
| `hypertension_clean.csv` | Output of the notebook's preprocessing pipeline (used by the app) |
| `requirements.txt` | Python dependencies |

## How to run

```bash
pip install -r requirements.txt
jupyter notebook st20368075_CMP7005_PRAC1.ipynb   # run all cells (creates hypertension_clean.csv)
streamlit run app.py
```

## Tested environment

Developed and tested with Python 3.13, pandas 3.0, numpy 2.5, statsmodels 0.15, Streamlit 1.68 and Plotly 7.2.
`requirements.txt` sets each library to the tested version or newer, but below the next major release, so future breaking versions are not installed.

## Key findings

1. Salt is the strongest modifiable factor (prevalence 18% low vs 54% very high; adjusted OR 9.2).
2. Risk factors accumulate: 16% prevalence with no modifiable risk factors vs 62% with three or more (all patients).
3. Men under 40 have about 2.5× the prevalence of women of the same age; the gap narrows significantly with age (age × sex interaction p = 0.013).
4. Hypertension clusters with raised waist, glucose, cholesterol and creatinine.
5. The dataset label uses the US 130/80 threshold; under UK NICE 140/90 prevalence falls from 35% to 12%.
