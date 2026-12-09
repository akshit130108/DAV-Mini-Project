# 🎬 Netflix Content Library Evolution — Mini Project

Analysis of how Netflix's movie & TV catalog has changed across **genres, countries, release years, ratings and duration**.

## Deploying a code-free version
Upload `deploy/index.html` (self-contained, output only). See `deploy/README_DEPLOY.md`.

## Quick start
```bash
pip install -r requirements.txt
./run_all.sh          # rebuilds + executes the notebook, regenerates figures & metrics
```
Or just open `notebooks/netflix_content_evolution.ipynb` (already executed) / `outputs/netflix_content_evolution.html`.

## Structure
```
data/netflix_titles.csv          raw dataset (6,234 rows)
data/netflix_clean.csv           cleaned dataset with engineered features
notebooks/                       executed analysis notebook
src/build_notebook.py            source of the notebook (code lives here)
outputs/figures/                 12 charts (PNG)
outputs/key_metrics.json         every number quoted in the report
outputs/scorecard_2016_2019.csv  year-by-year summary table
deploy/index.html                 code-free, deployable report
source_with_code/netflix_with_code.html  HTML export including code
REPORT.md                        findings & interpretation
```

## Pipeline
1. **Clean:** parse dates, de-duplicate, split multi-valued country/genre fields, harmonise movie/TV genre labels (e.g. *TV Dramas* + *Dramas* → *Dramas*), group ratings into Kids/Family/Teens/Adults/Not rated, extract runtime (min) and seasons.
2. **Analyse:** growth, freshness (release year vs year added), genre mix & shifts, country mix & specialisation, rating mix, duration, seasonality.
3. **Test:** Spearman correlation for runtime vs year added.
4. **Report:** metrics are saved to JSON so the report numbers are reproducible.

## Skills demonstrated
pandas wrangling of multi-valued columns · feature engineering · time-trend analysis · heatmaps / stacked charts (matplotlib, seaborn) · awareness of data bias (small early cohorts → analysis window starts in 2016).

## Data source
Kaggle "Netflix Movies and TV Shows" (Flixable), snapshot Jan 2020.
