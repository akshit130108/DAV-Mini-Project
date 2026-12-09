# DAV-Mini-Project

# Netflix Content Library Evolution — Findings Report

**Data:** Netflix titles snapshot (Kaggle/Flixable), 6,231 unique titles after de-duplication — 4,263 movies (68%) and 1,968 TV shows (32%) available as of January 2020.
**Method:** cleaning (dates, multi-valued country/genre fields, rating groups, durations) → exploratory analysis by year added, genre, country, rating and duration → statistical check where useful. Full code: `notebooks/netflix_content_evolution.ipynb`.

> **Read this first — the data is a snapshot, not a history.** It lists what was on Netflix in Jan 2020, not everything ever added. Titles that were removed are missing, so early "year added" cohorts are tiny (25 titles in 2014, 90 in 2015). All share/trend comparisons therefore start in **2016** (456 titles). Findings are descriptive, not causal.

## Headline findings

| # | Question | Finding |
|---|----------|---------|
| 1 | Growth | Titles added per year jumped from **456 (2016) → 1,299 → 1,782 → 2,347 (2019)** — 5× in three years. Growth slowed from +185% (2017) to ~+32–37% (2018–19). |
| 2 | Movies vs TV | The library is movie-heavy, and the TV share is **not a steady climb**: 42% (2016) → 28% (2018, low) → 34% (2019). |
| 3 | Freshness | Median release year is **2016**; 68% of the catalog was released 2015 or later, only 6% before 2000. The share of titles added within a year of release fell from **65% (2016) to 53% (2019)** — i.e. more back-catalog licensing as the library scaled. |
| 4 | Genres | "International" (2,925 tags), Dramas (2,219) and Comedies (1,549) dominate. 2018–19 vs 2016–17: **Dramas +6.1 pp, Action & Adventure +4.3, Comedies +4.2, Horror +2.4**; **Documentaries −7.8 pp, Stand-Up −2.6, Kids & Family −1.8**. |
| 5 | Countries | US 2,610 titles, then India (837), UK (602), Canada (318), France (271), Japan (230), Spain (178), South Korea (162). About half of recent additions have no US involvement (52% in 2019; peaked ~60% in 2017–18). **India's additions grew 2.8× (2018–19 vs 2016–17)**, faster than the US (2.4×). |
| 6 | Ratings | Mature content dominates: TV-MA + TV-14 = **60%** of titles. Adult-rated share of additions rose **27% (2016) → 43% (2019)** while kids-rated fell **16% → 9%**. Movies skew adult (44%) more than TV (35%); TV carries more kids content (17% vs 6%). |
| 7 | Duration | Median movie is **98 min**; median runtime of added movies rose 90 → 100 min (2016→2019; Spearman ρ = 0.12, p < 0.001 — significant but a weak effect). Stand-up is shortest (65 min), Dramas/Music longest (109). **67% of TV shows have just one season**; only 17.5% reach 3+. |
| 8 | Seasonality | December is the busiest month for additions, February the quietest (2016–19). |

## Interpretation

* **Scale over "TV-ification".** In this data Netflix's growth is volume-led and movie-heavy; the often-assumed march toward TV is not visible after 2016.
* **A catalog that is both new and deep.** Most titles are recent, but the freshness share erodes as Netflix licenses more library content to fill out regional and genre coverage.
* **Genre mix is consolidating around scripted fiction.** Dramas, comedies and action grow their share while documentaries and stand-up shrink *in share* (they still grow in absolute terms).
* **Internationalisation happened early.** The non-US share was already ~50% in 2016 and has been broadly stable since; the story after 2016 is *which* countries (among the top 10, India grew fastest, then the US, UK and Germany) rather than a steady US decline.
* **Maturing audience mix.** Kids content is a shrinking slice of additions, and adult-rated share grew sharply. *Caveat:* part of the adult-share rise comes from the "not rated" bucket shrinking (14% in 2016 → ~1% in 2019), so ratings coverage improved over time.
* **Longer movies, one-and-done shows.** Runtime creep is modest and partly a genre-mix effect (fewer short stand-up/documentary titles); the dominance of 1-season shows reflects Netflix's many limited series, international shows, and recent launches that haven't had time to renew.

## Limitations & next steps
* Snapshot/survivorship bias; no viewership, no per-country availability, no removal dates.
* Genre and country tags are multi-label (a title counts once per tag), and 7.6% of titles have no country.
* Some of the shifts (e.g. genre or runtime) could be artifacts of changing licensing mix — not a deliberate strategy.
* **Extensions:** join IMDb ratings; text-mine descriptions with TF-IDF/topic models; cluster titles; forecast additions; compare to later versions of the dataset to measure catalog churn.
