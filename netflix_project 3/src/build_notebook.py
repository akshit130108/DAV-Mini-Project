"""Builds notebooks/netflix_content_evolution.ipynb (executed afterwards with nbconvert)."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 🎬 Netflix Content Library Evolution
**Mini project — how has Netflix's movie & TV catalog changed across genres, countries, release years, ratings and duration?**

**Dataset:** `netflix_titles.csv` (Kaggle / Flixable snapshot, titles available on Netflix as of Jan 2020, 6,234 titles).

**Questions**
1. How fast did the library grow, and is it shifting from movies to TV shows?
2. Is Netflix adding *new* content or back-catalog? (release year vs. year added)
3. Which genres are rising or falling?
4. How international has the catalog become?
5. Is the catalog getting more mature (ratings)?
6. Are movies getting shorter / shows getting shorter-lived (duration)?

> **Caveat (survivorship bias):** the data is a *snapshot* of what was on Netflix in Jan 2020, not a log of every title ever added. Titles added and later removed are missing, so "year added" trends before ~2014 are thin and 2020 is a single month. Counts are shown for 2014–2019, but all *shares and comparisons* use **2016–2019** (≥450 titles per year); 2014–15 have only 25 and 90 titles.
""")

code("""
import json, re, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, matplotlib.ticker as mtick
import seaborn as sns
from scipy import stats
warnings.filterwarnings('ignore')

RED, DARK, GREY, LIGHT = '#E50914', '#221F1F', '#8C8C8C', '#F5F5F1'
sns.set_theme(style='whitegrid', context='notebook')
plt.rcParams.update({'figure.dpi': 110, 'axes.titleweight': 'bold', 'axes.titlesize': 13,
                     'axes.spines.top': False, 'axes.spines.right': False})
TYPE_PAL = {'Movie': RED, 'TV Show': DARK}
FIG_DIR = '../outputs/figures/'
def save(fig, name):
    fig.savefig(f'{FIG_DIR}{name}.png', bbox_inches='tight', dpi=150)
    plt.show()
KEY = {}   # key metrics collected for the report
""")

md("## 1. Load & clean")
code("""
raw = pd.read_csv('../data/netflix_titles.csv')
print(raw.shape)
display(raw.head(3))
display(raw.isna().mean().round(3).rename('missing share').to_frame().T)
""")

code("""
df = raw.copy()
df = df.drop_duplicates(subset=['title', 'type', 'release_year'])          # 3 duplicate titles

# dates
df['date_added'] = pd.to_datetime(df['date_added'].str.strip(), errors='coerce')
df['year_added']  = df['date_added'].dt.year.astype('Int64')
df['month_added'] = df['date_added'].dt.month.astype('Int64')
df['added_lag']   = (df['year_added'] - df['release_year']).astype('float')                    # age of title when added
df['decade']      = (df['release_year'] // 10 * 10).astype(int)

# countries
df['country'] = df['country'].fillna('Unknown').str.replace(r',\\s*$', '', regex=True)
df['country_list'] = df['country'].apply(lambda s: [c.strip() for c in s.split(',') if c.strip()])
df['primary_country'] = df['country_list'].str[0].fillna('Unknown')
df['is_us'] = df['country_list'].apply(lambda l: 'United States' in l)
df['non_us_only'] = ~df['is_us'] & (df['country'] != 'Unknown')

# ratings -> audience groups
GROUP = {'TV-Y':'Kids','TV-Y7':'Kids','TV-Y7-FV':'Kids','TV-G':'Kids','G':'Kids',
         'TV-PG':'Family','PG':'Family','TV-14':'Teens','PG-13':'Teens',
         'TV-MA':'Adults','R':'Adults','NC-17':'Adults','NR':'Not rated','UR':'Not rated'}
df['rating'] = df['rating'].fillna('NR')
df['rating_group'] = df['rating'].map(GROUP).fillna('Not rated')
GROUP_ORDER = ['Kids','Family','Teens','Adults','Not rated']

# duration
df['duration_num'] = df['duration'].str.extract(r'(\\d+)').astype(float)
df['runtime_min']  = np.where(df['type']=='Movie', df['duration_num'], np.nan)
df['seasons']      = np.where(df['type']=='TV Show', df['duration_num'], np.nan)

# genres: harmonise movie / TV labels so they can be compared
G_MAP = {'Children & Family Movies':'Kids & Family', "Kids' TV":'Kids & Family',
         'Dramas':'Dramas','TV Dramas':'Dramas','Comedies':'Comedies','TV Comedies':'Comedies',
         'Action & Adventure':'Action & Adventure','TV Action & Adventure':'Action & Adventure',
         'Romantic Movies':'Romance','Romantic TV Shows':'Romance',
         'Thrillers':'Thrillers','TV Thrillers':'Thrillers','Horror Movies':'Horror','TV Horror':'Horror',
         'Sci-Fi & Fantasy':'Sci-Fi & Fantasy','TV Sci-Fi & Fantasy':'Sci-Fi & Fantasy',
         'Documentaries':'Documentaries','Docuseries':'Documentaries','Science & Nature TV':'Documentaries',
         'Anime Features':'Anime','Anime Series':'Anime',
         'Stand-Up Comedy':'Stand-Up & Talk','Stand-Up Comedy & Talk Shows':'Stand-Up & Talk',
         'International Movies':'International','International TV Shows':'International',
         'Crime TV Shows':'Crime','TV Mysteries':'Mystery','Reality TV':'Reality',
         'Classic Movies':'Classic & Cult','Cult Movies':'Classic & Cult','Classic & Cult TV':'Classic & Cult',
         'Independent Movies':'Independent','Music & Musicals':'Music & Musicals',
         'Sports Movies':'Sports','LGBTQ Movies':'LGBTQ','Teen TV Shows':'Teen',
         'British TV Shows':'Regional TV','Korean TV Shows':'Regional TV','Spanish-Language TV Shows':'Regional TV',
         'Faith & Spirituality':'Faith & Spirituality','Movies':'Other','TV Shows':'Other'}
df['genre_list'] = df['listed_in'].str.split(', ').apply(lambda l: sorted({G_MAP.get(g.strip(), g.strip()) for g in l}))

gx = df.explode('genre_list').rename(columns={'genre_list':'genre'})        # one row per (title, genre)
cx = df.explode('country_list').rename(columns={'country_list':'ctry'})     # one row per (title, country)
cx = cx[cx['ctry'].notna()]
cx_known = cx[cx.ctry != 'Unknown']

Y0 = 2016                                                                    # first year with a usable sample (>=450 titles)
print('Clean titles:', len(df), '| genres:', gx.genre.nunique(), '| countries:', cx.ctry.nunique())
print(df.year_added.value_counts().sort_index().loc[2008:].to_dict())
""")

md("## 2. Library growth: movies vs TV shows")
code("""
by_year = df[df.year_added.between(2014, 2019)].groupby(['year_added','type']).size().unstack(fill_value=0)
by_year['total'] = by_year.sum(axis=1)
by_year['tv_share'] = by_year['TV Show'] / by_year['total']
by_year['yoy_growth'] = by_year['total'].pct_change()
display(by_year)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
by_year[['Movie','TV Show']].plot(kind='bar', stacked=True, color=[RED, DARK], ax=ax[0], width=.75)
ax[0].set_title('Titles added per year'); ax[0].set_xlabel(''); ax[0].set_ylabel('Titles'); ax[0].tick_params(axis='x', rotation=0)
for i, t in enumerate(by_year['total']): ax[0].text(i, t + 15, f'{t:,}', ha='center', fontsize=9)
ax[1].plot(by_year.index, by_year['tv_share'], marker='o', color=RED, lw=2.5)
ax[1].yaxis.set_major_formatter(mtick.PercentFormatter(1)); ax[1].set_ylim(0, .5)
ax[1].set_title('TV shows as a share of titles added'); ax[1].set_xlabel('')
ax[1].axvspan(2013.7, 2015.5, color=GREY, alpha=.15); ax[1].text(2014.6, .46, 'tiny sample\\n(n=25, 90)', ha='center', fontsize=8, color=GREY)
for x, y in by_year['tv_share'].items(): ax[1].annotate(f'{y:.0%}', (x, y), textcoords='offset points', xytext=(0, 8), ha='center')
fig.tight_layout(); save(fig, '01_growth_by_type')

KEY['titles_total'] = int(len(df)); KEY['movies'] = int((df.type=='Movie').sum()); KEY['tv'] = int((df.type=='TV Show').sum())
KEY['added_2014'] = int(by_year.loc[2014,'total']); KEY['added_2016'] = int(by_year.loc[2016,'total'])
KEY['added_2017'] = int(by_year.loc[2017,'total']); KEY['added_2018'] = int(by_year.loc[2018,'total']); KEY['added_2019'] = int(by_year.loc[2019,'total'])
KEY['tv_share_2016'] = round(float(by_year.loc[2016,'tv_share']),3); KEY['tv_share_2019'] = round(float(by_year.loc[2019,'tv_share']),3)
KEY['tv_share_low_year'] = int(by_year.loc[2016:,'tv_share'].idxmin()); KEY['tv_share_low'] = round(float(by_year.loc[2016:,'tv_share'].min()),3)
""")

md("## 3. Release year: new content or back-catalog?")
code("""
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

dec = df[df.decade >= 1940].groupby(['decade','type']).size().unstack(fill_value=0)
dec.plot(kind='bar', stacked=True, color=[RED, DARK], ax=ax[0], width=.8)
ax[0].set_title('Titles by release decade'); ax[0].set_xlabel(''); ax[0].set_ylabel('Titles'); ax[0].tick_params(axis='x', rotation=45)

lag = df[df.year_added.between(Y0, 2019)].groupby('year_added')['added_lag']
lag_tbl = pd.DataFrame({'median_age': lag.median(), 'share_within_1yr': lag.apply(lambda s: (s <= 1).mean())})
ax[1].plot(lag_tbl.index, lag_tbl['share_within_1yr'], marker='o', color=RED, lw=2.5)
ax[1].yaxis.set_major_formatter(mtick.PercentFormatter(1)); ax[1].set_ylim(0, 1)
ax[1].set_title('Share of additions released ≤1 year earlier'); ax[1].set_xlabel('Year added')

sub = df[(df.year_added.between(Y0, 2019))]
for t, c in TYPE_PAL.items():
    s = sub[sub.type == t].groupby('year_added')['added_lag'].median()
    ax[2].plot(s.index, s.values, marker='o', color=c, lw=2.5, label=t)
ax[2].set_title('Median age of title when added (years)'); ax[2].set_xlabel('Year added'); ax[2].legend()
fig.tight_layout(); save(fig, '02_release_year_freshness')
display(lag_tbl.round(2))

KEY['median_release_year'] = int(df.release_year.median())
KEY['share_released_2015_plus'] = round(float((df.release_year >= 2015).mean()), 3)
KEY['share_pre_2000'] = round(float((df.release_year < 2000).mean()), 3)
KEY['fresh_share_2016'] = round(float(lag_tbl.loc[2016,'share_within_1yr']),3); KEY['fresh_share_2019'] = round(float(lag_tbl.loc[2019,'share_within_1yr']),3)
KEY['median_age_2016'] = float(lag_tbl.loc[2016,'median_age']); KEY['median_age_2019'] = float(lag_tbl.loc[2019,'median_age'])
""")

md("## 4. Genres")
code("""
top = gx.genre.value_counts()
top_g = top.drop(['Other','International']).head(14).index.tolist()

fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), sharex=False)
for a, t in zip(ax, ['Movie', 'TV Show']):
    s = gx[(gx.type == t)].genre.value_counts().drop(['Other'], errors='ignore').head(10)[::-1]
    a.barh(s.index, s.values, color=TYPE_PAL[t]); a.set_title(f'Top genres — {t}s')
    for i, v in enumerate(s.values): a.text(v + 8, i, f'{v:,}', va='center', fontsize=9)
fig.tight_layout(); save(fig, '03_top_genres_by_type')
""")

code("""
g = gx[gx.year_added.between(Y0, 2019) & gx.genre.isin(top_g)]
share = (g.groupby(['genre','year_added']).size().unstack(fill_value=0)
          .div(df[df.year_added.between(Y0, 2019)].groupby('year_added').size(), axis=1))   # share of that year's titles carrying the genre
order = share.mean(axis=1).sort_values(ascending=False).index
fig, ax = plt.subplots(figsize=(9, 6.2))
sns.heatmap(share.loc[order], annot=True, fmt='.0%', cmap='Reds', cbar_kws={'label': 'Share of titles added that year'}, ax=ax, linewidths=.5)
ax.set_title('Genre mix by year added'); ax.set_xlabel('Year added'); ax.set_ylabel('')
save(fig, '04_genre_heatmap')

# rising / falling: 2016-17 vs 2018-19
early, late = share[[2016, 2017]].mean(axis=1), share[[2018, 2019]].mean(axis=1)
shift = ((late - early) * 100).sort_values()
fig, ax = plt.subplots(figsize=(8.5, 5.4))
ax.barh(shift.index, shift.values, color=[RED if v > 0 else GREY for v in shift.values])
ax.axvline(0, color=DARK, lw=1); ax.set_xlabel('Change in share of additions (percentage points)')
ax.set_title('Rising & falling genres: 2018–19 vs 2016–17')
for i, v in enumerate(shift.values): ax.text(v + (.4 if v > 0 else -.4), i, f'{v:+.1f}', va='center', ha='left' if v > 0 else 'right', fontsize=9)
save(fig, '05_genre_shift')
KEY['genre_gainers'] = shift.sort_values(ascending=False).head(4).round(1).to_dict()
KEY['genre_losers']  = shift.sort_values().head(4).round(1).to_dict()
KEY['top_genres_overall'] = top.drop(['Other']).head(6).to_dict()
""")

md("## 5. Countries: how international is the catalog?")
code("""
top_c = cx[cx.ctry != 'Unknown'].ctry.value_counts().head(12)
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].barh(top_c.index[::-1], top_c.values[::-1], color=RED); ax[0].set_title('Top 12 production countries (all credited)')
for i, v in enumerate(top_c.values[::-1]): ax[0].text(v + 15, i, f'{v:,}', va='center', fontsize=9)

yr = df[df.year_added.between(Y0, 2019) & (df.country != 'Unknown')].groupby('year_added').agg(
        us_share=('is_us', 'mean'), non_us_only=('non_us_only', 'mean'))
ax[1].plot(yr.index, yr['us_share'], marker='o', color=DARK, lw=2.5, label='Involves the US')
ax[1].plot(yr.index, yr['non_us_only'], marker='o', color=RED, lw=2.5, label='No US involvement')
ax[1].yaxis.set_major_formatter(mtick.PercentFormatter(1)); ax[1].set_ylim(0, 1); ax[1].legend()
ax[1].set_title('US vs. non-US content (by year added)'); ax[1].set_xlabel('')
fig.tight_layout(); save(fig, '06_countries_overview')
KEY['top_countries'] = top_c.head(8).to_dict()
KEY['us_share_2016'] = round(float(yr.loc[2016,'us_share']),3); KEY['us_share_2019'] = round(float(yr.loc[2019,'us_share']),3)
KEY['non_us_only_2016'] = round(float(yr.loc[2016,'non_us_only']),3); KEY['non_us_only_2019'] = round(float(yr.loc[2019,'non_us_only']),3)
""")

code("""
c8 = cx[cx.ctry != 'Unknown'].ctry.value_counts().head(10).index
cy = (cx[cx.year_added.between(Y0, 2019) & cx.ctry.isin(c8)].groupby(['ctry','year_added']).size().unstack(fill_value=0))
cy = cy.loc[c8]
fig, ax = plt.subplots(figsize=(9, 5.4))
sns.heatmap(cy, annot=True, fmt='d', cmap='Reds', linewidths=.5, ax=ax, cbar_kws={'label': 'Titles added'})
ax.set_title('Titles added by country and year'); ax.set_xlabel('Year added'); ax.set_ylabel('')
save(fig, '07_country_year_heatmap')

growth = (cy[[2018, 2019]].sum(axis=1) / cy[[2016, 2017]].sum(axis=1)).sort_values(ascending=False)
display(growth.round(2).rename('2018-19 vs 2016-17 (x)').to_frame())
KEY['country_growth_x'] = growth.round(2).head(4).to_dict()
""")

code("""
# What does each country specialise in? share of each country's titles per genre
cg = cx.merge(gx[['show_id','genre']], on='show_id')
cg = cg[cg.ctry.isin(c8[:8]) & ~cg.genre.isin(['Other','International'])]
pivot = cg.groupby(['ctry','genre']).size().unstack(fill_value=0)
pivot = pivot.div(cx[cx.ctry.isin(c8[:8])].groupby('ctry').size(), axis=0)
cols = pivot.mean().sort_values(ascending=False).head(12).index
fig, ax = plt.subplots(figsize=(11, 5))
sns.heatmap(pivot[cols], annot=True, fmt='.0%', cmap='Reds', linewidths=.5, ax=ax, cbar_kws={'label': 'Share of country titles'})
ax.set_title('Genre specialisation by country'); ax.set_xlabel(''); ax.set_ylabel(''); plt.xticks(rotation=40, ha='right')
save(fig, '08_country_genre_specialisation')
""")

md("## 6. Ratings: is Netflix getting more mature?")
code("""
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={'width_ratios': [1.3, 1, 1.3]})
rt = df.groupby(['rating','type']).size().unstack(fill_value=0)
rt = rt.loc[rt.sum(axis=1).sort_values(ascending=False).index].head(10)
rt.plot(kind='bar', color=[RED, DARK], ax=ax[0], width=.8); ax[0].set_title('Titles by rating'); ax[0].set_xlabel(''); ax[0].tick_params(axis='x', rotation=45)

mix_t = df.groupby(['type','rating_group']).size().unstack(fill_value=0)[GROUP_ORDER]
(mix_t.div(mix_t.sum(axis=1), axis=0)).plot(kind='bar', stacked=True, ax=ax[1], colormap='Reds', width=.7)
ax[1].yaxis.set_major_formatter(mtick.PercentFormatter(1)); ax[1].set_title('Audience mix by type'); ax[1].set_xlabel(''); ax[1].tick_params(axis='x', rotation=0); ax[1].get_legend().remove()

mix = df[df.year_added.between(Y0, 2019)].groupby(['year_added','rating_group']).size().unstack(fill_value=0)[GROUP_ORDER]
mixp = mix.div(mix.sum(axis=1), axis=0)
mixp.plot(kind='bar', stacked=True, ax=ax[2], colormap='Reds', width=.75)
ax[2].yaxis.set_major_formatter(mtick.PercentFormatter(1)); ax[2].set_title('Audience mix by year added'); ax[2].set_xlabel(''); ax[2].tick_params(axis='x', rotation=0); ax[2].legend(fontsize=8, loc='upper left', bbox_to_anchor=(1, 1))
fig.tight_layout(); save(fig, '09_ratings')
display((mixp*100).round(1))

KEY['adult_share_overall'] = round(float((df.rating_group=='Adults').mean()),3)
KEY['adult_share_2016'] = round(float(mixp.loc[2016,'Adults']),3); KEY['adult_share_2019'] = round(float(mixp.loc[2019,'Adults']),3)
KEY['kids_share_2016'] = round(float(mixp.loc[2016,'Kids']),3);   KEY['kids_share_2019'] = round(float(mixp.loc[2019,'Kids']),3)
KEY['tvma_tv14_share'] = round(float(df.rating.isin(['TV-MA','TV-14']).mean()),3)
KEY['tv_adult_share'] = round(float(mix_t.loc['TV Show','Adults']/mix_t.loc['TV Show'].sum()),3)
KEY['movie_adult_share'] = round(float(mix_t.loc['Movie','Adults']/mix_t.loc['Movie'].sum()),3)
""")

md("## 7. Duration: movie runtimes and TV-show lifespans")
code("""
mv = df[df.type == 'Movie'].dropna(subset=['runtime_min'])
mv = mv[mv.runtime_min.between(30, 300)]        # drop a handful of sub-30-minute shorts / outliers
tv = df[df.type == 'TV Show']

fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
ax[0].hist(mv.runtime_min, bins=40, color=RED, edgecolor='white'); ax[0].axvline(mv.runtime_min.median(), color=DARK, ls='--')
ax[0].set_title(f'Movie runtime (median {mv.runtime_min.median():.0f} min)'); ax[0].set_xlabel('Minutes')

ry = mv[mv.year_added.between(Y0, 2019)].groupby('year_added')['runtime_min'].agg(['median', 'mean'])
ax[1].plot(ry.index, ry['median'], marker='o', color=RED, lw=2.5, label='Median'); ax[1].plot(ry.index, ry['mean'], marker='s', color=DARK, lw=2, ls='--', label='Mean')
ax[1].set_title('Movie runtime by year added'); ax[1].legend(); ax[1].set_ylabel('Minutes')

sc = tv.seasons.value_counts().sort_index().head(10)
ax[2].bar(sc.index.astype(int), sc.values, color=DARK); ax[2].set_title('TV shows by number of seasons'); ax[2].set_xlabel('Seasons')
for x, v in zip(sc.index.astype(int), sc.values): ax[2].text(x, v + 15, f'{v:,}', ha='center', fontsize=8)
fig.tight_layout(); save(fig, '10_duration')

KEY['movie_median_runtime'] = float(mv.runtime_min.median())
KEY['runtime_median_2016'] = float(ry.loc[2016,'median']); KEY['runtime_median_2019'] = float(ry.loc[2019,'median'])
rho, p = stats.spearmanr(mv[mv.year_added.between(Y0,2019)]['year_added'], mv[mv.year_added.between(Y0,2019)]['runtime_min'])
KEY['runtime_vs_year_added_rho'] = round(float(rho),3); KEY['runtime_vs_year_added_p'] = float(p)
KEY['tv_one_season_share'] = round(float((tv.seasons == 1).mean()),3)
KEY['tv_3plus_seasons_share'] = round(float((tv.seasons >= 3).mean()),3)
""")

code("""
# Does runtime depend on genre / release decade?
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
gm = gx[(gx.type == 'Movie') & gx.genre.isin(top_g)].dropna(subset=['runtime_min'])
gm = gm[gm.runtime_min.between(30, 300)]
order = gm.groupby('genre')['runtime_min'].median().sort_values().index
sns.boxplot(data=gm, y='genre', x='runtime_min', order=order, color=RED, fliersize=1.5, ax=ax[0]); ax[0].set_title('Runtime by genre (movies)'); ax[0].set_xlabel('Minutes'); ax[0].set_ylabel('')

d = mv[mv.decade >= 1960].groupby('decade')['runtime_min'].median()
ax[1].plot(d.index, d.values, marker='o', color=RED, lw=2.5); ax[1].set_title('Median movie runtime by release decade'); ax[1].set_xlabel('Release decade'); ax[1].set_ylabel('Minutes')
fig.tight_layout(); save(fig, '11_runtime_genre_decade')
KEY['longest_genre'] = order[-1]; KEY['shortest_genre'] = order[0]
KEY['median_runtime_by_genre'] = gm.groupby('genre')['runtime_min'].median().round(0).sort_values().to_dict()
""")

md("## 8. Seasonality of additions")
code("""
mo = df[df.year_added.between(2016, 2019)].groupby(['year_added','month_added']).size().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(11, 3.8))
sns.heatmap(mo, annot=True, fmt='d', cmap='Reds', ax=ax, linewidths=.5, cbar=False)
ax.set_xticklabels(['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']); ax.set_title('Titles added by month'); ax.set_xlabel(''); ax.set_ylabel('')
save(fig, '12_seasonality')
KEY['busiest_month'] = int(mo.sum().idxmax()); KEY['quietest_month'] = int(mo.sum().idxmin())
""")

md("## 9. Putting it together — a Netflix 'Library Evolution' scorecard")
code("""
sc = pd.DataFrame({
    'Titles added': by_year['total'],
    'TV share': by_year['tv_share'],
    'Released ≤1 yr before add': lag_tbl['share_within_1yr'],
    'Non-US-only share': yr['non_us_only'],
    'Adult-rated share': mixp['Adults'],
    'Kids-rated share': mixp['Kids'],
    'Median movie runtime (min)': ry['median'],
}).loc[2016:2019]
fmt = {c: '{:.0%}' for c in sc.columns if 'share' in c.lower() or 'Released' in c}
fmt.update({'Titles added': '{:,.0f}', 'Median movie runtime (min)': '{:.0f}'})
display(sc.style.format(fmt).background_gradient(cmap='Reds', axis=0))
sc.to_csv('../outputs/scorecard_2016_2019.csv')

df.drop(columns=['country_list', 'genre_list']).to_csv('../data/netflix_clean.csv', index=False)
json.dump(KEY, open('../outputs/key_metrics.json', 'w'), indent=2, default=str)
print(json.dumps(KEY, indent=2, default=str))
""")

md("""
## 10. Conclusions
See `REPORT.md` for the written findings. In short: the library grew ~5x between 2016 and 2019 and is mostly recent releases, but it is movie-heavy (TV share fell from 42% to 34%). Roughly half of recent additions have no US involvement, a share that has been stable since 2016. Content skews to mature audiences, movies run ~90-100 minutes, and most shows are single-season.

**Limitations:** snapshot data (survivorship bias), no viewership numbers, no per-country availability, genre tags are Netflix's own and multi-label, and the dataset stops in Jan 2020.
""")

nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}}
notebook_path = Path(__file__).resolve().parent.parent / 'notebooks' / 'netflix_content_evolution.ipynb'
nbf.write(nb, str(notebook_path))
print('notebook written')
