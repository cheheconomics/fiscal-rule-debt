"""Stochastic debt simulation for the federal budget of Russia, 2027-2040.

Reproduces the calculations behind Fig. 5, 6, 7a-b and the online appendix
(Fig. P3, P4, Tables P2-P4, P6, P7) of
E. Yu. Ablaev, N. A. Maruev, R. G. Volkov, "In search of long-term balance of
the government budget" (Voprosy Ekonomiki).

Run:  python reproduce.py
Output: figures/*.svg with the numbers behind each figure in figures/*.csv,
        tables/*.csv, results/results.json.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import scipy.stats as st
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
TAB = ROOT / "tables"
RES = ROOT / "results"
PAR = json.loads((DATA / "parameters.json").read_text(encoding="utf-8"))


def by_year(spec, t):
    """Value for year t from {'2027': x, ..., 'from_2030': y}."""
    if str(t) in spec:
        return spec[str(t)]
    candidates = [int(k[5:]) for k in spec if k.startswith("from_") and int(k[5:]) <= t]
    if not candidates:
        raise ValueError(f"No parameter value specified for year {t}: {spec}")
    return spec[f"from_{max(candidates)}"]


SIM = {k: v["value"] for k, v in PAR["simulation"].items()}
INIT = {k: v["value"] for k, v in PAR["initial_conditions_end_2026"].items()}
GUAR = PAR["guarantees_pct_gdp"]["value"]
CP = {k: v["value"] for k, v in PAR["central_path"].items()}
RULE = {k: v["value"] for k, v in PAR["fiscal_rule"].items()}
OG = {k: v["value"] for k, v in PAR["oil_gas_revenue"].items()}
REV = {k: v["value"] for k, v in PAR["revenue_expenditure_figure_P4"].items()}
YEARS = range(SIM["first_year"], SIM["last_year"] + 1)

# ---------------------------------------------------------------- data
quarterly = pd.read_csv(DATA / "quarterly_2011_2025.csv")
annual = quarterly.groupby("year").agg(gdp=("nominal_gdp_bn_rub", "sum"),
                                       ogr=("oil_gas_revenue_bn_rub", "sum"),
                                       urals=("urals_usd_bbl", "mean"))
annual["ogr_share"] = 100 * annual.ogr / annual.gdp

fiscal = pd.read_csv(DATA / "annual_rate_growth_fiscal_gap_2013_2029.csv")
h0, h1 = SIM["history_years"]
hist = fiscal[(fiscal.year >= h0) & (fiscal.year <= h1)].set_index("year")
hist = hist[["eff_rate_pct", "nominal_gdp_growth_pct"]].rename(
    columns={"eff_rate_pct": "i", "nominal_gdp_growth_pct": "g"}).astype(float)
assert len(hist) == 13

official = pd.read_csv(DATA / "official_paths_2025_2040.csv").set_index("series")


def official_row(name):
    row = official.loc[name].drop(["unit", "source"])
    row.index = row.index.astype(int)
    return row.astype(float).dropna()


# ---------------------------------------------------------------- regressions (Tables P2-P4)
def ols(y, X, hac_lag=None):
    """OLS with ordinary or Newey-West (Bartlett, lag 1, no small-sample correction) errors."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    n, k = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    inv = np.linalg.inv(X.T @ X)
    if hac_lag is None:
        cov = inv * (e @ e) / (n - k)
    else:
        z = X * e[:, None]
        S = z.T @ z
        cross = z[1:].T @ z[:-1]
        S += 0.5 * (cross + cross.T)
        cov = inv @ S @ inv
    se = np.sqrt(np.diag(cov))
    t = beta / se
    r2 = 1 - (e @ e) / np.sum((y - y.mean()) ** 2)
    return dict(beta=beta, se=se, t=t, p=2 * st.t.sf(np.abs(t), n - k), resid=e, r2=r2,
                adj_r2=1 - (1 - r2) * (n - 1) / (n - k), n=n, k=k, X=X)


sample = annual.loc[2012:2025]
y = np.log(sample.ogr_share.values)
X = np.c_[np.ones(len(sample)), np.log(sample.urals.values), np.arange(len(sample))]
reg = ols(y, X)
reg_hac = ols(y, X, hac_lag=1)
log_p = np.log(sample.urals.values)
ar1 = ols(log_p[1:], np.c_[np.ones(len(log_p) - 1), log_p[:-1]])


def diagnostics(r):
    e, Xr, n = r["resid"], r["X"], r["n"]
    bp = n * ols(e ** 2, Xr)["r2"]
    bg = n * ols(e, np.c_[Xr, np.r_[0, e[:-1]]])["r2"]
    jb = st.jarque_bera(e)
    sw = st.shapiro(e)
    return pd.DataFrame([
        ["Breusch-Pagan LM", bp, st.chi2.sf(bp, Xr.shape[1] - 1)],
        ["Breusch-Godfrey LM (1 lag)", bg, st.chi2.sf(bg, 1)],
        ["Jarque-Bera", jb.statistic, jb.pvalue],
        ["Shapiro-Wilk", sw.statistic, sw.pvalue],
        ["Durbin-Watson", np.sum(np.diff(e) ** 2) / np.sum(e ** 2), np.nan],
    ], columns=["test", "statistic", "p_value"])


# ---------------------------------------------------------------- shocks
# Deviations of the effective rate and nominal growth of a resampled year k from
# their 2013-2025 means, and the centred AR(1) residual of the log Urals price of
# the same year k: rate, growth and oil price are drawn jointly.
dev = np.log(annual.loc[2012:2025, "urals"])
dev = dev - dev.mean()
price_resid = (dev - OG["urals_log_ar1"] * dev.shift(1)).loc[2013:2025]
price_resid = price_resid - price_resid.mean()


def simulate(s_rule=RULE["structural_primary_balance_from_2029_pct_gdp"], block=1,
             elast=OG["price_elasticity"], rho=OG["urals_log_ar1"], excl=(), p_const=None,
             n=SIM["n_paths"], seed=SIM["seed"]):
    """Simulate n paths of federal debt, % of GDP, for 2027-2040.

    s_rule  structural primary balance from 2029, % of GDP
    block   1: years drawn independently; 2: pairs of consecutive years
    excl    historical years left out of the resampling pool
    p_const constant central Urals price for the whole horizon (Fig. 5c)
    """
    rng = np.random.default_rng(seed)
    pool = np.array([j for j, t in enumerate(hist.index) if t not in excl])
    mean_i, mean_g = hist.i.values[pool].mean(), hist.g.values[pool].mean()
    resid = price_resid.values - price_resid.values[pool].mean()
    d = np.full(n, INIT["debt_excl_guarantees_pct_gdp"])   # debt without guarantees
    fnb = np.full(n, INIT["nwf_liquid_pct_gdp"])            # liquid National Wealth Fund
    log_urals_deviation = np.zeros(n)
    out = {}
    for t in YEARS:
        if block == 1 or (t - SIM["first_year"]) % 2 == 0:
            k = pool[rng.integers(0, len(pool) - (block - 1), n)]
        else:
            k = k + 1
        i = by_year(CP["effective_rate_pct"], t) + hist.i.values[k] - mean_i
        g = by_year(CP["nominal_gdp_growth_pct"], t) + hist.g.values[k] - mean_g
        log_urals_deviation = rho * log_urals_deviation + resid[k]
        pc = by_year(CP["urals_usd_bbl"], t) if p_const is None else p_const
        cut = RULE["cutoff_price_usd_bbl"] * (1 + RULE["cutoff_indexation_from_2031"]) ** max(0, t - 2030)
        price = pc * np.exp(log_urals_deviation)
        nbar = OG["base_revenue_2029_pct_gdp"] * np.exp(OG["trend_per_year"] * (t - 2029))
        n_star = nbar * (cut / 50) ** elast                  # base oil and gas revenue
        n_act = nbar * (price / 50) ** elast                 # actual oil and gas revenue
        excess = n_act - n_star
        # The Fund receives excess revenue and covers shortfalls until exhausted;
        # afterwards shortfalls are borrowed.
        fnb = fnb / (1 + g / 100) + excess
        borrow = np.where(fnb < 0, -fnb, 0)
        fnb = np.maximum(fnb, 0)
        interest = d * (i / 100) / (1 + g / 100)
        other = by_year(CP["other_debt_changes_pct_gdp"], t)
        if t <= 2028:                                         # 358-FZ primary balance
            pb = CP["primary_balance_pct_gdp"][str(t)]
            s_str = pb - nbar * ((pc / 50) ** elast - 1)
            prim = pb + nbar * ((price / 50) ** elast - (pc / 50) ** elast)
            d = d * (1 + i / 100) / (1 + g / 100) - pb + other + borrow
        else:                                                 # fiscal rule
            s_str = s_rule
            prim = s_rule + excess
            d = d * (1 + i / 100) / (1 + g / 100) - s_rule + other + borrow
        out[t] = dict(P=price, i=i, g=g, rg=i - g, n_act=n_act, nstar=np.full(n, n_star),
                      intr=interest, prim=prim, s_str=np.full(n, s_str), bal=prim - interest,
                      fnb=fnb.copy(), borrow=borrow, dng=d.copy(), debt=d + by_year(GUAR, t))
    return out


def metrics(o, s):
    """Criteria of Table P6 and Fig. 6 for one run."""
    peak = np.max([o[t]["debt"] for t in range(2030, 2041)], axis=0)    # every year 2030-2040
    mi = np.mean([o[t]["i"] for t in range(2029, 2041)], axis=0)
    mg = np.mean([o[t]["g"] for t in range(2029, 2041)], axis=0)
    p_star = o[2040]["dng"] * (mi - mg) / (100 + mg)                     # debt-stabilizing balance
    exhausted = np.any([o[t]["fnb"] <= 1e-9 for t in range(2027, 2041)], axis=0)
    d40 = o[2040]["debt"]
    pct_debt_2040_at_most_2029 = 100 * np.mean(d40 <= o[2029]["debt"])
    pct_balance_below_stabilizing = 100 * np.mean(s < p_star)
    return dict(
        med31=np.median(o[2031]["debt"]), p10_31=np.percentile(o[2031]["debt"], 10),
        p90_31=np.percentile(o[2031]["debt"], 90), med40=np.median(d40),
        p10_40=np.percentile(d40, 10), p90_40=np.percentile(d40, 90),
        P25=100 * np.mean(peak <= 25), P25_40=100 * np.mean(d40 <= 25),
        P30=100 * np.mean(peak <= 30), P35=100 * np.mean(peak <= 35),
        P40=100 * np.mean(peak <= 40), P45=100 * np.mean(peak <= 45),
        Pstab=pct_debt_2040_at_most_2029,
        nonstab=pct_balance_below_stabilizing, fnb=100 * np.mean(exhausted))


def quantiles(o, key):
    return [[t, *np.percentile(o[t][key], [10, 25, 50, 75, 90])] for t in o]


# ---------------------------------------------------------------- runs
main_run = simulate()
main = {str(s): metrics(main_run if s == 0 else simulate(s_rule=s), s) for s in (0.0, 0.5, 1.0)}

variants = [("Основной расчет", {}), ("Пары последовательных лет", {"block": 2}),
            ("Без 2021–2022 гг.", {"excl": (2021, 2022)}), ("Эластичность 0,3", {"elast": 0.3}),
            ("Эластичность 0,6", {"elast": 0.6}), ("Без автокорреляции цены Urals", {"rho": 0.0})]
robustness = {name: metrics(main_run if not kw else simulate(**kw), 0.0) for name, kw in variants}

g0, g1, gs = PAR["figures"]["balance_grid"]["value"]
grid = []
for s in np.arange(g0, g1 + 1e-4, gs):
    m = metrics(simulate(s_rule=float(s)), float(s))
    grid.append([round(float(s), 2), m["P30"], m["P35"], m["P40"], m["P45"], m["Pstab"], m["P25"], m["P25_40"]])

p0, p1, ps = PAR["figures"]["constant_urals_prices"]["value"]
fnb_prices = [[pc, metrics(simulate(p_const=pc), 0.0)["fnb"]] for pc in range(p0, p1 + 1, ps)]

# Revenue and expenditure for Fig. P4: before 2029 the 358-FZ revenue corrected for
# oil and gas deviations; from 2029 non-oil-gas revenue fixed at the 2029 share and
# primary expenditure equal to non-oil-gas plus base oil and gas revenue (the rule).
o = main_run
e = OG["price_elasticity"]
r29 = REV["revenue_2029_pct_gdp"] - OG["base_revenue_2029_pct_gdp"] * (CP["urals_usd_bbl"]["2029"] / 50) ** e
for t in o:
    nb = OG["base_revenue_2029_pct_gdp"] * np.exp(OG["trend_per_year"] * (t - 2029))
    if t <= 2028:
        pc = CP["urals_usd_bbl"][str(t)]
        rev = REV["revenue_2027_2028_pct_gdp"] + nb * ((o[t]["P"] / 50) ** e - (pc / 50) ** e)
        pexp = REV["revenue_2027_2028_pct_gdp"] - CP["primary_balance_pct_gdp"][str(t)]
    else:
        rev = r29 + o[t]["n_act"]
        pexp = r29 + float(o[t]["nstar"][0])
    o[t]["revenue"] = rev
    o[t]["primary_exp"] = np.full(SIM["n_paths"], pexp)
    o[t]["spending"] = pexp + o[t]["intr"]

Q = {key: quantiles(o, key) for key in o[2027]}
initial_year = SIM["first_year"] - 1
initial_debt = INIT["debt_excl_guarantees_pct_gdp"] + by_year(GUAR, initial_year)
Q["debt"].insert(0, [initial_year, *([initial_debt] * 5)])

RES.mkdir(exist_ok=True)
results = {"main": main, "robustness": robustness, "quantiles": Q, "probability_grid": grid,
           "fnb_prices": fnb_prices}
(RES / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1, default=float),
                                  encoding="utf-8")

# ---------------------------------------------------------------- tables
TAB.mkdir(exist_ok=True)
names = ["Константа", "Логарифм цены Urals", "Линейный тренд"]
pd.DataFrame({"coef": reg["beta"], "se": reg["se"], "t": reg["t"], "p": reg["p"],
              "se_newey_west": reg_hac["se"], "p_newey_west": reg_hac["p"]}, index=names
             ).to_csv(TAB / "tableP2_P3_oil_gas_revenue_regression.csv", float_format="%.4f")
diag = diagnostics(reg)
diag.loc[len(diag)] = ["R2", reg["r2"], np.nan]
diag.loc[len(diag)] = ["AR(1) of log Urals, rho", ar1["beta"][1], ar1["p"][1]]
diag.to_csv(TAB / "tableP4_diagnostics.csv", index=False, float_format="%.4f")
pd.DataFrame(main).T.to_csv(TAB / "tableP6_criteria_by_balance.csv", float_format="%.2f")
pd.DataFrame(robustness).T.to_csv(TAB / "tableP7_robustness.csv", float_format="%.2f")
pd.DataFrame({"mean": [hist.i.mean(), hist.g.mean(), (hist.i - hist.g).mean(), np.nan],
              "sd": [hist.i.std(), hist.g.std(), (hist.i - hist.g).std(), price_resid.std()],
              "corr_with_price_residual": [np.corrcoef(hist.i, price_resid)[0, 1],
                                           np.corrcoef(hist.g, price_resid)[0, 1], np.nan, np.nan]},
             index=["Ставка обслуживания госдолга, %", "Рост номинального ВВП, %",
                    "Ставка минус рост, п. п.", "Остаток AR(1) логарифма цены Urals"]
             ).to_csv(TAB / "tableP1_history_2013_2025.csv", float_format="%.3f")
dev_i, dev_g = hist.i - hist.i.mean(), hist.g - hist.g.mean()
pairs = [("Ставка и рост", dev_i, dev_g), ("Ставка и цена Urals", dev_i, price_resid),
         ("Рост и цена Urals", dev_g, price_resid), ("Ставка минус рост и цена Urals", dev_i - dev_g, price_resid)]
pd.DataFrame([[name, *st.pearsonr(a, b), *st.spearmanr(a, b)] for name, a, b in pairs],
             columns=["pair", "pearson", "p_pearson", "spearman", "p_spearman"]
             ).to_csv(TAB / "tableP5_shock_correlations.csv", index=False, float_format="%.3f")

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "legend.frameon": False,
                     "svg.fonttype": "none", "savefig.bbox": "tight"})
FIG.mkdir(exist_ok=True)
BAND_OUT, BAND_IN, MEDIAN = "#c6dbef", "#6baed6", "#08306b"
RU_NUM = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "\u2212"))


def finish(fig, path):
    """Russian number format on every axis, then save."""
    for ax in fig.axes:
        if ax.axison:
            ax.yaxis.set_major_formatter(RU_NUM)
            ax.xaxis.set_major_formatter(RU_NUM)
    fig.savefig(path)
    plt.close(fig)
ORANGE = "#d55e00"


def fan(ax, q, start=None):
    """Median with 25-75 and 10-90 percentile bands; start: observed points before 2027."""
    q = np.asarray(q)
    t, p10, p25, p50, p75, p90 = q.T
    if start is not None:
        s = start.loc[start.index < t[0]]
        t = np.r_[s.index.values, t]
        p10, p25, p50, p75, p90 = (np.r_[s.values, v] for v in (p10, p25, p50, p75, p90))
    ax.fill_between(t, p10, p90, color=BAND_OUT, lw=0, label="10–90-й процентили")
    ax.fill_between(t, p25, p75, color=BAND_IN, lw=0, label="25–75-й процентили")
    ax.plot(t, p50, color=MEDIAN, lw=1.6, label="Медиана")
    ax.set_xlim(t[0], t[-1])
    ax.set_xticks([2026, 2030, 2035, 2040])
    return pd.DataFrame({"year": t, "p10": p10, "p25": p25, "median": p50, "p75": p75, "p90": p90})


# Fig. 5
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.2))
axs = axs.ravel()
dq = np.asarray(Q["debt"])
ax = axs[0]
csv_a = fan(ax, dq)
for name, label, style in [("debt_fz358", "ФЗ-358", dict(color="black", ls="--")),
                           ("debt_budget_forecast_base", "Прогноз до 2042 г.: базовый", dict(color=ORANGE, ls="--")),
                           ("debt_budget_forecast_conservative", "Прогноз до 2042 г.: консервативный", dict(color=ORANGE, ls=":"))]:
    r = official_row(name)
    ax.plot(r.index, r.values, lw=1.1, label=label, **style)
    csv_a[name] = csv_a.year.map(r)
ax.set_title("а) Государственный долг, % ВВП")
ax = axs[1]
csv_b = fan(ax, Q["bal"], start=official_row("overall_balance_fz358"))
r = official_row("overall_balance_fz358")
ax.plot(r.index, r.values, color="black", ls="--", lw=1.1, label="ФЗ-358")
sstr = pd.Series({t: float(o[t]["s_str"][0]) for t in o})
sstr = pd.concat([official_row("structural_primary_balance"), sstr])
ax.plot(sstr.index, sstr.values, color="grey", lw=1.1, ls=(0, (1, 1.5)), label="Структурное первичное сальдо")
for name, label, style in [("balance_budget_forecast_base", "Прогноз до 2042 г.: базовый", dict(color=ORANGE, ls="--")),
                           ("balance_budget_forecast_conservative", "Прогноз до 2042 г.: консервативный", dict(color=ORANGE, ls=":"))]:
    rb = official_row(name)
    ax.plot(rb.index, rb.values, lw=1.1, label=label, **style)
    csv_b[name] = csv_b.year.map(rb)
ax.axhline(0, color="black", lw=0.5)
csv_b["overall_balance_fz358"] = csv_b.year.map(r)
csv_b["structural_primary_balance"] = csv_b.year.map(sstr)
ax.set_title("б) Сальдо федерального бюджета, % ВВП")
ax = axs[2]
fp = np.asarray(fnb_prices)
ax.plot(fp[:, 0], fp[:, 1], color=MEDIAN, marker="o", ms=3, lw=1.4)
ax.axvline(RULE["cutoff_price_usd_bbl"], color="grey", lw=0.8, ls="--")
ax.text(RULE["cutoff_price_usd_bbl"] + 0.5, 95, "цена отсечения", fontsize=7, color="#555555", va="top")
ax.set_xlabel("Цена Urals на центральной траектории, долл./барр.")
ax.set_ylim(-3, 103)
ax.set_title("в) Вероятность исчерпания ликвидной части ФНБ\nдо 2040 г., %")
handles, labels = {}, []
for a in axs[:2]:
    for h, l in zip(*a.get_legend_handles_labels()):
        handles.setdefault(l, h)
axs[3].axis("off")
axs[3].legend(handles.values(), handles.keys(), loc="center left", fontsize=7)
fig.tight_layout(h_pad=1.6, w_pad=1.5)
finish(fig, FIG / "fig5_debt_balance_nwf.svg")
csv_a.to_csv(FIG / "fig5a_debt.csv", index=False, float_format="%.4f")
csv_b.to_csv(FIG / "fig5b_balance.csv", index=False, float_format="%.4f")
pd.DataFrame(fp, columns=["urals_usd_bbl", "nwf_exhausted_pct"]).to_csv(
    FIG / "fig5c_nwf_exhaustion.csv", index=False, float_format="%.3f")

# Fig. 6
g = pd.DataFrame(grid, columns=["structural_primary_balance", "P30_every_year", "P35_every_year",
                                "P40_every_year", "P45_every_year", "P_stable_2040",
                                "P25_every_year", "P25_in_2040"])
fig, ax = plt.subplots(figsize=(5.0, 3.2))
curves = [("P30_every_year", "не выше 30% ВВП в каждом году 2030–2040 гг.", "-"),
          ("P35_every_year", "не выше 35% ВВП в каждом году 2030–2040 гг.", "--"),
          ("P40_every_year", "не выше 40% ВВП в каждом году 2030–2040 гг.", "-."),
          ("P45_every_year", "не выше 45% ВВП в каждом году 2030–2040 гг.", ":"),
          ("P25_in_2040", "не выше 25% ВВП в 2040 г.", "-")]
colors = ["#08306b", "#2171b5", "#6baed6", "#9ecae1", ORANGE]
for (col, label, ls), c in zip(curves, colors):
    ax.plot(g.structural_primary_balance, g[col], color=c, ls=ls, lw=1.5, label=label)
ax.axhline(90, color="grey", lw=0.7)
ax.text(g.structural_primary_balance.iloc[0], 91, "90%", fontsize=7, color="#555555", va="bottom")
ax.axvline(0, color="black", lw=0.5)
ax.set_xlabel("Структурное первичное сальдо с 2029 г., % ВВП")
ax.set_ylabel("Доля траекторий, %")
ax.set_ylim(-2, 103)
ax.set_title("Вероятность непревышения заданного уровня госдолга")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=7)
finish(fig, FIG / "fig6_probability_by_balance.svg")
g.to_csv(FIG / "fig6_probability_by_balance.csv", index=False, float_format="%.3f")

# Fig. 7a-b (data only)
f7 = fiscal.set_index("year")
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
ax = axs[0]
ax.bar(f7.index, f7.fiscal_gap_pct_gdp, color=[MEDIAN if s == "actual" else "#9ecae1" for s in f7.status], width=0.7)
means = []
for (a, b) in [(2017, 2021), (2022, 2026), (2027, 2029)]:
    m = f7.loc[a:b, "fiscal_gap_pct_gdp"].mean()
    ax.hlines(m, a - 0.4, b + 0.4, color=ORANGE, lw=1.4)
    means.append(f"{a}–{b} гг.: {m:+.1f}".replace(".", ",").replace("-", "\u2212"))
ax.text(0.98, 0.97, "Средние (линии):\n" + "\n".join(means), transform=ax.transAxes,
        ha="right", va="top", fontsize=7, color=ORANGE)
ax.axhline(0, color="black", lw=0.5)
ax.set_title("а) Фискальный разрыв, % ВВП")
ax = axs[1]
ax.plot(f7.index, f7.primary_balance_pct_gdp, color=MEDIAN, lw=1.5, marker="o", ms=2.5, label="Первичное сальдо")
ax.plot(f7.index, f7.stabilizing_primary_balance_pct_gdp, color=ORANGE, lw=1.5, ls="--", marker="s", ms=2.5,
        label="Стабилизирующее первичное сальдо")
ax.axhline(0, color="black", lw=0.5)
ax.set_title("б) Первичное сальдо и стабилизирующий уровень, % ВВП")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=7)
for ax in axs:
    ax.set_xticks([2013, 2017, 2021, 2025, 2029])
fig.tight_layout(w_pad=1.5)
finish(fig, FIG / "fig7ab_fiscal_gap.svg")
f7[["status", "primary_balance_pct_gdp", "stabilizing_primary_balance_pct_gdp", "fiscal_gap_pct_gdp"]].to_csv(
    FIG / "fig7ab_fiscal_gap.csv", float_format="%.4f")


def fan_figure(panels, title_file, ncols):
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(7.2, 2.3 * nrows))
    frames = []
    for ax, (key, title, start, extra, forecast) in zip(np.ravel(axs), panels):
        if key == "primary_exp":   # deterministic under the rule: median only
            q = np.asarray(Q[key])
            s = official_row(start)
            t = np.r_[s.index.values, q[:, 0]]
            v = np.r_[s.values, q[:, 3]]
            ax.plot(t, v, color=MEDIAN, lw=1.6, label="Медиана")
            ax.set_xlim(t[0], t[-1])
            ax.set_xticks([2026, 2030, 2035, 2040])
            df = pd.DataFrame({"year": t, "median": v})
        else:
            df = fan(ax, Q[key], start=official_row(start))
        if extra is not None:
            ax.plot(extra.index, extra.values, color="grey", ls=(0, (1, 1.5)), lw=1.0,
                    label="а) Цена отсечения; в) базовые нефтегазовые доходы")
            df["reference_line"] = df.year.map(extra)
        if forecast is not None:
            for variant, label, ls in [("base", "Прогноз до 2042 г.: базовый", "--"),
                                       ("conservative", "Прогноз до 2042 г.: консервативный", ":")]:
                name = f"{forecast}_budget_forecast_{variant}"
                fr = official_row(name)
                ax.plot(fr.index, fr.values, color=ORANGE, ls=ls, lw=1.1, label=label)
                df[name] = df.year.map(fr)
        if key == "prim":
            ax.axhline(0, color="black", lw=0.5)
        ax.set_title(title)
        df.insert(0, "panel", title)
        frames.append(df)
    for ax in np.ravel(axs)[len(panels):]:
        ax.axis("off")
    leg = {}
    for a in np.ravel(axs)[:len(panels)]:
        for hh, ll in zip(*a.get_legend_handles_labels()):
            leg.setdefault(ll, hh)
    h, l = list(leg.values()), list(leg.keys())
    bottom = 0.45 / fig.get_size_inches()[1]
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 0))
    fig.tight_layout(h_pad=1.2, w_pad=1.2, rect=(0, bottom, 1, 1))
    finish(fig, FIG / f"{title_file}.svg")
    pd.concat(frames).to_csv(FIG / f"{title_file}.csv", index=False, float_format="%.4f")


cutoff = pd.Series({t: RULE["cutoff_price_usd_bbl"] * (1 + RULE["cutoff_indexation_from_2031"]) ** max(0, t - 2030)
                    for t in o})
nstar = pd.Series({t: float(o[t]["nstar"][0]) for t in o})
fan_figure([("P", "а) Цена Urals, долл./барр.", "urals_price", cutoff, None),
            ("rg", "б) Ставка минус рост, п. п.", "rate_minus_growth", None, None),
            ("n_act", "в) Нефтегазовые доходы, % ВВП", "oil_gas_revenue", nstar, "oil_gas_revenue"),
            ("intr", "г) Процентные расходы, % ВВП", "interest_expenditure", None, None),
            ("prim", "д) Первичное сальдо, % ВВП", "primary_balance", None, None),
            ("fnb", "е) Ликвидная часть ФНБ, % ВВП", "nwf_liquid_assets_end_year", None, None)],
           "figP3_components", 3)
fan_figure([("revenue", "а) Доходы, % ВВП", "revenue", None, "revenue"),
            ("primary_exp", "б) Первичные расходы, % ВВП", "primary_expenditure", None, None),
            ("spending", "в) Расходы, % ВВП", "expenditure", None, "expenditure")],
           "figP4_revenue_expenditure", 3)

m = main["0.0"]
print(f"Медиана госдолга в 2040 г.: {m['med40']:.1f}% ВВП (10–90-й процентили {m['p10_40']:.1f}–{m['p90_40']:.1f})")
print(f"Сальдо ниже стабилизирующего: {m['nonstab']:.1f}% траекторий; не выше 25% ВВП в 2040 г.: {m['P25_40']:.1f}%; "
      f"не выше 35% ВВП в каждом году 2030–2040 гг.: {m['P35']:.1f}%; исчерпание ФНБ: {m['fnb']:.1f}%")
print("Готово:", FIG, TAB, RES)
