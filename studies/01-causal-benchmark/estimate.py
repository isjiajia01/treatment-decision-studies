"""Study 01: effect of quitting smoking (qsmk) on 1971-82 weight change (wt82_71), NHEFS.

One estimand (ATE, kg), four routes: unadjusted, outcome regression (standardisation /
g-formula), IPW (stabilised), augmented IPW (doubly robust). Covariate set and model
forms follow Hernán & Robins, *Causal Inference: What If*, ch. 12-13, so the numbers can
be checked against the book. Bootstrap percentile CIs. Writes results.md next to this file.

Run: uv run python studies/01-causal-benchmark/estimate.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from causaldata import nhefs

OUT = Path(__file__).with_name("results.md")
SEED = 20261211
B = 500

COVS = (
    "C(sex) + C(race) + age + I(age**2) + C(education) + smokeintensity + I(smokeintensity**2)"
    " + smokeyrs + I(smokeyrs**2) + C(exercise) + C(active) + wt71 + I(wt71**2)"
)
PS_FORMULA = f"qsmk ~ {COVS}"
OR_FORMULA = f"wt82_71 ~ qsmk + qsmk:smokeintensity + {COVS}"


def load() -> pd.DataFrame:
    d = nhefs.load_pandas().data
    d = d[d["wt82"].notna()].copy()  # complete-case for the outcome, as in the book (n=1566)
    return d.reset_index(drop=True)


def propensity(d: pd.DataFrame) -> np.ndarray:
    return smf.logit(PS_FORMULA, d).fit(disp=0).predict(d).to_numpy()


def outcome_preds(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    m = smf.ols(OR_FORMULA, d).fit()
    return m.predict(d.assign(qsmk=1)).to_numpy(), m.predict(d.assign(qsmk=0)).to_numpy()


def estimates(d: pd.DataFrame) -> dict[str, float]:
    a = d["qsmk"].to_numpy()
    y = d["wt82_71"].to_numpy()
    e = propensity(d)
    m1, m0 = outcome_preds(d)
    p = a.mean()
    w = np.where(a == 1, p / e, (1 - p) / (1 - e))  # stabilised weights
    ipw = np.sum(w * a * y) / np.sum(w * a) - np.sum(w * (1 - a) * y) / np.sum(w * (1 - a))
    aipw = np.mean(m1 - m0 + a * (y - m1) / e - (1 - a) * (y - m0) / (1 - e))
    return {
        "unadjusted": y[a == 1].mean() - y[a == 0].mean(),
        "outcome regression (g-formula)": np.mean(m1 - m0),
        "IPW (stabilised)": ipw,
        "AIPW (doubly robust)": aipw,
    }


def misspecified(d: pd.DataFrame) -> dict[str, float]:
    """Deliberately wrong models: linear-only terms, dropping smoking intensity and years.

    Shows which route degrades when which nuisance model is wrong.
    """
    covs_bad = "C(sex) + C(race) + age + C(education) + C(exercise) + C(active) + wt71"
    a = d["qsmk"].to_numpy()
    y = d["wt82_71"].to_numpy()
    e_good = propensity(d)
    e_bad = smf.logit(f"qsmk ~ {covs_bad}", d).fit(disp=0).predict(d).to_numpy()
    m_good1, m_good0 = outcome_preds(d)
    mb = smf.ols(f"wt82_71 ~ qsmk + {covs_bad}", d).fit()
    m_bad1, m_bad0 = mb.predict(d.assign(qsmk=1)).to_numpy(), mb.predict(d.assign(qsmk=0)).to_numpy()

    def aipw(e, m1, m0):
        return np.mean(m1 - m0 + a * (y - m1) / e - (1 - a) * (y - m0) / (1 - e))

    return {
        "outcome model wrong, propensity right": aipw(e_good, m_bad1, m_bad0),
        "outcome model right, propensity wrong": aipw(e_bad, m_good1, m_good0),
        "both wrong": aipw(e_bad, m_bad1, m_bad0),
        "(outcome regression alone, wrong model)": np.mean(m_bad1 - m_bad0),
    }


def bootstrap(d: pd.DataFrame, fn) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = [fn(d.iloc[rng.integers(0, len(d), len(d))].reset_index(drop=True)) for _ in range(B)]
    return pd.DataFrame(rows)


def positivity(d: pd.DataFrame) -> str:
    e = propensity(d)
    a = d["qsmk"].to_numpy()
    q = lambda x: np.quantile(x, [0, 0.01, 0.5, 0.99, 1])  # noqa: E731
    p = a.mean()
    w = np.where(a == 1, p / e, (1 - p) / (1 - e))
    lines = [
        "| group | min | p1 | median | p99 | max |",
        "|---|---|---|---|---|---|",
        "| e(x), quitters | " + " | ".join(f"{v:.3f}" for v in q(e[a == 1])) + " |",
        "| e(x), non-quitters | " + " | ".join(f"{v:.3f}" for v in q(e[a == 0])) + " |",
        "| stabilised weight | " + " | ".join(f"{v:.2f}" for v in q(w)) + " |",
    ]
    lines.append(f"\nMean stabilised weight: {w.mean():.3f} (should be close to 1).")
    return "\n".join(lines)


def balance(d: pd.DataFrame) -> str:
    e = propensity(d)
    a = d["qsmk"].to_numpy()
    p = a.mean()
    w = np.where(a == 1, p / e, (1 - p) / (1 - e))
    rows = ["| covariate | SMD raw | SMD weighted |", "|---|---|---|"]
    for c in ["age", "sex", "race", "smokeintensity", "smokeyrs", "wt71", "exercise", "active", "education"]:
        x = d[c].astype(float).to_numpy()
        sd = np.sqrt((x[a == 1].var() + x[a == 0].var()) / 2)
        raw = (x[a == 1].mean() - x[a == 0].mean()) / sd
        wm1 = np.average(x[a == 1], weights=w[a == 1])
        wm0 = np.average(x[a == 0], weights=w[a == 0])
        rows.append(f"| {c} | {raw:+.3f} | {(wm1 - wm0) / sd:+.3f} |")
    return "\n".join(rows)


def main() -> None:
    d = load()
    point = estimates(d)
    boot = bootstrap(d, estimates)
    mis = misspecified(d)
    bmis = bootstrap(d, misspecified)

    lines = [
        "# Study 01 results (generated by estimate.py; do not edit by hand)",
        "",
        f"NHEFS, n = {len(d)} with observed 1982 weight; {int(d.qsmk.sum())} quitters. "
        f"Estimand: average treatment effect of quitting smoking on weight change, kg. "
        f"Bootstrap: {B} resamples, seed {SEED}, 95% percentile intervals.",
        "",
        "## Main estimates",
        "",
        "| route | ATE (kg) | 95% CI |",
        "|---|---|---|",
    ]
    for k, v in point.items():
        lo, hi = np.quantile(boot[k], [0.025, 0.975])
        lines.append(f"| {k} | {v:.2f} | [{lo:.2f}, {hi:.2f}] |")
    lines += [
        "",
        "## Doubly robust check: AIPW with one or both nuisance models misspecified",
        "",
        "Misspecified = linear terms only and smoking intensity/years omitted.",
        "",
        "| setting | ATE (kg) | 95% CI |",
        "|---|---|---|",
    ]
    for k, v in mis.items():
        lo, hi = np.quantile(bmis[k], [0.025, 0.975])
        lines.append(f"| {k} | {v:.2f} | [{lo:.2f}, {hi:.2f}] |")
    lines += ["", "## Positivity", "", positivity(d), "", "## Covariate balance (standardised mean differences)", "", balance(d), ""]
    OUT.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
