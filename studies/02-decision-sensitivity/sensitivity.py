"""Study 02: does the summary of a patient change the treatment decision?

Data: UCI Diabetes 130-US hospitals 1999-2008 (Strack et al. 2014), first encounter per patient.
Action A: diabetes medication changed during the stay (change == "Ch").
Outcome Y: readmitted within 30 days.
Population: patients on diabetes medication (otherwise "change" is not a real option).

The decision rule may only see a summary S of the patient; identification always adjusts for
the full covariate set L. Each summary defines its own conditional effect
tau_S(s) = E[Y(1) - Y(0) | S = s] and its own rule "change medication if tau_S(s) < 0".

Summaries of the same patient record:
  raw     all covariates L (age, sex, race, admission/discharge/source codes, utilisation,
          lab and medication counts, diagnoses, HbA1c, glucose)
  binned  a clinician-style coarse summary: HbA1c category x prior inpatient visits (0/1/2+)
          x age band (<60/60-80/80+): 4 x 3 x 3 = 36 cells
  score   a learned one-number summary: predicted baseline readmission risk
          (prognostic score fitted on untreated patients, cross-fitted)

Method (repeated R times with different sample splits):
  1. Cross-fitted AIPW pseudo-outcomes phi from gradient-boosted nuisance models on L.
  2. Two-fold policy learning: regress phi on S in one half, predict tau_S on the other.
  3. Compare the three rules per patient: decision flip rate, Spearman rank correlation of
     tau_S, and doubly robust policy value (estimated 30-day readmission under the rule).
  4. Noise floor: the same summary refitted on a different split. Flips across summaries
     only mean something if they exceed flips within a summary.
Also reported: how well each summary predicts the outcome (AUC), to compare
"reconstructs the outcome well" with "preserves the decision".

Run: uv run python studies/02-decision-sensitivity/sensitivity.py
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "diab" / "diabetic_data.csv"
OUT = Path(__file__).with_name("results.md")
R = 20
SEED = 20261211
CLIP = 0.02
SUMMARIES = ["raw", "binned", "score"]

# discharge codes for death or hospice: no readmission possible
EXCLUDE_DISCHARGE = {11, 13, 14, 19, 20, 21}


def icd_group(code) -> str:
    if pd.isna(code):
        return "missing"
    s = str(code)
    if s.startswith(("V", "E")):
        return "other"
    v = float(s)
    if 390 <= v <= 459 or v == 785:
        return "circulatory"
    if 460 <= v <= 519 or v == 786:
        return "respiratory"
    if 520 <= v <= 579 or v == 787:
        return "digestive"
    if int(v) == 250:
        return "diabetes"
    if 800 <= v <= 999:
        return "injury"
    if 710 <= v <= 739:
        return "musculoskeletal"
    if 580 <= v <= 629 or v == 788:
        return "genitourinary"
    if 140 <= v <= 239:
        return "neoplasms"
    return "other"


def load() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
    d = pd.read_csv(DATA, na_values="?", low_memory=False)
    d = d.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")
    d = d[~d["discharge_disposition_id"].isin(EXCLUDE_DISCHARGE)]
    d = d[d["diabetesMed"] == "Yes"]
    d = d[d["gender"] != "Unknown/Invalid"].reset_index(drop=True)

    a = (d["change"] == "Ch").astype(int).to_numpy()
    y = (d["readmitted"] == "<30").astype(int).to_numpy()

    age_mid = d["age"].str.extract(r"\[(\d+)-")[0].astype(int) + 5
    X = pd.DataFrame(
        {
            "age": age_mid,
            "female": (d["gender"] == "Female").astype(int),
            "time_in_hospital": d["time_in_hospital"],
            "num_lab_procedures": d["num_lab_procedures"],
            "num_procedures": d["num_procedures"],
            "num_medications": d["num_medications"],
            "number_outpatient": d["number_outpatient"],
            "number_emergency": d["number_emergency"],
            "number_inpatient": d["number_inpatient"],
            "number_diagnoses": d["number_diagnoses"],
        }
    )
    cats = {
        "race": d["race"].fillna("missing"),
        "admission_type": d["admission_type_id"].astype(str),
        "discharge": d["discharge_disposition_id"].astype(str),
        "admission_source": d["admission_source_id"].astype(str),
        "a1c": d["A1Cresult"].fillna("none"),
        "glu": d["max_glu_serum"].fillna("none"),
        "diag1": d["diag_1"].map(icd_group),
        # medication columns (insulin, metformin, ...) are excluded: their Up/Down levels
        # record the change itself, so they would leak the action into L.
    }
    for k, v in cats.items():
        top = v.value_counts().index[:8]
        X = X.join(pd.get_dummies(v.where(v.isin(top), "other"), prefix=k, dtype=int))

    a1c = d["A1Cresult"].fillna("none")
    inp = np.clip(d["number_inpatient"], 0, 2)
    ageb = pd.cut(age_mid, [0, 60, 80, 200], right=False, labels=False)
    cell = a1c.astype(str) + "|" + inp.astype(str) + "|" + ageb.astype(str)
    meta = pd.DataFrame({"cell": cell})
    return X, a, y, meta


def gbc(seed):
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=seed)


def gbr(seed):
    return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=1.0, random_state=seed)


def nuisances(X, a, y, seed):
    """Cross-fitted propensity e, outcome models m0/m1, prognostic score (risk under no change)."""
    n = len(y)
    e, m0, m1 = np.zeros(n), np.zeros(n), np.zeros(n)
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        e[te] = gbc(seed).fit(Xtr, a[tr]).predict_proba(Xte)[:, 1]
        t0, t1 = tr[a[tr] == 0], tr[a[tr] == 1]
        m0[te] = gbc(seed).fit(X.iloc[t0], y[t0]).predict_proba(Xte)[:, 1]
        m1[te] = gbc(seed).fit(X.iloc[t1], y[t1]).predict_proba(Xte)[:, 1]
    e = np.clip(e, CLIP, 1 - CLIP)
    g1 = m1 + a * (y - m1) / e
    g0 = m0 + (1 - a) * (y - m0) / (1 - e)
    return e, m0, m1, g0, g1


def fit_predict_tau(summary, S_tr, phi_tr, S_te, seed):
    if summary == "binned":
        tab = pd.DataFrame({"c": S_tr, "p": phi_tr}).groupby("c")["p"].agg(["sum", "count"])
        k = 200  # shrink small cells toward the overall mean
        overall = phi_tr.mean()
        means = (tab["sum"] + k * overall) / (tab["count"] + k)
        return pd.Series(S_te).map(means).fillna(overall).to_numpy()
    return gbr(seed).fit(S_tr, phi_tr).predict(S_te)


def one_rep(X, a, y, meta, r):
    seed = SEED + r
    e, m0, m1, g0, g1 = nuisances(X, a, y, seed)
    phi = g1 - g0
    S = {"raw": X, "binned": meta["cell"].to_numpy(), "score": m0.reshape(-1, 1)}
    tau = {s: np.zeros(len(y)) for s in SUMMARIES}
    halves = list(KFold(2, shuffle=True, random_state=seed + 1000).split(X))
    for tr, te in halves:
        for s in SUMMARIES:
            Ss = S[s]
            take = (lambda idx: Ss.iloc[idx]) if s == "raw" else (lambda idx: Ss[idx])
            tau[s][te] = fit_predict_tau(s, take(tr), phi[tr], take(te), seed)
    pol = {s: (tau[s] < 0).astype(int) for s in SUMMARIES}
    pol["always change"] = np.ones(len(y), int)
    pol["never change"] = np.zeros(len(y), int)
    pol["observed"] = a
    value = {k: np.mean(p * g1 + (1 - p) * g0) for k, p in pol.items()}

    # predictive fidelity: how well each summary (plus the action) predicts 30-day readmission
    auc = {}
    for s in SUMMARIES:
        if s == "binned":
            Z = pd.get_dummies(pd.Series(S[s]), dtype=int)
        elif s == "score":
            Z = pd.DataFrame({"score": m0})
        else:
            Z = S[s].copy()
        Z = Z.assign(_a=a)
        Z.columns = Z.columns.astype(str)
        p = np.zeros(len(y))
        for tr, te in KFold(5, shuffle=True, random_state=seed).split(Z):
            p[te] = gbc(seed).fit(Z.iloc[tr], y[tr]).predict_proba(Z.iloc[te])[:, 1]
        auc[s] = roc_auc_score(y, p)
    return tau, pol, value, auc, e, phi


def synthetic_outcome(X, a, meta, seed):
    """Semi-synthetic check: real covariates and real actions, simulated readmission with a
    known effect that depends on prior inpatient visits and HbA1c (both visible to all three
    summaries, at different resolution). Returns y and the true per-patient effect."""
    rng = np.random.default_rng(seed)
    inp = np.clip(X["number_inpatient"].to_numpy(), 0, 3)
    high_a1c = meta["cell"].str.startswith(">").to_numpy().astype(float)
    base = 0.06 + 0.04 * inp + 0.002 * (X["age"].to_numpy() - 65) / 10
    tau = 0.06 - 0.05 * inp - 0.04 * high_a1c  # change helps frequent re-admitters and high HbA1c
    p = np.clip(base + a * tau, 0.005, 0.95)
    return rng.binomial(1, p), tau


def check_synthetic(X, a, meta, reps=5):
    L = ["", "## Semi-synthetic check (known effect; real covariates and actions)", "",
         "True effect: tau = 0.06 - 0.05 x min(prior inpatient visits, 3) - 0.04 x [HbA1c > 7].", "",
         "Agreement alone is not evidence: few patients truly benefit, so the rule 'never change'",
         "already agrees with the optimal rule for most patients. Read the Spearman column and",
         "the sensitivity/precision among patients who truly benefit.", "",
         "| rule | agreement with true optimal rule | Spearman with true tau | sensitivity (true benefit recommended) | precision | flip rate vs next split |",
         "|---|---|---|---|---|---|"]
    res = {s: ([], [], [], [], []) for s in SUMMARIES + ["never change"]}
    share = []
    prev = None
    for r in range(reps):
        ys, tau_true = synthetic_outcome(X, a, meta, SEED + 500 + r)
        tau, pol, *_ = one_rep(X, a, ys, meta, 100 + r)
        pol = dict(pol)
        tau = dict(tau)
        tau["never change"] = np.full(len(ys), np.nan)
        opt = tau_true < 0
        share.append(opt.mean())
        for s in SUMMARIES + ["never change"]:
            p = pol[s].astype(bool)
            res[s][0].append(np.mean(p == opt))
            res[s][1].append(spearmanr(tau[s], tau_true).statistic if s != "never change" else np.nan)
            res[s][2].append(p[opt].mean())
            res[s][3].append(opt[p].mean() if p.any() else np.nan)
            if prev is not None:
                res[s][4].append(np.mean(p != prev[s].astype(bool)))
        prev = pol
    L.insert(4, f"Share of patients for whom changing medication truly helps: {np.mean(share):.1%}.")
    L.insert(5, "")
    fmt = lambda v: "n/a" if np.all(np.isnan(v)) else f"{np.nanmean(v):.3f}"  # noqa: E731
    for s in SUMMARIES + ["never change"]:
        L.append("| " + s + " | " + " | ".join(fmt(np.array(v, float)) for v in res[s]) + " |")
    return L


def main():
    X, a, y, meta = load()
    reps = [one_rep(X, a, y, meta, r) for r in range(R)]
    print("reps done")

    def summary(vals):
        v = np.array(vals)
        return f"{v.mean():.3f} [{np.quantile(v, 0.05):.3f}, {np.quantile(v, 0.95):.3f}]"

    # across summaries, same split
    flips, rhos = {}, {}
    for s1, s2 in itertools.combinations(SUMMARIES, 2):
        flips[(s1, s2)] = [np.mean(rp[1][s1] != rp[1][s2]) for rp in reps]
        rhos[(s1, s2)] = [spearmanr(rp[0][s1], rp[0][s2]).statistic for rp in reps]
    # within summary, different splits (noise floor)
    wflip, wrho = {s: [] for s in SUMMARIES}, {s: [] for s in SUMMARIES}
    for i in range(R - 1):
        for s in SUMMARIES:
            wflip[s].append(np.mean(reps[i][1][s] != reps[i + 1][1][s]))
            wrho[s].append(spearmanr(reps[i][0][s], reps[i + 1][0][s]).statistic)

    treat_share = {s: [rp[1][s].mean() for rp in reps] for s in SUMMARIES}
    vals = {k: [rp[2][k] for rp in reps] for k in reps[0][2]}
    aucs = {s: [rp[3][s] for rp in reps] for s in SUMMARIES}
    e = reps[0][4]
    ate = [rp[5].mean() for rp in reps]

    L = [
        "# Study 02 results (generated by sensitivity.py; do not edit by hand)",
        "",
        f"Patients: {len(y):,} (first encounter, on diabetes medication, discharged alive and not to hospice). "
        f"Medication changed: {a.mean():.1%}. 30-day readmission: {y.mean():.2%}. "
        f"Repetitions: {R} sample splits; cells show mean [5th, 95th percentile] across repetitions.",
        "",
        f"Overall AIPW effect of changing medication on 30-day readmission: {summary(ate)} (risk difference).",
        f"Propensity range after clipping at {CLIP}: [{e.min():.3f}, {e.max():.3f}]; "
        f"share clipped: {np.mean((e <= CLIP) | (e >= 1 - CLIP)):.2%}.",
        "",
        "## Decisions across summaries (same sample split)",
        "",
        "| pair | decision flip rate | Spearman of tau_S |",
        "|---|---|---|",
    ]
    for k in flips:
        L.append(f"| {k[0]} vs {k[1]} | {summary(flips[k])} | {summary(rhos[k])} |")
    L += [
        "",
        "## Noise floor: same summary, next sample split",
        "",
        "| summary | decision flip rate | Spearman of tau_S | share recommended to change |",
        "|---|---|---|---|",
    ]
    for s in SUMMARIES:
        L.append(f"| {s} | {summary(wflip[s])} | {summary(wrho[s])} | {summary(treat_share[s])} |")
    L += [
        "",
        "## Policy value (doubly robust estimate of 30-day readmission rate under each rule; lower is better)",
        "",
        "| rule | readmission rate |",
        "|---|---|",
    ]
    for k, v in vals.items():
        L.append(f"| {k} | {summary(v)} |")
    L += [
        "",
        "## Predictive fidelity: AUC for 30-day readmission from summary + action (5-fold CV)",
        "",
        "| summary | AUC |",
        "|---|---|",
    ]
    for s in SUMMARIES:
        L.append(f"| {s} | {summary(aucs[s])} |")
    L += check_synthetic(X, a, meta)
    L.append("")
    OUT.write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
