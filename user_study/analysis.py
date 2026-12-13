"""Compute every user-study result reported in the paper from the hashed responses.

    PYTHONPATH=. python -m user_study.analysis [--fig-dir DIR]

Inputs (all in git): the jsPsych logs in user_study/user_study_data_hashed/ (Prolific IDs
replaced by keyed hashes; no analysis uses them), the PsyScam PT labels in
data/hybrid_data/clean_psyscam_hybrid.jsonl, and the explained training pool in
user_study/scam_ham_200_explanations_gpt-5.jsonl.

In the paper's order, prints Tables 4, 5, 6, 7, 20 and 21 in the paper's layout and every
in-text number as a "name  value" line, rounded as in the paper (including the trial count and
PT accuracies quoted in the abstract, introduction and conclusion, and the pay and completion
time in Recruitment), and writes Figures 8, 9 and 11 as PDFs to --fig-dir.

"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from scipy.special import expit
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

import config.viz_config as viz_config

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "user_study" / "user_study_data_hashed"
CLEAN_HYBRID = ROOT / "data" / "hybrid_data" / "clean_psyscam_hybrid.jsonl"
EXPLAINED_POOL = ROOT / "user_study" / "scam_ham_200_explanations_gpt-5.jsonl"

GROUPS = ["control", "plain", "pt"]
LABELS = {"control": "Control", "plain": "Plain", "pt": "PT"}
FILE_PREFIX = {"control": "control", "plain": "plainv2", "pt": "ptv1"}
# The two sessions with fewer than 16 evaluation decisions; recruitment() checks this.
INCOMPLETE = {"6xx3gg2", "a21b9t8"}
PTS = ["Authority and Impersonation", "Phantom Riches", "Fear and Intimidation", "Liking",
       "Urgency and Scarcity", "Pretext and Trust", "Reciprocity", "Consistency", "Social Proof"]


# ------------------------------------------------------------------------------------------------
# Output formatting
# ------------------------------------------------------------------------------------------------

def fmt(value, pattern):
    """Format value like pattern, e.g. "0", "0.00", "+0.00" (explicit +) or ".000" (no leading
    zero); never prints -0."""
    body = pattern.lstrip("+-")
    decimals = len(body.split(".")[1]) if "." in body else 0
    s = f"{value:.{decimals}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    if pattern.startswith("+") and not s.startswith("-"):
        s = "+" + s
    if body.startswith("."):
        s = s.replace("0.", ".", 1)
    return s


def section(title):
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def show(label, value, pattern=None):
    """Print one in-text number; value is formatted with fmt(value, pattern), or with three
    significant digits if pattern is None."""
    text = fmt(value, pattern) if pattern else f"{value:.3g}"
    print(f"{label:<74}  {text:>8}")


def table(title, header, rows):
    """rows: (label, cells), each cell an already formatted string."""
    print(f"\n{title}")
    lines = [[label] + cells for label, cells in rows]
    widths = [max(len(str(x)) for x in col) for col in zip(header, *lines)]
    for cells in [header] + lines:
        print("  ".join(str(c).ljust(w) for c, w in zip(cells, widths)).rstrip())


def the_only(values):
    """The single value shared by every element, or NaN if they differ."""
    values = pd.unique(np.asarray(values))
    return values[0] if len(values) == 1 else np.nan


# ------------------------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------------------------

def load_raw():
    """Every logged jsPsych row per condition, without the incomplete sessions. Sessions saved
    more than once (identical task data) appear once per file; the tables below deduplicate."""
    raw = {}
    for group, prefix in FILE_PREFIX.items():
        rows = [r for f in sorted(DATA_DIR.glob(f"{prefix}_*.json")) for r in json.loads(f.read_text())]
        df = pd.DataFrame(rows)
        df["group"] = group
        raw[group] = df[~df.subject.isin(INCOMPLETE)].copy()
    return raw


def evaluation_trials(raw):
    """One row per baseline (trial index 4-11) or post-training (24-31) evaluation decision."""
    frames = []
    for df in raw.values():
        z = df[df.trial_type.eq("html-slider-response")].copy()
        z["true_label"] = z.message_type.combine_first(z.true_label)  # the baseline logs message_type
        z = z[["subject", "group", "trial_index", "message_id", "message_text", "choice", "confidence",
               "rt", "true_label"]].drop_duplicates()
        z["phase"] = np.where(z.trial_index.between(4, 11), "baseline",
                              np.where(z.trial_index.between(24, 31), "testing", None))
        z = z[z.phase.notna()].copy()
        z["post"] = (z.phase == "testing").astype(int)
        z["predicted"] = (z.choice == "Report Scam").astype(int)
        z["true_label"] = z.true_label.astype(int)
        z["correct_calc"] = (z.predicted == z.true_label).astype(int)
        z["confidence"] = pd.to_numeric(z.confidence)
        z["rt"] = pd.to_numeric(z.rt)
        frames.append(z)
    return pd.concat(frames, ignore_index=True)


def training_trials(raw):
    """One row per training trial: participant, message ID and whether it is a scam."""
    t = pd.concat(raw.values())
    t = t[t.trial_type.eq("scam-html-button-response")].drop_duplicates(["subject", "trial_index"])
    return pd.DataFrame({"subject": t.subject, "message_id": t.message_id.astype(int),
                         "scam": t.true_label.eq("scam").astype(int)})


def demographics_table(raw):
    rows = []
    for group, df in raw.items():
        z = df[(df.trial_index == 34) & df.response.map(lambda x: isinstance(x, dict))]
        for _, r in z.drop_duplicates("subject").iterrows():
            d = r.response
            rows.append({"subject": r.subject, "group": group, "age": int(d["age"]), "gender": d["gender"],
                         "education": d["education"], "race": d["race"],
                         "english": int(d["english_fluency"])})
    return pd.DataFrame(rows)


def participants(raw, trials):
    """One row per participant: baseline and post accuracy, gain, demographics and moderator
    codings. Returns it and the trials with the moderator columns the models need."""
    acc = trials.groupby(["subject", "group", "phase"]).correct_calc.mean().unstack()
    subj = acc.reset_index().rename(columns={"baseline": "baseline_acc", "testing": "testing_acc"})
    subj["gain"] = subj.testing_acc - subj.baseline_acc
    subj = subj.merge(demographics_table(raw), on=["subject", "group"], how="left")
    subj["lowedu"] = subj.education.isin(["highschool", "college"]).astype(int)
    subj["baseline_correct"] = np.rint(subj.baseline_acc * 8).astype(int)
    subj["baseline_band"] = pd.cut(subj.baseline_correct, [-1, 6, 7, 8], labels=["0-6/8", "7/8", "8/8"])
    trials = trials.merge(subj[["subject", "group", "age", "education", "lowedu", "baseline_acc"]],
                          on=["subject", "group"], how="left")
    return trials, subj


def participant_phase_metrics(trials):
    """One row per participant and phase: accuracy, FPR, FNR, confidence (0-1) and Brier score."""
    d = trials.copy()
    d["fp"] = ((d.true_label == 0) & (d.predicted == 1)).astype(int)
    d["fn"] = ((d.true_label == 1) & (d.predicted == 0)).astype(int)
    d["brier"] = (d.confidence / 100 - d.correct_calc) ** 2
    rows = []
    for (subject, group, phase), z in d.groupby(["subject", "group", "phase"]):
        rows.append({"subject": subject, "group": group, "phase": phase,
                     "accuracy": z.correct_calc.mean(), "fpr": z[z.true_label.eq(0)].fp.mean(),
                     "fnr": z[z.true_label.eq(1)].fn.mean(), "confidence": z.confidence.mean() / 100,
                     "brier": z.brier.mean()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# Statistics
# ------------------------------------------------------------------------------------------------

def holm(ps):
    ps = np.asarray(ps, dtype=float)
    out = np.empty_like(ps)
    running = 0.0
    for rank, idx in enumerate(np.argsort(ps)):
        running = max(running, (len(ps) - rank) * ps[idx])
        out[idx] = min(1.0, running)
    return out.tolist()


def normal_test(estimate, se):
    """Wald z-test: two-sided p, one-sided p for a positive effect, and the 95% CI."""
    z = estimate / se
    return {"estimate": estimate, "p": float(2 * stats.norm.sf(abs(z))), "p_one_sided": float(stats.norm.sf(z)),
            "ci_low": estimate - 1.96 * se, "ci_high": estimate + 1.96 * se}


def paired_change(long, metric, scale):
    """Within-participant baseline-to-post change per condition with paired t-test and d_z."""
    out = {}
    for g in GROUPS:
        w = long[long.group.eq(g)].pivot(index="subject", columns="phase", values=metric) * scale
        diff = w.testing - w.baseline
        t = stats.ttest_rel(w.testing, w.baseline)
        out[g] = {"n": len(w), "base": w.baseline.mean(), "post": w.testing.mean(), "delta": diff.mean(),
                  "t": t.statistic, "df": len(w) - 1, "p": t.pvalue, "dz": diff.mean() / diff.std(ddof=1)}
    return out


def change_contrast(long, metric, a, b):
    """Welch test of the difference in mean participant-level baseline-to-post change in metric
    between conditions a and b, with its 95% CI."""
    w = long.pivot(index=["subject", "group"], columns="phase", values=metric).reset_index()
    change = w.testing - w.baseline
    x, y = change[w.group.eq(a)].to_numpy(float), change[w.group.eq(b)].to_numpy(float)
    diff = x.mean() - y.mean()
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = math.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    crit = stats.t.ppf(0.975, df)
    return {"estimate": diff, "ci_low": diff - crit * se, "ci_high": diff + crit * se,
            "p": float(2 * stats.t.sf(abs(diff / se), df))}


def contrast_vector(names, weights):
    """The coefficient vector of a linear combination given as {coefficient name: weight}."""
    c = np.zeros(len(names))
    for name, weight in weights.items():
        c[names.index(name)] = weight
    return c


def contrast(beta, cov, names, weights):
    """Wald z-test of one linear combination of the coefficients."""
    c = contrast_vector(names, weights)
    return normal_test(float(c @ beta), math.sqrt(max(0.0, float(c @ cov @ c))))


def wald_test(beta, cov, names, rows):
    """Joint Wald test p-value that every linear combination in rows is zero."""
    c = np.vstack([contrast_vector(names, w) for w in rows])
    theta = c @ beta
    stat = float(theta @ np.linalg.pinv(c @ cov @ c.T) @ theta)
    return float(stats.chi2.sf(stat, len(rows)))


def did_frame(trials):
    """The evaluation trials with phase and condition as categoricals for the DiD models."""
    d = trials.rename(columns={"correct_calc": "correct"})
    d["phase"] = pd.Categorical(d.phase, ["baseline", "testing"])
    d["group"] = pd.Categorical(d.group, GROUPS)
    d["message_id"] = d.message_id.astype(str)
    return d


DID_FORMULA = ("correct ~ C(phase, Treatment(reference='baseline')) "
               "* C(group, Treatment(reference='control'))")


def interaction(names, group):
    """The phase(testing) x condition(group) coefficient name."""
    return next(n for n in names if ":" in n and "T.testing" in n and f"T.{group}" in n)


def fit_did_glmm(d):
    """Trial-level DiD logistic model with crossed random intercepts for participant and message,
    fitted by variational Bayes. Returns the DiD contrasts on the log-odds scale."""
    model = BinomialBayesMixedGLM.from_formula(
        DID_FORMULA, {"participant": "0 + C(subject)", "message": "0 + C(message_id)"}, d)
    result = model.fit_vb()
    names = list(model.exog_names)
    mean = dict(zip(names, np.asarray(result.fe_mean, dtype=float)))
    sd = dict(zip(names, np.asarray(result.fe_sd, dtype=float)))
    pt, plain = interaction(names, "pt"), interaction(names, "plain")
    # fit_vb gives marginal posterior SDs only, so PT - Plain assumes independent coefficients.
    return {"pt_control": normal_test(mean[pt], sd[pt]),
            "pt_plain": normal_test(mean[pt] - mean[plain], math.sqrt(sd[pt] ** 2 + sd[plain] ** 2)),
            "plain_control": normal_test(mean[plain], sd[plain])}


def fit_did_gee(d):
    """Participant-clustered logistic GEE DiD (exchangeable correlation) for the sensitivity analysis."""
    result = smf.gee(DID_FORMULA, groups="subject", data=d, family=sm.families.Binomial(),
                     cov_struct=sm.cov_struct.Exchangeable()).fit()
    names = list(result.params.index)
    beta, cov = result.params.to_numpy(), result.cov_params().to_numpy()
    pt, plain = interaction(names, "pt"), interaction(names, "plain")
    return {"pt_control": contrast(beta, cov, names, {pt: 1.0}),
            "pt_plain": contrast(beta, cov, names, {pt: 1.0, plain: -1.0})}


def two_way_cluster_cov(x, resid, weights, cluster1, cluster2):
    """Sandwich covariance of a GLM fit clustered by participant and by message (Cameron, Gelbach
    and Miller), with a small-sample correction per clustering."""
    bread = np.linalg.pinv(x.T @ (weights[:, None] * x))
    n, k = x.shape

    def meat(clusters):
        labels = pd.Series(clusters).astype(str).to_numpy()
        unique = pd.unique(labels)
        m = np.zeros((k, k))
        for c in unique:
            idx = labels == c
            score = x[idx].T @ resid[idx]
            m += np.outer(score, score)
        g = len(unique)
        return (g / (g - 1)) * ((n - 1) / (n - k)) * m

    pair = np.array([f"{a}::{b}" for a, b in zip(cluster1, cluster2)], dtype=object)
    return bread @ (meat(cluster1) + meat(cluster2) - meat(pair)) @ bread


def fit_logit(x, y, subject, message):
    """Logistic regression by Newton-Raphson with participant-and-message clustered covariance."""
    beta = np.zeros(x.shape[1])
    for _ in range(300):
        mu = expit(x @ beta)
        w = np.clip(mu * (1 - mu), 1e-8, None)
        step = np.linalg.pinv(x.T @ (w[:, None] * x)) @ (x.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    mu = expit(x @ beta)
    w = np.clip(mu * (1 - mu), 1e-8, None)
    return beta, two_way_cluster_cov(x, y - mu, w, subject, message)


def ols_hc3(x, y):
    xtxi = np.linalg.pinv(x.T @ x)
    beta = xtxi @ x.T @ y
    leverage = np.sum((x @ xtxi) * x, axis=1)
    scaled = (y - x @ beta) / np.clip(1 - leverage, 1e-8, None)
    return beta, xtxi @ (x.T @ ((scaled ** 2)[:, None] * x)) @ xtxi


def rcs_raw(x, knots):
    """Restricted cubic spline basis with one linear and K-2 nonlinear terms."""
    x = np.asarray(x, float)
    scale = (knots[-1] - knots[0]) ** 2
    out = [(x - knots[0]) / (knots[-1] - knots[0])]
    last_gap = knots[-1] - knots[-2]
    for j in range(len(knots) - 2):
        term = (np.maximum(x - knots[j], 0) ** 3
                - np.maximum(x - knots[-2], 0) ** 3 * (knots[-1] - knots[j]) / last_gap
                + np.maximum(x - knots[-1], 0) ** 3 * (knots[-2] - knots[j]) / last_gap) / scale
        out.append(term)
    return np.column_stack(out)


def make_rcs_spec(age):
    """Age spline with knots at the 5/35/65/95th percentiles, standardized over the sample."""
    knots = np.quantile(np.asarray(age, float), [.05, .35, .65, .95])
    raw = rcs_raw(age, knots)
    return {"knots": knots, "center": raw.mean(axis=0), "scale": raw.std(axis=0, ddof=0)}


def rcs_transform(age, spec):
    return (rcs_raw(age, spec["knots"]) - spec["center"]) / spec["scale"]


def moderator_design(d, spec, baseline_mean, edu_cols, message_class):
    """Condition (Plain, PT vs. Control) interacted with message class (trial-level model only),
    centered baseline accuracy, the education columns and the age spline."""
    plain = d.group.eq("plain").astype(float).to_numpy()
    pt = d.group.eq("pt").astype(float).to_numpy()
    columns = {"intercept": np.ones(len(d)), "plain": plain, "pt": pt}
    moderators = {}
    if message_class:
        moderators["true_label"] = d.true_label.astype(float).to_numpy()
    moderators["baseline"] = d.baseline_acc.to_numpy(float) - baseline_mean
    for col in edu_cols:
        moderators[col] = d[col].to_numpy(float)
    for j, b in enumerate(rcs_transform(d.age.to_numpy(), spec).T):
        moderators[f"age{j}"] = b
    for name, m in moderators.items():
        columns.update({name: m, f"plain_{name}": plain * m, f"pt_{name}": pt * m})
    return np.column_stack(list(columns.values())), list(columns)


def moderation_tests(beta, cov, names, edu_cols):
    """Holm-adjusted omnibus condition-by-moderator tests for age, education and baseline, and the
    Holm-adjusted condition contrasts of the baseline interaction."""
    omnibus = {
        "age": wald_test(beta, cov, names, [{f"{g}_age{j}": 1.0} for g in ["plain", "pt"] for j in range(3)]),
        "education": wald_test(beta, cov, names, [{f"{g}_{col}": 1.0} for g in ["plain", "pt"] for col in edu_cols]),
        "baseline": wald_test(beta, cov, names, [{"plain_baseline": 1.0}, {"pt_baseline": 1.0}]),
    }
    baseline = {
        "pt_control": contrast(beta, cov, names, {"pt_baseline": 1})["p"],
        "pt_plain": contrast(beta, cov, names, {"pt_baseline": 1, "plain_baseline": -1})["p"],
        "plain_control": contrast(beta, cov, names, {"plain_baseline": 1})["p"],
    }
    return {"omnibus": dict(zip(omnibus, holm(list(omnibus.values())))),
            "baseline": dict(zip(baseline, holm(list(baseline.values()))))}


def moderation(trials, subj, spec, edu_cols=("lowedu",)):
    """Moderation tests from the trial-level logistic model of post-training correctness (errors
    clustered by participant and message) and from the participant-level OLS model of post
    accuracy (HC3 errors)."""
    post = trials[trials.post.eq(1)]
    baseline_mean = float(subj.baseline_acc.mean())
    x, names = moderator_design(post, spec, baseline_mean, edu_cols, message_class=True)
    beta, cov = fit_logit(x, post.correct_calc.to_numpy(float), post.subject.to_numpy(),
                          post.message_id.to_numpy())
    trial = moderation_tests(beta, cov, names, edu_cols)
    x, names = moderator_design(subj, spec, baseline_mean, edu_cols, message_class=False)
    beta, cov = ols_hc3(x, subj.testing_acc.to_numpy(float))
    return trial, moderation_tests(beta, cov, names, edu_cols)


def mean_ci(x):
    x = np.asarray(x, float)
    mean = float(x.mean())
    se = float(x.std(ddof=1) / math.sqrt(len(x)))
    crit = float(stats.t.ppf(.975, len(x) - 1))
    return mean, mean - crit * se, mean + crit * se, len(x)


SUBGROUP_LEVELS = {"age": ["19-35", "36-55", "56+"], "education": ["Bachelor's+", "No bachelor's"],
                   "baseline": ["0-6/8", "7/8", "8/8"]}


def subgroup_gains(subj):
    """Mean within-participant accuracy gain with t-based 95% CI per subgroup and condition,
    indexed by (axis, level, group)."""
    bands = {
        "age": pd.cut(subj.age, [18, 35, 55, np.inf], labels=SUBGROUP_LEVELS["age"], include_lowest=True),
        "education": pd.Series(np.where(subj.lowedu.eq(1), "No bachelor's", "Bachelor's+"), index=subj.index),
        "baseline": subj.baseline_band,
    }
    rows = []
    for axis, levels in SUBGROUP_LEVELS.items():
        for level in levels:
            z = subj[bands[axis].astype(str).eq(level)]
            for group in GROUPS:
                mean, lo, hi, n = mean_ci(z[z.group.eq(group)].gain)
                rows.append({"axis": axis, "level": level, "group": group, "n": n,
                             "mean_gain": mean, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows).set_index(["axis", "level", "group"])


# ------------------------------------------------------------------------------------------------
# Paper sections
# ------------------------------------------------------------------------------------------------

def study_design(raw, trials):
    section("Study Design and Participants: stimuli")
    clean = {row["id"]: row for row in map(json.loads, CLEAN_HYBRID.open())}
    train = training_trials(raw)
    per_phase = trials.groupby(["subject", "phase"]).agg(n=("true_label", "size"), scam=("true_label", "sum"))
    per_train = train.groupby("subject").agg(n=("scam", "size"), scam=("scam", "sum"))
    show("items per evaluation phase (same for every participant and phase)", the_only(per_phase.n), "0")
    show("  of which scam", the_only(per_phase.scam), "0")
    show("training trials (same for every participant)", the_only(per_train.n), "0")
    show("  of which scam", the_only(per_train.scam), "0")
    pool = [json.loads(line) for line in EXPLAINED_POOL.open()]
    show("explained training pool: scam messages", sum(p["scam"] == 1 for p in pool), "0")
    show("explained training pool: paired benign messages", sum(p["scam"] == 0 for p in pool), "0")

    def pt_share(scam_ids):
        """% of the scam trials whose message has each PT (dataset labels)."""
        has = pd.DataFrame([clean[int(m)]["features"] for m in scam_ids])[PTS].astype(int)
        return {pt: 100 * float(has[pt].mean()) for pt in PTS}

    pct = {"training": pt_share(train[train.scam.eq(1)].message_id)}
    for phase in ["baseline", "testing"]:
        pct[phase] = pt_share(trials[trials.phase.eq(phase) & trials.true_label.eq(1)].message_id)
    tr, evals = pct["training"], [pct["baseline"], pct["testing"]]

    def eval_range(pts):
        vals = [e[p] for e in evals for p in pts]
        return min(vals), max(vals)

    core = ["Authority and Impersonation", "Urgency and Scarcity", "Pretext and Trust"]
    lo, hi = eval_range(core)
    show("Authority, Urgency, Pretext: % of training scams (lowest)", min(tr[p] for p in core), "0")
    show("Authority, Urgency, Pretext: % of evaluation scams, lowest", lo, "0")
    show("Authority, Urgency, Pretext: % of evaluation scams, highest", hi, "0")
    mid = ["Phantom Riches", "Fear and Intimidation"]
    lo, hi = eval_range(mid)
    show("Phantom Riches, Fear: % of training scams (lowest)", min(tr[p] for p in mid), "0")
    show("Phantom Riches, Fear: % of training scams (highest)", max(tr[p] for p in mid), "0")
    show("Phantom Riches, Fear: % of evaluation scams, lowest", lo, "0")
    show("Phantom Riches, Fear: % of evaluation scams, highest", hi, "0")
    lo, hi = eval_range(["Reciprocity"])
    show("Reciprocity: % of training scams", tr["Reciprocity"], "0")
    show("Reciprocity: % of evaluation scams, lowest", lo, "0")
    show("Reciprocity: % of evaluation scams, highest", hi, "0")
    rare = ["Liking", "Consistency", "Social Proof"]
    show("Liking, Consistency, Social Proof: max % of scam trials (any phase)",
         max(pct[ph][p] for ph in pct for p in rare), "0.0")
    show("message-level trials, evaluation + training (abstract, intro, conclusion)", len(trials) + len(train), "0")


def recruitment(raw, trials, subj):
    section("Recruitment and Screening")
    minutes = pd.concat(raw.values()).groupby("subject").time_elapsed.max() / 60000  # start to final screen
    pay = 2 + 0.10 * trials.groupby("subject").correct_calc.sum()  # stated scheme; payments are not logged
    show("mean pay ($2 + $0.10 per correct evaluation answer, $)", pay.mean(), "0.00")
    show("mean completion time (minutes)", minutes.mean(), "0.0")
    show("mean pay / mean completion time ($ per hour)", pay.mean() / (minutes.mean() / 60), "0")
    n_eval = {}
    for f in sorted(DATA_DIR.glob("*.json")):
        sid = f.stem.split("_")[1]
        n = sum(t["trial_type"] == "html-slider-response" for t in json.loads(f.read_text()))
        n_eval[sid] = max(n_eval.get(sid, 0), n)
    incomplete = {s for s, n in n_eval.items() if n < 16}
    assert incomplete == INCOMPLETE, incomplete
    show("responses collected (distinct participant sessions)", len(n_eval), "0")
    show("excluded: incomplete (fewer than 16 evaluation decisions)", len(incomplete), "0")
    show("participants analyzed", len(subj), "0")
    for g in GROUPS:
        show(f"  {LABELS[g]}", subj.group.eq(g).sum(), "0")


def demographics(subj):
    n = len(subj)
    age = pd.cut(subj.age, [18, 25, 35, 45, 55, 65, 100], right=False,
                 labels=["18--24", "25--34", "35--44", "45--54", "55--64", "65+"])

    def count(series, level):
        k = int((series == level).sum())
        return f"{k} ({100 * k / n:.1f})"

    edu = [("highschool", "High school"), ("college", "Some college"),
           ("bachelor", "Bachelor's degree"), ("graduate", "Graduate degree")]
    ages = ["18--24", "25--34", "35--44", "45--54", "55--64", "65+"]
    rows = [(a, [count(age, a)]) for a in ages]
    rows += [(label, [count(subj.education, key)]) for key, label in edu]
    table("Table 4: Selected demographics (Age and Education blocks)", ["Level", "N (%)"], rows)

    def full(series, level, label):
        k = int((series == level).sum())
        return label, [str(k), f"{100 * k / n:.1f}"]

    rows = [
        full(subj.gender, "female", "Gender: Female"),
        full(subj.gender, "male", "Gender: Male"),
        full(subj.gender, "prefer_not_to_say", "Gender: Prefer not to say"),
    ]
    rows += [full(age, a, f"Age: {a}") for a in ages]
    rows += [full(subj.education, key, f"Education: {label}") for key, label in edu]
    rows += [full(subj.english, 5, "English Fluency: Fluent (5/5)"),
             full(subj.english, 4, "English Fluency: Proficient (4/5)")]
    races = [("white", "White"), ("black", "Black"), ("more_than_one", "Multiracial"), ("asian", "Asian"),
             ("none_of_above", "Other"), ("prefer_not_to_say", "Prefer not to say")]
    rows += [full(subj.race, key, f"Race/Ethnicity: {label}") for key, label in races]
    table("Table 21: Full demographics", ["Category: Response", "N", "%"], rows)


def t_cell(r):
    return f"{fmt(r['t'], '0.000')}({r['df']})"


def detection(long, d):
    acc = paired_change(long, "accuracy", 100)
    rows = []
    for g in GROUPS:
        x = acc[g]
        rows.append((LABELS[g], [fmt(x["n"], "0"), fmt(x["base"], "0.00"), fmt(x["post"], "0.00"),
                                 fmt(x["delta"], "+0.00"), t_cell(x), fmt(x["p"], ".000"),
                                 fmt(x["dz"], "0.000")]))
    table("Table 5 Panel A: Condition-level change in accuracy (%)",
          ["Group", "n", "Baseline", "Post", "Delta(pp)", "t(df)", "p", "d_z"], rows)

    did = fit_did_glmm(d)
    holm_p = dict(zip(["pt_control", "pt_plain"], holm([did["pt_control"]["p"], did["pt_plain"]["p"]])))
    rows = []
    for key, label in [("pt_control", "PT - Control"), ("pt_plain", "PT - Plain"),
                       ("plain_control", "Plain - Control")]:
        x = did[key]
        ci = f"[{fmt(np.exp(x['ci_low']), '0.00')}, {fmt(np.exp(x['ci_high']), '0.00')}]"
        holm_cell = fmt(holm_p[key], ".0000") if key in holm_p else "--"
        rows.append((label, [fmt(np.exp(x["estimate"]), "0.000"), ci, fmt(x["p"], ".0000"), holm_cell]))
    table("Table 5 Panel B: Trial-level DiD contrasts (logistic mixed-effects model)",
          ["Contrast", "OR", "95% CI", "p", "Holm p"], rows)

    section("Detection Performance (text)")
    show("trial-level decisions in the DiD model", len(d), "0")
    show("participants in the DiD model", d.subject.nunique(), "0")
    show("PT - Control OR (text)", np.exp(did["pt_control"]["estimate"]), "0.00")
    show("PT - Control Holm p (text)", holm_p["pt_control"], ".000")
    show("PT - Plain OR (text)", np.exp(did["pt_plain"]["estimate"]), "0.00")
    show("PT - Plain 95% CI low (text)", np.exp(did["pt_plain"]["ci_low"]), "0.00")
    show("PT - Plain 95% CI high (text)", np.exp(did["pt_plain"]["ci_high"]), "0.00")
    show("PT accuracy before training, as a proportion (abstract, intro)", acc["pt"]["base"] / 100, "0.000")
    show("PT accuracy after training, as a proportion (abstract, intro)", acc["pt"]["post"] / 100, "0.000")
    show("  paired t-test p (abstract, intro, conclusion)", acc["pt"]["p"], "0.000")
    return did


def error_types(trials, long):
    fpr, fnr = paired_change(long, "fpr", 100), paired_change(long, "fnr", 100)
    rows = []
    for g in GROUPS:
        vals = [fpr[g]["base"], fpr[g]["post"], fpr[g]["delta"], fnr[g]["base"], fnr[g]["post"], fnr[g]["delta"]]
        rows.append((LABELS[g], [fmt(v, p) for v, p in zip(vals, ["0.00", "0.00", "+0.00"] * 2)]))
    table("Table 6: False-positive and false-negative rates (%)",
          ["Condition", "FPR Base", "FPR Post", "FPR Delta", "FNR Base", "FNR Post", "FNR Delta"], rows)

    section("False Positives and False Negatives (text)")
    for metric in ["fpr", "fnr"]:
        x = change_contrast(long, metric, "pt", "control")
        name = metric.upper()
        show(f"{name} change, PT - Control (pp, Welch)", 100 * x["estimate"], "0.00")
        show("  95% CI low", 100 * x["ci_low"], "0.00")
        show("  95% CI high", 100 * x["ci_high"], "0.00")
        show("  p", x["p"], ".000")
    # Benign trials: logit of a correct answer on phase x condition, clustered by participant and
    # message; a false alarm is the complement, so its odds ratio is the inverse.
    ham = trials[trials.true_label.eq(0)]
    plain = ham.group.eq("plain").astype(float).to_numpy()
    pt = ham.group.eq("pt").astype(float).to_numpy()
    post = ham.post.astype(float).to_numpy()
    x = np.column_stack([np.ones(len(ham)), post, plain, pt, plain * post, pt * post])
    beta, cov = fit_logit(x, ham.correct_calc.to_numpy(float), ham.subject.to_numpy(), ham.message_id.to_numpy())
    fa = contrast(beta, cov, ["intercept", "post", "plain", "pt", "plain_post", "pt_post"], {"pt_post": 1})
    show("false-alarm OR, PT - Control (benign trials, two-way clustered logit)", np.exp(-fa["estimate"]), "0.00")
    show("  p", fa["p"], ".000")


def response_time(trials):
    section("Response Time (text)")
    t = trials[(trials.rt >= 500) & (trials.rt <= 120000)].copy()
    t["rt_s"] = t.rt / 1000
    s = t.groupby(["subject", "group", "phase"]).rt_s.mean().unstack().reset_index()
    s["change"] = s.testing - s.baseline
    for g in GROUPS:
        z = s[s.group.eq(g)]
        show(f"{LABELS[g]}: mean RT baseline (s)", z.baseline.mean(), "0.00")
        show(f"{LABELS[g]}: mean RT post (s)", z.testing.mean(), "0.00")
        show(f"{LABELS[g]}: paired t-test p", stats.ttest_rel(z.testing, z.baseline).pvalue)
    changes = [s[s.group.eq(g)].change for g in GROUPS]
    show("ANOVA on RT change across conditions, p", stats.f_oneway(*changes).pvalue, ".000")
    pairwise = [stats.ttest_ind(changes[i], changes[j]).pvalue for i, j in [(0, 1), (0, 2), (1, 2)]]
    show("smallest pairwise t-test p on RT change", min(pairwise), ".000")
    median = t.rt_s.median()
    show("pooled median RT (s)", median, "0.0")
    t["quality"] = ((t.rt_s <= median) & (t.confidence >= 66) & (t.correct_calc == 1)).astype(int)
    q = t.groupby(["subject", "group", "phase"]).quality.mean().unstack().reset_index()
    for g in GROUPS:
        z = q[q.group.eq(g)]
        show(f"{LABELS[g]}: change in correct+fast+confident share (pp)",
             100 * (z.testing - z.baseline).mean(), "0.0")


def subgroups(trials, subj, fig_path):
    section("Subgroup Analysis (main text and Appendix: Subgroup Analysis)")
    spec = make_rcs_spec(subj.age)
    models = dict(zip(["trial-level", "participant-level HC3"], moderation(trials, subj, spec)))
    nc_subj = subj[subj.baseline_correct.lt(8)]
    nc_trial, nc_part = moderation(trials[trials.subject.isin(nc_subj.subject)], nc_subj, spec)
    gains = subgroup_gains(subj)

    post = trials[trials.post.eq(1)]
    show("participant clusters (post-training trials)", post.subject.nunique(), "0")
    show("source-message ID clusters (post-training trials)", post.message_id.nunique(), "0")
    pt_age = [100 * gains.loc[("age", a, "pt"), "mean_gain"] for a in SUBGROUP_LEVELS["age"]]
    for a, v in zip(SUBGROUP_LEVELS["age"], pt_age):
        show(f"PT mean gain, ages {a} (pp)", v, "0.00")
    show("PT mean gain across age groups, lowest (pp)", min(pt_age), "0.00")
    show("PT mean gain across age groups, highest (pp)", max(pt_age), "0.00")
    show("PT mean gain, Bachelor's+ (pp)", 100 * gains.loc[("education", "Bachelor's+", "pt"), "mean_gain"], "0.00")
    show("PT mean gain, no bachelor's (pp)", 100 * gains.loc[("education", "No bachelor's", "pt"), "mean_gain"], "0.00")
    for g, pattern in [("pt", "0"), ("control", "0"), ("plain", "0.00")]:
        show(f"{LABELS[g]} mean gain, baseline 8/8 (pp)", 100 * gains.loc[("baseline", "8/8", g), "mean_gain"], pattern)
    for model, tests in models.items():
        for axis in ["age", "education", "baseline"]:
            show(f"{model}: {axis} moderation omnibus p_Holm", tests["omnibus"][axis], ".000")
    for model, tests in models.items():
        for contrast_name, pattern in zip(["pt_plain", "plain_control", "pt_control"], [".000", ".000", None]):
            show(f"{model}: baseline x {contrast_name.replace('_', '-')} interaction p_Holm",
                 tests["baseline"][contrast_name], pattern)
    show("excluding 8/8: trial-level baseline omnibus p_Holm", nc_trial["omnibus"]["baseline"], ".000")
    show("excluding 8/8: participant-level baseline omnibus p_Holm", nc_part["omnibus"]["baseline"], ".000")
    # Education as an ordered score (0-3) or as three category indicators instead of no bachelor's.
    levels = ["highschool", "college", "bachelor", "graduate"]
    t2, s2 = trials.copy(), subj.copy()
    for d in (t2, s2):
        d["edu_rank"] = d.education.map({e: i for i, e in enumerate(levels)})
        for e in levels[1:]:
            d[f"edu_{e}"] = d.education.eq(e).astype(float)
    for coding, cols in [("ordered", ["edu_rank"]), ("categorical", [f"edu_{e}" for e in levels[1:]])]:
        trial, part = moderation(t2, s2, spec, cols)
        show(f"education coded {coding}: trial-level omnibus p_Holm", trial["omnibus"]["education"])
        show(f"education coded {coding}: participant-level omnibus p_Holm", part["omnibus"]["education"])

    rows = []
    for axis, axis_levels in SUBGROUP_LEVELS.items():
        for level in axis_levels:
            for g in GROUPS:
                x = gains.loc[(axis, level, g)]
                rows.append((f"{axis} {level} {LABELS[g]}",
                             [str(int(x.n)), f"{100 * x.mean_gain:+.2f}",
                              f"[{100 * x.ci_low:+.2f}, {100 * x.ci_high:+.2f}]"]))
    table("Figure 11 data: subgroup sizes (printed in the figure), mean gains and 95% CIs (pp)",
          ["Subgroup", "n", "mean gain", "95% CI"], rows)
    plot_subgroup_gains(gains, fig_path)


def plot_subgroup_gains(gains, path):
    """Figure 11: mean within-participant accuracy gain with 95% CI per subgroup and condition."""
    viz_config.set_paper_style(constrained_layout=False)  # the layout is set by subplots_adjust()
    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9.2, "axes.labelsize": 8.5, "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8, "legend.fontsize": 7.6, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": .65, "axes.grid": True, "grid.alpha": .18,
        "grid.linewidth": .5,
    })
    colors = {"control": "#4C78A8", "plain": "#F58518", "pt": "#54A24B"}
    offsets = {"control": -.19, "plain": 0, "pt": .19}
    panels = [("age", "A. Age", SUBGROUP_LEVELS["age"]),
              ("education", "B. Education", SUBGROUP_LEVELS["education"]),
              ("baseline", "C. Baseline proficiency",
               ["At least 2 errors\n(0-6/8)", "1 error\n(7/8)", "No errors\n(8/8)"])]
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.3), sharey=True)
    for ax, (axis, title, tick_labels) in zip(axes, panels):
        base_x = np.arange(len(tick_labels))
        for group in GROUPS:
            z = gains.xs((axis, group), level=("axis", "group")).loc[SUBGROUP_LEVELS[axis]]
            x = base_x + offsets[group]
            est, lo, hi = (z[c].to_numpy() * 100 for c in ["mean_gain", "ci_low", "ci_high"])
            ax.errorbar(x, est, yerr=[est - lo, hi - est], fmt="o", markersize=3.5, capsize=2.2,
                        elinewidth=.9, color=colors[group], label=LABELS[group])
            for xx, lower, n in zip(x, lo, z.n):
                ax.text(xx, lower - 1.2, f"{int(n)}", ha="center", va="top", fontsize=6.5, color=colors[group])
        ax.axhline(0, color="#666666", ls="--", lw=.75)
        ax.set_title(title, fontweight="bold", loc="left")
        ax.set_xticks(base_x, tick_labels)
        ax.set_ylim(-31, 26)
        ax.set_yticks([-30, -20, -10, 0, 10, 20])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Within-person accuracy gain (pp)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, 0.039),
               columnspacing=.9, handletextpad=.3)
    fig.subplots_adjust(left=.075, right=.995, top=0.899, bottom=0.314, wspace=.16)
    viz_config.save_fig(path, fig=fig, facecolor="white")
    plt.close(fig)


def confidence(long):
    conf = paired_change(long, "confidence", 100)
    rows = []
    for g in GROUPS:
        x = conf[g]
        rows.append((LABELS[g], [fmt(x["base"], "0.00"), fmt(x["post"], "0.00"), fmt(x["delta"], "+0.00"),
                                 t_cell(x), fmt(x["p"], ".000"), fmt(x["dz"], ".000")]))
    table("Table 7: Confidence before and after training (0-100)",
          ["Group", "Baseline", "Post", "Delta", "t(df)", "p", "d_z"], rows)

    section("Confidence and Calibration (text)")
    for a, b in [("plain", "control"), ("pt", "control")]:
        x = change_contrast(long, "confidence", a, b)
        show(f"confidence change, {LABELS[a]} - {LABELS[b]} (points, Welch)", 100 * x["estimate"], "0.00")
        show("  95% CI low", 100 * x["ci_low"], "0.00")
        show("  95% CI high", 100 * x["ci_high"], "0.00")
        show("  p", x["p"], ".000")
    show("Brier-score change, PT - Control p", change_contrast(long, "brier", "pt", "control")["p"], ".000")
    show("Brier-score change, Plain - Control p", change_contrast(long, "brier", "plain", "control")["p"], ".000")


def likert_table(raw):
    rows = []
    for g, df in raw.items():
        z = df[df.trial_type.eq("survey-likert") & df.trial_index.eq(32)].drop_duplicates("subject")
        for resp in z.response:
            rows.append({"group": g, "Helpfulness": resp["Q0"], "Understanding": resp["Q1"],
                         "Trustworthiness": resp["Q2"]})
    return pd.DataFrame(rows)


def preference_choices(raw):
    """One row per participant: assigned condition, preferred explanation style, and the display
    position (1-3) of the chosen style."""
    rows = []
    for group, df in raw.items():
        z = df[(df.trial_index == 33) & df.response.map(lambda x: isinstance(x, dict))].drop_duplicates("subject")
        for _, r in z.iterrows():
            if not isinstance(r.order, list):
                continue
            chosen = r.response.get("preferred")
            version = {d["letter"]: d["version"] for d in r.order}[chosen]
            rows.append({"assigned": group, "preferred": {"control": "control", "v1": "pt", "v2": "plain"}[version],
                         "position": [d["letter"] for d in r.order].index(chosen) + 1})
    return pd.DataFrame(rows)


def plot_likert(likert, path):
    viz_config.set_paper_style()
    colors = sns.color_palette("colorblind", n_colors=3)
    metrics = ["Helpfulness", "Understanding", "Trustworthiness"]
    summary = pd.DataFrame([
        {"Group": LABELS[g], "Metric": m, "Mean": likert.loc[likert.group.eq(g), m].mean(),
         "SE": likert.loc[likert.group.eq(g), m].std() / np.sqrt(likert.group.eq(g).sum())}
        for g in GROUPS for m in metrics])
    fig, ax = plt.subplots(figsize=(3.33, 3.33 / 1.618))
    sns.barplot(data=summary, x="Metric", y="Mean", hue="Group", palette=colors,
                hue_order=[LABELS[g] for g in GROUPS], saturation=1, ax=ax, errorbar=None)
    width = 0.8 / len(GROUPS)
    for i, g in enumerate(GROUPS):
        z = summary[summary.Group.eq(LABELS[g])]
        ax.errorbar(np.arange(len(metrics)) + (i - 1) * width, z.Mean, yerr=z.SE,
                    fmt="none", color="black", capsize=3, alpha=0.7)
    ax.set_ylabel("Mean Rating (1-5)")
    ax.set_xlabel("")
    ax.set_ylim(1, 5)
    ax.legend(title="")
    viz_config.save_fig(path, fig=fig)
    plt.close(fig)


def plot_preference(counts, path):
    viz_config.set_paper_style()
    colors = sns.color_palette("colorblind", n_colors=3)
    order = [LABELS[g] for g in GROUPS]
    data = pd.DataFrame({"Preference": order, "Count": [counts[g] for g in GROUPS]})
    fig, ax = plt.subplots()  # paper style's default 3.3 x 2.04 in, as in the paper's Figure 9
    sns.barplot(data=data, x="Preference", y="Count", palette=colors, order=order,
                hue="Preference", saturation=1, ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fontsize=10)
    ax.set_ylabel("Count")
    ax.set_xlabel("Preferred Explanation Type")
    ax.set_ylim(0, data.Count.max() * 1.15)
    viz_config.save_fig(path, fig=fig)
    plt.close(fig)


def perception(raw, fig_dir):
    section("Helpfulness, Understanding, Trust and Preference (text; Figures 8 and 9)")
    likert = likert_table(raw)
    for g in GROUPS:
        show(f"Likert responses, {LABELS[g]}", likert.group.eq(g).sum(), "0")
    for m in ["Helpfulness", "Understanding", "Trustworthiness"]:
        show(f"{m}: Kruskal-Wallis p", stats.kruskal(*[likert.loc[likert.group.eq(g), m] for g in GROUPS]).pvalue,
             ".000")
    plot_likert(likert, fig_dir / "fig8_likert_summary.pdf")

    choices = preference_choices(raw)
    pref = pd.crosstab(choices.assigned, choices.preferred).reindex(index=GROUPS, columns=GROUPS, fill_value=0)
    total = pref.sum()
    n = int(total.sum())
    show("participants choosing a preferred style", n, "0")
    for g in ["pt", "plain", "control"]:
        show(f"preferred {LABELS[g]}: count", total[g], "0")
        show(f"preferred {LABELS[g]}: %", 100 * total[g] / n, "0.0")
    show("preference by assigned condition, chi-square p", stats.chi2_contingency(pref.to_numpy()).pvalue, ".0000")
    for g in ["pt", "plain", "control"]:
        show(f"{LABELS[g]}-assigned participants preferring PT (%)", 100 * pref.loc[g, "pt"] / pref.loc[g].sum(), "0.0")
    positions = choices.position.value_counts().reindex([1, 2, 3], fill_value=0)
    show("display position vs choice, chi-square p", stats.chisquare(positions.to_numpy()).pvalue, ".000")
    show("User Preferences: overall PT preference rate (%)", 100 * total["pt"] / n, "0")
    plot_preference(total, fig_dir / "fig9_preference_overall.pdf")


def between_condition(did, d):
    rows = []
    for key, label in [("pt_control", "PT vs. Control"), ("pt_plain", "PT vs. Plain")]:
        x = did[key]
        rows.append((label, [fmt(x["estimate"], "0.000"), fmt(np.exp(x["estimate"]), "0.000"),
                             fmt(x["p"], ".0000"), fmt(x["p_one_sided"], ".0000")]))
    table("Table 20: Trial-level difference-in-differences contrasts",
          ["Contrast", "log OR", "OR", "two-sided p", "one-sided p"], rows)

    section("Appendix: Between-Condition Analysis (text)")
    show("trial-level observations", len(d), "0")
    show("participants", d.subject.nunique(), "0")
    show("unique source-message IDs ('unique messages')", d.message_id.nunique(), "0")
    show("decisions per participant (same for every participant)", the_only(d.groupby("subject").size()), "0")
    gee = fit_did_gee(d)
    for key, label, names in [("pt_control", "PT vs. Control", ["log OR", "OR", "two-sided p", "one-sided p"]),
                              ("pt_plain", "PT vs. Plain", ["log OR", "OR", "two-sided p"])]:
        x = gee[key]
        values = [x["estimate"], np.exp(x["estimate"]), x["p"], x["p_one_sided"]]
        for name, v, pattern in zip(names, values, ["0.000", "0.000", ".0000", ".0000"]):
            show(f"GEE sensitivity, {label}: {name}", v, pattern)


def supplementary(trials):
    section("Appendix: User Study Supplementary (text)")
    show("longest evaluation message (words; the stimulus pools cap them at 120)",
         trials.message_text.str.split().str.len().max(), "0")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--fig-dir", type=Path, default=Path("outputs/user_study"),
                        help="directory for the Figure 8, 9 and 11 PDFs")
    args = parser.parse_args()
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw()
    trials, subj = participants(raw, evaluation_trials(raw))
    long = participant_phase_metrics(trials)
    d = did_frame(trials)
    study_design(raw, trials)
    recruitment(raw, trials, subj)
    demographics(subj)
    did = detection(long, d)
    error_types(trials, long)
    response_time(trials)
    subgroups(trials, subj, args.fig_dir / "fig11_subgroup_accuracy_changes.pdf")
    confidence(long)
    perception(raw, args.fig_dir)
    between_condition(did, d)
    supplementary(trials)


if __name__ == "__main__":
    main()
