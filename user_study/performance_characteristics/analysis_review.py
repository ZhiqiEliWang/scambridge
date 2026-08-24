import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy import stats


# This module lives in user_study/performance_characteristics/, so the study
# data and results directories resolve relative to the parent user_study/ dir.
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "user_study_data"
RESULTS_DIR = ROOT / "results"
INCOMPLETE = {"6xx3gg2", "a21b9t8"}
GROUP_FILES = {"control": "control", "plain": "plainv2", "pt": "ptv1"}
RNG = np.random.default_rng(20260813)


def py(v):
    if isinstance(v, dict):
        return {str(k): py(x) for k, x in v.items()}
    if isinstance(v, list):
        return [py(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.ndarray):
        return [py(x) for x in v.tolist()]
    return v


def pnorm(z):
    return float(2 * stats.norm.sf(abs(z)))


def holm(ps):
    ps = np.asarray(ps, dtype=float)
    order = np.argsort(ps)
    out = np.empty_like(ps)
    running = 0.0
    m = len(ps)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * ps[idx])
        out[idx] = min(1.0, running)
    return out.tolist()


def load_group(group, prefix):
    files = sorted(DATA_DIR.glob(f"{prefix}_*.json"))
    rows = []
    file_subjects = []
    for f in files:
        obj = json.loads(f.read_text())
        rows.extend(obj)
        subjects = {r.get("subject") for r in obj if r.get("subject")}
        file_subjects.extend(subjects)
    df = pd.DataFrame(rows)
    df["group"] = group
    return df, files, Counter(file_subjects)


def prepare():
    raw = {}
    audit = {"files": {}, "raw_unique_subjects": {}}
    for group, prefix in GROUP_FILES.items():
        df, files, file_counts = load_group(group, prefix)
        raw[group] = df[~df["subject"].isin(INCOMPLETE)].copy()
        audit["files"][group] = {
            "n_files": len(files),
            "n_subjects": int(raw[group]["subject"].nunique()),
            "subjects_with_multiple_snapshot_files": int(sum(v > 1 for v in file_counts.values())),
            "max_snapshot_files_per_subject": int(max(file_counts.values())),
        }

    eval_frames = []
    key_conflicts = {}
    for group, df in raw.items():
        z = df[df["trial_type"].eq("html-slider-response")].copy()
        z["true_label"] = z["message_type"].combine_first(z["true_label"])
        keep = ["subject", "group", "trial_index", "message_id", "message_text", "choice",
                "confidence", "rt", "true_label", "correct"]
        z = z[keep].drop_duplicates()
        dup = z.groupby(["subject", "trial_index"]).size()
        key_conflicts[group] = {
            "rows_after_exact_dedup": int(len(z)),
            "subject_trial_keys_with_multiple_rows": int((dup > 1).sum()),
            "max_rows_per_subject_trial_key": int(dup.max()),
        }
        z["phase"] = np.where(z["trial_index"].between(4, 11), "baseline",
                              np.where(z["trial_index"].between(24, 31), "testing", None))
        z = z[z["phase"].notna()].copy()
        z["post"] = (z["phase"] == "testing").astype(int)
        z["predicted"] = (z["choice"] == "Report Scam").astype(int)
        z["true_label"] = z["true_label"].astype(int)
        z["correct_calc"] = (z["predicted"] == z["true_label"]).astype(int)
        z["confidence"] = pd.to_numeric(z["confidence"])
        z["rt"] = pd.to_numeric(z["rt"])
        eval_frames.append(z)
    trials = pd.concat(eval_frames, ignore_index=True)
    audit["dedup"] = key_conflicts
    return raw, trials, audit


def subject_table(trials):
    acc = trials.groupby(["subject", "group", "phase"])["correct_calc"].mean().unstack()
    conf = trials.groupby(["subject", "group", "phase"])["confidence"].mean().unstack()
    out = acc.reset_index().rename(columns={"baseline": "baseline_acc", "testing": "testing_acc"})
    out["gain"] = out["testing_acc"] - out["baseline_acc"]
    c = conf.reset_index().rename(columns={"baseline": "baseline_conf", "testing": "testing_conf"})
    out = out.merge(c, on=["subject", "group"], how="left")
    return out


def welch_contrast(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    diff = a.mean() - b.mean()
    va, vb = a.var(ddof=1), b.var(ddof=1)
    se = math.sqrt(va / len(a) + vb / len(b))
    df = (va / len(a) + vb / len(b)) ** 2 / (
        (va / len(a)) ** 2 / (len(a) - 1) + (vb / len(b)) ** 2 / (len(b) - 1)
    )
    t = diff / se
    p = float(2 * stats.t.sf(abs(t), df))
    crit = stats.t.ppf(0.975, df)
    sp = math.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2))
    d = diff / sp
    j = 1 - 3 / (4 * (len(a) + len(b)) - 9)
    return {"diff": diff, "se": se, "df": df, "t": t, "p": p,
            "ci95": [diff - crit * se, diff + crit * se], "hedges_g": j * d}


def permutation_p_gain(subj, left, right, n_perm=50000):
    sub = subj[subj["group"].isin([left, right])].copy()
    vals = sub["gain"].to_numpy()
    labels = sub["group"].to_numpy()
    n_left = int((labels == left).sum())
    observed = vals[labels == left].mean() - vals[labels == right].mean()
    count = 0
    for _ in range(n_perm):
        idx = RNG.permutation(len(vals))
        stat = vals[idx[:n_left]].mean() - vals[idx[n_left:]].mean()
        count += abs(stat) >= abs(observed) - 1e-15
    return (count + 1) / (n_perm + 1)


def design_with_message(df):
    d = df.copy()
    plain = (d["group"] == "plain").astype(float).to_numpy()
    pt = (d["group"] == "pt").astype(float).to_numpy()
    post = d["post"].astype(float).to_numpy()
    msg = pd.get_dummies(d["message_id"].astype(str), prefix="msg", drop_first=True, dtype=float)
    base = pd.DataFrame({
        "intercept": np.ones(len(d)), "plain": plain, "pt": pt,
        "plain_post": plain * post, "pt_post": pt * post,
    }, index=d.index)
    xdf = pd.concat([base, msg.set_axis(d.index)], axis=1)
    return xdf.to_numpy(float), list(xdf.columns)


def design_basic(df):
    d = df.copy()
    plain = (d["group"] == "plain").astype(float).to_numpy()
    pt = (d["group"] == "pt").astype(float).to_numpy()
    post = d["post"].astype(float).to_numpy()
    columns = {
        "intercept": np.ones(len(d)), "post": post, "plain": plain, "pt": pt,
        "plain_post": plain * post, "pt_post": pt * post,
    }
    if d["true_label"].nunique() > 1:
        columns["true_label"] = d["true_label"].astype(float).to_numpy()
    xdf = pd.DataFrame(columns, index=d.index)
    return xdf.to_numpy(float), list(xdf.columns)


def cluster_cov(x, resid_like, weights, clusters, bread_hessian=True):
    if bread_hessian:
        h = x.T @ (weights[:, None] * x)
    else:
        h = x.T @ x
    bread = np.linalg.pinv(h)
    meat = np.zeros((x.shape[1], x.shape[1]))
    for c in pd.unique(clusters):
        idx = np.asarray(clusters == c)
        score = x[idx].T @ resid_like[idx]
        meat += np.outer(score, score)
    m, n, k = len(pd.unique(clusters)), len(x), x.shape[1]
    correction = (m / (m - 1)) * ((n - 1) / (n - k))
    return bread @ meat @ bread * correction


def two_way_cluster_cov(x, resid_like, weights, cluster1, cluster2, bread_hessian=True):
    if bread_hessian:
        h = x.T @ (weights[:, None] * x)
    else:
        h = x.T @ x
    bread = np.linalg.pinv(h)
    n, k = len(x), x.shape[1]

    def corrected_meat(clusters):
        labels = pd.Series(clusters).astype(str).to_numpy()
        unique = pd.unique(labels)
        meat = np.zeros((k, k))
        for c in unique:
            idx = labels == c
            score = x[idx].T @ resid_like[idx]
            meat += np.outer(score, score)
        g = len(unique)
        correction = (g / (g - 1)) * ((n - 1) / (n - k)) if g > 1 else 1.0
        return correction * meat

    pair = np.array([f"{a}::{b}" for a, b in zip(cluster1, cluster2)], dtype=object)
    meat = corrected_meat(cluster1) + corrected_meat(cluster2) - corrected_meat(pair)
    return bread @ meat @ bread


def logistic_cluster(df, outcome="correct_calc"):
    x, names = design_with_message(df)
    y = df[outcome].to_numpy(float)
    beta = np.zeros(x.shape[1])
    for _ in range(100):
        mu = expit(x @ beta)
        w = np.clip(mu * (1 - mu), 1e-8, None)
        step = np.linalg.pinv(x.T @ (w[:, None] * x)) @ (x.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    mu = expit(x @ beta)
    w = np.clip(mu * (1 - mu), 1e-8, None)
    cov = cluster_cov(x, y - mu, w, df["subject"].to_numpy(), True)
    return beta, cov, names


def logistic_two_way(df, outcome="correct_calc"):
    x, names = design_basic(df)
    y = df[outcome].to_numpy(float)
    beta = np.zeros(x.shape[1])
    for _ in range(100):
        mu = expit(x @ beta)
        w = np.clip(mu * (1 - mu), 1e-8, None)
        step = np.linalg.pinv(x.T @ (w[:, None] * x)) @ (x.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    mu = expit(x @ beta)
    w = np.clip(mu * (1 - mu), 1e-8, None)
    cov = two_way_cluster_cov(
        x, y - mu, w, df["subject"].to_numpy(), df["message_id"].to_numpy(), True
    )
    return beta, cov, names


def linear_cluster(df, outcome):
    x, names = design_with_message(df)
    y = df[outcome].to_numpy(float)
    beta = np.linalg.pinv(x) @ y
    resid = y - x @ beta
    cov = cluster_cov(x, resid, np.ones(len(x)), df["subject"].to_numpy(), False)
    return beta, cov, names


def linear_two_way(df, outcome):
    x, names = design_basic(df)
    y = df[outcome].to_numpy(float)
    beta = np.linalg.pinv(x) @ y
    resid = y - x @ beta
    cov = two_way_cluster_cov(
        x, resid, np.ones(len(x)), df["subject"].to_numpy(), df["message_id"].to_numpy(), False
    )
    return beta, cov, names


def contrasts(beta, cov, names, exponentiate=False):
    def one(weights):
        c = np.zeros(len(beta))
        for name, value in weights.items():
            c[names.index(name)] = value
        est = float(c @ beta)
        se = float(math.sqrt(max(0, c @ cov @ c)))
        z = est / se
        lo, hi = est - 1.96 * se, est + 1.96 * se
        out = {"estimate": est, "se": se, "z": z, "p": pnorm(z), "ci95": [lo, hi]}
        if exponentiate:
            out.update({"odds_ratio": math.exp(est), "or_ci95": [math.exp(lo), math.exp(hi)]})
        return out
    return {
        "plain_vs_control_change": one({"plain_post": 1}),
        "pt_vs_control_change": one({"pt_post": 1}),
        "pt_vs_plain_change": one({"pt_post": 1, "plain_post": -1}),
    }


def ols_hc3(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xtxi = np.linalg.pinv(x.T @ x)
    beta = xtxi @ x.T @ y
    resid = y - x @ beta
    leverage = np.sum((x @ xtxi) * x, axis=1)
    scaled = resid / np.clip(1 - leverage, 1e-8, None)
    meat = x.T @ ((scaled ** 2)[:, None] * x)
    cov = xtxi @ meat @ xtxi
    return beta, cov


def baseline_moderation(subj):
    plain = (subj["group"] == "plain").astype(float).to_numpy()
    pt = (subj["group"] == "pt").astype(float).to_numpy()
    b = subj["baseline_acc"].to_numpy(float)
    x = np.column_stack([np.ones(len(subj)), b, plain, pt, b * plain, b * pt])
    names = ["intercept", "baseline", "plain", "pt", "baseline_plain", "baseline_pt"]
    beta, cov = ols_hc3(x, subj["testing_acc"].to_numpy(float))

    c_int = np.array([[0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]], float)
    wald = float((c_int @ beta).T @ np.linalg.pinv(c_int @ cov @ c_int.T) @ (c_int @ beta))
    out = {"omnibus_interaction_wald_chi2": wald, "df": 2,
           "p": float(stats.chi2.sf(wald, 2)), "slopes": {}}
    for g, c in {
        "control": np.array([0, 1, 0, 0, 0, 0]),
        "plain": np.array([0, 1, 0, 0, 1, 0]),
        "pt": np.array([0, 1, 0, 0, 0, 1]),
    }.items():
        est, se = float(c @ beta), float(math.sqrt(c @ cov @ c))
        out["slopes"][g] = {"estimate": est, "se": se, "p": pnorm(est / se)}
    out["pt_vs_plain_slope"] = {}
    c = np.array([0, 0, 0, 0, -1, 1], float)
    est, se = float(c @ beta), float(math.sqrt(c @ cov @ c))
    out["pt_vs_plain_slope"] = {"estimate": est, "se": se, "p": pnorm(est / se),
                                 "ci95": [est - 1.96 * se, est + 1.96 * se]}
    out["predicted_contrasts"] = {}
    for bv in sorted(subj["baseline_acc"].unique()):
        rows = {
            "control": np.array([1, bv, 0, 0, 0, 0], float),
            "plain": np.array([1, bv, 1, 0, bv, 0], float),
            "pt": np.array([1, bv, 0, 1, 0, bv], float),
        }
        entry = {"support_n": subj[subj["baseline_acc"].eq(bv)].groupby("group").size().to_dict(),
                 "predicted": {g: float(r @ beta) for g, r in rows.items()}, "contrasts": {}}
        for label, c in {"pt_minus_plain": rows["pt"] - rows["plain"],
                         "pt_minus_control": rows["pt"] - rows["control"]}.items():
            est, se = float(c @ beta), float(math.sqrt(c @ cov @ c))
            entry["contrasts"][label] = {"estimate": est, "se": se, "p": pnorm(est / se),
                                           "ci95": [est - 1.96 * se, est + 1.96 * se]}
        out["predicted_contrasts"][str(bv)] = entry
    return out


def extract_demographics(raw):
    rows = []
    for group, df in raw.items():
        z = df[(df["trial_index"] == 34) & df["response"].map(lambda x: isinstance(x, dict))]
        z = z.drop_duplicates("subject")
        for _, r in z.iterrows():
            d = r["response"]
            rows.append({"subject": r["subject"], "group": group, "age": int(d["age"]),
                         "gender": d["gender"], "education": d["education"],
                         "race": d["race"], "english": int(d["english_fluency"])})
    return pd.DataFrame(rows)


def quality_audit(raw, trials, subj):
    out = {}
    per_key = trials.groupby(["subject", "phase"]).size().unstack(fill_value=0)
    out["evaluation_trials_per_subject_phase"] = {
        col: {"min": int(per_key[col].min()), "max": int(per_key[col].max())}
        for col in per_key.columns
    }
    out["label_counts_per_phase"] = trials.groupby(["phase", "true_label"]).size().to_dict()
    out["unique_message_sequences"] = {}
    for phase in ["baseline", "testing"]:
        seq = trials[trials["phase"].eq(phase)].sort_values(["subject", "trial_index"]).groupby("subject")["message_id"].apply(tuple)
        out["unique_message_sequences"][phase] = int(seq.nunique())
        out[f"unique_messages_{phase}"] = int(trials[trials["phase"].eq(phase)]["message_id"].nunique())
    base_msgs = set(trials.loc[trials["phase"].eq("baseline"), "message_id"])
    test_msgs = set(trials.loc[trials["phase"].eq("testing"), "message_id"])
    out["messages_shared_across_phases"] = int(len(base_msgs & test_msgs))
    occ = trials.groupby("message_id").size()
    out["message_occurrences"] = {
        "median": float(occ.median()), "p90": float(occ.quantile(.9)), "max": int(occ.max()),
        "singletons": int((occ == 1).sum())}
    out["subject_message_pairs_with_repeats"] = int(
        (trials.groupby(["subject", "message_id"]).size() > 1).sum()
    )

    out["confidence_range"] = [float(trials["confidence"].min()), float(trials["confidence"].max())]
    out["rt_seconds"] = {
        "median": float(trials["rt"].median() / 1000),
        "p01": float(trials["rt"].quantile(.01) / 1000),
        "p99": float(trials["rt"].quantile(.99) / 1000),
        "below_0_5s": int((trials["rt"] < 500).sum()),
        "above_120s": int((trials["rt"] > 120000).sum()),
    }

    completion = []
    external = []
    button_orders = []
    train_rows = []
    for group, df in raw.items():
        for subject, s in df.groupby("subject"):
            end = s["time_elapsed"].dropna()
            if len(end):
                completion.append({"subject": subject, "group": group, "minutes": end.max() / 60000})
            q0 = s[(s["trial_index"] == 0) & s["response"].map(lambda x: isinstance(x, dict))]
            if len(q0):
                external.append((subject, str(q0.iloc[0]["response"].get("Q0"))))
            maps = s["subject_choice_mapping"].dropna()
            if len(maps):
                button_orders.append((subject, tuple(x["label"] for x in maps.iloc[0])))
            tr = s[s["trial_index"].between(13, 22)].copy()
            tr = tr.drop_duplicates(subset=["subject", "trial_index", "message_id", "user_response", "true_label"])
            if len(tr):
                tr["group"] = group
                train_rows.append(tr[["subject", "group", "trial_index", "message_id", "user_response", "true_label"]])
    comp = pd.DataFrame(completion).drop_duplicates("subject")
    out["completion_minutes"] = {
        "median": float(comp["minutes"].median()), "p05": float(comp["minutes"].quantile(.05)),
        "p95": float(comp["minutes"].quantile(.95)), "under_5min": int((comp["minutes"] < 5).sum())}
    ext = pd.DataFrame(external, columns=["subject", "external_id"]).drop_duplicates()
    duplicated_ids = ext.groupby("external_id")["subject"].nunique()
    out["external_participant_id_duplicates_across_subjects"] = int((duplicated_ids > 1).sum())
    bo = pd.DataFrame(button_orders, columns=["subject", "order"]).drop_duplicates("subject")
    out["choice_button_order_counts"] = {" | ".join(k): int(v) for k, v in bo["order"].value_counts().items()}
    train = pd.concat(train_rows, ignore_index=True)
    train_counts = train.groupby(["subject", "group"]).size()
    out["training_trials_per_subject"] = {"min": int(train_counts.min()), "max": int(train_counts.max())}
    out["training_unique_message_sequences_by_group"] = {
        g: int(x.sort_values(["subject", "trial_index"]).groupby("subject")["message_id"].apply(tuple).nunique())
        for g, x in train.groupby("group")
    }
    out["training_rows_contain_stimulus_or_explanation"] = False
    return out


def preference_audit(raw):
    rows = []
    for group, df in raw.items():
        z = df[(df["trial_index"] == 33) & df["response"].map(lambda x: isinstance(x, dict))].drop_duplicates("subject")
        for _, r in z.iterrows():
            order = r.get("order")
            if not isinstance(order, list):
                continue
            chosen = r["response"].get("preferred")
            by_letter = {d["letter"]: d["version"] for d in order}
            by_pos = {d["letter"]: i + 1 for i, d in enumerate(order)}
            ver = by_letter.get(chosen)
            label = {"control": "control", "v1": "pt", "v2": "plain"}.get(ver, ver)
            rows.append({"subject": r["subject"], "assigned": group, "preferred": label,
                         "position": by_pos.get(chosen)})
    d = pd.DataFrame(rows)
    pos_counts = d["position"].value_counts().sort_index().reindex([1, 2, 3], fill_value=0)
    chi_pos = stats.chisquare(pos_counts.to_numpy())
    out = {"n": len(d), "preferred_position_counts": pos_counts.to_dict(),
           "position_bias_chi2": float(chi_pos.statistic), "position_bias_p": float(chi_pos.pvalue),
           "pt_vs_plain_binomial": {}}
    for g in ["all", "control", "plain", "pt"]:
        x = d if g == "all" else d[d["assigned"] == g]
        x = x[x["preferred"].isin(["pt", "plain"])]
        n_pt = int((x["preferred"] == "pt").sum())
        bt = stats.binomtest(n_pt, len(x), .5)
        out["pt_vs_plain_binomial"][g] = {"pt": n_pt, "plain": int(len(x) - n_pt), "p": float(bt.pvalue)}
    return out


def item_audit(trials):
    test = trials[trials["post"].eq(1)]
    rates = test.groupby(["message_id", "group"])["correct_calc"].mean().unstack()
    rates = rates.dropna(subset=["control", "plain", "pt"]).copy()
    rates["pt_minus_plain"] = rates["pt"] - rates["plain"]
    rates["pt_minus_control"] = rates["pt"] - rates["control"]
    out = {}
    for col in ["pt_minus_plain", "pt_minus_control"]:
        vals = rates[col]
        w = stats.wilcoxon(vals, alternative="two-sided", zero_method="wilcox") if len(vals) and np.any(vals != 0) else None
        out[col] = {"n_messages_shared_all_groups": int(len(vals)),
                    "mean": float(vals.mean()) if len(vals) else np.nan,
                    "min": float(vals.min()) if len(vals) else np.nan,
                    "max": float(vals.max()) if len(vals) else np.nan,
                    "n_positive": int((vals > 0).sum()), "n_equal": int((vals == 0).sum()),
                    "n_negative": int((vals < 0).sum()), "wilcoxon_p": None if w is None else float(w.pvalue)}
    return out


def completion_table(raw):
    rows = []
    for group, df in raw.items():
        for subject, s in df.groupby("subject"):
            t = s["time_elapsed"].dropna()
            if len(t):
                rows.append({"subject": subject, "group": group, "minutes": float(t.max() / 60000)})
    return pd.DataFrame(rows).sort_values("minutes").drop_duplicates("subject", keep="last")


def main():
    raw, trials, audit = prepare()
    subj = subject_table(trials)

    audit["quality"] = quality_audit(raw, trials, subj)
    audit["groups"] = subj.groupby("group").size().to_dict()
    audit["n_eval_trials"] = len(trials)
    audit["n_complete_subjects"] = subj["subject"].nunique()

    # Baseline randomization check and demographic balance.
    base_samples = [subj[subj["group"] == g]["baseline_acc"] for g in ["control", "plain", "pt"]]
    fbase = stats.f_oneway(*base_samples)
    demos = extract_demographics(raw)
    fage = stats.f_oneway(*[demos[demos["group"] == g]["age"] for g in ["control", "plain", "pt"]])
    gender_tab = pd.crosstab(demos["group"], demos["gender"])
    gender_chi = stats.chi2_contingency(gender_tab)
    balance = {
        "baseline_accuracy": {"means": subj.groupby("group")["baseline_acc"].mean().to_dict(),
                              "F": float(fbase.statistic), "p": float(fbase.pvalue)},
        "age": {"means": demos.groupby("group")["age"].mean().to_dict(), "F": float(fage.statistic), "p": float(fage.pvalue)},
        "gender_chi2": float(gender_chi.statistic), "gender_p": float(gender_chi.pvalue),
    }

    desc = subj.groupby("group").agg(n=("subject", "size"), baseline=("baseline_acc", "mean"),
                                      testing=("testing_acc", "mean"), gain=("gain", "mean"),
                                      gain_sd=("gain", "std")).to_dict("index")
    pairs = [("pt", "control"), ("plain", "control"), ("pt", "plain")]
    gain_tests = {}
    ps = []
    for a, b in pairs:
        res = welch_contrast(subj[subj["group"] == a]["gain"], subj[subj["group"] == b]["gain"])
        res["permutation_p_50000"] = permutation_p_gain(subj, a, b)
        gain_tests[f"{a}_minus_{b}"] = res
        ps.append(res["p"])
    for key, padj in zip(gain_tests, holm(ps)):
        gain_tests[key]["holm_p"] = padj

    beta, cov, names = logistic_cluster(trials)
    mixed_like = {"all_trials": contrasts(beta, cov, names, True)}
    for label, name in [(0, "ham_only"), (1, "scam_only")]:
        b, c, n = logistic_cluster(trials[trials["true_label"].eq(label)].copy())
        mixed_like[name] = contrasts(b, c, n, True)

    two_way = {}
    b, c, n = logistic_two_way(trials)
    two_way["all_trials"] = contrasts(b, c, n, True)
    for label, name in [(0, "ham_only"), (1, "scam_only")]:
        b, c, n = logistic_two_way(trials[trials["true_label"].eq(label)].copy())
        two_way[name] = contrasts(b, c, n, True)

    work = trials.copy()
    work["brier"] = (work["confidence"] / 100 - work["correct_calc"]) ** 2
    work["log_rt"] = np.log(work["rt"] / 1000)
    continuous = {}
    for outcome in ["confidence", "brier", "log_rt"]:
        b, c, n = linear_cluster(work, outcome)
        b2, c2, n2 = linear_two_way(work, outcome)
        continuous[outcome] = {
            "message_fixed_subject_clustered": contrasts(b, c, n, False),
            "participant_and_message_two_way_clustered": contrasts(b2, c2, n2, False),
        }
    sens = work[(work["rt"] >= 500) & (work["rt"] <= 120000)].copy()
    b, c, n = linear_cluster(sens, "log_rt")
    b2, c2, n2 = linear_two_way(sens, "log_rt")
    continuous["log_rt_0_5_to_120s_sensitivity"] = {
        "message_fixed_subject_clustered": contrasts(b, c, n, False),
        "participant_and_message_two_way_clustered": contrasts(b2, c2, n2, False),
    }

    # Quality sensitivity: exclude participants completing the full study in under 5 minutes.
    comp = completion_table(raw)
    retained = set(comp.loc[comp["minutes"] >= 5, "subject"])
    subj_q = subj[subj["subject"].isin(retained)].copy()
    trials_q = trials[trials["subject"].isin(retained)].copy()
    quality_sensitivity = {"retained_n": int(len(subj_q)), "excluded_n": int(len(subj) - len(subj_q)),
                           "gain_contrasts": {}, "trial_level_two_way": {}}
    for a, bname in pairs:
        quality_sensitivity["gain_contrasts"][f"{a}_minus_{bname}"] = welch_contrast(
            subj_q[subj_q["group"] == a]["gain"], subj_q[subj_q["group"] == bname]["gain"]
        )
    b, c, n = logistic_two_way(trials_q)
    quality_sensitivity["trial_level_two_way"] = contrasts(b, c, n, True)

    results = {
        "audit": audit,
        "balance": balance,
        "descriptive": desc,
        "gain_difference_in_differences": gain_tests,
        "trial_level_logistic_message_fixed_subject_clustered": mixed_like,
        "trial_level_logistic_participant_and_message_two_way_clustered": two_way,
        "continuous_message_fixed_subject_clustered": continuous,
        "quality_sensitivity_excluding_under_5min": quality_sensitivity,
        "baseline_moderation_exploratory": baseline_moderation(subj),
        "item_level_exploratory": item_audit(trials),
        "preference": preference_audit(raw),
    }
    out_path = RESULTS_DIR / "user_study_reanalysis" / "review_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(py(results), indent=2))
    print(json.dumps(py(results), indent=2))


if __name__ == "__main__":
    main()
