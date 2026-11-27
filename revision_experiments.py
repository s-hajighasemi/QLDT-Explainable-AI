"""
Revision experiments for manuscript inventions-4587964.
The analysis settings, the comparison scores and the five inferential paired
comparisons (PRE_SPECIFIED below) were fixed on 2026-10-02 before the analyses
were run. The paired comparison of mu_final with mu_rule was added afterwards;
it is reported separately and is not part of the Holm family.
Uses the ORIGINAL, unmodified qldt_plus.py / run_cv.py from the reproducibility
package. Only new analyses are implemented here.
Outputs: results/oof_<dataset>_theta<θ>.csv, results/summary.json
"""
import json, os, sys, math, time
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.isotonic import IsotonicRegression
from scipy import stats

from run_cv import load_diabetes, load_banknote
from qldt_plus import (build_qldt_plus, select_threshold, eval_path,
                       normalize_row, evidence, rho as rho_fn, collect_leaves)

SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
THETAS = [0.50, 0.525, 0.55, 0.575, 0.60]
PRIMARY_THETA = 0.55
COVS = [0.2, 0.4, 0.6, 0.8, 1.0]
PRE_SPECIFIED = ["delta", "r", "delta_r", "soft_path", "isotonic"]   # Holm family
ADDITIONAL = ["mu_rule"]                                             # reported separately
OUT = "results"
os.makedirs(OUT, exist_ok=True)


# ----------------------------------------------------------------- model ---
def fit(Xtr, ytr, feats, theta):
    m = build_qldt_plus(Xtr, ytr, feats, theta)
    tau = select_threshold(m, Xtr, ytr)
    nrs = [normalize_row(r, m["normalizers"], feats) for r in Xtr]
    leaves = m["L1"] + m["L0"]
    info = []
    for l in leaves:
        E, N = evidence(l.path, nrs, ytr)
        info.append(dict(path=l.path, label=int(l.label), rho=l.rho_p, E=E, N=N))
    return m, tau, info


def reestimate_rho(info, X, y, m, feats):
    """rho_p for the SAME leaves, estimated on another sample (honest)."""
    nrs = [normalize_row(r, m["normalizers"], feats) for r in X]
    out = []
    for d in info:
        E, N = evidence(d["path"], nrs, y)
        out.append(rho_fn(E, N))
    return out


def components(m, tau, info, raw, feats, rho_override=None):
    nr = normalize_row(raw, m["normalizers"], feats)
    acts = np.array([eval_path(d["path"], nr) for d in info])
    labels = np.array([d["label"] for d in info])
    rhos = np.array(rho_override if rho_override is not None else [d["rho"] for d in info])
    e = acts[labels == 1].sum()
    yhat = 1 if e > tau else 0
    mask = labels == yhat
    a = acts[mask]
    mu_rule = a.sum()
    rp = rhos[mask] if yhat == 1 else 1 - rhos[mask]
    r = (a * rp).sum() / mu_rule if mu_rule > 0 else 0.5   # same fallback as run_cv.py
    delta = (e - tau) / (1 - tau) if yhat == 1 else (tau - e) / tau
    delta = min(1.0, max(0.0, delta))
    q = (acts * rhos).sum()                                   # soft path probability
    soft = q if yhat == 1 else 1 - q
    return dict(e=e, yhat=yhat, mu_rule=mu_rule, r=r, delta=delta,
                D=abs(e - tau), mu_final=(mu_rule + r + delta) / 3, soft=soft,
                partition=acts.sum())


def inner_isotonic(Xtr, ytr, feats, theta, seed):
    """Isotonic map [e] -> P(y=1), fitted on inner-5-fold OOF scores of the
    outer training fold (never sees the outer test fold)."""
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    sc, ys = [], []
    idx = np.arange(len(ytr))
    for a, b in skf.split(idx, ytr):
        mi, ti, inf = fit([Xtr[i] for i in a], [ytr[i] for i in a], feats, theta)
        for i in b:
            sc.append(components(mi, ti, inf, Xtr[i], feats)["e"]); ys.append(ytr[i])
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
    iso.fit(sc, ys)
    return iso


# ---------------------------------------------------------------- metrics --
def aurc(score, err, idx):
    order = np.lexsort((idx, -score))           # desc score, ties by index
    e = err[order]
    risks = np.cumsum(e) / np.arange(1, len(e) + 1)
    return risks.mean()


def at_coverage(score, err, y, yhat, idx, cov):
    order = np.lexsort((idx, -score))
    k = max(1, int(cov * len(score)))
    s = order[:k]
    yy, yh = y[s], yhat[s]
    rec = []
    for c in (0, 1):
        m = yy == c
        rec.append((yh[m] == c).mean() if m.any() else np.nan)
    return dict(risk=err[s].mean(), bal_acc=np.nanmean(rec), rec0=rec[0], rec1=rec[1],
                share_pred0=(yh == 0).mean(), n=k)


def auroc(score, correct):
    if correct.all() or (~correct).all():
        return np.nan
    return stats.mannwhitneyu(score[correct], score[~correct]).statistic / (correct.sum() * (~correct).sum())


# ------------------------------------------------------------------- runs --
def run_dataset(loader, name, theta, full=True):
    X, y, feats = loader()
    rows, folds_meta = [], []
    for seed in SEEDS:
        skf = StratifiedKFold(5, shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(skf.split(np.arange(len(y)), y)):
            Xtr = [X[i] for i in tr]; ytr = [y[i] for i in tr]
            m, tau, info = fit(Xtr, ytr, feats, theta)
            s = np.array([d["E"] + d["N"] for d in info])
            meta = dict(seed=seed, fold=k, tau=tau, n_train=len(tr), n_test=len(te),
                        n_leaves=len(info), n_leaves1=int(sum(d["label"] for d in info)),
                        mean_len=float(np.mean([len(d["path"]) for d in info])),
                        s_min=float(s.min()), s_med=float(np.median(s)), s_sum=float(s.sum()))
            iso = None; honest = None
            if full:
                iso = inner_isotonic(Xtr, ytr, feats, theta, seed)
                # honest split: tree on A, rho on A vs B
                A, B = train_test_split(np.arange(len(tr)), test_size=0.5, stratify=ytr, random_state=seed)
                XA = [Xtr[i] for i in A]; yA = [ytr[i] for i in A]
                XB = [Xtr[i] for i in B]; yB = [ytr[i] for i in B]
                mA, tA, infA = fit(XA, yA, feats, theta)
                rhoB = reestimate_rho(infA, XB, yB, mA, feats)
                meta["honest_leaves"] = [dict(label=d["label"], rhoA=d["rho"], rhoB=rb,
                                              len=len(d["path"])) for d, rb in zip(infA, rhoB)]
                honest = (mA, tA, infA, rhoB)
            folds_meta.append(meta)
            for i in te:
                c = components(m, tau, info, X[i], feats)
                row = dict(seed=seed, fold=k, idx=int(i), y=y[i], tau=tau, **c)
                if full:
                    p = float(iso.predict([c["e"]])[0])
                    row["iso"] = p if c["yhat"] == 1 else 1 - p
                    mA, tA, infA, rhoB = honest
                    ca = components(mA, tA, infA, X[i], feats)
                    cb = components(mA, tA, infA, X[i], feats, rho_override=rhoB)
                    row.update(h_yhat=ca["yhat"], h_final_A=ca["mu_final"], h_final_B=cb["mu_final"],
                               h_rA=ca["r"], h_rB=cb["r"])
                rows.append(row)
    return rows, folds_meta


def to_arrays(rows):
    keys = rows[0].keys()
    return {k: np.array([r[k] for r in rows]) for k in keys}


SCORES = {
    "S3_mu_final": lambda a: a["mu_final"],
    "delta": lambda a: a["delta"],
    "mu_rule": lambda a: a["mu_rule"],
    "r": lambda a: a["r"],
    "delta_r": lambda a: (a["delta"] + a["r"]) / 2,
    "murule_r": lambda a: (a["mu_rule"] + a["r"]) / 2,
    "soft_path": lambda a: a["soft"],
    "isotonic": lambda a: a["iso"],
}


def per_seed(a, scorefn):
    out = []
    for sd in SEEDS:
        m = a["seed"] == sd
        err = (a["y"][m] != a["yhat"][m]).astype(float)
        out.append(aurc(scorefn(a)[m] if callable(scorefn) else scorefn[m], err, a["idx"][m]))
    return np.array(out)


def per_fold(a, sc):
    out = []
    for sd in SEEDS:
        for k in range(5):
            m = (a["seed"] == sd) & (a["fold"] == k)
            err = (a["y"][m] != a["yhat"][m]).astype(float)
            out.append(aurc(sc[m], err, a["idx"][m]))
    return np.array(out)


def corrected_t(diffs, n_train, n_test):
    J = len(diffs); mu = diffs.mean(); var = diffs.var(ddof=1)
    t = mu / math.sqrt((1 / J + n_test / n_train) * var) if var > 0 else np.nan
    p = 2 * stats.t.sf(abs(t), J - 1)
    return float(mu), float(t), float(p)


def holm_adjust(pvalues):
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def cluster_bootstrap(a, sc1, sc2, B=2000, rng=None):
    rng = rng or np.random.default_rng(12345)
    n = a["idx"].max() + 1
    # per seed, arrays indexed by instance id
    by_seed = []
    for sd in SEEDS:
        m = a["seed"] == sd
        o = np.argsort(a["idx"][m])
        err = (a["y"][m] != a["yhat"][m]).astype(float)[o]
        by_seed.append((sc1[m][o], sc2[m][o], err))
    stat = []
    for _ in range(B):
        s = rng.integers(0, n, n)
        d = []
        for x1, x2, e in by_seed:
            idx = np.arange(n)  # tie-break by resample position
            d.append(aurc(x1[s], e[s], idx) - aurc(x2[s], e[s], idx))
        stat.append(np.mean(d))
    return [float(np.percentile(stat, 2.5)), float(np.percentile(stat, 97.5))]


def summarize(a, meta, name):
    res = {"n_instances": int(a["idx"].max() + 1)}
    err_all = a["y"] != a["yhat"]
    # predictive per seed
    acc, f1 = [], []
    for sd in SEEDS:
        m = a["seed"] == sd
        yy, yh = a["y"][m], a["yhat"][m]
        acc.append((yy == yh).mean())
        tp = ((yh == 1) & (yy == 1)).sum(); fp = ((yh == 1) & (yy == 0)).sum(); fn = ((yh == 0) & (yy == 1)).sum()
        f1.append(2 * tp / (2 * tp + fp + fn))
    acc, f1 = np.array(acc), np.array(f1)
    res["acc_per_seed"] = acc.round(4).tolist(); res["f1_per_seed"] = f1.round(4).tolist()
    res["acc_mean_sd"] = [acc.mean(), acc.std(ddof=1), acc.std(ddof=0)]
    res["f1_mean_sd"] = [f1.mean(), f1.std(ddof=1), f1.std(ddof=0)]
    res["seed42_z_acc_f1_sampleSD"] = [(acc[0] - acc.mean()) / acc.std(ddof=1), (f1[0] - f1.mean()) / f1.std(ddof=1)]
    # partition + evidence mass
    res["max_partition_dev"] = float(np.abs(a["partition"] - 1).max())
    res["evidence_mass_min"] = float(min(m_["s_min"] for m_ in meta))
    res["evidence_mass_min_per_seed"] = [float(min(m_["s_min"] for m_ in meta if m_["seed"] == sd)) for sd in SEEDS]
    res["evidence_mass_sum_equals_ntrain"] = bool(all(abs(m_["s_sum"] - m_["n_train"]) < 1e-6 for m_ in meta))
    res["n_leaves_range"] = [min(m_["n_leaves"] for m_ in meta), max(m_["n_leaves"] for m_ in meta)]
    res["tau_mean_sd"] = [float(np.mean([m_["tau"] for m_ in meta])), float(np.std([m_["tau"] for m_ in meta], ddof=1))]
    # correlations
    cor = {}
    for grp, m in [("pooled", np.ones_like(err_all, bool)), ("yhat0", a["yhat"] == 0), ("yhat1", a["yhat"] == 1)]:
        M = np.vstack([a["mu_rule"][m], a["r"][m], a["delta"][m]])
        cor[grp] = dict(pearson=np.corrcoef(M).round(4).tolist(),
                        spearman=stats.spearmanr(M.T).statistic.round(4).tolist(), n=int(m.sum()))
    res["correlations_mu_r_delta"] = cor
    # error separation (pooled over seeds -> per seed means)
    sep = {}
    for sname in ["S3_mu_final", "delta", "mu_rule", "r"]:
        sc = SCORES[sname](a); out = {}
        for grp in ["all", "yhat0", "yhat1"]:
            vals = []
            for sd in SEEDS:
                m = a["seed"] == sd
                if grp != "all": m = m & (a["yhat"] == int(grp[-1]))
                corr = ~err_all[m]
                vals.append([sc[m][corr].mean(), sc[m][~corr].mean(), auroc(sc[m], corr), corr.sum(), (~corr).sum()])
            v = np.array(vals, float)
            out[grp] = dict(mean_correct=v[:, 0].mean(), mean_incorrect=v[:, 1].mean(),
                            diff_mean=(v[:, 0] - v[:, 1]).mean(), diff_sd=(v[:, 0] - v[:, 1]).std(ddof=1),
                            auroc_mean=np.nanmean(v[:, 2]), auroc_sd=np.nanstd(v[:, 2], ddof=1),
                            n_correct_per_seed=v[:, 3].mean(), n_incorrect_per_seed=v[:, 4].mean())
        sep[sname] = out
    res["error_separation"] = sep
    # AURC per score
    au = {}
    for sname, fn in SCORES.items():
        if sname not in ("isotonic",) or "iso" in a:
            v = per_seed(a, fn(a))
            au[sname] = [float(v.mean()), float(v.std(ddof=1))]
    # oracle & random reference
    v_or = []; v_rand = []
    for sd in SEEDS:
        m = a["seed"] == sd; e = err_all[m].astype(float); n = len(e); r_ = e.mean()
        k = np.arange(1, n + 1); ne = int(e.sum())
        orisk = np.maximum(0, k - (n - ne)) / k
        v_or.append(orisk.mean()); v_rand.append(r_)
    au["_oracle"] = [float(np.mean(v_or)), float(np.std(v_or, ddof=1))]
    au["_random"] = [float(np.mean(v_rand)), float(np.std(v_rand, ddof=1))]
    res["AURC"] = au
    # paired comparisons
    comp = {}
    ntr = np.mean([m_["n_train"] for m_ in meta]); nte = np.mean([m_["n_test"] for m_ in meta])
    base = SCORES["S3_mu_final"](a)
    for other in ["delta", "r", "delta_r", "mu_rule", "soft_path", "isotonic"]:   # original run order
        o = SCORES[other](a)
        d = per_fold(a, base) - per_fold(a, o)
        mu, t, p = corrected_t(d, ntr, nte)
        ci = cluster_bootstrap(a, base, o, B=2000)
        comp[f"S3_minus_{other}"] = dict(mean_fold_dAURC=mu, t_corrected=t, p_corrected=p, cluster_boot_CI95=ci)
    p_holm = holm_adjust([comp[f"S3_minus_{k}"]["p_corrected"] for k in PRE_SPECIFIED])
    for k, ph in zip(PRE_SPECIFIED, p_holm):
        comp[f"S3_minus_{k}"].update(p_holm=float(ph), comparison_status="pre-specified")
    for k in ADDITIONAL:
        comp[f"S3_minus_{k}"].update(p_holm=None, comparison_status="additional")
    res["paired_AURC"] = comp
    # coverage table per score
    cov = {}
    for sname in ["S3_mu_final", "delta", "r", "delta_r", "isotonic"]:
        sc = SCORES[sname](a); tab = {}
        for c in COVS:
            vals = []
            for sd in SEEDS:
                m = a["seed"] == sd
                vals.append(at_coverage(sc[m], err_all[m].astype(float), a["y"][m], a["yhat"][m], a["idx"][m], c))
            tab[f"{int(c*100)}"] = {k_: [float(np.nanmean([v[k_] for v in vals])), float(np.nanstd([v[k_] for v in vals], ddof=1))]
                                    for k_ in ["risk", "bal_acc", "rec0", "rec1", "share_pred0"]}
        cov[sname] = tab
    res["coverage"] = cov
    res["base_share_pred0"] = float((a["yhat"] == 0).mean())
    # analytical asymmetry at mean tau
    t = res["tau_mean_sd"][0]
    res["asym_equal_delta_max"] = (1 - 2 * t) / 3
    res["asym_equal_D"] = {f"{D:.3f}": (1 - 2 * t) / 3 * (1 + D / (t * (1 - t))) for D in [0, 0.05, 0.1, 0.2, t]}
    # honest reliability
    if "h_rA" in a:
        opt = []
        for m_ in meta:
            for l in m_["honest_leaves"]:
                rA = l["rhoA"] if l["label"] == 1 else 1 - l["rhoA"]
                rB = l["rhoB"] if l["label"] == 1 else 1 - l["rhoB"]
                opt.append(rA - rB)
        opt = np.array(opt)
        hA, hB = [], []
        for sd in SEEDS:
            m = a["seed"] == sd
            e = (a["y"][m] != a["h_yhat"][m]).astype(float)
            hA.append(aurc(a["h_final_A"][m], e, a["idx"][m])); hB.append(aurc(a["h_final_B"][m], e, a["idx"][m]))
        res["honest"] = dict(leaf_class_reliability_optimism_mean=float(opt.mean()), sd=float(opt.std(ddof=1)),
                             min=float(opt.min()), max=float(opt.max()), n_leaves=len(opt),
                             AURC_S3_rA=[float(np.mean(hA)), float(np.std(hA, ddof=1))],
                             AURC_S3_rB=[float(np.mean(hB)), float(np.std(hB, ddof=1))],
                             mean_abs_r_diff_instance=float(np.abs(a["h_rA"] - a["h_rB"]).mean()))
    # weight grid
    grid = []
    eq = base
    for i in range(11):
        for j in range(11 - i):
            w = (i / 10, j / 10, (10 - i - j) / 10)
            sc = w[0] * a["mu_rule"] + w[1] * a["r"] + w[2] * a["delta"]
            au_ = per_seed(a, sc)
            rk, sh, rho_s = [], [], []
            for sd in SEEDS:
                m = a["seed"] == sd
                v = at_coverage(sc[m], err_all[m].astype(float), a["y"][m], a["yhat"][m], a["idx"][m], 0.4)
                rk.append(v["risk"]); sh.append(v["share_pred0"])
                rho_s.append(stats.spearmanr(sc[m], eq[m]).statistic)
            grid.append(dict(w=w, AURC=float(au_.mean()), risk40=float(np.mean(rk)),
                             share_pred0_40=float(np.mean(sh)), spearman_vs_equal=float(np.nanmean(rho_s))))
    res["weight_grid"] = grid
    return res


def theta_sweep(loader, name):
    out = {}
    for th in THETAS:
        rows, meta = run_dataset(loader, name, th, full=False)
        a = to_arrays(rows)
        acc, f1, aS, aD, auc = [], [], [], [], []
        for sd in SEEDS:
            m = a["seed"] == sd
            yy, yh = a["y"][m], a["yhat"][m]
            acc.append((yy == yh).mean())
            tp = ((yh == 1) & (yy == 1)).sum(); fp = ((yh == 1) & (yy == 0)).sum(); fn = ((yh == 0) & (yy == 1)).sum()
            f1.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
            e = (yy != yh).astype(float)
            aS.append(aurc(a["mu_final"][m], e, a["idx"][m])); aD.append(aurc(a["delta"][m], e, a["idx"][m]))
            auc.append(auroc(a["mu_final"][m], e == 0))
        f = lambda v: [float(np.mean(v)), float(np.std(v, ddof=1))]
        out[str(th)] = dict(acc=f(acc), f1=f(f1), AURC_S3=f(aS), AURC_delta=f(aD), AUROC_S3=f(auc),
                            n_leaves=[min(m_["n_leaves"] for m_ in meta), max(m_["n_leaves"] for m_ in meta)],
                            mean_path_len=float(np.mean([m_["mean_len"] for m_ in meta])),
                            s_min=float(min(m_["s_min"] for m_ in meta)),
                            s_med=float(np.median([m_["s_med"] for m_ in meta])))
        print(name, th, out[str(th)]["acc"], out[str(th)]["n_leaves"], flush=True)
    return out


def worked_examples(loader, name, theta=PRIMARY_THETA, seed=42):
    X, y, feats = loader()
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    cand = []
    for k, (tr, te) in enumerate(skf.split(np.arange(len(y)), y)):
        Xtr = [X[i] for i in tr]; ytr = [y[i] for i in tr]
        m, tau, info = fit(Xtr, ytr, feats, theta)
        for i in te:
            c = components(m, tau, info, X[i], feats)
            cand.append((k, int(i), c, m, tau, info))
    c1 = [z for z in cand if z[2]["yhat"] == 1 and y[z[1]] == 1]
    c1.sort(key=lambda z: (z[2]["mu_final"], z[1]))
    ex_a = c1[len(c1) // 2]
    wrong = [z for z in cand if z[2]["yhat"] != y[z[1]]]
    ex_b = min(wrong, key=lambda z: (z[2]["D"], z[1]))
    out = {}
    for tag, (k, i, c, m, tau, info) in [("median_correct_class1", ex_a), ("closest_misclassified", ex_b)]:
        nr = normalize_row(X[i], m["normalizers"], feats)
        out[tag] = dict(fold=k, idx=i, raw=X[i], normalized={f: round(nr[f], 4) for f in feats}, y=y[i], tau=tau,
                        leaves=[dict(path=[(f, bool(p)) for f, p in d["path"]], label=d["label"], rho=round(d["rho"], 4),
                                     s=round(d["E"] + d["N"], 2), act=round(eval_path(d["path"], nr), 4)) for d in info],
                        **{kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in c.items()})
    return out


if __name__ == "__main__":
    t0 = time.time()
    summary = {"protocol": "revision protocol with five pre-specified paired comparisons (Holm family) plus one separately reported additional comparison (mu_rule); see README.md", "seeds": SEEDS}
    for loader, name in [(load_diabetes, "Diabetes"), (load_banknote, "Banknote")]:
        rows, meta = run_dataset(loader, name, PRIMARY_THETA, full=True)
        a = to_arrays(rows)
        import csv
        with open(f"{OUT}/oof_{name}_theta0.55.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        summary[name] = summarize(a, meta, name)
        print(name, "main done", round(time.time() - t0), "s", flush=True)
        summary[name]["theta_sweep"] = theta_sweep(loader, name)
        summary[name]["worked_examples"] = worked_examples(loader, name)
        json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
    print("total", round(time.time() - t0), "s")
