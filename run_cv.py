import csv, math
from sklearn.model_selection import StratifiedKFold
from qldt_plus import (build_qldt_plus, select_threshold, score, eval_path,
                        normalize_row)

SEED = 42

def load_diabetes():
    with open('diabetes.csv') as f:
        rows = list(csv.DictReader(f))
    feats = ['Glucose', 'BMI', 'Age', 'Pregnancies']
    X = [{k: float(r[k]) for k in feats} for r in rows]
    y = [int(r['Outcome']) for r in rows]
    return X, y, feats

def load_banknote():
    with open('banknote.csv') as f:
        rows = list(csv.DictReader(f))
    feats = ['variance', 'skewness', 'curtosis', 'entropy']
    X = [{k: float(r[k]) for k in feats} for r in rows]
    y = [int(r['class']) for r in rows]
    return X, y, feats


def mu_rule_rho_delta(model, raw_row, tau):
    s, nr = score(model, raw_row)
    yhat = 1 if s > tau else 0
    if yhat == 1:
        active = [(l, eval_path(l.path, nr)) for l in model['L1']]
        active = [(l, a) for l, a in active if a > 0]
        mu_rule = sum(a for l, a in active)
        if mu_rule > 0:
            rho_x = sum(a * l.rho_p for l, a in active) / mu_rule
        else:
            rho_x = 0.5
        delta = (s - tau) / (1 - tau) if tau < 1 else 0.0
    else:
        active = [(l, eval_path(l.path, nr)) for l in model['L0']]
        active = [(l, a) for l, a in active if a > 0]
        mu_rule = sum(a for l, a in active)
        if mu_rule > 0:
            rho_x = sum(a * (1 - l.rho_p) for l, a in active) / mu_rule
        else:
            rho_x = 0.5
        delta = (tau - s) / tau if tau > 0 else 0.0
    delta = max(0.0, min(1.0, delta))
    mu_final = (mu_rule + rho_x + delta) / 3.0
    return s, yhat, mu_rule, rho_x, delta, mu_final


def run_cv(X, y, feats, theta_rho, seed=SEED, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    idx = list(range(len(y)))
    results = []  # per-instance dict
    taus = []
    for train_idx, test_idx in skf.split(idx, y):
        X_train = [X[i] for i in train_idx]
        y_train = [y[i] for i in train_idx]
        model = build_qldt_plus(X_train, y_train, feats, theta_rho)
        tau = select_threshold(model, X_train, y_train)
        taus.append(tau)
        for i in test_idx:
            s, yhat, mu_rule, rho_x, delta, mu_final = mu_rule_rho_delta(model, X[i], tau)
            results.append({
                'idx': i, 'y': y[i], 'score': s, 'tau': tau, 'yhat': yhat,
                'mu_rule': mu_rule, 'rho': rho_x, 'delta': delta, 'mu_final': mu_final,
            })
    return results, taus


def summarize(results, taus, name):
    n = len(results)
    correct = [r for r in results if r['yhat'] == r['y']]
    incorrect = [r for r in results if r['yhat'] != r['y']]
    acc = len(correct) / n
    tp = sum(1 for r in results if r['yhat'] == 1 and r['y'] == 1)
    fp = sum(1 for r in results if r['yhat'] == 1 and r['y'] == 0)
    fn = sum(1 for r in results if r['yhat'] == 0 and r['y'] == 1)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    mean_tau = sum(taus) / len(taus)
    std_tau = (sum((t - mean_tau) ** 2 for t in taus) / len(taus)) ** 0.5

    print(f"\n=== {name}: Table II (performance) ===")
    print(f"n={n} Accuracy={acc:.4f} F1={f1:.4f} Mean tau={mean_tau:.4f} +/- {std_tau:.4f}")

    def avg(lst, key):
        return sum(r[key] for r in lst) / len(lst) if lst else float('nan')

    print(f"\n=== {name}: Table III (confidence behavior) ===")
    pred1 = [r for r in results if r['yhat'] == 1]
    pred0 = [r for r in results if r['yhat'] == 0]
    for label, grp in [("Correct", correct), ("Incorrect", incorrect),
                        ("Pred class 1", pred1), ("Pred class 0", pred0)]:
        print(f"  {label}: n={len(grp)} mu_final={avg(grp,'mu_final'):.4f} "
              f"mu_rule={avg(grp,'mu_rule'):.4f} rho={avg(grp,'rho'):.4f} "
              f"delta={avg(grp,'delta'):.4f}")

    print(f"\n=== {name}: Table IV (borderline) ===")
    for eps in [0.02, 0.05, 0.10]:
        grp = [r for r in results if abs(r['score'] - r['tau']) <= eps]
        if grp:
            acc_b = sum(1 for r in grp if r['yhat'] == r['y']) / len(grp)
            print(f"  |score-tau|<={eps}: n={len(grp)} acc={acc_b:.4f} mean_mu_final={avg(grp,'mu_final'):.4f}")
        else:
            print(f"  |score-tau|<={eps}: n=0")

    print(f"\n=== {name}: Table V (selective prediction) ===")
    ranked = sorted(results, key=lambda r: -r['mu_final'])
    for cov in [1.0, 0.8, 0.6, 0.4, 0.2]:
        k = int(cov * n)
        top = ranked[:k]
        acc_c = sum(1 for r in top if r['yhat'] == r['y']) / len(top) if top else float('nan')
        print(f"  coverage={cov:.0%}: n={k} acc={acc_c:.4f} err={1-acc_c:.4f}")

    print(f"\n=== {name}: Table VI (component-wise ablation @40% coverage) ===")
    k = int(0.4 * n)
    for comp in ['mu_rule', 'rho', 'delta', 'mu_final']:
        ranked_c = sorted(results, key=lambda r: -r[comp])
        top = ranked_c[:k]
        acc_c = sum(1 for r in top if r['yhat'] == r['y']) / len(top)
        print(f"  ranked by {comp}: acc={acc_c:.4f} err={1-acc_c:.4f}")

    print(f"\n=== {name}: Table VII (weight sensitivity, from group means) ===")
    mu_r_c, rho_c, d_c = avg(correct,'mu_rule'), avg(correct,'rho'), avg(correct,'delta')
    mu_r_i, rho_i, d_i = avg(incorrect,'mu_rule'), avg(incorrect,'rho'), avg(incorrect,'delta')
    for w in [(1/3,1/3,1/3), (0.20,0.20,0.60), (0.60,0.20,0.20), (0.20,0.60,0.20)]:
        c_val = w[0]*mu_r_c + w[1]*rho_c + w[2]*d_c
        i_val = w[0]*mu_r_i + w[1]*rho_i + w[2]*d_i
        print(f"  w={w}: correct={c_val:.4f} incorrect={i_val:.4f} diff={c_val-i_val:.4f}")


if __name__ == "__main__":
    Xd, yd, fd = load_diabetes()
    resd, tausd = run_cv(Xd, yd, fd, theta_rho=0.55)
    summarize(resd, tausd, "Diabetes")

    Xb, yb, fb = load_banknote()
    resb, tausb = run_cv(Xb, yb, fb, theta_rho=0.55)
    summarize(resb, tausb, "Banknote")
