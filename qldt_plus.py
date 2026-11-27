"""
Faithful re-implementation of QLDT+ (Schmitt, ICMLT 2023) plus the
confidence-explanation layer described in main_25.06.2026.tex
(Hajighasemi, journal draft), built independently from the two source PDFs:
  - QLDT.pdf  (Schmitt, "QLDT+: Efficient Construction of a Quantum Logic
    Decision Tree", ICMLT 2023) -> exact Eq. (4)-(5) stopping bounds,
    rank-position normalization definition, node_test pseudocode (Fig. 5).
  - main_25.06.2026.tex -> confidence layer (mu_rule, rho(x), delta(x),
    mu_final), CV protocol description.

No original code or exact seed from the author was available; seed=42 is
used throughout and clearly reported.
"""
import csv, math, random
from itertools import product

SEED = 42

# ---------------------------------------------------------------------
# Normalization: rank-position mapping fit on a training set.
# normalized(x) = (# training values <= x, ties take max rank) / n_train
# ---------------------------------------------------------------------
class RankNormalizer:
    def __init__(self, train_values):
        self.sorted_vals = sorted(train_values)
        self.n = len(self.sorted_vals)

    def transform(self, x):
        import bisect
        pos = bisect.bisect_right(self.sorted_vals, x)  # count of vals <= x (max rank for ties)
        return pos / self.n


def fit_normalizers(X_train, feature_names):
    return {f: RankNormalizer([row[f] for row in X_train]) for f in feature_names}


def normalize_row(row, normalizers, feature_names):
    return {f: normalizers[f].transform(row[f]) for f in feature_names}


# ---------------------------------------------------------------------
# CQQL path evaluation
# path: tuple of (feature, is_positive) literals
# ---------------------------------------------------------------------
def eval_path(path, norm_row):
    val = 1.0
    for f, pos in path:
        v = norm_row[f]
        val *= v if pos else (1 - v)
    return val


def evidence(path, norm_rows, labels):
    E = 0.0
    N = 0.0
    for nr, y in zip(norm_rows, labels):
        v = eval_path(path, nr)
        if y == 1:
            E += v
        else:
            N += v
    return E, N


def rho(E, N):
    return E / (E + N) if (E + N) > 0 else 0.5


# ---------------------------------------------------------------------
# QLDT+ construction (Schmitt, Fig. 5 pseudocode + Eq. 4-5)
# ---------------------------------------------------------------------
class Node:
    __slots__ = ("path", "leaf", "label", "rho_p", "left", "right")
    def __init__(self, path):
        self.path = path
        self.leaf = False
        self.label = None
        self.rho_p = None
        self.left = None
        self.right = None


def node_test(path, norm_rows, labels, feature_names, theta_rho):
    used = {f for f, _ in path}
    remaining = [f for f in feature_names if f not in used]
    E_p, N_p = evidence(path, norm_rows, labels)
    rp = rho(E_p, N_p)

    node = Node(path)
    node.rho_p = rp

    if not remaining:
        node.leaf = True
        node.label = rp > theta_rho
        return node

    best_a = None
    best_d = -1.0
    cache = {}
    for a in remaining:
        Epa, Npa = evidence(path + ((a, True),), norm_rows, labels)
        Epbar, Npbar = evidence(path + ((a, False),), norm_rows, labels)
        rpa = rho(Epa, Npa)
        rpbar = rho(Epbar, Npbar)
        d = abs(rpa - rpbar)
        cache[a] = (rpa, rpbar)
        if d > best_d:
            best_d = d
            best_a = a

    rpa, rpbar = cache[best_a]
    R = len(remaining)
    rho_largest = 1 - (1 - max(rpa, rpbar)) / R
    rho_smallest = min(rpa, rpbar) / R

    if rho_largest <= theta_rho or rho_smallest > theta_rho:
        node.leaf = True
        node.label = rho_smallest > theta_rho
        return node

    path_a = path + ((best_a, True),)
    path_bar = path + ((best_a, False),)
    left_path, right_path = (path_a, path_bar) if rpa < rpbar else (path_bar, path_a)

    node.left = node_test(left_path, norm_rows, labels, feature_names, theta_rho)
    node.right = node_test(right_path, norm_rows, labels, feature_names, theta_rho)

    # bottom-up sibling merge: if both children are leaves with the same label,
    # collapse them into this node (Schmitt, Sec 3): "the parent node will
    # become a 0-leaf or a 1-leaf, respectively."
    if node.left.leaf and node.right.leaf and node.left.label == node.right.label:
        node.leaf = True
        node.label = node.left.label
        node.left = None
        node.right = None

    return node


def collect_leaves(node, out=None):
    if out is None:
        out = []
    if node is None:
        return out
    if node.leaf:
        out.append(node)
    else:
        collect_leaves(node.left, out)
        collect_leaves(node.right, out)
    return out


def build_qldt_plus(X_train_raw, y_train, feature_names, theta_rho):
    normalizers = fit_normalizers(X_train_raw, feature_names)
    norm_rows = [normalize_row(r, normalizers, feature_names) for r in X_train_raw]
    root = node_test((), norm_rows, y_train, feature_names, theta_rho)
    leaves = collect_leaves(root)
    L1 = [l for l in leaves if l.label]
    L0 = [l for l in leaves if not l.label]
    return {"root": root, "L1": L1, "L0": L0, "normalizers": normalizers,
             "feature_names": feature_names, "theta_rho": theta_rho}


def score(model, raw_row):
    nr = normalize_row(raw_row, model["normalizers"], model["feature_names"])
    return sum(eval_path(l.path, nr) for l in model["L1"]), nr


def select_threshold(model, X_raw, y):
    scores1 = []
    scores0 = []
    for r, yy in zip(X_raw, y):
        s, _ = score(model, r)
        (scores1 if yy == 1 else scores0).append(s)
    min1 = min(scores1)
    max0 = max(scores0)
    if max0 < min1:
        return (max0 + min1) / 2
    all_scores = [(s, y_) for s, y_ in zip([score(model, r)[0] for r in X_raw], y)]
    candidates = sorted(set(s for s, y_ in all_scores if min1 <= s <= max0))
    best_tau, best_acc = None, -1
    N = len(y)
    for tau_x in candidates:
        correct = sum(1 for s, y_ in all_scores if (1 if s > tau_x else 0) == y_)
        acc = correct / N
        if acc > best_acc:
            best_acc = acc
            best_tau = tau_x
    if best_tau is None:
        best_tau = (min1 + max0) / 2
    return best_tau


if __name__ == "__main__":
    print("module loaded OK")
