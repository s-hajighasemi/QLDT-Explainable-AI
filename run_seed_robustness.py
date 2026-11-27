"""
Repeated-seed robustness check for Table "Repeated-seed robustness check"
in the manuscript "Decision-Level Confidence Explanations for Quantum Logic
Decision Trees" (Hajighasemi).

Runs the full stratified 5-fold cross-validation protocol (theta_rho=0.55)
under 10 independent random seeds and reports mean +/- population standard
deviation of Accuracy and F1-score for the Banknote Authentication and
Diabetes datasets, matching the values reported in the paper:

  Banknote (n=1372): Accuracy 0.8715 +/- 0.0035, F1 0.8548 +/- 0.0044
  Diabetes (n=768):  Accuracy 0.7367 +/- 0.0058, F1 0.5672 +/- 0.0128

Usage:
    python run_seed_robustness.py
"""
import statistics as st
from run_cv import load_diabetes, load_banknote, run_cv

SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def multi_seed(loader, name, theta_rho=0.55):
    X, y, feats = loader()
    accs, f1s, taus_all = [], [], []
    for seed in SEEDS:
        results, taus = run_cv(X, y, feats, theta_rho=theta_rho, seed=seed)
        n = len(results)
        correct = sum(1 for r in results if r['yhat'] == r['y'])
        acc = correct / n
        tp = sum(1 for r in results if r['yhat'] == 1 and r['y'] == 1)
        fp = sum(1 for r in results if r['yhat'] == 1 and r['y'] == 0)
        fn = sum(1 for r in results if r['yhat'] == 0 and r['y'] == 1)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        accs.append(acc)
        f1s.append(f1)
        taus_all.append(sum(taus) / len(taus))

    print(f"\n=== {name}: seeds={SEEDS} ===")
    print(f"  Accuracy per seed: {[round(a, 4) for a in accs]}")
    print(f"  F1 per seed:       {[round(a, 4) for a in f1s]}")
    print(f"  Accuracy: mean={st.mean(accs):.4f}  std={st.pstdev(accs):.4f}")
    print(f"  F1:       mean={st.mean(f1s):.4f}  std={st.pstdev(f1s):.4f}")
    print(f"  Mean tau: mean={st.mean(taus_all):.4f}  std={st.pstdev(taus_all):.4f}")


if __name__ == "__main__":
    multi_seed(load_diabetes, "Diabetes")
    multi_seed(load_banknote, "Banknote")
