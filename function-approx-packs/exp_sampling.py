"""
exp_sampling.py -- compare input sampling distributions, repeated over seeds.

KEY METHODOLOGICAL POINT: models trained on different distributions cannot be
compared by their TRAINING loss -- a model trained on centre-clustered points
has an easy training set and will report a flattering score while being wrong
at the corners. Every run is therefore scored on the SAME held-out grid.
"""
import statistics as st
import torch
from nnlab import make_data, test_grid, build, train, metrics, TARGETS

# ---------------- configuration ----------------
TARGET  = 'eggbox'          # any key in TARGETS, or your own f(x,y)
N_TRAIN = 1600
H       = 64
ACT     = 'relu'
EPOCHS  = 4000
SEEDS   = [0, 1, 2]         # >= 3; use 5-10 when differences are small
DISTS   = ['grid', 'uniform', 'normal', 'beta', 'sobol']
# ------------------------------------------------

Xte, Tte = test_grid(TARGET, n=60)      # common yardstick for every run

print(f"target={TARGET}  H={H}  act={ACT}  epochs={EPOCHS}  "
      f"n_train={N_TRAIN}  seeds={SEEDS}")
print()
print(f"{'dist':>8} | {'train MSE':>10} | {'TEST MSE (mean +/- sd)':>26} "
      f"| {'test relL2':>10} | {'max err':>8}")
print("-" * 78)

results = {}
for dist in DISTS:
    tr, te, rl, mx = [], [], [], []
    for seed in SEEDS:
        X, T = make_data(TARGET, n=N_TRAIN, dist=dist, seed=seed)
        model = build(H=H, act=ACT, seed=seed)
        train(model, X, T, epochs=EPOCHS)

        tr.append(metrics(model, X, T)['mse'])          # training score
        d = metrics(model, Xte, Tte)                    # held-out score
        te.append(d['mse']); rl.append(d['rel_L2']); mx.append(d['max_abs_err'])

    results[dist] = dict(train=st.mean(tr), test=st.mean(te),
                         sd=st.stdev(te), rel=st.mean(rl), mx=st.mean(mx))
    print(f"{dist:>8} | {st.mean(tr):>10.6f} | {st.mean(te):>13.6f} "
          f"+/- {st.stdev(te):<9.6f} | {100*st.mean(rl):>9.3f}% | {st.mean(mx):>8.4f}")

print()
worst = max(results, key=lambda d: results[d]['test'] / results[d]['train'])
r = results[worst]
print(f"largest generalisation gap: '{worst}' -- test/train ratio "
      f"{r['test']/r['train']:.1f}x  (trains well, generalises badly)")
