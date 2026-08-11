"""
exp_targets.py -- benchmark a ladder of target functions at fixed settings,
so the difficulty ordering is empirical rather than asserted.

KEY POINT: difficulty is not "how complicated the function looks". It is how
well the target matches what the architecture naturally builds. A ReLU network
builds piecewise-linear surfaces, so |x-.5|+|y-.5| -- which IS piecewise linear
-- is far EASIER for it than the smooth eggbox. Run with ACT='tanh' to see the
ordering partly invert.
"""
import torch
from nnlab import make_data, test_grid, build, train, metrics, TARGETS

# ---------------- configuration ----------------
H       = 128
ACT     = 'relu'            # try 'tanh' and compare -- the ordering changes
EPOCHS  = 6000
N_TRAIN = 1600
DIST    = 'grid'
SEED    = 0
TOL     = 1e-3              # 0.1% relative L2
NAMES   = ['paraboloid', 'saddle', 'abs_kinks', 'gaussian', 'ridge',
           'eggbox', 'twin_peaks', 'osc_decay', 'spike', 'highfreq']
# ------------------------------------------------

print(f"H={H}  act={ACT}  epochs={EPOCHS}  dist={DIST}  seed={SEED}")
print()
print(f"{'target':>14} | {'test MSE':>10} | {'rel L2':>9} | {'max err':>8} | {'0.1%?':>6}")
print("-" * 60)

rows = []
for name in NAMES:
    X, T = make_data(name, n=N_TRAIN, dist=DIST, seed=SEED)
    Xte, Tte = test_grid(name, n=60)
    model = build(H=H, act=ACT, seed=SEED)
    train(model, X, T, epochs=EPOCHS)
    d = metrics(model, Xte, Tte)
    rows.append((name, d))
    print(f"{name:>14} | {d['mse']:>10.2e} | {100*d['rel_L2']:>8.2f}% "
          f"| {d['max_abs_err']:>8.4f} | {'YES' if d['rel_L2'] < TOL else 'no':>6}")

print()
rows.sort(key=lambda r: r[1]['rel_L2'])
print("easiest -> hardest for this architecture:")
print("  " + "  <  ".join(n for n, _ in rows))
