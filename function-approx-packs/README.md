# nnlab

A small toolkit for one-hidden-layer function-approximation experiments in PyTorch.

## Files
- `nnlab.py`      -- sampling, model building, training, L-BFGS polishing, metrics
- `viz.py`        -- surface / error visualisation, loss-curve plotting
- `exp_sampling.py` -- experiment: compare sampling distributions across seeds
- `exp_targets.py`  -- experiment: benchmark a ladder of target functions

## Install
```
pip install torch matplotlib
```

## Quick start
```python
from nnlab import fit
from viz import plot_model

model, X, T, m = fit('eggbox', H=64, act='tanh', tol=1e-3)
plot_model(model, 'eggbox', save='eggbox.png')
```

## Defining your own target
A target is any callable `f(x, y) -> tensor` where `x` and `y` are 1-D tensors
(the two columns of the input batch). Use `torch.*` ops so it acts elementwise.

```python
f = lambda x, y: torch.sin(3*x) * torch.exp(-y)
X, T = make_data(f, n=1600, dist='uniform', seed=0)
```

## Metric note
`rel_L2` is the relative L2 error, ||pred - T||_2 / ||T||_2. This is exactly
equal to RMSE / RMS(T) -- the 1/N inside each square root cancels in the ratio.
