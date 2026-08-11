"""
nnlab.py -- a small toolkit for function-approximation experiments with
one-hidden-layer networks in PyTorch.

    from nnlab import make_data, build, train, metrics, TARGETS
"""
import math
import torch
import torch.nn as nn


# =====================================================================
# TARGET FUNCTIONS
# ---------------------------------------------------------------------
# A target function must have the signature  f(x, y) -> tensor
# where x and y are 1-D tensors of the same length N (the columns of the
# input batch), and the return value is a 1-D tensor of length N.
# Use torch.* operations (not math.*) so it works elementwise on tensors.
# =====================================================================
pi = torch.pi

TARGETS = {
    'paraboloid' : lambda x, y: x**2 + 2*y**2,
    'eggbox'     : lambda x, y: torch.sin(2*pi*x) * torch.sin(2*pi*y),
    'gaussian'   : lambda x, y: torch.exp(-30*((x-0.5)**2 + (y-0.5)**2)),
    'abs_kinks'  : lambda x, y: (x-0.5).abs() + (y-0.5).abs(),
    'ridge'      : lambda x, y: torch.tanh(20*(y - x)),
    'twin_peaks' : lambda x, y: (torch.exp(-60*((x-0.3)**2 + (y-0.3)**2))
                                 - torch.exp(-60*((x-0.7)**2 + (y-0.7)**2))),
    'osc_decay'  : lambda x, y: torch.sin(12*pi*x*y) * torch.exp(-2*(x+y)),
    'highfreq'   : lambda x, y: torch.sin(8*pi*x) * torch.sin(8*pi*y),
    'spike'      : lambda x, y: 1.0 / (0.05 + (x-0.5)**2 + (y-0.5)**2),
    'saddle'     : lambda x, y: (x-0.5)**2 - (y-0.5)**2,
    'checker'    : lambda x, y: torch.sign(torch.sin(4*pi*x) * torch.sin(4*pi*y)),
    'rosenbrock' : lambda x, y: (1-x)**2 + 100*(y - x**2)**2,
}


# =====================================================================
# SAMPLING
# =====================================================================
def sample_inputs(n, dist='uniform', seed=0):
    """Return an [n, 2] tensor of points in [0,1]^2 drawn according to `dist`.

    'grid'    deterministic sqrt(n) x sqrt(n) lattice
    'uniform' i.i.d. uniform over the square
    'normal'  Gaussian clustered at the centre, clipped to the square
    'beta'    Beta(1/2,1/2) arcsine law -- piles up near edges and corners
    'sobol'   quasi-random low-discrepancy sequence (no clumps or gaps)
    """
    g = torch.Generator().manual_seed(seed)

    if dist == 'grid':
        k = int(round(n ** 0.5))
        c = torch.linspace(0, 1, k)
        gx, gy = torch.meshgrid(c, c, indexing='ij')
        return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)

    if dist == 'uniform':
        return torch.rand(n, 2, generator=g)

    if dist == 'normal':
        return (0.5 + 0.18 * torch.randn(n, 2, generator=g)).clamp(0, 1)

    if dist == 'beta':
        u = torch.rand(n, 2, generator=g)
        return torch.sin(0.5 * math.pi * u) ** 2       # closed-form inverse CDF

    if dist == 'sobol':
        eng = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=seed)
        return eng.draw(n)

    raise ValueError(f"unknown dist: {dist}")


def make_data(f, n=1600, dist='grid', seed=0):
    """Sample n inputs and evaluate target f on them.

    Returns X of shape [n, 2] and T of shape [n, 1].
    `f` may be a callable f(x, y) or a string key into TARGETS.
    """
    if isinstance(f, str):
        f = TARGETS[f]
    X = sample_inputs(n, dist, seed)
    T = f(X[:, 0], X[:, 1]).unsqueeze(1)
    return X, T


def test_grid(f, n=60):
    """A dense held-out evaluation grid -- use the SAME one for every run
    when comparing sampling schemes, or the comparison is meaningless."""
    if isinstance(f, str):
        f = TARGETS[f]
    c = torch.linspace(0, 1, n)
    gx, gy = torch.meshgrid(c, c, indexing='ij')
    X = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)
    return X, f(X[:, 0], X[:, 1]).unsqueeze(1)


# =====================================================================
# MODEL
# =====================================================================
ACTIVATIONS = {'relu': nn.ReLU, 'tanh': nn.Tanh, 'gelu': nn.GELU,
               'silu': nn.SiLU, 'sigmoid': nn.Sigmoid}


def build(H=128, act='relu', seed=0):
    """One hidden layer:  f_hat = W2 . act(W x + b) + b2"""
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(2, H), ACTIVATIONS[act](), nn.Linear(H, 1))


# =====================================================================
# TRAINING
# =====================================================================
def train(model, X, T, epochs=8000, lr=1e-2, step=2000, gamma=0.3,
          log_every=None, tol=None):
    """Adam + StepLR. If `tol` is given (relative L2), stop early when met."""
    loss_fn = nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=step, gamma=gamma)
    rms_T = T.pow(2).mean().sqrt()
    hist = []
    for e in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(X), T)
        loss.backward()
        opt.step()
        sch.step()
        hist.append(loss.item())
        if log_every and e % log_every == 0:
            print(f"  epoch {e:6d} | MSE = {loss.item():.3e} "
                  f"| relL2 = {100*(loss.sqrt()/rms_T).item():.4f}%")
        if tol is not None and e % 100 == 0:
            if (loss.sqrt() / rms_T).item() < tol:
                print(f"  tolerance met at epoch {e}")
                break
    return model, hist


def polish(model, X, T, iters=400, tol=None):
    """L-BFGS refinement -- run AFTER train() to squeeze out high precision.

    L-BFGS does a line search, so it re-evaluates the loss several times per
    step; that is why it needs a `closure` rather than a precomputed gradient.
    """
    loss_fn = nn.MSELoss()
    rms_T = T.pow(2).mean().sqrt()
    opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=20,
                            history_size=100, line_search_fn='strong_wolfe')
    for e in range(iters):
        def closure():
            opt.zero_grad()
            l = loss_fn(model(X), T)
            l.backward()
            return l
        opt.step(closure)
        if tol is not None and e % 20 == 0:
            with torch.no_grad():
                cur = loss_fn(model(X), T)
            if (cur.sqrt() / rms_T).item() < tol:
                print(f"  tolerance met at L-BFGS iter {e}")
                break
    return model


def fit(f, H=64, act='tanh', n=1600, dist='grid', seed=0,
        adam_epochs=2000, lbfgs_iters=400, tol=1e-3, verbose=True):
    """Convenience: data -> build -> Adam -> L-BFGS -> report."""
    X, T = make_data(f, n=n, dist=dist, seed=seed)
    model = build(H, act, seed)
    train(model, X, T, epochs=adam_epochs, step=1000, gamma=0.5, tol=tol)
    if lbfgs_iters:
        polish(model, X, T, iters=lbfgs_iters, tol=tol)
    m = metrics(model, X, T)
    if verbose:
        print(f"  MSE {m['mse']:.3e} | relL2 {100*m['rel_L2']:.4f}% "
              f"| max|err| {m['max_abs_err']:.4f} "
              f"| {'MEETS' if m['rel_L2'] < tol else 'misses'} tol {100*tol:g}%")
    return model, X, T, m


# =====================================================================
# METRICS
# =====================================================================
def metrics(model, X, T):
    """Note: rel_L2 == rmse / rms(T) exactly -- the 1/N cancels in the ratio."""
    with torch.no_grad():
        P = model(X)
        R = P - T
        mse = R.pow(2).mean().item()
    rmse = math.sqrt(mse)
    rms_T = T.pow(2).mean().sqrt().item()
    rng_T = (T.max() - T.min()).item()
    return {
        'mse': mse,
        'rmse': rmse,
        'rel_L2': rmse / rms_T,                                  # = ||R||2 / ||T||2
        'rel_L2_direct': (torch.linalg.norm(R) / torch.linalg.norm(T)).item(),
        'rel_rmse_range': rmse / rng_T,
        'max_abs_err': R.abs().max().item(),
    }
