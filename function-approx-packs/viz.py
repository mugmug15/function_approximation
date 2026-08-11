"""
viz.py -- visualise the surface a trained model represents.

    from viz import plot_model
    plot_model(model, f, save='out.png')
"""
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')          # file output; drop this line for interactive use
import matplotlib.pyplot as plt


def plot_model(model, f_true=None, n=100, title=None, save=None,
               X_train=None, show=False):
    """Plot the function a trained model has learned.

    model    trained nn.Module taking [N,2] -> [N,1]
    f_true   optional ground truth f(x, y) -> tensor. If given, produces four
             panels (true / prediction / signed error / |error| map); if None,
             produces a single surface plot of the model alone.
    n        grid resolution (n x n points)
    X_train  optional [N,2] training inputs, scattered over the error map --
             error that clusters where these are ABSENT is a sampling problem,
             not a capacity problem.
    save     path to write a PNG
    """
    c = torch.linspace(0, 1, n)
    gx, gy = torch.meshgrid(c, c, indexing='ij')
    Xg = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)

    model.eval()
    with torch.no_grad():                      # inference: no graph needed
        P = model(Xg).reshape(n, n).numpy()
    GX, GY = gx.numpy(), gy.numpy()

    if f_true is None:
        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot_surface(GX, GY, P, cmap='viridis', linewidth=0, antialiased=True)
        ax.set_xlabel('x'); ax.set_ylabel('y')
        ax.set_title(title or 'model surface')
    else:
        if isinstance(f_true, str):
            from nnlab import TARGETS
            f_true = TARGETS[f_true]
        with torch.no_grad():
            TR = f_true(Xg[:, 0], Xg[:, 1]).reshape(n, n).numpy()
        ERR = np.abs(P - TR)
        mse = float(((P - TR) ** 2).mean())
        rms = float(np.sqrt((TR ** 2).mean()))
        relL2 = 100 * np.sqrt(mse) / rms

        fig = plt.figure(figsize=(16, 4.2))
        vmin, vmax = TR.min(), TR.max()
        panels = [(TR, 'true f(x,y)'), (P, 'model prediction'), (P - TR, 'signed error')]
        for i, (Z, ttl) in enumerate(panels):
            ax = fig.add_subplot(1, 4, i + 1, projection='3d')
            kw = dict(cmap='RdBu_r', vmin=vmin, vmax=vmax) if i < 2 else dict(cmap='coolwarm')
            ax.plot_surface(GX, GY, Z, linewidth=0, antialiased=True, **kw)
            ax.set_title(ttl, fontsize=10)
            ax.set_xlabel('x'); ax.set_ylabel('y')
            if i < 2:
                ax.set_zlim(vmin, vmax)

        ax = fig.add_subplot(1, 4, 4)
        im = ax.contourf(GX, GY, ERR, levels=25, cmap='inferno')
        if X_train is not None:
            ax.scatter(X_train[:, 0], X_train[:, 1], s=1, c='cyan', alpha=0.35)
        ax.set_title(f'|error|   max={ERR.max():.4f}\n'
                     f'MSE={mse:.2e}   relL2={relL2:.3f}%', fontsize=9)
        ax.set_xlabel('x'); ax.set_ylabel('y')
        plt.colorbar(im, ax=ax)
        if title:
            fig.suptitle(title, y=1.04, fontsize=12)

    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=110, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_loss(hist, title='training curve', save=None, logy=True):
    """Plot a loss history. The SHAPE is the diagnostic:
       flat  -> not expressive enough (widen H)
       still falling -> under-trained (more epochs)
       bouncing -> learning rate too large (add/steepen the schedule)"""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hist, lw=1)
    if logy:
        ax.set_yscale('log')
    ax.set_xlabel('epoch'); ax.set_ylabel('MSE'); ax.set_title(title)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=110, bbox_inches='tight')
    plt.close(fig)
    return fig
