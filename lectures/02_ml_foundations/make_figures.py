"""Regenerate the plots for Lecture 02 (Machine Learning & Deep Learning Foundations).

Every curve here is computed, not drawn: small experiments on synthetic data and scikit-learn's
digits / breast-cancer datasets, plus the published Chinchilla scaling-law fit. Runs on a laptop
CPU in about a minute.

    python make_figures.py   # writes PNGs into ./figures
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

# Same palette and style as Lecture 01.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
PALETTE = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False,
})


def save(fig, name, title=None):
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------- 1. under/overfitting
def fig_fit_regimes():
    rng = np.random.default_rng(0)
    f = lambda x: np.sin(2 * np.pi * x)
    x = np.sort(rng.uniform(0, 1, 15)); y = f(x) + rng.normal(0, 0.25, x.size)
    xt = rng.uniform(0, 1, 500); yt = f(xt) + rng.normal(0, 0.25, xt.size)
    grid = np.linspace(0, 1, 400)

    def fit(deg):
        X = np.vander(x, deg + 1); w = np.linalg.lstsq(X, y, rcond=None)[0]
        return lambda z: np.vander(z, deg + 1) @ w

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax, deg, name in zip(axes[:3], [1, 3, 12], ["Underfit (degree 1)", "Good fit (degree 3)",
                                                    "Overfit (degree 12)"]):
        p = fit(deg)
        ax.plot(grid, f(grid), color=INK2, lw=1.5, ls="--", label="true function")
        ax.plot(grid, p(grid), color=BLUE, lw=2, label="model")
        ax.scatter(x, y, s=28, color=ORANGE, zorder=3, label="15 training points")
        ax.set_ylim(-1.8, 1.8); ax.set_title(name)
        mse = np.mean((p(xt) - yt) ** 2)
        ax.text(0.02, 0.04, f"test MSE {mse:.2f}", transform=ax.transAxes, color=INK2)
    axes[0].legend(loc="upper right", fontsize=8)

    degs = range(0, 14)
    tr = [np.mean((fit(d)(x) - y) ** 2) for d in degs]
    te = [np.mean((fit(d)(xt) - yt) ** 2) for d in degs]
    axes[3].plot(degs, tr, "-o", color=BLUE, ms=5, lw=2, label="training error")
    axes[3].plot(degs, te, "-o", color=ORANGE, ms=5, lw=2, label="test error")
    axes[3].set_yscale("log"); axes[3].set_xlabel("model complexity (polynomial degree)")
    axes[3].set_ylabel("MSE (log)"); axes[3].set_title("The classical U-curve")
    axes[3].legend(fontsize=9)
    save(fig, "01_fit_regimes.png", "Generalization: fit the signal, not the noise")


# ---------------------------------------------------------------- 2. double descent
def fig_double_descent():
    """Min-norm least squares on random ReLU features (Belkin et al. 2019 setting)."""
    rng = np.random.default_rng(1)
    n, d, n_test = 100, 20, 2000
    w_true = rng.normal(size=d) / np.sqrt(d)
    ps = np.unique(np.round(np.geomspace(5, 2000, 40)).astype(int))
    errs = np.zeros((10, ps.size))
    for s in range(10):
        X = rng.normal(size=(n, d)); Xt = rng.normal(size=(n_test, d))
        y = np.tanh(X @ w_true * 2) + rng.normal(0, 0.1, n); yt = np.tanh(Xt @ w_true * 2)
        W = rng.normal(size=(d, ps.max())) / np.sqrt(d)
        for j, p in enumerate(ps):
            F, Ft = np.maximum(X @ W[:, :p], 0), np.maximum(Xt @ W[:, :p], 0)
            beta = np.linalg.pinv(F) @ y  # minimum-norm solution when p > n
            errs[s, j] = np.mean((Ft @ beta - yt) ** 2)
    med = np.median(errs, 0)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(ps / n, med, "-o", color=BLUE, ms=4, lw=2)
    ax.axvline(1, color=RED, lw=1.5, ls="--")
    ax.text(1.08, med.max() * 0.6, "interpolation threshold\n#parameters = #samples", color=RED, fontsize=9)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("#parameters / #training samples"); ax.set_ylabel("test MSE (median of 10 runs)")
    ax.text(0.12, med.min() * 1.4, "classical\nregime", color=INK2, fontsize=9)
    ax.text(5, med.min() * 1.4, "over-parameterized regime:\nmore parameters → lower error", color=INK2, fontsize=9)
    save(fig, "02_double_descent.png", "Double descent: why huge networks still generalize")


# ---------------------------------------------------------------- 3. discriminative vs generative
def fig_disc_vs_gen():
    rng = np.random.default_rng(2)
    a = rng.multivariate_normal([0, 0], [[1.0, 0.6], [0.6, 1.0]], 150)
    b = rng.multivariate_normal([2.2, 0.4], [[0.4, -0.2], [-0.2, 1.2]], 150)
    X = np.vstack([a, b]); y = np.r_[np.zeros(150), np.ones(150)]
    lr = LogisticRegression().fit(X, y); qda = QuadraticDiscriminantAnalysis(store_covariance=True).fit(X, y)
    xx, yy = np.meshgrid(np.linspace(-3.5, 5, 300), np.linspace(-3.5, 4, 300))
    G = np.c_[xx.ravel(), yy.ravel()]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, model, title in [(axes[0], lr, "Discriminative: logistic regression models p(y | x)"),
                             (axes[1], qda, "Generative: Gaussian class models p(x | y) p(y)")]:
        ax.scatter(*a.T, s=12, color=BLUE, alpha=0.6, label="class 0")
        ax.scatter(*b.T, s=12, color=ORANGE, alpha=0.6, label="class 1")
        ax.contour(xx, yy, model.predict_proba(G)[:, 1].reshape(xx.shape), levels=[0.5], colors=INK, linewidths=2)
        ax.set_title(title, fontsize=11); ax.set_xticks([]); ax.set_yticks([])
    for k, c in enumerate([BLUE, ORANGE]):  # the generative model's class densities
        mu, S = qda.means_[k], qda.covariance_[k]
        Si = np.linalg.inv(S); D = G - mu
        dens = np.exp(-0.5 * np.einsum("ij,jk,ik->i", D, Si, D)).reshape(xx.shape)
        axes[1].contour(xx, yy, dens, levels=[0.1, 0.4, 0.8], colors=c, linewidths=1)
    axes[0].legend(loc="upper left", fontsize=8)
    axes[0].text(0.02, 0.03, "learns only the boundary", transform=axes[0].transAxes, color=INK2)
    axes[1].text(0.02, 0.03, "learns each class's distribution → can also sample x", transform=axes[1].transAxes, color=INK2)

    # Ng & Jordan (2001): the generative model reaches its (higher) asymptote with fewer samples.
    data = load_breast_cancer(); Xb = StandardScaler().fit_transform(data.data); yb = data.target
    sizes = [10, 20, 40, 80, 160, 320]; res = {"Naive Bayes (generative)": [], "Logistic regression (discriminative)": []}
    for m in sizes:
        e_nb, e_lr = [], []
        for s in range(30):
            Xtr, Xte, ytr, yte = train_test_split(Xb, yb, train_size=m, stratify=yb, random_state=s)
            e_nb.append(1 - GaussianNB().fit(Xtr, ytr).score(Xte, yte))
            e_lr.append(1 - LogisticRegression(max_iter=2000).fit(Xtr, ytr).score(Xte, yte))
        res["Naive Bayes (generative)"].append(np.mean(e_nb))
        res["Logistic regression (discriminative)"].append(np.mean(e_lr))
    for (name, e), c in zip(res.items(), [AQUA, VIOLET]):
        axes[2].plot(sizes, np.array(e) * 100, "-o", color=c, lw=2, ms=6, label=name)
    axes[2].set_xscale("log"); axes[2].set_xlabel("training examples (breast-cancer dataset)")
    axes[2].set_ylabel("test error (%)"); axes[2].legend(fontsize=9)
    axes[2].set_title("Naive Bayes plateaus early; logistic regression keeps improving", fontsize=11)
    save(fig, "03_disc_vs_gen.png", "Discriminative vs generative learning")


# ---------------------------------------------------------------- 4. unsupervised learning
def fig_unsupervised():
    X, y = load_digits(return_X_y=True)
    Z = PCA(2, random_state=0).fit_transform(X)
    km = KMeans(10, n_init=10, random_state=0).fit(X)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    cmap = plt.get_cmap("tab10")
    for ax, lab, title in [(axes[0], y, "PCA of 8×8 digits, colored by TRUE label"),
                           (axes[1], km.labels_, "Same points, colored by k-means CLUSTER")]:
        ax.scatter(*Z.T, c=[cmap(l) for l in lab], s=6, alpha=0.7)
        ax.set_title(title, fontsize=11); ax.set_xticks([]); ax.set_yticks([])
    for k in range(10):
        cx, cy = np.median(Z[y == k], 0)
        axes[0].text(cx, cy, str(k), fontsize=14, fontweight="bold", ha="center", va="center",
                     color="white", bbox=dict(facecolor=INK, alpha=0.6, edgecolor="none", pad=1.5))
    axes[1].text(0.02, 0.03, f"adjusted Rand index vs labels: {adjusted_rand_score(y, km.labels_):.2f}",
                 transform=axes[1].transAxes, color=INK2)
    centers = km.cluster_centers_.reshape(10, 8, 8)
    axes[2].axis("off"); axes[2].set_title("k-means centroids = 'prototype' digits", fontsize=11)
    for k in range(10):
        ins = axes[2].inset_axes([(k % 5) * 0.2, 0.5 - (k // 5) * 0.45, 0.18, 0.4])
        ins.imshow(centers[k], cmap="gray_r"); ins.set_xticks([]); ins.set_yticks([]); ins.grid(False)
    save(fig, "04_unsupervised.png", "Unsupervised learning finds structure without labels")


# ---------------------------------------------------------------- 5. reinforcement learning
def fig_bandit():
    """10-armed testbed (Sutton & Barto, Fig. 2.2): exploration vs exploitation."""
    rng = np.random.default_rng(3)
    runs, steps = 1000, 1000
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    for eps, c in zip([0.0, 0.01, 0.1], [INK2, BLUE, ORANGE]):
        q = rng.normal(size=(runs, 10)); best = q.argmax(1)
        Q = np.zeros((runs, 10)); N = np.zeros((runs, 10))
        R = np.zeros(steps); opt = np.zeros(steps)
        for t in range(steps):
            explore = rng.random(runs) < eps
            a = np.where(explore, rng.integers(0, 10, runs), Q.argmax(1))
            r = q[np.arange(runs), a] + rng.normal(size=runs)
            N[np.arange(runs), a] += 1
            Q[np.arange(runs), a] += (r - Q[np.arange(runs), a]) / N[np.arange(runs), a]
            R[t] = r.mean(); opt[t] = (a == best).mean()
        lab = f"ε = {eps}" + (" (greedy)" if eps == 0 else "")
        axes[0].plot(R, color=c, lw=1.5, label=lab); axes[1].plot(opt * 100, color=c, lw=1.5, label=lab)
    axes[0].set_xlabel("steps"); axes[0].set_ylabel("average reward"); axes[0].legend()
    axes[1].set_xlabel("steps"); axes[1].set_ylabel("% optimal action"); axes[1].set_ylim(0, 100)
    axes[0].set_title("Reward over time (1,000 runs)", fontsize=11)
    axes[1].set_title("Never exploring locks in a bad choice", fontsize=11)
    save(fig, "05_rl_bandit.png", "Reinforcement learning: learning from reward, not labels")


# ---------------------------------------------------------------- 6. optimizers
def fig_optimizers():
    a, b = 1.0, 100.0  # ill-conditioned quadratic: f = (a x^2 + b y^2) / 2
    f = lambda p: 0.5 * (a * p[0] ** 2 + b * p[1] ** 2)
    grad = lambda p: np.array([a * p[0], b * p[1]])
    start, T = np.array([-4.5, 1.5]), 80

    def run(step):
        p, state, path = start.copy(), {}, [start.copy()]
        for t in range(1, T + 1):
            p = step(p, grad(p) + np.random.default_rng(t).normal(0, 0.1, 2), state, t); path.append(p.copy())
        return np.array(path)

    # Step sizes: each tuned for the lowest final loss (SGD is near its stability limit 2/b).
    def sgd(p, g, s, t): return p - 0.019 * g

    def momentum(p, g, s, t):
        s["v"] = 0.9 * s.get("v", 0) + g
        return p - 0.01 * s["v"]

    def adam(p, g, s, t):
        s["m"] = 0.9 * s.get("m", 0) + 0.1 * g; s["v"] = 0.999 * s.get("v", 0) + 0.001 * g ** 2
        mh, vh = s["m"] / (1 - 0.9 ** t), s["v"] / (1 - 0.999 ** t)
        return p - 0.2 * mh / (np.sqrt(vh) + 1e-8)

    xx, yy = np.meshgrid(np.linspace(-5, 5, 300), np.linspace(-2, 2, 300))
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
    axes[0].contour(xx, yy, f([xx, yy]), levels=np.geomspace(0.05, 60, 14), colors=GRID, linewidths=1)
    for (name, step), c in zip([("SGD", sgd), ("SGD + momentum", momentum), ("Adam", adam)], [INK2, BLUE, ORANGE]):
        path = run(step)
        axes[0].plot(*path.T, "-o", color=c, ms=2.5, lw=1.5, label=name)
        axes[1].plot([f(p) for p in path], color=c, lw=2, label=name)
    axes[0].scatter(0, 0, marker="*", s=200, color=RED, zorder=4, label="minimum")
    axes[0].set_title("Noisy gradient descent on a narrow valley (condition number 100)", fontsize=11)
    axes[0].legend(loc="upper right", fontsize=9); axes[0].set_xticks([]); axes[0].set_yticks([])
    axes[1].set_yscale("log"); axes[1].set_xlabel("iteration"); axes[1].set_ylabel("loss (log)")
    axes[1].set_title("Loss curves", fontsize=11); axes[1].legend(fontsize=9)
    save(fig, "06_optimizers.png", "Optimization: SGD crawls along the valley; momentum and Adam get there faster")


# ---------------------------------------------------------------- 7. scaling laws
def fig_scaling():
    # Chinchilla fit (Hoffmann et al. 2022, Approach 3): L(N, D) = E + A / N^alpha + B / D^beta
    E, A, B, al, be = 1.69, 406.4, 410.7, 0.34, 0.28
    L = lambda N, D: E + A / N ** al + B / D ** be
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    N = np.geomspace(1e7, 1e12, 400)
    for C, c in zip([1e19, 1e21, 1e23, 1e25], [AQUA, BLUE, VIOLET, ORANGE]):
        D = C / (6 * N); loss = L(N, D); k = loss.argmin()
        axes[0].plot(N, loss, color=c, lw=2, label=f"compute {C:.0e} FLOPs")
        axes[0].scatter(N[k], loss[k], color=c, s=50, zorder=3, edgecolor=SURFACE)
    axes[0].set_xscale("log"); axes[0].set_ylim(1.8, 4.2)
    axes[0].set_xlabel("model parameters N"); axes[0].set_ylabel("predicted loss")
    axes[0].set_title("Fixed compute (C ≈ 6·N·D): too small or too big both lose", fontsize=11)
    axes[0].legend(fontsize=9)

    models = [("GPT-3", 175e9, 300e9), ("Gopher", 280e9, 300e9), ("Chinchilla", 70e9, 1.4e12),
              ("Llama 2 70B", 70e9, 2e12), ("Llama 3 8B", 8e9, 15e12), ("Llama 3 70B", 70e9, 15e12)]
    n = np.geomspace(1e8, 1e12, 10)
    axes[1].plot(n, 20 * n, color=INK2, ls="--", lw=1.5, label="Chinchilla-optimal: ~20 tokens / parameter")
    for name, Nm, Dm in models:
        axes[1].scatter(Nm, Dm, s=55, color=BLUE, edgecolor=SURFACE, zorder=3)
        off = {"GPT-3": (-40, -14), "Gopher": (6, 4)}.get(name, (6, -3))
        axes[1].annotate(name, (Nm, Dm), xytext=off, textcoords="offset points", fontsize=9)
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_xlabel("parameters"); axes[1].set_ylabel("training tokens")
    axes[1].set_title("Models moved from under-trained to over-trained (cheaper inference)", fontsize=11)
    axes[1].legend(fontsize=9, loc="upper left")
    save(fig, "07_scaling_laws.png", "Pre-training follows predictable scaling laws")


if __name__ == "__main__":
    fig_fit_regimes(); fig_double_descent(); fig_disc_vs_gen(); fig_unsupervised()
    fig_bandit(); fig_optimizers(); fig_scaling()
