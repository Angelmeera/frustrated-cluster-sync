"""Draw the five figures of the manuscript from the results stored by notebooks 02, 03, 06, 10 and 11.

The figures are drawn at their printed width (7 in, the text width of the two-column Chaos layout) so that every label is
at least 8 pt. Run from the repository root or from paper/:  python paper/make_figures.py
"""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "src"))
import signedsync as ss  # noqa: E402

WIDTH = 7.0  # inches, printed width of a two-column figure
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5, "figure.dpi": 100, "savefig.dpi": 300, "lines.markersize": 4,
})
RED, BLUE = "#c0392b", "#1f5f9e"


def fig_ring():
    d = np.load(os.path.join(RES, "exp02", "ring6_rescue.npz"))
    ts, ws = d["ts"], d["ws"]
    k, m = 6, 6
    t_fine = np.linspace(ts.min(), ts.max(), 300)
    mu = np.array([ss.split_spectrum(-ss.paper2_C(m, 1.0, t), [list(range(m))])[1].min() for t in t_fine])
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7), sharey=True)
    dt, dw = ts[1] - ts[0], ws[1] - ws[0]
    for ax, q in zip(axes, (3, 2)):
        held, pred = d[f"held{q}"], d[f"pred{q}"]
        ax.imshow(held, origin="lower", aspect="auto", cmap="Greens", vmin=-0.3, vmax=1.3,
                  extent=[ts[0] - dt / 2, ts[-1] + dt / 2, ws[0] - dw / 2, ws[-1] + dw / 2])
        c = np.cos(2 * np.pi * q / k)
        ax.plot(t_fine, np.maximum(0, -mu) / (-2 * m * c), "k-", lw=1.5, label=r"theory $w^\ast$")
        bad = np.argwhere((held != pred) & (ws[:, None] > 0))
        if len(bad):
            ax.plot(ts[bad[:, 1]], ws[bad[:, 0]], "rx", ms=6, label="theory $\\neq$ simulation")
        ax.set_ylim(ws[0] - dw / 2, ws[-1] + dw / 2)
        ax.set_title(f"({'a' if q == 3 else 'b'}) {'collinear' if q == 3 else 'non-collinear'} twist $q={q}$ "
                     f"(offset {360 * q / k:.0f}$^\\circ$)")
        ax.set_xlabel("shape parameter $t$ of the cells")
    axes[0].set_ylabel("repulsion $w$ between clusters")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "exp02", "fig04_ring6_rescue.png"))
    plt.close(fig)


def fig_nonuniform():
    m = 6
    blk = ss.paper2_adjacency(m, 1.0, -1.5)
    mu = ss.split_spectrum(ss.laplacian(blk), [list(range(m))])[1].min()
    rows = np.load(os.path.join(RES, "exp06", "thresholds.npy"))
    rows3 = np.load(os.path.join(RES, "exp06", "thresholds_splay.npy"))
    rng = np.random.default_rng(606)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7), sharey=True)
    rr = np.arange(1, m + 1)
    for ax, R_all, title in ((axes[0], rows, "(a) two anti-phase clusters (collinear)"),
                             (axes[1], rows3, "(b) three-cluster splay (non-collinear)")):
        for r in range(1, m + 1):
            R = R_all[R_all[:, 0] == r]
            x = r + 0.25 * (rng.random(len(R)) - 0.5)
            fin = np.isfinite(R[:, 1])
            ax.scatter(x[fin], R[fin, 1], s=10, color=BLUE, label="exact $w^\\ast$" if r == 3 else None)
            ax.scatter(x[~fin], np.full((~fin).sum(), 5.5), marker="x", color=RED, s=18,
                       label="no rescue at any $w$" if r == 1 else None)
            hi = fin & (R[:, 1] > 6)
            ax.scatter(x[hi], np.full(hi.sum(), 5.85), marker="^", color=BLUE, s=18,
                       label="finite $w^\\ast>6$ (off scale)" if r == 1 else None)
        ax.plot(rr, -mu / rr, "k-", lw=1.2, label="uniform formula $-\\mu_{\\min}/r$")
        ax.set_ylim(0, 6)
        ax.set_xlabel("links per node into each other cluster, $r$")
        ax.set_title(title)
    axes[0].set_ylabel("rescue threshold $w^\\ast$")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "exp06", "fig09_nonuniform.png"))
    plt.close(fig)


def fig_rev():
    rowsA = np.load(os.path.join(RES, "exp10", "partA.npy"))
    rowsB = np.load(os.path.join(RES, "exp10", "partB.npy"))
    rowsD = np.load(os.path.join(RES, "exp10", "partD.npy"))
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.6))
    R = rowsA[(rowsA[:, 4] == 1) & (rowsA[:, 6] > 1e-9)]
    ax[0].loglog(R[:, 7], R[:, 6], "o", ms=2.5, color="0.55", label="lower (Weyl)")
    ax[0].loglog(R[:, 8], R[:, 6], "s", ms=2.5, mfc="none", color="k", label="upper (Schur)")
    lim = [max(1e-3, np.nanmin(R[:, 6:9])), np.nanmax(R[:, 6:9])]
    ax[0].plot(lim, lim, "k:", lw=1)
    ax[0].set(xlabel="bound", ylabel="exact $w^\\ast$", title=f"(a) Theorem 5, {len(R)} networks")
    ax[0].legend(loc="upper left")
    names = ["splay, $r=4$", "anti-phase, $r=4$", "anti-phase, $r=2$"]
    styles = [dict(color=RED, marker="o"), dict(color=BLUE, marker="o"), dict(color=BLUE, marker="s", mfc="none")]
    for ci in range(3):
        Rb = rowsB[rowsB[:, 0] == ci]
        ax[1].plot(Rb[:, 2], Rb[:, 3], ls="none", ms=3.5, alpha=0.8, label=names[ci], **styles[ci])
    ax[1].axvline(ss.fsfn_threshold("B"), color="k", lw=0.8, ls="--")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set(xlabel="fraction $p$ of links kept in cells", ylabel="$\\lambda_\\perp$", title="(b) fragmentation")
    ax[1].set_ylim(-0.05, 2.0)
    ax[1].legend(loc="upper left")
    for c, col, lab in ((0, RED, "non-collinear"), (1, BLUE, "collinear")):
        Rd = rowsD[rowsD[:, 3] == c]
        ax[2].scatter(Rd[:, 4], Rd[:, 5], s=8, color=col, alpha=0.8, label=lab)
    mx = rowsD[:, 4:6].max() * 1.05
    ax[2].plot([0, mx], [0, mx], "k:", lw=1)
    ax[2].set(xlabel="fold along $+\\delta\\omega$", ylabel="fold along $-\\delta\\omega$",
              title="(c) same $W^\\ast$, different $B^\\ast$")
    ax[2].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "exp10", "fig13_revision_checks.png"))
    plt.close(fig)


def fig_spread():
    recB = np.load(os.path.join(RES, "exp03", "partB.npy"))
    cs = [1.25, 2.0, 4.0]
    cols = dict(zip(cs, ["#c0392b", "#e08e0b", "#2e8b57"]))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7))
    for c in cs:
        r = recB[(recB[:, 0] == c) & (recB[:, 7] == 0)]
        axes[0].loglog(r[:, 2], r[:, 4], "o", ms=3, color=cols[c], alpha=0.75,
                       label=f"$w={c}\\,w^\\ast$, $\\lambda_\\perp={r[0, 3]:.2f}$")
        axes[1].semilogx(r[:, 2], r[:, 4] / r[:, 6], "o", ms=3, color=cols[c], alpha=0.75)
    axes[0].set(xlabel="partition error $\\delta$", ylabel="largest spread in a cluster (rad)",
                title="(a) spread against $\\delta$")
    h, lab = axes[0].get_legend_handles_labels()
    axes[1].legend(h, lab, loc="center right")
    axes[1].axhline(1, color="k", lw=1, ls=":")
    axes[1].set(xlabel="partition error $\\delta$", ylabel="largest spread / $(\\beta\\delta/\\lambda_\\perp)$", ylim=(0, 1.1),
                title="(b) bound held in all 259 runs")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "exp03", "fig06_noise_spread.png"))
    plt.close(fig)


def fig_fold():
    rowsB = np.load(os.path.join(RES, "exp11", "partB.npy"))
    rowsC = np.load(os.path.join(RES, "exp11", "partC.npy"))
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.8))
    R = rowsB[rowsB[:, 1] == 0]
    ax[0].scatter(R[:, 2] - R[:, 3], R[:, 4] - R[:, 5], s=9, color=RED, alpha=0.75)
    lim = 2.2
    ax[0].plot([-lim, lim], [-lim, lim], "k:", lw=1)
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].axvline(0, color="k", lw=0.5)
    ax[0].set(xlabel="exact fold$(+)$ $-$ fold$(-)$", ylabel="predicted from $L^\\ast+sL_1+s^2L_2$",
              title="(a) finite margin, non-collinear")
    for net in range(1, 7):
        Rn = rowsC[(rowsC[:, 0] == 3) & (rowsC[:, 1] == net)]
        ax[1].loglog(Rn[:, 2], Rn[:, 7], "o-", color=RED, ms=3.5, lw=1,
                     label="predicted side" if net == 1 else None)
        ax[1].loglog(Rn[:, 2], Rn[:, 8], "s--", color=RED, mfc="none", ms=3.5, lw=0.8,
                     label="other side" if net == 1 else None)
        ax[1].loglog(Rn[:, 2], Rn[:, 6], "k+", ms=6, label=r"$\lambda^2/(4|c_2\,u\cdot v|)$" if net == 1 else None)
    for net in range(1, 4):
        Rn = rowsC[(rowsC[:, 0] == 2) & (rowsC[:, 1] == net)]
        ax[1].loglog(Rn[:, 2], Rn[:, 7], "o-", color=BLUE, ms=3.5, lw=1,
                     label="collinear" if net == 1 else None)
    ax[1].set(xlabel=r"transverse margin $\lambda_\perp$", ylabel="fold amplitude $s$",
              title="(b) near the rescue threshold")
    ax[1].set_ylim(1e-6, 1e5)
    ax[1].legend(loc="upper left", ncol=2, fontsize=8.5, columnspacing=0.8, handlelength=1.6)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "exp11", "fig14_fold_normal_form.png"))
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig_ring, fig_nonuniform, fig_rev, fig_spread, fig_fold):
        f()
        print("drew", f.__name__)
