"""Draw the figures of the manuscript from the results stored by notebooks 02, 03, 06, 10, 11 and 14.

The figures are drawn at close to their printed width (6.69 in; a Physical Review two-column figure is set at 7.0 in)
so that every label is at least 8 pt, i.e. capitals at least 2 mm high. Run from the repository root:  python scripts/make_figures.py
"""
import os
import sys

import numpy as np
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "src"))
import signedsync as ss  # noqa: E402

WIDTH = 6.69  # inches; set at the full two-column width (7.0 in) in Physical Review, so labels grow slightly
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5, "figure.dpi": 100, "savefig.dpi": 300, "lines.markersize": 4,
})
RED, BLUE = "#c0392b", "#1f5f9e"
# Sub- and superscript numerals (log-axis exponents, L_1, s^2, c_2) are drawn at 0.7 of the font size by default,
# 1.6 mm high in print; APS asks for >= 2 mm. 0.9 brings them to 2.06 mm.
import matplotlib._mathtext as _mathtext  # noqa: E402
_mathtext.SHRINK_FACTOR = 0.9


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
        ax.plot(t_fine, np.maximum(0, -mu) / (-2 * m * c), "k-", lw=1.5, label=r"Theory $w^\ast$")
        bad = np.argwhere((held != pred) & (ws[:, None] > 0))
        if len(bad):
            ax.plot(ts[bad[:, 1]], ws[bad[:, 0]], "rx", ms=6, label="Theory $\\neq$ simulation")
        ax.set_ylim(ws[0] - dw / 2, ws[-1] + dw / 2)
        ax.set_title(f"({'a' if q == 3 else 'b'}) {'Collinear' if q == 3 else 'Noncollinear'} twist $q={q}$ "
                     f"(offset {360 * q / k:.0f}°)")
        ax.set_xlabel("Shape parameter $t$ of the cells")
    axes[0].set_ylabel("Repulsion $w$ between clusters")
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
    for ax, R_all, title in ((axes[0], rows, "(a) Two antiphase clusters (collinear)"),
                             (axes[1], rows3, "(b) Three-cluster splay (noncollinear)")):
        for r in range(1, m + 1):
            R = R_all[R_all[:, 0] == r]
            x = r + 0.25 * (rng.random(len(R)) - 0.5)
            fin = np.isfinite(R[:, 1])
            ok = fin & (R[:, 1] <= 6)
            ax.scatter(x[ok], R[ok, 1], s=10, color=BLUE, label="Exact $w^\\ast$" if r == 3 else None)
            ax.scatter(x[~fin], np.full((~fin).sum(), 6.55), marker="x", color=RED, s=18,
                       label="No rescue at any $w$" if r == 1 else None)
            hi = fin & (R[:, 1] > 6)
            ax.scatter(x[hi], np.full(hi.sum(), 6.25), marker="^", color=BLUE, s=18,
                       label="Finite $w^\\ast>6$ (off scale)" if r == 1 else None)
        ax.plot(rr, -mu / rr, "k-", lw=1.2, label="Uniform formula $-\\mu_{\\min}/r$")
        ax.set_ylim(0, 6.8)
        ax.set_yticks(range(7))
        ax.axhline(6.05, color="0.5", lw=0.6)  # values above this line are off scale (caption)
        ax.set_xlabel("Links per node into each other cluster, $r$")
        ax.set_title(title)
    axes[0].set_ylabel("Rescue threshold $w^\\ast$")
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
    ax[0].loglog(R[:, 7], R[:, 6], "o", ms=3.5, color="0.55", label="Lower (Weyl)")
    ax[0].loglog(R[:, 8], R[:, 6], "s", ms=4, mew=0.8, mfc="none", color="k", label="Upper (Schur)")
    lim = [max(1e-3, np.nanmin(R[:, 6:9])), np.nanmax(R[:, 6:9])]
    ax[0].plot(lim, lim, "k:", lw=1)
    ax[0].set(xlabel="Bound", ylabel="Exact $w^\\ast$", title=f"(a) Threshold, {len(R)} networks")
    ax[0].set_ylim(top=1e5)  # headroom so the legend does not cover data
    ax[0].legend(loc="upper left")
    names = ["Splay, $r=4$", "Antiphase, $r=4$", "Antiphase, $r=2$"]
    styles = [dict(color=RED, marker="^"), dict(color=BLUE, marker="o"), dict(color=BLUE, marker="s", mfc="none")]
    for ci in range(3):
        Rb = rowsB[rowsB[:, 0] == ci]
        ax[1].plot(Rb[:, 2], Rb[:, 3], ls="none", ms=3.5, alpha=0.8, label=names[ci], **styles[ci])
    ax[1].axvline(ss.fsfn_threshold("B"), color="k", lw=0.8, ls="--", ymax=0.55)  # stop below the legend
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set(xlabel="Fraction $p$ of links kept in cells", ylabel="$\\lambda_\\perp$", title="(b) Fragmentation")
    ax[1].set_ylim(-0.05, 2.75)
    ax[1].legend(loc="upper left")
    for c, col, lab, mk in ((0, RED, "Noncollinear", "^"), (1, BLUE, "Collinear", "o")):
        Rd = rowsD[rowsD[:, 3] == c]
        ax[2].scatter(Rd[:, 4], Rd[:, 5], s=8, color=col, marker=mk, alpha=0.8, label=lab)
    mx = rowsD[:, 4:6].max() * 1.05
    ax[2].plot([0, mx], [0, mx], "k:", lw=1)
    ax[2].set(xlabel="Fold along $+\\delta\\omega$", ylabel="Fold along $-\\delta\\omega$",
              title="(c) Same $W^\\ast$, different $B^\\ast$")
    ax[2].set_ylim(-0.2, 5.6)  # headroom so the legend does not cover the collinear points on the diagonal
    ax[2].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "exp10", "fig13_revision_checks.png"))
    plt.close(fig)


def fig_spread():
    recB = np.load(os.path.join(RES, "exp03", "partB.npy"))
    cs = [1.25, 2.0, 4.0]
    cols = dict(zip(cs, ["#482475", "#21918c", "#7ad151"]))  # viridis 0.1/0.5/0.8: colour-blind safe, distinct grays
    mks = dict(zip(cs, ["o", "s", "^"]))  # distinct markers so the panels also read in black and white
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7))
    for c in cs:
        r = recB[(recB[:, 0] == c) & (recB[:, 7] == 0)]
        axes[0].loglog(r[:, 2], r[:, 4], mks[c], ms=3, color=cols[c], mec="0.15", mew=0.5, alpha=0.75,
                       label=f"$w={c}\\,w^\\ast$, $\\lambda_\\perp={r[0, 3]:.2f}$")
        axes[1].semilogx(r[:, 2], r[:, 4] / r[:, 6], mks[c], ms=3, color=cols[c], mec="0.15", mew=0.5, alpha=0.75)
    axes[0].set(xlabel="Partition error $\\delta$", ylabel="Largest spread in a cluster (rad)",
                title="(a) Spread against $\\delta$")
    h, lab = axes[0].get_legend_handles_labels()
    axes[1].legend(h, lab, loc="center right")
    axes[1].axhline(1, color="k", lw=1, ls=":")
    axes[1].set(xlabel="Partition error $\\delta$", ylabel="Largest spread / $(\\beta\\delta/\\lambda_\\perp)$", ylim=(0, 1.1),
                title="(b) Bound held in all 259 runs")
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
    ax[0].set(xlabel="Exact fold$(+)$ $-$ fold$(-)$", ylabel="Predicted fold$(+)$ $-$ fold$(-)$",
              title="(a) Finite margin, noncollinear")
    for net in range(1, 7):
        Rn = rowsC[(rowsC[:, 0] == 3) & (rowsC[:, 1] == net)]
        ax[1].loglog(Rn[:, 2], Rn[:, 7], "o-", color=RED, ms=3.5, lw=1,
                     label="Predicted side" if net == 1 else None)
        ax[1].loglog(Rn[:, 2], Rn[:, 8], "s--", color=RED, mfc="none", ms=3.5, lw=0.8,
                     label="Other side" if net == 1 else None)
        ax[1].loglog(Rn[:, 2], Rn[:, 6], "k+", ms=6, label=r"$\lambda^2/(4|c_2\,u\cdot v|)$" if net == 1 else None)
    for net in range(1, 4):
        Rn = rowsC[(rowsC[:, 0] == 2) & (rowsC[:, 1] == net)]
        ax[1].loglog(Rn[:, 2], Rn[:, 7], "D-", color=BLUE, ms=3.5, lw=1.6,
                     label="Collinear" if net == 1 else None)
    ax[1].set(xlabel=r"Transverse margin $\lambda_\perp$", ylabel="Fold amplitude $s$",
              title="(b) Near the rescue threshold")
    ax[1].set_ylim(1e-6, 1e5)
    ax[1].set_xticks([1e-3, 2e-3, 4e-3])  # 3x10^-3 and 4x10^-3 labels touched
    ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].legend(loc="upper left", ncol=2, fontsize=8.5, columnspacing=0.8, handlelength=1.6)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "exp11", "fig14_fold_normal_form.png"))
    plt.close(fig)


FILES = ["exp02/fig04_ring6_rescue.png", "exp06/fig09_nonuniform.png", "exp10/fig13_revision_checks.png",
         "exp03/fig06_noise_spread.png", "exp11/fig14_fold_normal_form.png", "exp14/fig15_pattern_rule.png"]


def fig_rule(path=None):
    """Which patterns attraction can hold: examples, stable states of random attractive networks, best stability."""
    import pattern_rule as pr
    states = np.load(os.path.join(RES, "exp14", "random_states.npy"))
    best = np.load(os.path.join(RES, "exp14", "best_lambda.npy"))
    fig = plt.figure(figsize=(WIDTH, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.15], wspace=0.42, left=0.02, right=0.985, bottom=0.18, top=0.89)
    inner = gs[0].subgridspec(2, 2, wspace=0.08, hspace=0.42)
    wide = 95 * np.pi / 180
    examples = [("3 at 120°", np.arange(3) * 2 * np.pi / 3), ("5 at 72°", np.arange(5) * 2 * np.pi / 5),
                ("5, gap 95°", np.arange(5) * (2 * np.pi - wide) / 4),
                ("5, gap 110°", np.arange(5) * (2 * np.pi - 110 * np.pi / 180) / 4)]
    for i, (name, ph) in enumerate(examples):
        ax = fig.add_subplot(inner[i // 2, i % 2])
        ok = pr.attraction_suffices(ph)
        ph = ph - ph[-1] / 2 + 1.5 * np.pi  # widest gap at the top
        t = np.linspace(0, 2 * np.pi, 200)
        ax.plot(np.cos(t), np.sin(t), color="0.75", lw=1)
        ax.plot(np.cos(ph), np.sin(ph), "o" if ok else "^", color=BLUE if ok else RED, ms=6)
        ax.set_title(name, fontsize=8.5, pad=2)
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-1.25, 1.25)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.text(0.02, 0.955, "(a) Patterns", fontsize=9)
    fig.text(0.02, 0.085, "●", color=BLUE, fontsize=8, family="DejaVu Sans", va="center")
    fig.text(0.05, 0.085, "attraction suffices", fontsize=8.5, va="center")
    fig.text(0.02, 0.025, "▲", color=RED, fontsize=8, family="DejaVu Sans", va="center")
    fig.text(0.05, 0.025, "repulsion needed", fontsize=8.5, va="center")

    ax = fig.add_subplot(gs[1])
    k = states[:, 0] + np.random.default_rng(0).uniform(-0.28, 0.28, len(states))
    ax.plot(k, np.degrees(states[:, 1]), ".", color=BLUE, ms=2, alpha=0.45, rasterized=True)
    ks = np.arange(5, 16)
    ax.step(np.r_[4.5, ks + 0.5], np.degrees([pr.largest_gap_limit(5)] + [pr.largest_gap_limit(j) for j in ks]),
            where="pre", color=RED, lw=1.5)
    ax.axhline(np.degrees(pr.largest_gap_limit()), color="k", lw=0.8, ls="--")
    ax.text(15.4, 104.3, "102.55°", ha="right", fontsize=8.5)
    ax.set(xlim=(4.4, 15.6), ylim=(20, 112), xlabel="Number of distinct phases $k$", ylabel="Largest gap (deg)",
           title="(b) Stable states found")
    ax.set_xticks([5, 7, 9, 11, 13, 15])

    ax = fig.add_subplot(gs[2])
    ok = best[:, 2] < 1
    ax.axhline(0, color="0.6", lw=0.8)
    ax.axvline(1, color="k", lw=0.8, ls="--")
    ax.plot(best[ok, 2], 100 * best[ok, 3], "o", color=BLUE, ms=3)
    ax.plot(best[~ok, 2], 100 * best[~ok, 3], "^", color=RED, ms=3)
    ax.set(xlabel=r"$\Sigma\,\tan g_i\;/\;|\tan g_{\max}|$", ylabel=r"Best attainable $\lambda_2$ ($\times10^{-2}$)",
           title="(c) Best attractive network")
    fig.savefig(path or os.path.join(RES, "exp14", "fig15_pattern_rule.png"))
    plt.close(fig)


def to_rgb():
    """Drop the alpha channel matplotlib writes (production takes RGB), keeping 300 dpi."""
    from PIL import Image
    for f in FILES:
        path = os.path.join(RES, f)
        Image.open(path).convert("RGB").save(path, dpi=(300, 300))


if __name__ == "__main__":
    for f in (fig_ring, fig_nonuniform, fig_rev, fig_spread, fig_fold, fig_rule):
        f()
        print("drew", f.__name__)
    to_rgb()
