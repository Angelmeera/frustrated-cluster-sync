"""Draw the three figures of the paper from the results stored by notebooks 14 and 15.

Run from the repository root:  python scripts/make_figures.py [--pdf DIR] [--clusters]
"""
import argparse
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

WIDTH = 6.69  # inches (170 mm)
plt.rcParams.update({
    "font.family": ["Liberation Sans", "DejaVu Sans"], "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic", "mathtext.cal": "Liberation Sans:italic", "mathtext.fallback": "stix", "pdf.fonttype": 42,
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5, "figure.dpi": 100, "savefig.dpi": 300, "lines.markersize": 4,
})
RED, BLUE = "#c0392b", "#1f5f9e"
# Sub- and superscripts are drawn at 0.7 of the font size by default, too small in print.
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
         "exp03/fig06_noise_spread.png", "exp11/fig14_fold_normal_form.png", "exp15/fig1_rule.png",
         "exp15/fig3_price.png", "exp15/fig2_limits.png"]


def spring(ax, p, q, coils, amp, **kw):
    """Zigzag from p to q."""
    p, q = np.array(p), np.array(q)
    u = (q - p) / np.hypot(*(q - p))
    t = np.r_[0, 0.18, np.linspace(0.18, 0.82, 2 * coils + 1)[1:-1], 0.82, 1]
    side = np.r_[0, 0, [amp * (-1) ** i for i in range(2 * coils - 1)], 0, 0]
    xy = p + t[:, None] * (q - p) + side[:, None] * np.array([-u[1], u[0]])
    ax.plot(*xy.T, solid_joinstyle="round", **kw)


def fig_rule():
    """The rule: ring of springs, the key inequality for all pairs of a forbidden pattern, best stability."""
    import pattern_rule as pr
    best = np.load(os.path.join(RES, "exp14", "best_lambda.npy"))
    deg = np.pi / 180
    fig = plt.figure(figsize=(WIDTH, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.15], wspace=0.42, left=0.0, right=0.985, bottom=0.18, top=0.89)

    ax = fig.add_subplot(gs[0])
    wide = 100 * deg
    small = np.array([70, 58, 74, 58]) * deg  # sum 260
    ph = np.r_[0, np.cumsum(small)] + np.pi / 2 + wide / 2
    xy = np.c_[np.cos(ph), np.sin(ph)]
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="0.8", lw=0.8))
    for a, b in zip(xy[:-1], xy[1:]):
        spring(ax, a, b, 5, 0.07, color=BLUE, lw=1.1)
    spring(ax, xy[-1], xy[0], 5, 0.07, color=RED, lw=1.1)
    ax.plot(*xy.T, "o", color="k", ms=5.5, zorder=3)
    t = np.linspace(ph[-1], ph[0] + 2 * np.pi, 60)
    ax.plot(1.17 * np.cos(t), 1.17 * np.sin(t), color=RED, lw=0.9)
    ax.text(0, 1.22, r"$g_{\max}>90^\circ$", ha="center", va="bottom", fontsize=9)
    ax.text(0, 0.38, "negative stiffness", ha="center", va="center", fontsize=8)
    ax.text(0, -0.2, "positive\nstiffness", ha="center", va="center", fontsize=8)
    ax.set(xlim=(-1.25, 1.25), ylim=(-1.35, 1.5))
    ax.set_aspect("equal")
    ax.axis("off")
    fig.text(ax.get_position().x0 + ax.get_position().width / 2, 0.915, "(a) Ring of springs", ha="center", fontsize=9)

    ax = fig.add_subplot(gs[1])
    g = np.array([28, 20, 45, 31, 24, 40, 26, 34]) * deg  # sum 248, widest gap 112 deg
    phi, h = np.r_[0, np.cumsum(g)], np.r_[0, np.cumsum(np.tan(g))]
    assert not pr.attraction_suffices(phi) and abs(pr.gaps(phi).max() / deg - 112) < 1e-9
    i, j = np.triu_indices(9, 1)
    d, X = phi[j] - phi[i], h[j] - h[i]
    assert np.all(X * np.cos(d) <= np.sin(d) + 1e-12)
    top = 6.4
    lo, hi = np.linspace(0, np.arctan(top), 200), np.linspace(np.pi, np.pi + np.arctan(top), 200)
    ax.fill_between(lo / deg, np.tan(lo), top, color=RED, alpha=0.13, lw=0)
    ax.fill_between(np.r_[hi / deg, 270], 0, np.r_[np.tan(hi), top], color=RED, alpha=0.13, lw=0)
    ax.plot(lo / deg, np.tan(lo), color=RED, lw=1.2)
    ax.plot(hi / deg, np.tan(hi), color=RED, lw=1.2)
    ax.plot(d / deg, X, "o", color=BLUE, ms=3, zorder=3)
    ax.text(36, 4.0, "excluded", ha="center", va="center", rotation=90, fontsize=8.5)
    ax.text(258, 1.3, "excluded", ha="center", va="center", rotation=90, fontsize=8.5)
    ax.set(xlim=(0, 270), ylim=(0, top), xlabel=r"Phase difference $\delta$ (deg)", ylabel=r"Difference $X$ of displacement",
           title="(b) Pairs in a forbidden pattern")
    ax.set_xticks([0, 90, 180, 270])

    ax = fig.add_subplot(gs[2])
    ok = best[:, 2] < 1
    ax.axhline(0, color="0.6", lw=0.8)
    ax.axvline(1, color="k", lw=0.8, ls="--")
    ax.plot(best[ok, 2], 100 * best[ok, 3], "o", color=BLUE, ms=3, label="allowed")
    ax.plot(best[~ok, 2], 100 * best[~ok, 3], "^", color=RED, ms=3, label="forbidden")
    ax.legend(frameon=False, handletextpad=0.1, borderaxespad=0.1)
    ax.set(xlabel=r"Ratio $S\;/\;|\tan g_{\max}|$", ylabel=r"Best $\lambda_2(L^{*})$ ($\times10^{-2}$)",
           title="(c) Best attractive network")
    save(fig, "fig1_rule")


def fig_price():
    """Least repulsion and least frequency cost of forbidden patterns with the bounds, and fate beyond the limit."""
    import pattern_rule as pr
    price, beyond = (np.load(os.path.join(RES, "exp15", f + ".npy")) for f in ("price", "beyond"))
    colors, marks = {3: "#6a4ce2", 5: "#d9601f", 8: "#009b7d"}, {3: "s", 5: "o", 8: "^"}
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.55))
    for ax, col, ymax, name in ((axes[0], 2, 2.25, "Least total repulsion $R$"), (axes[1], 4, 9.0, r"Least $\Sigma_i\,\delta\omega_i y_i\,/\,\sigma$")):
        for k in (3, 5, 8):
            p = price[price[:, 0] == k]
            G = np.concatenate([np.linspace(a, b, 60, endpoint=False) for a, b in ((92, 179.99), (180.01, 300))])
            bound = pr.repulsion_needed if col == 2 else pr.frequencies_needed
            b = np.full(len(G), np.nan)
            for i, x in enumerate(G):
                ph = np.arange(k) * (360 - x) * np.pi / 180 / (k - 1)
                if not pr.attraction_suffices(ph) and (col == 2 or np.sort(pr.gaps(ph))[-2] < np.pi / 2):
                    b[i] = bound(ph)
            if k == 3 and col == 2:
                b[np.flatnonzero(G > 180)[0] - 1] = np.nan
            ax.plot(G, b, color=colors[k], lw=1.3)
            keep = np.arange(len(p)) % (3 if k > 3 else 1) == 0
            y = p[keep, col]
            ax.plot(p[keep, 1][y < ymax], y[y < ymax], marks[k], color=colors[k], ms=3.2, mfc="white" if k == 3 else colors[k],
                    label=f"$k={k}$")
        ax.set(xlim=(88, 304), ylim=(0, ymax), xlabel="Widest gap (deg)")
        ax.set_xticks([90, 180, 270])
        ax.set_title(("(a) " if col == 2 else "(b) ") + name)
    axes[0].legend(frameon=False, loc="upper right", ncol=3, handletextpad=0.0, columnspacing=0.6, borderaxespad=0.1)
    ax = axes[2]
    for k in (5, 8):
        b = beyond[beyond[:, 0] == k]
        lim = np.degrees(pr.largest_gap_limit(k))
        ax.plot([80, lim], [80, lim], color="0.55", lw=1, ls=":")
        ax.plot(np.r_[lim, b[b[:, 1] > lim, 1]], np.r_[lim, b[b[:, 1] > lim, 5]], color=colors[k], lw=1.3)
        ax.plot([lim, lim], [60, lim], color=colors[k], lw=0.8, ls="--")
        ax.plot(b[:, 1], b[:, 3:5].mean(1), marks[k], color=colors[k], ms=3.5, label=f"$k={k}$")
    ax.legend(frameon=False, loc="upper right", handletextpad=0.0, borderaxespad=0.1)
    ax.set(xlabel="Widest gap of the target (deg)", title="(c) Final widest gap (deg)", ylim=(74, 104), xlim=(88, 123))
    fig.tight_layout(w_pad=1.4)
    save(fig, "fig3_price")


def fig_limits():
    """Examples, and widest gaps of attractive networks pushed to the edge of stability."""
    import pattern_rule as pr
    pushed = np.load(os.path.join(RES, "exp15", "pushed_states.npy"))
    fig = plt.figure(figsize=(WIDTH, 2.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.7], wspace=0.25, left=0.02, right=0.985, bottom=0.18, top=0.89)
    inner = gs[0].subgridspec(2, 2, wspace=0.08, hspace=0.42)
    examples = [("3 at 120°", 3, 120), ("5 at 72°", 5, 72), ("5, gap 95°", 5, 95), ("5, gap 110°", 5, 110)]
    for i, (name, k, wide) in enumerate(examples):
        ax = fig.add_subplot(inner[i // 2, i % 2])
        ph = np.arange(k) * (360 - wide) * np.pi / 180 / (k - 1)
        ok = pr.attraction_suffices(ph)
        ph = ph - ph[-1] / 2 + 1.5 * np.pi  # widest gap at the top
        t = np.linspace(0, 2 * np.pi, 200)
        ax.plot(np.cos(t), np.sin(t), color="0.75", lw=1)
        ax.plot(np.cos(ph), np.sin(ph), "o" if ok else "^", color=BLUE if ok else RED, ms=6)
        ax.set_title(name, fontsize=8.5, pad=2)
        ax.set(xlim=(-1.25, 1.25), ylim=(-1.25, 1.25))
        ax.set_aspect("equal")
        ax.axis("off")
    fig.text(0.02, 0.955, "(a) Patterns", fontsize=9)
    for y, mark, color, text in ((0.085, "o", BLUE, "attraction suffices"), (0.025, "^", RED, "repulsion needed")):
        fig.add_artist(plt.Line2D([0.03], [y], marker=mark, color=color, ms=5, ls=""))
        fig.text(0.05, y, text, fontsize=8.5, va="center")

    ax = fig.add_subplot(gs[1])
    k = pushed[:, 0] + np.random.default_rng(0).uniform(-0.28, 0.28, len(pushed))
    ax.plot(k, np.degrees(pushed[:, 1]), ".", color=BLUE, ms=3, alpha=0.6)
    ks = np.arange(5, 24)
    lim = np.degrees([pr.largest_gap_limit(j) for j in ks])
    ax.step(np.r_[4.5, ks + 0.5], np.r_[lim[0], lim], where="pre", color=RED, lw=1.5)
    ax.axhline(np.degrees(pr.largest_gap_limit()), color="k", lw=0.8, ls="--")
    ax.text(22.4, 103.2, "102.55°", ha="right", fontsize=8.5)
    ax.axhline(90, color="0.8", lw=0.8)
    ax.set(xlim=(4.5, 22.6), ylim=(50, 107), xlabel="Number of distinct phases $k$", ylabel="Widest gap (deg)",
           title="(b) Attractive networks at the edge of stability")
    ax.set_xticks(range(5, 23, 2))
    save(fig, "fig2_limits")


PDF_DIR = None


def save(fig, name):
    fig.savefig(os.path.join(RES, "exp15", name + ".png"))
    if PDF_DIR:
        fig.savefig(os.path.join(PDF_DIR, "Figure_" + name[3] + ".pdf"))
    plt.close(fig)


def to_rgb():
    """Drop the alpha channel matplotlib writes (production takes RGB), keeping 300 dpi."""
    from PIL import Image
    for f in FILES:
        path = os.path.join(RES, f)
        Image.open(path).convert("RGB").save(path, dpi=(300, 300))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--pdf", metavar="DIR", help="also write Figure_1.pdf to Figure_3.pdf to this folder")
    args.add_argument("--clusters", action="store_true", help="also draw the figures of the cluster results (notebooks 01-13)")
    args = args.parse_args()
    PDF_DIR = args.pdf
    for f in (fig_rule, fig_limits, fig_price) + ((fig_ring, fig_nonuniform, fig_rev, fig_spread, fig_fold) if args.clusters else ()):
        f()
        print("drew", f.__name__)
    to_rgb()
