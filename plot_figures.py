"""Regenerate the four manuscript figures from archived or recomputed data."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "reproduced"


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


C_U, C_V, C_W = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def error_style():
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.linewidth": 0.6, "lines.linewidth": 1.4, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def ref_line(ax, t_all, e_all, ta, tb, lam, label, up=20, dx=1.2):
    tt = np.array([ta, tb]); i = np.argmin(abs(t_all - ta))
    y0 = up * max(e_all[i:i + 12].max(), 1e-300)
    ax.semilogy(tt, y0 * np.exp(-lam * (tt - ta)), color=MUTED, lw=0.8)
    ax.text(tb - dx, y0 * np.exp(-lam * (tb - ta)) * 6, label, color=MUTED, fontsize=8)


def figure1():
    error_style()
    A1 = load("A_interval.json")
    A2 = load("A_square.json")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8), sharey=True)
    t1 = np.array(A1["decay"]["t"])
    curves1 = [np.maximum(np.array(A1["decay"][k]), 1e-16) for k in "uvw"]
    t2 = np.array(A2["t"]); E2 = np.maximum(np.array(A2["err"]), 1e-16)
    curves2 = [E2[:, 0], E2[:, 1], E2[:, 2]]
    eig = sorted(A1["eig_k0"], key=lambda z: z[0])
    lam_fast, lam_slow = -eig[0][0], -eig[-1][0]
    for ax, t, cs, title in ((axes[0], t1, curves1, r"(a) $n=1$, $N=200$"), (axes[1], t2, curves2, r"(b) $n=2$, $48\times48$ cells")):
        for c, col, ls, lab in zip(cs, (C_U, C_V, C_W), ("-", "--", ":"),
                                   (r"$\|u-u_*\|_{L^\infty}$", r"$\|v-v_*\|_{L^\infty}$", r"$\|w-w_*\|_{L^\infty}$")):
            ax.semilogy(t, c, color=col, ls=ls, label=lab)
        e_all = np.max(np.vstack(cs), axis=0)
        ref_line(ax, t, e_all, 1.0, 11.0, lam_fast, r"$e^{-%.2f\,t}$" % lam_fast)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel(r"$t$"); ax.grid(True, color=GRID, lw=0.5); ax.set_xlim(0, 25); ax.set_ylim(1e-14, 1)
    ref_line(axes[0], t1, np.max(np.vstack(curves1), axis=0), 16.0, 24.0, lam_slow, r"$e^{-%.2f\,t}$" % lam_slow)
    axes[0].set_ylabel("distance to steady state")
    axes[1].legend(loc="upper right", fontsize=7.5)
    fig.tight_layout(); save(fig, "1_convergence")


def figure2():
    """Figure 2. maximum-norm errors for Holling II uptake (single panel)."""
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False})
    colors = ['#185d93','#ba4d26','#418150']
    hdata=load("A_hollingII.json")
    fig,ax=plt.subplots(figsize=(4.8,3.0),layout='constrained')
    d=hdata['meshes']['200']
    for i,(name,col) in enumerate(zip('uvw',colors)):
        ax.semilogy(d['t'],np.maximum(d['errors'][i],1e-16),color=col,label=name)
    ax.set(xlabel='Time t',ylabel=r'$L^\infty$ error',xlim=(0,35),ylim=(1e-13,1))
    ax.grid(alpha=.2); ax.legend(fontsize=8)
    save(fig, "2_hollingII")


def figure3():
    error_style()
    B = load("B_exclusion.json")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8))
    d = B["neg"]; t = np.array(d["t"])
    cs = [np.maximum(np.array(d[k]), 1e-16) for k in ("eu", "ev", "ew")]
    for c, col, ls, lab in zip(cs, (C_U, C_V, C_W), ("-", "--", ":"),
                               (r"$\|u-\hat u\|_{L^\infty}$", r"$\|v\|_{L^\infty}$", r"$\|w-\hat w\|_{L^\infty}$")):
        axes[0].semilogy(t, c, color=col, ls=ls, label=lab)
    g = -d["Gamma"]
    ref_line(axes[0], t, np.max(np.vstack(cs), axis=0), 8.0, 36.0, g, r"$e^{-%.3f\,t}$" % g, dx=4)
    axes[0].set_title(r"(a) $\Gamma_v=%.3f$" % d["Gamma"], fontsize=8, color=INK)
    axes[0].set_xlabel(r"$t$"); axes[0].set_ylabel("distance to $(\\hat u,0,\\hat w)$")
    axes[0].grid(True, color=GRID, lw=0.5); axes[0].set_xlim(0, 40); axes[0].set_ylim(1e-14, 1)
    axes[0].legend(loc="upper right", fontsize=7.5)
    d = B["zero"]; t = np.array(d["t"]); m = t > 0
    ev = np.array(d["ev"]); eu = np.array(d["eu"]); ew = np.array(d["ew"])
    axes[1].loglog(t[m], eu[m], color=C_U, ls="-", label=r"$\|u-\hat u\|_{L^\infty}$")
    axes[1].loglog(t[m], ev[m], color=C_V, ls="--", label=r"$\|v\|_{L^\infty}$")
    axes[1].loglog(t[m], ew[m], color=C_W, ls=":", label=r"$\|w-\hat w\|_{L^\infty}$")
    tt = np.array([1e2, 1e5]); i = np.argmin(abs(t - 1e2))
    axes[1].loglog(tt, 3 * ev[i] * (tt / 1e2) ** -1.0, color=MUTED, lw=0.8)
    axes[1].text(2e3, 3 * ev[i] * (2e3 / 1e2) ** -1.0 * 2.2, r"$\propto t^{-1}$", color=MUTED, fontsize=8)
    axes[1].set_title(r"(b) $\Gamma_v=0$", fontsize=8, color=INK)
    axes[1].set_xlabel(r"$t$"); axes[1].grid(True, which="major", color=GRID, lw=0.5)
    axes[1].set_xlim(1e-1, 1e5)
    fig.tight_layout(); save(fig, "3_exclusion")


BLUE, ORANGE, GREEN, GOLD = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
III, II = "#075D83", "#B84B16"


def mean_series(rows, law):
    """Return the plotted portion of C(t), the mean per consumer on (0,1)."""
    t, u, v = np.asarray([
        [float(row[k]) for k in ("t", "u_mean", "v_mean")]
        for row in rows if row["law"] == law
    ]).T
    keep = t >= 0.1
    return t[keep], (u[keep] + v[keep]) / 2


def figure4():
    INK, MUTED, GRID = "#111111", "#444440", "#e7e7e4"
    with (DATA / "C_linear.json").open(encoding="utf-8") as f:
        E = json.load(f)
    with (DATA / "series.csv").open(encoding="utf-8", newline="") as f:
        series = list(csv.DictReader(f))

    mpl.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 8.5, "text.color": INK, "pdf.fonttype": 42,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.55, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "lines.linewidth": 1.2, "path.simplify": False,
        "legend.frameon": False, "legend.fontsize": 8,
        "legend.handlelength": 1.8, "legend.handletextpad": 0.5,
        "legend.labelspacing": 0.31, "legend.borderaxespad": 0.4,
    })
    # Fixed geometry in PDF points for a single row at full manuscript width.
    width, height = 6.3 * 72, 180
    fig = plt.figure(figsize=(width / 72, height / 72), facecolor="white")
    a, b, c = [
        fig.add_axes((left / width, 28 / height, 120 / width, 134 / height))
        for left in (35, 172, 323)
    ]
    for ax, title in zip((a, b, c), (
        r"(a)  $(a_2,b_3)=(2,3)$",
        r"(b)  $a_2=b_3=a$,  $\|u\|_{L^\infty}$",
        r"(c)  $a_2=b_3=3$,  $C(t)$",
    )):
        ax.set_title(title, fontsize=9, pad=6)
        ax.set_xlabel(r"$t$", fontsize=9, labelpad=1)
        ax.xaxis.set_label_coords(0.5, -0.126)
        ax.set_yscale("log")
        ax.grid(which="major", color=GRID, linewidth=0.43)
        ax.tick_params(which="major", length=2.6, width=0.55, pad=2.6)
        ax.yaxis.set_minor_locator(NullLocator())
    for ax in a, b:
        ax.set_ylim(0.2, 2e6)
        ax.set_yticks([10**n for n in range(7)])
    b.tick_params(axis="y", labelleft=False)

    # (a) Spatial maxima and the homogeneous solution from the initial means.
    d, ode = E["a"]["200"], E["a"]["ode"]
    a.plot(d["t"], d["u_inf"], color=BLUE, label=r"$\|u\|_{L^\infty}$")
    a.plot(d["t"], d["v_inf"], color=ORANGE, ls="--", label=r"$\|v\|_{L^\infty}$")
    a.plot(ode["t"], ode["U"], color=MUTED, lw=0.78, ls=":",
           label=r"$U,V$ (homogeneous)")
    a.plot(ode["t"], ode["V"], color=MUTED, lw=0.78, ls=":")
    threshold_time = d["T_blowup"]  # Stopping time at 10^6, not a singular time.
    a.axvline(threshold_time, color=MUTED, lw=0.6, ls="-.", zorder=1.6)
    a.text(threshold_time - 0.085, 320, r"$T_{200}=%.4f$" % threshold_time,
           ha="right", color=MUTED, fontsize=8)
    a.set_xlim(0, 2.25)
    a.set_xticks([0, 0.75, 1.5, 2.25], ["0", "0.75", "1.50", "2.25"])
    a.set_ylabel(r"$L^\infty$ norm", labelpad=3)
    a.legend(loc="upper left")

    # (b) Linear uptake on either side of the threshold. The archived
    # trajectories for 3.1 and 3.2 run to t=200. Display only t <= 20.
    for value, style, colour in (
        ("2.8", "-", BLUE), ("2.9", "--", ORANGE),
        ("3.1", "-.", GREEN), ("3.2", ":", GOLD),
    ):
        r = E["b"][value]
        b.plot(r["t"], r["u_inf"], color=colour, ls=style,
               label=rf"$a={value}$")
    b.set_xlim(0, 20)
    b.set_xticks([0, 5, 10, 15, 20])
    b.legend(loc="upper right")

    # (c) Critical case. Both time and mean density have logarithmic scales.
    c.set_xscale("log")
    c.set_xlim(0.1, 1e5)
    c.set_ylim(0.36, 360)
    c.set_xticks([0.1, 1, 10, 100, 1000, 1e4, 1e5],
                 [r"$10^{-1}$", "1", "10", r"$10^2$", r"$10^3$", r"$10^4$", r"$10^5$"])
    c.set_yticks([0.5, 1, 3, 10, 30, 100, 300],
                 ["0.5", "1", "3", "10", "30", "100", "300"])
    c.xaxis.set_minor_locator(NullLocator())
    t3, c3 = mean_series(series, "III")
    t2, c2 = mean_series(series, "II")
    c.plot(t3, c3, lw=1.44, color=III)
    c.plot(t2, c2, lw=1.32, color=II, ls="--")
    c.text(3.0, 42, "Holling III", color=III, fontsize=8.5)
    c.text(8, 0.61, "Holling II", color=II, fontsize=8.5)
    c.annotate(f"{c3[-1]:.3f}", (t3[-1], c3[-1]), xytext=(-20, 0),
               textcoords="offset points", ha="right", va="center",
               color=III, fontsize=8,
               arrowprops={"arrowstyle": "-", "lw": 0.6, "color": III})
    c.annotate(f"{c2[-1]:.3f}", (t2[-1], c2[-1]), xytext=(-3, 5),
               textcoords="offset points", ha="right", color=II, fontsize=8)

    save(fig, "4_critical")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", nargs="?", type=Path, default=DATA)
    DATA = parser.parse_args().data_dir
    OUT.mkdir(exist_ok=True)
    for draw in (figure1, figure2, figure3, figure4):
        with mpl.rc_context():
            draw()
    print(f"Wrote four PDFs to {OUT}")
