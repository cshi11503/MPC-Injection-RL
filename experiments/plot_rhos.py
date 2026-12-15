"""
Figure: SAC with MPC injection at rho = 0, 0.25, 0.5, 0.75 vs MPC (needs the per-episode results
in results/comparison/compare_rhos.npz).

    python -m experiments.plot_rhos                     # fixed start/goal  -> results/comparison/rhos.png
    python -m experiments.plot_rhos --task randends     # random start/goal -> results/comparison/rhos_randends.png
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.compare import RUNS, wilson
from experiments.plot_comparison import INK, MUTED, SURFACE, curve, style

COLORS = {0.0: "#eb6834", 0.25: "#9b6bd6", 0.5: "#2a78d6", 0.75: "#0f4c8a"}
# task -> (run dir of each rho, npz with "rho<r> best.pt" / "rho<r> final.pt" per rho, figure, title)
TASKS = {
    "fixedends": ({0.0: f"{RUNS}/sac_rho0_random_fixedends_cudagraph_seed0",
                   **{r: f"{RUNS}/sac_rho{r:g}_random_fixedends_seed0" for r in (0.25, 0.5, 0.75)}},
                  "results/comparison/compare_rhos.npz", "results/comparison/rhos.png",
                  "random 4-obstacle layouts, fixed start/goal (seed 0)"),
    "randends": ({r: f"{RUNS}/sac_rho{r:g}_random_seed0" for r in COLORS},
                 "results/comparison/compare_randends.npz", "results/comparison/rhos_randends.png",
                 "random 4-obstacle layouts, random start/goal (seed 0)"),
}
MPC_COLOR = "#1baf7a"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=list(TASKS), default="fixedends")
    runs, npz, out, task_title = TASKS[p.parse_args().task]
    RHOS = {r: (run, COLORS[r]) for r, run in runs.items()}
    z = np.load(npz)
    res = {str(n): z[f"r{i}"] for i, n in enumerate(z["names"])}
    mpc = res["MPC"]

    fig = plt.figure(figsize=(13, 8.5), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1], hspace=0.5, wspace=0.3)

    # ---- training curves ----
    for ax, xmax, title in ((fig.add_subplot(gs[0, :2]), 5e6, "Training success over 5M steps"),
                            (fig.add_subplot(gs[0, 2]), 4e5, "First 400k steps")):
        style(ax, title)
        for rho, (run, c) in RHOS.items():
            x, y = curve(run)
            ax.plot(x[x <= xmax] / 1e6, y[x <= xmax], color=c, linewidth=1.6, label=f"rho = {rho:g}")
        ax.axhline(mpc[:, 0].mean(), color=MPC_COLOR, linewidth=2, linestyle=(0, (4, 3)), label="MPC")
        ax.set_xlim(0, xmax / 1e6)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("environment steps (millions)", color=MUTED, fontsize=9)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    fig.axes[0].set_ylabel("success, training episodes\n(rolling mean)", color=MUTED, fontsize=9)
    fig.axes[0].legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK, ncol=5)

    # ---- held-out metrics: best (filled) and 5M-step final (hollow) checkpoint per rho ----
    xs = np.arange(len(RHOS))
    ticks = [f"ρ={r:g}" for r in RHOS] + ["MPC"]

    def points(ax, f, fmt, ci=False):
        for x, (rho, (run, c)) in zip(xs, RHOS.items()):
            for ck, dx, fill in (("best.pt", -0.12, c), ("final.pt", 0.12, SURFACE)):
                r = res[f"rho{rho:g} {ck}"]
                v = f(r)
                if ci:
                    lo, hi = wilson(int(r[:, 0].sum()), len(r))
                    ax.errorbar(x + dx, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=c, linewidth=1.5, capsize=3)
                ax.plot(x + dx, v, "o", color=c, markerfacecolor=fill, markersize=8, markeredgewidth=2)
                ax.annotate(fmt.format(v), (x + dx, v), xytext=(0, 8 if fill == c else -14), textcoords="offset points",
                            ha="center", fontsize=7.5, color=INK)
        v = f(mpc)
        if ci:
            lo, hi = wilson(int(mpc[:, 0].sum()), len(mpc))
            ax.errorbar(len(RHOS), v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=MPC_COLOR, linewidth=1.5, capsize=3)
        ax.plot(len(RHOS), v, "D", color=MPC_COLOR, markersize=8)
        ax.annotate(fmt.format(v), (len(RHOS), v), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=7.5, color=INK)
        ax.set_xticks(list(xs) + [len(RHOS)], ticks, color=INK, fontsize=8.5)
        ax.set_xlim(-0.6, len(RHOS) + 0.6)

    ax = fig.add_subplot(gs[1, 0])
    style(ax, "Success on held-out layouts (95% CI)")
    points(ax, lambda r: r[:, 0].mean(), "{:.1%}", ci=True)
    lo = min(res[n][:, 0].mean() for n in res)
    ax.set_ylim(lo - 0.012, 1.004)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")

    ax = fig.add_subplot(gs[1, 1])
    style(ax, "Collision rate")
    points(ax, lambda r: r[:, 1].mean(), "{:.2%}")
    ax.set_ylim(-0.002, max(res[n][:, 1].mean() for n in res) * 1.2)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1%}")

    ax = fig.add_subplot(gs[1, 2])
    style(ax, "Steps to reach the goal (successes)")
    points(ax, lambda r: r[r[:, 0] > 0, 3].mean(), "{:.1f}")
    st = [res[n][res[n][:, 0] > 0, 3].mean() for n in res]
    ax.set_ylim(min(st) - 9, max(st) + 5)

    reach = {rho: json.load(open(f"{run}/summary.json"))["steps_to_success_threshold"] for rho, (run, _) in RHOS.items()}
    n_pol, n_mpc = len(res["rho0 best.pt"]), len(mpc)
    fig.suptitle(f"MPC injection ratio rho: {task_title}",
                 x=0.065, ha="left", fontsize=13, color=INK)
    fig.text(0.065, 0.015,
             f"Bottom row: deterministic policies on {n_pol:,} unseen layouts (MPC: first {n_mpc:,}). "
             "Filled = best.pt (top-5 on validation, re-ranked on 2,000 test layouts), hollow = 5M-step final checkpoint.\n"
             "Steps until stochastic eval success >= 80%: "
             + ", ".join(f"rho={r:g}: {s / 1e3:.0f}k" for r, s in reach.items()) + ".",
             fontsize=8.5, color=MUTED)
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
