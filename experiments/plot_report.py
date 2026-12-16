"""
Figures of the final report (RL_Report.tex):

    python -m experiments.plot_report      # -> figures/curves.pdf, figures/layouts.pdf
"""
import csv
import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from experiments.make_comparison_gif import run_mpc, run_policy
from experiments.plot_comparison import GRID, INK, MUTED
from experiments.plot_rhos import TASKS

# baseline orange; injection ratio = light -> dark blue; line styles keep it readable in grayscale
STYLE = {0.0: ("#eb6834", "-"), 0.25: ("#7fb2ea", "-"), 0.5: ("#2a78d6", "--"), 0.75: ("#0b3566", "-.")}
MPC = ("#1baf7a", ":")
WINDOW = 200                                    # training episodes in the rolling success rate
TITLES = {"randends": "Random start and goal", "fixedends": "Fixed start and goal"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42})


def rolling(run):
    rows = list(csv.DictReader(open(f"{run}/episodes.csv")))
    goal = np.array([r["outcome"] == "goal" for r in rows], float)
    step = np.array([float(r["step"]) for r in rows])
    return step[WINDOW - 1:], np.convolve(goal, np.ones(WINDOW) / WINDOW, "valid")


def curves():
    fig, axes = plt.subplots(2, 1, figsize=(3.49, 3.6), sharex=True)
    for ax, (task, title) in zip(axes, TITLES.items()):
        for rho, run in TASKS[task][0].items():
            x, y = rolling(run)
            keep = np.unique(np.r_[np.arange(0, len(x), 40), len(x) - 1])
            ax.plot(x[keep] / 1e6, 100 * y[keep], STYLE[rho][1], color=STYLE[rho][0], lw=1.1, label=rf"$\rho={rho:g}$")
        z = np.load(TASKS[task][1])
        ax.axhline(100 * z[f"r{list(z['names']).index('MPC')}"][:, 0].mean(), color=MPC[0], ls=MPC[1], lw=1.4, label="MPC")
        ax.set(xlim=(0, 5), ylim=(0, 103), ylabel="success [%]")
        ax.set_title(title, fontsize=8, loc="left", color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.tick_params(colors=MUTED, length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    axes[1].set_xlabel("environment steps [millions]")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False,
               fontsize=7.5, columnspacing=0.9, handlelength=1.9, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.93), pad=0.3, h_pad=0.8)
    fig.savefig("figures/curves.pdf")


def layouts(seeds=(50_000, 50_001, 50_034, 50_013)):
    """First two test layouts, then the first one only rho=0 fails and the first one rho=0.5 fails."""
    from experiments import generate_mpc_data as g
    runs = TASKS["randends"][0]
    cfg = json.load(open(f"{runs[0.0]}/config.json"))
    g._init(cfg["env"]["n_obstacles"], True)
    fig, axes = plt.subplots(1, 4, figsize=(7.14, 2.15))
    for ax, seed, tag in zip(axes, seeds, "abcd"):
        for rho in (0.0, 0.5, None):
            if rho is None:
                traj, event, env = run_mpc(seed)
                (c, ls), name = MPC, "MPC"
            else:
                traj, event, env = run_policy(f"{runs[rho]}/best.pt", cfg["env"], cfg["args"]["hidden"], seed)
                (c, ls), name = STYLE[rho], rf"SAC, $\rho={rho:g}$"
            print(seed, name, event, len(traj) - 1)
            ax.plot(*traj.T, ls, color=c, lw=1.5, label=name, zorder=4)
            if event != "goal":
                ax.plot(*traj[-1], "x", color=c, ms=7, mew=2, zorder=6)
        for cx, cy, r in env.obstacles:
            ax.add_patch(Circle((cx, cy), r, color="#c9c8c2", lw=0))
        ax.add_patch(Circle(env.goal, cfg["env"]["goal_radius"], fill=False, ec=INK, lw=0.9, zorder=5))
        ax.plot(*env.start, "s", color=INK, ms=3.5, zorder=5)
        ax.set(xlim=(0, 10), ylim=(0, 10), xticks=[], yticks=[], aspect="equal")
        ax.set_xlabel(f"({tag})", labelpad=2)
        for s in ax.spines.values():
            s.set_color(MUTED)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.92), pad=0.3, w_pad=0.6)
    fig.savefig("figures/layouts.pdf")


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    curves()
    layouts()
