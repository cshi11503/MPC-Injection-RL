"""
Upload finished runs to Weights & Biases from their CSV logs (run `wandb login` once first).

    python -m experiments.wandb_upload results/runs/*            # every run
    python -m experiments.wandb_upload results/runs/sac_rho0.5_random_fixedends_seed0

Each run folder becomes one W&B run with the same name (to upload a folder again, delete its W&B run first).
"""
import argparse
import csv
import json
import math
import os

import wandb


def rows(path, prefix):
    """{step: {prefix/column: value}} for the numeric columns of a CSV."""
    out = {}
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            vals = {}
            for k, v in r.items():
                try:
                    if k != "step" and not math.isnan(float(v)):
                        vals[f"{prefix}/{k}"] = float(v)
                except (TypeError, ValueError):
                    pass                                   # text columns (e.g. det_event)
            out[int(float(r["step"]))] = vals
    return out


def upload(run_dir, project):
    run_dir = run_dir.rstrip("/")
    name = os.path.basename(run_dir)
    load = lambda f: json.load(open(os.path.join(run_dir, f))) if os.path.exists(os.path.join(run_dir, f)) else {}
    steps = rows(os.path.join(run_dir, "train_log.csv"), "train")
    for step, vals in rows(os.path.join(run_dir, "eval.csv"), "eval").items():
        steps.setdefault(step, {}).update(vals)
    run = wandb.init(project=project, name=name, id=name, config=load("config.json"), resume="never", reinit=True)
    for step in sorted(steps):
        run.log(steps[step], step=step)
    run.summary.update({k: v for k, v in load("summary.json").items() if not isinstance(v, (list, dict))})
    top5 = load("top5.json")
    if top5:
        run.summary["top5"] = top5
    run.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--project", default="MPC-Injection-RL")
    args = p.parse_args()
    for d in args.run_dirs:
        if os.path.exists(os.path.join(d, "train_log.csv")):
            upload(d, args.project)
