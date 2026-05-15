"""
Aggregate results from one or more run directories and produce comparison
tables / plots:
  - validation loss curve overlay (Fig. 5a)
  - per-block output magnitude bar chart (Fig. 5b)
  - per-block gradient norm bar chart (Fig. 5c)
  - long-context passkey accuracy / logprob-gap heatmap

Reads:
    <run_dir>/history.json       (val loss curve)
    <run_dir>/probes.json        (per-block magnitude + grad norm)
    <run_dir>/longtext.json      (passkey eval grid)

Usage:
    python -m src.analyze --runs ckpt/tiny_prenorm ckpt/tiny_attnres \
        --labels baseline block_attnres --out_dir reports/tiny
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_run(run_dir: Path) -> dict:
    out: dict = {}
    h = run_dir / "history.json"
    p = run_dir / "probes.json"
    l = run_dir / "longtext.json"
    if h.exists():
        out["history"] = json.loads(h.read_text())
    if p.exists():
        out["probes"] = json.loads(p.read_text())
    if l.exists():
        out["longtext"] = json.loads(l.read_text())
    return out


def plot_loss_curves(runs: list[dict], labels: list[str], out_path: Path):
    plt.figure(figsize=(6, 4))
    for run, lbl in zip(runs, labels):
        if "history" not in run:
            continue
        steps = [r["step"] for r in run["history"]]
        loss = [r["val_loss"] for r in run["history"]]
        plt.plot(steps, loss, marker=".", label=lbl)
    plt.xlabel("step")
    plt.ylabel("val loss")
    plt.title("Validation loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def plot_per_block(
    runs: list[dict], labels: list[str], key: str, ylabel: str, out_path: Path
):
    plt.figure(figsize=(7, 4))
    for run, lbl in zip(runs, labels):
        if "probes" not in run:
            continue
        vals = run["probes"][key]
        idx = list(range(len(vals)))
        plt.plot(idx, vals, marker="o", label=lbl, linewidth=2)
    plt.xlabel("transformer block index")
    plt.ylabel(ylabel)
    plt.title(ylabel)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def print_loss_table(runs: list[dict], labels: list[str]):
    if not all("history" in r for r in runs):
        print("(loss table skipped — missing history)")
        return
    print(f"{'step':>6}", end="")
    for lbl in labels:
        print(f"{lbl:>14}", end="")
    if len(runs) >= 2:
        print(f"{'Δ':>10}", end="")
    print()
    n = min(len(r["history"]) for r in runs)
    for i in range(n):
        s = runs[0]["history"][i]["step"]
        print(f"{s:6d}", end="")
        vals = []
        for run in runs:
            v = run["history"][i]["val_loss"]
            vals.append(v)
            print(f"{v:14.4f}", end="")
        if len(runs) >= 2:
            print(f"{vals[1] - vals[0]:+10.4f}", end="")
        print()


def print_probe_table(runs: list[dict], labels: list[str]):
    if not all("probes" in r for r in runs):
        print("(probe table skipped — missing probes)")
        return
    n = len(runs[0]["probes"]["output_norms_per_block"])
    print()
    print(f"per-block output magnitude:")
    print(f"{'blk':>4}", end="")
    for lbl in labels:
        print(f"{lbl:>14}", end="")
    print()
    for i in range(n):
        print(f"{i:4d}", end="")
        for run in runs:
            print(f"{run['probes']['output_norms_per_block'][i]:14.3f}", end="")
        print()
    print(f"max/min: ", end="")
    for run, lbl in zip(runs, labels):
        v = run["probes"]["output_norms_per_block"]
        print(f"{lbl}={max(v)/min(v):.2f}x  ", end="")
    print()

    print()
    print(f"per-block gradient norm:")
    print(f"{'blk':>4}", end="")
    for lbl in labels:
        print(f"{lbl:>14}", end="")
    print()
    for i in range(n):
        print(f"{i:4d}", end="")
        for run in runs:
            print(f"{run['probes']['grad_norms_per_block'][i]:14.4e}", end="")
        print()
    print(f"max/min: ", end="")
    for run, lbl in zip(runs, labels):
        v = run["probes"]["grad_norms_per_block"]
        print(f"{lbl}={max(v)/min(v):.2f}x  ", end="")
    print()


def print_longtext_table(runs: list[dict], labels: list[str]):
    if not all("longtext" in r for r in runs):
        print("(longtext table skipped — missing longtext)")
        return
    print()
    print(f"long-context passkey: greedy accuracy / logprob gap (nats)")
    for run, lbl in zip(runs, labels):
        print(f"\n{lbl}")
        grid_a = run["longtext"]["grid_greedy_acc"]
        grid_g = run["longtext"]["grid_logprob_gap_nats"]
        ctxs = sorted([int(k) for k in grid_a.keys()])
        depths = sorted({float(d) for v in grid_a.values() for d in v.keys()})
        print(f"{'ctx':>6}", end="")
        for d in depths:
            print(f"  d={d:.2f}", end="")
        print()
        for c in ctxs:
            print(f"{c:6d} acc:", end="")
            for d in depths:
                print(f" {grid_a[str(c)].get(f'{d:.2f}', float('nan')):>5.2f}", end="")
            print()
            print(f"        gap:", end="")
            for d in depths:
                v = grid_g[str(c)].get(f"{d:.2f}", float("nan"))
                print(f" {v:+5.2f}", end="")
            print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--out_dir", default="reports/default")
    args = p.parse_args()
    assert len(args.runs) == len(args.labels)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = [load_run(Path(r)) for r in args.runs]

    print("================ VALIDATION LOSS ================")
    print_loss_table(runs, args.labels)
    print_probe_table(runs, args.labels)
    print_longtext_table(runs, args.labels)

    plot_loss_curves(runs, args.labels, out_dir / "val_loss.png")
    plot_per_block(
        runs, args.labels,
        "output_norms_per_block",
        "per-block ||output||",
        out_dir / "per_block_output_magnitude.png",
    )
    plot_per_block(
        runs, args.labels,
        "grad_norms_per_block",
        "per-block ||grad||",
        out_dir / "per_block_gradient_norm.png",
    )
    print(f"\n[analyze] plots saved to {out_dir}/")


if __name__ == "__main__":
    main()
