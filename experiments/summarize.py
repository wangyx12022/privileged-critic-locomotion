"""Compute per-seed statistics first. Aggregate across seeds with sample SD."""
from pathlib import Path
import argparse

import pandas as pd


def g1(df):
    main = df[df.force_N.isin([100, 220, 340])]
    cols = ["fall", "peak_tilt_deg", "peak_height_drop_cm", "rms_roll_pitch_rate_rad_s", "mean_xy_error_mps"]
    if not (main.groupby(["seed", "method"]).size() == 576).all():
        raise ValueError("Each G1 run needs 576 standard trials.")
    yield "overall", main, [], cols
    yield "sweep", df[df.command == "walk_06"], ["force_N"], ["fall"]
    for field in ("command", "direction"):
        yield field, df[df.force_N == 340], [field], ["fall"]


def benchmark(df):
    idx = ["task", "seed", "command", "direction", "trial"]
    df = df[df.force_n == 420]
    reached = df.pivot(index=idx, columns="variant", values="reached_push")
    valid = reached[["baseline", "feet"]].eq(1).all(axis=1)
    data = df.merge(valid.rename("paired").reset_index(), on=idx)
    data = data[data.paired].copy()
    data["failure"] = 100 * (1 - data.survived)
    yield "failure", data.rename(columns={"variant": "method"}), ["task"], ["failure"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=["g1", "benchmark"])
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "runs")
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--names", nargs="+", required=True, help="G1 methods or benchmark tasks")
    args = p.parse_args()
    root = args.root / args.suite
    files = sorted({root / f"seed{seed}" / "evaluation" / f"{name}.csv"
                    for seed in args.seeds for name in args.names})
    if not files:
        p.error(f"No evaluation CSVs under {root}")
    frames = []
    for f in files:
        d = pd.read_csv(f)
        d["seed"] = int(f.parents[1].name[4:])
        if args.suite == "g1":
            d["method"] = f.stem
        elif not d["task"].eq(f.stem).all():
            raise ValueError(f"Unexpected task in {f}")
        frames.append(d)
    compute = g1 if args.suite == "g1" else benchmark
    for name, data, keys, cols in compute(pd.concat(frames, ignore_index=True)):
        groups = keys + ["method"]
        trials = data.groupby(groups + ["seed"])
        per_seed = trials[cols].mean()
        per_seed.assign(trials=trials.size()).to_csv(root / f"{name}_seeds.csv")
        stats = per_seed.groupby(level=groups).agg(["mean", "std", "count"])
        stats.columns = ["_".join(c) for c in stats.columns]
        if name == "failure":
            means = stats.failure_mean.unstack()
            reduction = 100 * (1 - means.feet / means.baseline.replace(0, float("nan")))
            reduction.to_csv(root / "relative_reduction.csv", header=["reduction_percent"])
        stats.to_csv(root / f"{name}.csv")
        print(name, stats.round(3).to_string(), sep="\n")


if __name__ == "__main__":
    main()
