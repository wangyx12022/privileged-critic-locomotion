"""Run independent jobs serially, each in a fresh simulator process."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TASKS = ("h1", "cassie", "go2", "a1", "anymal_c", "spot")
G1 = ("ppo", "feet", "com", "impulse")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=["g1", "benchmark"])
    p.add_argument("stage", choices=["train", "test", "eval"])
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    p.add_argument("--methods", nargs="+")
    p.add_argument("--usd", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--root", type=Path, default=ROOT / "runs")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    g1 = args.suite == "g1"
    folder = ROOT / ("unitree_rl_lab" if g1 else "isaaclab_benchmark")
    if args.stage != "train":
        args.stage = "eval"
        folder = ROOT / "experiments" / args.suite
    available = G1 if g1 else ("baseline", "feet")
    if not g1 and args.methods:
        args.methods = ["baseline" if m == "ppo" else m for m in args.methods]
    if args.methods and (not set(args.methods) <= set(available) or
                         (not g1 and args.stage == "eval")):
        p.error("Choose methods from this suite. Benchmark evaluation requires both methods.")
    if g1 and args.stage == "train" and not (args.usd and args.usd.is_file()):
        p.error("G1 training requires --usd pointing to the G1 USD file.")

    def run(script, *options):
        cmd = list(map(str, [sys.executable, folder / script, *options]))
        print(subprocess.list2cmdline(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)

    sim = ["--headless", "--device", args.device]
    for seed in args.seeds:
        base = args.root / args.suite / f"seed{seed}"
        for task in (["g1"] if g1 else args.tasks):
            if not g1 and args.stage == "eval":
                run("evaluate.py", *sim, "--task", task, "--runs", base,
                    "--output", base / "evaluation" / f"{task}.csv")
                continue
            for method in args.methods or available:
                out = base / task / method
                if args.stage == "train":
                    if (out / ("completed.json" if g1 else "complete")).exists():
                        continue
                    if out.exists():
                        raise FileExistsError(f"Move incomplete run before restarting: {out}")
                    opts = ["--usd", args.usd.resolve()] if g1 else ["--task", task]
                    run("train.py", *sim, *opts, "--critic", method, "--seed", seed, "--output", out)
                else:
                    record = out / "completed.json"
                    if args.dry_run and not record.exists():
                        checkpoint = out / "<checkpoint-from-completed.json>"
                    else:
                        if not record.is_file():
                            raise FileNotFoundError(f"No completed training record: {record}")
                        checkpoint = out / json.loads(record.read_text(encoding="utf-8"))["checkpoint"]
                        if not checkpoint.is_file():
                            raise FileNotFoundError(checkpoint)
                    run("evaluate.py", "--checkpoint", checkpoint,
                        "--output", base / "evaluation" / f"{method}.csv")


    if args.stage == "eval":
        names = (args.methods or available) if g1 else args.tasks
        run(ROOT / "experiments" / "summarize.py", args.suite, "--root", args.root,
            "--seeds", *args.seeds, "--names", *names)


if __name__ == "__main__":
    main()
