"""Run the forgetting trajectory check for staircase vs shuffled_staircase (100 epochs).

Trains both schedules saving snapshots across the 100-epoch run, then evaluates all snapshots on
CIFAR-10-C (clean-recalibrated BN) with CIFAR-10-C cached once in RAM and exports a flat CSV table.

Usage:
    python colab/run_forgetting.py --data-dir /content/data --out-dir /content/forgetting --seeds 0,1,2 --per-gpu 6
"""
import argparse
import csv
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_EPOCHS = "5,12,20,25,30,37,38,45,50,60,75,90,100"
CONDS = ["staircase", "shuffled_staircase"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="/content/data")
    p.add_argument("--out-dir", default="/content/forgetting")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--epochs", default=DEFAULT_EPOCHS)
    p.add_argument("--per-gpu", type=int, default=6)
    p.add_argument("--delete-ckpts", action="store_true")
    a = p.parse_args()

    out_root = Path(a.out_dir)
    (out_root / "logs").mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    jobs = [(c, s) for c in CONDS for s in seeds]

    def run_train(job):
        c, s = job
        rd = out_root / "runs" / "full" / c / str(s)
        if (rd / "trajectory.json").exists():
            print(f"skip train {c} s{s}: trajectory.json exists", flush=True)
            return 0
        if (rd / "ckpt_ep100.pt").exists():
            print(f"skip train {c} s{s}: ckpt_ep100.pt exists", flush=True)
            return 0
        log = out_root / "logs" / f"full_{c}_{s}.log"
        cmd = (f"python -m src.train --config configs/full/{c}_s{s}.json --data-dir {a.data_dir} "
               f"--out-dir {rd} --resume --save-epochs {a.epochs} > {log} 2>&1")
        t0 = time.time()
        print(f"start train {c} s{s}", flush=True)
        rc = subprocess.run(cmd, shell=True).returncode
        print(f"done  train {c} s{s} rc={rc} ({(time.time() - t0)/60:.1f} min)", flush=True)
        return rc

    t_all = time.time()
    with ThreadPoolExecutor(max_workers=a.per_gpu) as pool:
        rcs = list(pool.map(run_train, jobs))
    if any(rc != 0 for rc in rcs):
        raise SystemExit(f"Some training jobs failed: {list(zip(jobs, rcs))}")

    run_dirs = [str(out_root / "runs" / "full" / c / str(s)) for c, s in jobs]
    eval_cmd = ["python", "-m", "src.eval_trajectory", "--data-dir", a.data_dir, "--run-dirs", *run_dirs]
    if a.delete_ckpts:
        eval_cmd.append("--delete-ckpts")
    rc = subprocess.run(eval_cmd).returncode
    if rc != 0:
        raise SystemExit(f"eval_trajectory failed with rc={rc}")

    # Export combined flat CSV
    csv_path = out_root / "forgetting_curves.csv"
    fieldnames = ["budget", "condition", "seed", "epoch", "clean", "c_seen", "c_unseen", "c_noise", "c_contrast", "c_all"]
    rows = []
    for c, s in jobs:
        rd = out_root / "runs" / "full" / c / str(s)
        for r in json.loads((rd / "trajectory.json").read_text()):
            rows.append({
                "budget": "full", "condition": c, "seed": s, "epoch": r["epoch"],
                "clean": f"{r['clean']:.6f}", "c_seen": f"{r['seen_mean']:.6f}",
                "c_unseen": f"{r['unseen_mean']:.6f}", "c_noise": f"{r['noise_mean']:.6f}",
                "c_contrast": f"{r['contrast']:.6f}", "c_all": f"{r['all_mean']:.6f}",
            })
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"\nWrote {csv_path} ({len(rows)} rows) in {(time.time() - t_all)/60:.1f} min total!", flush=True)
    # Print concise mean summary
    from collections import defaultdict
    by_ce = defaultdict(list)
    for r in rows:
        by_ce[(r["condition"], int(r["epoch"]))].append((float(r["clean"]), float(r["c_seen"]), float(r["c_unseen"])))
    eps = sorted({int(r["epoch"]) for r in rows})
    print("\nEpoch | staircase (clean / seen / unseen) | shuffled_staircase (clean / seen / unseen) | diff unseen")
    print("-" * 98)
    for ep in eps:
        st = by_ce[("staircase", ep)]
        sh = by_ce[("shuffled_staircase", ep)]
        m = lambda xs, i: 100 * sum(x[i] for x in xs) / len(xs)
        print(f"{ep:5d} | {m(st,0):5.1f} / {m(st,1):5.1f} / {m(st,2):5.1f}             | "
              f"{m(sh,0):5.1f} / {m(sh,1):5.1f} / {m(sh,2):5.1f}                      | {m(st,2)-m(sh,2):+5.1f}")


if __name__ == "__main__":
    main()
