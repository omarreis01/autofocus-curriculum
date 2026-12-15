"""Run the final suite on one machine with several GPUs (e.g. a RunPod pod).

Same jobs as colab/run_final_suite.sh (stages full1, full2, short1, short2), but every job takes a free
GPU slot, so runs spread over all GPUs. A shuffled run waits for its teacher_pg arm log. Jobs that fail
(for example out of memory) get one more pass, resuming from their checkpoint. Then diag and collect.

Usage: python colab/run_pod.py [--gpus 4] [--per-gpu 4] [--dry-run]
Paths follow run_final_suite.sh: results in $D (default /content/drive/MyDrive/auto-curriculum).
"""
import argparse
import os
import queue
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

D = Path(os.environ.get("D", "/content/drive/MyDrive/auto-curriculum"))
DATA = os.environ.get("DATA", "/content/data")
SEEDS = range(5)
SNAP_EPOCHS = "0,1,5,10,20,30,50,75,100"
SNAP_CONDS = {"teacher_pg", "teacher_rpg", "teacher_tpg", "random"}
STAGES = [
    ("full", ["teacher_pg", "teacher_spg", "teacher_rpg", "teacher_tpg", "teacher_alp", "sharp", "staircase",
              "shuffled_staircase", "reverse", "random", "random_blur"]),
    ("full", ["random_image", "teacher_pg_image", "teacher_rpg_image"]),
    ("full", ["shuffled"]),
    ("short", ["teacher_pg", "teacher_spg", "teacher_rpg", "teacher_tpg", "teacher_alp", "sharp", "staircase",
               "shuffled_staircase", "reverse", "staircase_f025", "staircase_f075", "random", "random_blur",
               "random_contrast"]),
    ("short", ["random_image", "random_contrast_image", "teacher_pg_image", "teacher_rpg_image", "sharp_gn",
               "random_gn", "random_contrast_gn", "teacher_pg_gn"]),
    ("short", ["shuffled"]),
]


def jobs():
    return [(b, c, s) for b, conds in STAGES for c in conds for s in SEEDS]


def out_dir(b, c, s):
    return D / "results" / b / c / str(s)


def command(b, c, s):
    out, log = out_dir(b, c, s), D / "logs" / f"{b}_{c}_{s}.log"
    extra = f" --save-epochs {SNAP_EPOCHS}" if b == "full" and s == 3 and c in SNAP_CONDS else ""
    return (f"python -m src.train --config configs/{b}/{c}_s{s}.json --data-dir {DATA} --out-dir {out} --resume{extra}"
            f" > {log} 2>&1 && python -m src.eval --ckpt {out}/last.pt --data-dir {DATA} --out {out}/eval.json >> {log} 2>&1"
            f" && python -m src.probe --ckpt {out}/last.pt --data-dir {DATA} --out {out}/probe.json >> {log} 2>&1")


def done(b, c, s):
    return (out_dir(b, c, s) / "probe.json").exists()


def run_all(todo, gpus, per_gpu, dry):
    slots = queue.Queue()
    for k in range(per_gpu):
        for g in range(gpus):
            slots.put(g)
    finished = {j: threading.Event() for j in todo}

    def run(job):
        b, c, s = job
        try:
            return run_one(job)
        finally:
            finished[job].set()

    def run_one(job):
        b, c, s = job
        if c == "shuffled" and not dry:  # replays the teacher_pg arm log of the same budget and seed
            teacher = (b, "teacher_pg", s)
            if teacher in finished:
                finished[teacher].wait()
            if not (out_dir(*teacher) / "arms.npy").exists():
                print(f"skip {b} {c} {s}: teacher_pg arm log missing", flush=True)
                return 1
        g = slots.get()
        try:
            if dry:
                print(f"gpu {g}: {b} {c} {s}")
                return 0
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            t = time.time()
            rc = subprocess.run(command(b, c, s), shell=True, env=env).returncode
            print(f"{time.strftime('%H:%M:%S')} gpu {g} {b} {c} {s} rc={rc} {time.time() - t:.0f}s", flush=True)
            return rc
        finally:
            slots.put(g)

    with ThreadPoolExecutor(gpus * per_gpu) as pool:
        list(pool.map(run, todo))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", type=int, default=4)
    p.add_argument("--per-gpu", type=int, default=4)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    (D / "logs").mkdir(parents=True, exist_ok=True)
    for attempt in (1, 2):
        todo = [j for j in jobs() if not done(*j)]
        print(f"pass {attempt}: {len(todo)} jobs", flush=True)
        run_all(todo, a.gpus, 1 if attempt == 2 and not a.dry_run else a.per_gpu, a.dry_run)
        if a.dry_run:
            return
    missing = [j for j in jobs() if not done(*j)]
    print(f"missing after 2 passes: {missing}", flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    for stage in ("diag", "collect"):
        subprocess.run(f"bash colab/run_final_suite.sh {stage}", shell=True, env=env)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
