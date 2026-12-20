"""Evaluate CIFAR-10-C accuracy across saved epoch snapshots (forgetting trajectory).

Loads CIFAR-10-C once into host RAM (~2.9 GB) and scores every ckpt_ep*.pt snapshot in one or more
run directories using the exact same clean-recalibrated BatchNorm procedure as src.eval.
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from .data import CORRUPTIONS, SEEN, load_cifar10
from .eval import recalibrate_bn
from .train import accuracy, amp_dtype, build_model

NOISE = ["gaussian_noise", "shot_noise", "impulse_noise", "speckle_noise"]


def load_all_cifar10c(c_dir):
    c_dir = Path(c_dir)
    labels = torch.from_numpy(np.load(c_dir / "labels.npy")).long()
    corrs = {}
    for name in CORRUPTIONS:
        arr = np.load(c_dir / f"{name}.npy")  # (50000, 32, 32, 3) uint8
        corrs[name] = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
    return corrs, labels


def eval_snapshot(model, data, corrs, labels, batch=2000):
    device = data["x_test"].device
    dtype = amp_dtype(device)
    recalibrate_bn(model, data, n_batches=100, batch=512, seed=0)
    clean = accuracy(model, data["x_test"], data["y_test"], dtype, batch)
    corr_mean = {}
    n = len(labels) // 5
    for name in CORRUPTIONS:
        x_all = corrs[name]
        sevs = []
        for sev in range(5):
            lo, hi = sev * n, (sev + 1) * n
            x = x_all[lo:hi].to(device, non_blocking=True)
            y = labels[lo:hi].to(device, non_blocking=True)
            sevs.append(accuracy(model, x, y, dtype, batch))
        corr_mean[name] = float(np.mean(sevs))
    return {
        "clean": float(clean),
        "seen_mean": float(np.mean([corr_mean[c] for c in SEEN])),
        "unseen_mean": float(np.mean([corr_mean[c] for c in CORRUPTIONS if c not in SEEN])),
        "noise_mean": float(np.mean([corr_mean[c] for c in NOISE])),
        "contrast": float(corr_mean["contrast"]),
        "all_mean": float(np.mean(list(corr_mean.values()))),
        "corruption_mean": corr_mean,
    }


def ckpt_epoch(path):
    m = re.search(r"ckpt_ep(\d+)\.pt$", path.name)
    return int(m.group(1)) if m else -1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dirs", nargs="+", required=True, help="run directories containing ckpt_ep*.pt")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--batch", type=int, default=2000)
    p.add_argument("--delete-ckpts", action="store_true", help="delete ckpt_ep*.pt after evaluating each run")
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    data = load_cifar10(a.data_dir, device)
    corrs, labels = load_all_cifar10c(Path(a.data_dir) / "CIFAR-10-C")
    print(f"loaded CIFAR-10 + CIFAR-10-C into RAM in {time.time() - t0:.1f}s", flush=True)

    for rd in a.run_dirs:
        rd = Path(rd)
        ckpts = sorted((p for p in rd.glob("ckpt_ep*.pt") if ckpt_epoch(p) >= 0), key=ckpt_epoch)
        if not ckpts:
            print(f"skip {rd}: no ckpt_ep*.pt found", flush=True)
            continue
        out_path = rd / "trajectory.json"
        existing = {}
        if out_path.exists():
            existing = {int(r["epoch"]): r for r in json.loads(out_path.read_text())}
        model = None
        for ck_path in ckpts:
            ep = ckpt_epoch(ck_path)
            if ep in existing:
                continue
            t1 = time.time()
            ck = torch.load(ck_path, map_location=device, weights_only=False)
            if model is None:
                model = build_model(device, ck["cfg"].get("norm", "bn"))
            model.load_state_dict(ck["model"])
            res = eval_snapshot(model, data, corrs, labels, batch=a.batch)
            res["epoch"] = ep
            res["sec"] = round(time.time() - t1, 1)
            existing[ep] = res
            print(f"{rd.parent.name}/s{rd.name} ep={ep:3d} clean={res['clean']*100:.2f} "
                  f"seen={res['seen_mean']*100:.2f} unseen={res['unseen_mean']*100:.2f} ({res['sec']}s)", flush=True)
            rows = [existing[e] for e in sorted(existing)]
            out_path.write_text(json.dumps(rows, indent=1))
        if a.delete_ckpts:
            for ck_path in ckpts:
                ck_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
