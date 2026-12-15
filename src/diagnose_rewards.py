import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import augment, fake_cifar10, load_cifar10
from .degrade import arm_grid
from .train import DEFAULTS, amp_dtype, autocast, build_model, lr_at, measure_loss, prepare

METRICS = ("loss_before", "grad_norm", "pg", "rpg", "spg", "rspg", "tpg", "rtpg")


def _set_bn_track(model, track):
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.track_running_stats = track


def diagnose_checkpoint(model, state_dict, cfg, data, epoch, n_batches=8, seed=0):
    """Compare counterfactual 1-step learning progress across all 16 arms at one frozen checkpoint.

    Every arm is evaluated on the exact same underlying image batches and frozen weights, eliminating
    both selection bias and inter-arm batch noise.
    """
    device = data["x_train"].device
    dtype = amp_dtype(device)
    arms = arm_grid(cfg["sigmas"], cfg["contrasts"])
    n, bs = len(data["y_train"]), cfg["batch_size"]
    spe = max(1, n // bs)
    total = spe * cfg["epochs"]
    # Evaluate with the exact training LR at this epoch (clamped to mid-final-epoch if at end).
    step = min(epoch * spe, max(0, total - max(1, spe // 2)))
    lr = lr_at(step, total, cfg["lr"], cfg["warmup_frac"])
    wd = cfg["weight_decay"]

    # Pre-sample identical raw batches across all arms for paired counterfactual comparison.
    g = torch.Generator(device=device).manual_seed(seed * 100_003 + epoch * 997 + 17)
    batches = []
    for _ in range(n_batches):
        idx_tr = torch.randint(0, n, (bs,), device=device, generator=g)
        idx_fr = torch.randint(0, n, (bs,), device=device, generator=g)
        idx_cl = torch.randint(0, n, (bs,), device=device, generator=g)
        batches.append((
            augment(data["x_train"][idx_tr], g), data["y_train"][idx_tr],
            augment(data["x_train"][idx_fr], g), data["y_train"][idx_fr],
            augment(data["x_train"][idx_cl], g), data["y_train"][idx_cl],
        ))

    frozen = {k: v.detach().clone() for k, v in state_dict.items()}
    model.train()
    out_arms = {}

    for arm_idx, (sigma, contrast) in enumerate(arms):
        rec = {m: [] for m in METRICS}
        for x_tr_raw, y_tr, x_fr_raw, y_fr, x_cl_raw, y_cl in batches:
            model.load_state_dict(frozen)
            model.train()
            _set_bn_track(model, False)

            x_tr = prepare(x_tr_raw, sigma, contrast)
            x_fr = prepare(x_fr_raw, sigma, contrast)
            x_cl = prepare(x_cl_raw, 0.0, 1.0)

            fresh_before = measure_loss(model, model, x_fr, y_fr, dtype).item()
            clean_before = measure_loss(model, model, x_cl, y_cl, dtype).item()

            model.zero_grad(set_to_none=True)
            _set_bn_track(model, False)
            with autocast(dtype):
                loss = F.cross_entropy(model(x_tr), y_tr)
            loss_before = loss.detach().float().item()
            loss.backward()

            grad_sq = 0.0
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is not None:
                        g_fp32 = p.grad.detach().float()
                        grad_sq += float(g_fp32.pow(2).sum().item())
                        p.data.add_(p.grad + wd * p.data, alpha=-lr)
            grad_norm = grad_sq ** 0.5

            loss_after = measure_loss(model, model, x_tr, y_tr, dtype).item()
            fresh_after = measure_loss(model, model, x_fr, y_fr, dtype).item()
            clean_after = measure_loss(model, model, x_cl, y_cl, dtype).item()

            pg = loss_before - loss_after
            spg = fresh_before - fresh_after
            tpg = clean_before - clean_after
            rec["loss_before"].append(loss_before)
            rec["grad_norm"].append(grad_norm)
            rec["pg"].append(pg)
            rec["rpg"].append(pg / max(loss_before, 1e-8))
            rec["spg"].append(spg)
            rec["rspg"].append(spg / max(fresh_before, 1e-8))
            rec["tpg"].append(tpg)
            rec["rtpg"].append(tpg / max(clean_before, 1e-8))

        out_arms[str(arm_idx)] = {
            "sigma": sigma,
            "contrast": contrast,
            **{m: [float(np.mean(rec[m])), float(np.std(rec[m]))] for m in METRICS},
        }

    _set_bn_track(model, True)
    model.load_state_dict(frozen)
    return {"epoch": epoch, "step": step, "lr": lr, "n_batches": n_batches, "arms": out_arms}


def summarize_realized(run_dir):
    """Summarize realized per-arm rewards from teacher.npz + arms.npy across fifths of training."""
    t_path, a_path = run_dir / "teacher.npz", run_dir / "arms.npy"
    if not (t_path.exists() and a_path.exists()):
        return None
    tz = np.load(t_path)
    if "rewards" not in tz.files:
        return None
    rewards = tz["rewards"]
    arms = np.load(a_path)
    total = len(arms)
    bins = np.array_split(np.arange(total), 5)
    out = []
    for fifth_idx, idx in enumerate(bins):
        per_arm = {}
        if rewards.ndim == 1:
            r_bin, a_bin = rewards[idx], arms[idx]
            for a in range(16):
                vals = r_bin[a_bin == a]
                if len(vals):
                    per_arm[str(a)] = {"count": int(len(vals)), "mean": float(np.mean(vals)), "std": float(np.std(vals))}
        else:
            # Per-image teacher: rewards has shape [total, n_arms] with NaN where absent.
            r_bin = rewards[idx]
            for a in range(rewards.shape[1]):
                vals = r_bin[:, a]
                vals = vals[~np.isnan(vals)]
                if len(vals):
                    per_arm[str(a)] = {"count": int(len(vals)), "mean": float(np.mean(vals)), "std": float(np.std(vals))}
        out.append({"fifth": fifth_idx + 1, "arms": per_arm})
    return out


def discover_checkpoints(run_dir):
    found = {}
    for p in run_dir.glob("ckpt_ep*.pt"):
        m = re.fullmatch(r"ckpt_ep(\d+)\.pt", p.name)
        if m:
            found[int(m.group(1))] = p
    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        found.setdefault(int(ck["epoch"]), last)
    return sorted(found.items())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--n-batches", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fake-data", action="store_true")
    a = p.parse_args()

    run_dir = Path(a.run_dir)
    out_path = Path(a.out) if a.out else run_dir / "reward_diag.json"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = fake_cifar10(128, 32, device) if a.fake_data else load_cifar10(a.data_dir, device)

    ckpts = discover_checkpoints(run_dir)
    if not ckpts:
        raise FileNotFoundError(f"no checkpoints found in {run_dir}")

    t0 = time.time()
    results = []
    model = None
    for epoch, path in ckpts:
        ck = torch.load(path, map_location=device, weights_only=False)
        cfg = dict(DEFAULTS) | ck.get("cfg", {})
        if model is None:
            model = build_model(device, cfg.get("norm", "bn"))
        r = diagnose_checkpoint(model, ck["model"], cfg, data, epoch, n_batches=a.n_batches, seed=a.seed)
        results.append(r)
        top_pg = max(r["arms"].items(), key=lambda kv: kv[1]["pg"][0])
        top_rpg = max(r["arms"].items(), key=lambda kv: kv[1]["rpg"][0])
        top_tpg = max(r["arms"].items(), key=lambda kv: kv[1]["tpg"][0])
        print(f"ep {epoch:3d} lr {r['lr']:.4f} | top PG arm {top_pg[0]} ({top_pg[1]['pg'][0]:.4f})"
              f" | top RPG arm {top_rpg[0]} ({top_rpg[1]['rpg'][0]:.4f})"
              f" | top TPG arm {top_tpg[0]} ({top_tpg[1]['tpg'][0]:.4f})", flush=True)

    payload = {
        "run_dir": str(run_dir),
        "checkpoints": results,
        "realized": summarize_realized(run_dir),
        "sec": round(time.time() - t0, 1),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=1))
    print(f"wrote {out_path} ({payload['sec']}s)")


if __name__ == "__main__":
    main()
