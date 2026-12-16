"""Export a finished results tree into outputs/<name>/: raw per-run files, logs, summaries, flat CSV tables, MANIFEST.json.

Usage: python -m src.export_outputs --src ~/autofocus-final-results --out outputs/final --manifest-extra extra.json
Checkpoints (*.pt) are not copied.
"""
import argparse
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np

from .data import CORRUPTIONS, SEEN
from .degrade import arm_grid

RUN_FILES = ("eval.json", "probe.json", "metrics.jsonl", "arms.npy", "teacher.npz", "reward_diag.json")
SUMMARY_FILES = ("full_summary.json", "short_summary.json", "final_digest.json", "final_curves.json")
EPS = ("1/255", "2/255", "4/255")
SIGMAS = ("1.0", "2.0", "3.0")
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def runs(src):
    for b in ("full", "short"):
        for d in sorted((src / "results" / b).glob("*/*")):
            if (d / "eval.json").exists():
                yield b, d.parent.name, int(d.name), d


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def r6(x):
    return None if x is None else round(float(x), 6)


def run_row(b, c, s, d, cfg):
    e = json.loads((d / "eval.json").read_text())
    p = json.loads((d / "probe.json").read_text()) if (d / "probe.json").exists() else {}
    m = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines()]
    cm = e["corruption_mean"]
    row = {"budget": b, "condition": c, "seed": s, "source": "final", "epochs": cfg.get("epochs"), "norm": cfg.get("norm", "bn"),
           "clean": e["clean"], "c_seen": e["seen_mean"], "c_unseen": e["unseen_mean"], "c_all": e["all_mean"],
           "c_noise": np.mean([cm[k] for k in ("gaussian_noise", "shot_noise", "impulse_noise", "speckle_noise")])}
    row |= {f"c_{k}": cm[k] for k in CORRUPTIONS}
    for sg in SIGMAS:
        row[f"lowpass_{sg[0]}"] = p.get("lowpass", {}).get(sg)
        row[f"highpass_{sg[0]}"] = p.get("highpass", {}).get(sg)
        h = p.get("hybrid", {}).get(sg, {})
        row[f"lf_pref_{sg[0]}"] = h.get("bias")
        row[f"hybrid_p_low_{sg[0]}"] = h.get("p_low")
        row[f"hybrid_p_high_{sg[0]}"] = h.get("p_high")
    for k in EPS:
        n = k.split("/")[0]
        row[f"fgsm_{n}"] = p.get("fgsm", {}).get(k)
        row[f"fgsm_matched_{n}"] = p.get("fgsm_matched", {}).get(k)
        row[f"rand10_matched_{n}"] = p.get("rand10_matched", {}).get(k)
        row[f"pgd10_{n}"] = p.get("pgd10", {}).get(k)
    row["pgd_clean"] = p.get("pgd_clean_fp32")
    row["final_train_loss"] = m[-1]["train_loss"]
    row["train_sec"] = sum(r["sec"] for r in m)
    return {k: (r6(v) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()}


def ci(vals):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    n = len(v)
    if n == 0:
        return [0, None, None, None, None]
    mean = float(np.mean(v))
    if n == 1:
        return [1, mean, None, None, None]
    sd = float(np.std(v, ddof=1))
    h = T95.get(n - 1, 1.96) * sd / math.sqrt(n)
    return [n, mean, sd, mean - h, mean + h]


CHECK_FILES = ("eval_bn_none.json", "eval_bn_test.json", "bn_contrast.json", "attacks.json")


def eval_cols(e):
    cm = e["corruption_mean"]
    return [r6(e["clean"]), r6(e["seen_mean"]), r6(e["unseen_mean"]), r6(e["all_mean"])] + [r6(cm[k]) for k in CORRUPTIONS]


def export_checks(checks, src, out, t):
    # Evaluation-only checks on saved checkpoints, merged into runs/ and three tables.
    modes, contrast, sweep = [], [], []
    for d in sorted(checks.glob("*/*/*")):
        b, c, s = d.parts[-3], d.parts[-2], int(d.parts[-1])
        present = [f for f in CHECK_FILES if (d / f).exists()]
        if not present:
            continue
        for f in present:
            shutil.copy2(d / f, out / "runs" / b / c / str(s) / f)
        if (d / "eval_bn_none.json").exists():
            for mode, f in (("clean", src / "results" / b / c / str(s) / "eval.json"), ("none", d / "eval_bn_none.json"),
                            ("test", d / "eval_bn_test.json")):
                if f.exists():
                    modes.append([b, c, s, mode] + eval_cols(json.loads(f.read_text())))
        if (d / "bn_contrast.json").exists():
            for state, per in json.loads((d / "bn_contrast.json").read_text()).items():
                if isinstance(per, dict):
                    for pert, v in per.items():
                        if isinstance(v, dict):
                            contrast.append([b, c, s, state, pert, r6(v.get("cos")), r6(v.get("rel_l2")), r6(v.get("norm_ratio"))])
        if (d / "attacks.json").exists():
            a = json.loads((d / "attacks.json").read_text())
            sweep.append([b, c, s, "clean_fp32", 0, r6(a["clean_fp32"]), a["n"]])
            for atk, per in a.items():
                if isinstance(per, dict):
                    for eps, acc in per.items():
                        sweep.append([b, c, s, atk, float(eps.split("/")[0]), r6(acc), a["n"]])
    write_csv(t / "bn_modes.csv", ["budget", "condition", "seed", "bn_mode", "clean", "c_seen", "c_unseen", "c_all"] +
              [f"c_{k}" for k in CORRUPTIONS], modes)
    write_csv(t / "bn_contrast.csv", ["budget", "condition", "seed", "bn_state", "perturbation", "cos", "rel_l2", "norm_ratio"], contrast)
    write_csv(t / "attack_sweep.csv", ["budget", "condition", "seed", "attack", "eps_over_255", "accuracy", "n_images"], sweep)


PAIRS = ("staircase_vs_shuffled_staircase", "staircase_vs_reverse", "shuffled_staircase_vs_reverse", "teacher_pg_vs_shuffled",
         "random_vs_staircase", "random_vs_shuffled_staircase", "random_vs_random_image", "random_vs_random_blur",
         "random_vs_teacher_rpg", "random_vs_teacher_tpg", "teacher_pg_image_vs_random_image",
         "teacher_rpg_image_vs_random_image")
PAIR_METRICS = ("clean", "c_seen", "c_unseen", "c_noise", "c_contrast", "lf_pref_2", "highpass_1", "pgd10_1", "pgd10_2")


def midterm_rows(summary, budget, have, cfgdir, out):
    # Runs that exist only in the midterm summary (collect.py format): one row per (condition, seed) not in `have`.
    rows, arm_rows, curves = [], [], []
    for c, r in sorted(summary.items()):
        probes = {Path(p["ckpt"]).parent.name: p for p in r.get("probe", [])}
        for i, s in enumerate(r["seeds"]):
            if (budget, c, int(s)) in have:
                continue
            cfg = json.loads((cfgdir / budget / f"{c}_s{s}.json").read_text())
            cm = {k: v[i] for k, v in r["corruption_mean"].items()}
            e = {"clean": r["clean"][i], "seen_mean": r["seen_mean"][i], "unseen_mean": r["unseen_mean"][i],
                 "all_mean": r["all_mean"][i], "corruption_mean": cm}
            dst = out / "runs" / budget / c / s
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
            (dst / "midterm_eval_means.json").write_text(json.dumps(e, indent=1) + "\n")
            (dst / "midterm_arm_hist.json").write_text(json.dumps(r["arm_hist"][i]) + "\n")
            if s in probes:
                (dst / "probe.json").write_text(json.dumps(probes[s], indent=1) + "\n")
            rows.append(summary_row(budget, c, int(s), cfg, e, probes.get(s, {})))
            for ep, cnt in enumerate(r["arm_hist"][i]):
                arm_rows.extend([budget, c, int(s), ep + 1, arm, k, "batches"] for arm, k in enumerate(cnt) if k)
                curves.append((budget, c, int(s), ep + 1, np.array(cnt, dtype=float)))
    return rows, arm_rows, curves


def summary_row(b, c, s, cfg, e, p):
    cm = e["corruption_mean"]
    row = {"budget": b, "condition": c, "seed": s, "source": "midterm", "epochs": cfg.get("epochs"), "norm": cfg.get("norm", "bn"),
           "clean": e["clean"], "c_seen": e["seen_mean"], "c_unseen": e["unseen_mean"], "c_all": e["all_mean"],
           "c_noise": np.mean([cm[k] for k in ("gaussian_noise", "shot_noise", "impulse_noise", "speckle_noise")])}
    row |= {f"c_{k}": cm[k] for k in CORRUPTIONS}
    for sg in SIGMAS:
        row[f"lowpass_{sg[0]}"] = p.get("lowpass", {}).get(sg)
        row[f"highpass_{sg[0]}"] = p.get("highpass", {}).get(sg)
        h = p.get("hybrid", {}).get(sg, {})
        row[f"lf_pref_{sg[0]}"] = h.get("bias")
        row[f"hybrid_p_low_{sg[0]}"] = h.get("p_low")
        row[f"hybrid_p_high_{sg[0]}"] = h.get("p_high")
    for k in EPS:
        n = k.split("/")[0]
        row[f"fgsm_{n}"] = p.get("fgsm", {}).get(k)
        row[f"fgsm_matched_{n}"] = None
        row[f"rand10_matched_{n}"] = None
        row[f"pgd10_{n}"] = p.get("pgd10", {}).get(k)
    row["pgd_clean"] = p.get("pgd_clean_fp32")
    row["final_train_loss"] = None
    row["train_sec"] = None
    return {k: (r6(v) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()}


def paired(rows):
    by = {(r["budget"], r["condition"], r["seed"]): r for r in rows}
    out = []
    for b in ("full", "short"):
        for name in PAIRS:
            x, y = name.split("_vs_")
            seeds = sorted(s for (bb, c, s) in by if bb == b and c == x and (b, y, s) in by)
            if len(seeds) < 2:
                continue
            for m in PAIR_METRICS:
                d = [by[(b, x, s)][m] - by[(b, y, s)][m] for s in seeds if by[(b, x, s)][m] is not None and by[(b, y, s)][m] is not None]
                if len(d) < 2:
                    continue
                n, mean, sd, lo, hi = ci(d)
                out.append([b, name, m, n, ";".join(map(str, seeds)), r6(mean), r6(sd), r6(hi - mean)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--configs", default="configs")
    ap.add_argument("--manifest-extra", default=None)
    ap.add_argument("--checks", default=None, help="results of colab/run_checks.sh: <budget>/<condition>/<seed>/*.json")
    ap.add_argument("--midterm-summary", default=None, help="midterm collect.py summary; adds runs not in --src")
    ap.add_argument("--midterm-budget", default="short")
    a = ap.parse_args()
    src, out, cfgdir = Path(a.src).expanduser(), Path(a.out), Path(a.configs)
    if out.exists():
        shutil.rmtree(out)
    rows, sev, curves, arm_rows, train_rows, policy, diag, realized, files = [], [], [], [], [], [], [], [], []
    arms = None
    for b, c, s, d in runs(src):
        cfg = json.loads((cfgdir / b / f"{c}_s{s}.json").read_text())
        cfg_full = {"sigmas": [0.0, 0.75, 1.5, 3.0], "contrasts": [1.0, 0.6, 0.35, 0.2], "batch_size": 512} | cfg
        arms = arms or arm_grid(cfg_full["sigmas"], cfg_full["contrasts"])
        dst = out / "runs" / b / c / str(s)
        dst.mkdir(parents=True, exist_ok=True)
        for f in RUN_FILES:
            if (d / f).exists():
                shutil.copy2(d / f, dst / f)
        (dst / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
        rows.append(run_row(b, c, s, d, cfg))
        e = json.loads((d / "eval.json").read_text())
        for k in CORRUPTIONS:
            for sv, acc in e["cifar10c"][k].items():
                sev.append([b, c, s, k, int(sv), int(k in SEEN), r6(acc)])
        for r in (json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines()):
            train_rows.append([b, c, s, r["epoch"], r6(r["train_loss"]), r6(r["test_acc"]), r["sec"]])
        log = np.load(d / "arms.npy")
        epochs = cfg["epochs"]
        spe = len(log) // epochs
        sig = np.array([a_[0] for a_ in arms])
        con = np.array([a_[1] for a_ in arms])
        tz = np.load(d / "teacher.npz") if (d / "teacher.npz").exists() else None
        per_image = tz is not None and "arm_counts" in tz.files
        for ep in range(epochs):
            if per_image:  # per-image teachers: images per arm per step
                cnt = tz["arm_counts"][ep * spe:(ep + 1) * spe].sum(0)
            else:  # one arm per batch (random_image: arm of the first image)
                seg = log[ep * spe:(ep + 1) * spe]
                cnt = np.bincount(seg[seg >= 0], minlength=16)
            for arm, k in enumerate(cnt):
                if k:
                    arm_rows.append([b, c, s, ep + 1, arm, int(k), "images" if per_image else "batches"])
            sh = cnt / max(1, cnt.sum())
            curves.append([b, c, s, ep + 1, r6((sh * sig).sum()), r6((sh * con).sum()), r6(sh[15]), r6(sh[0])])
        if (d / "teacher.npz").exists() and "probs" in np.load(d / "teacher.npz").files:
            t = np.load(d / "teacher.npz")
            pr = t["probs"]
            for ep in range(epochs):
                mp = pr[ep * spe:(ep + 1) * spe].mean(0)
                policy.extend([b, c, s, ep + 1, arm, r6(v)] for arm, v in enumerate(mp))
        if (d / "reward_diag.json").exists():
            rd = json.loads((d / "reward_diag.json").read_text())
            for ck in rd["checkpoints"]:
                for arm, m in ck["arms"].items():
                    for key, v in m.items():
                        if key in ("sigma", "contrast"):
                            continue
                        diag.append([b, c, s, ck["epoch"], ck["step"], r6(ck["lr"]), ck["n_batches"], int(arm), m["sigma"],
                                     m["contrast"], key, r6(v[0]), r6(v[1])])
            for fifth in rd.get("realized") or []:
                for arm, m in fifth["arms"].items():
                    realized.append([b, c, s, fifth["fifth"], int(arm), m["count"], r6(m["mean"]), r6(m["std"])])

    if a.midterm_summary:
        have = {(r["budget"], r["condition"], r["seed"]) for r in rows}
        mrows, marm, mcur = midterm_rows(json.loads(Path(a.midterm_summary).expanduser().read_text()), a.midterm_budget,
                                         have, cfgdir, out)
        rows += mrows
        arm_rows += marm
        sig = np.array([a_[0] for a_ in arms])
        con = np.array([a_[1] for a_ in arms])
        for b, c, s, ep, cnt in mcur:
            sh = cnt / max(1, cnt.sum())
            curves.append([b, c, s, ep, r6((sh * sig).sum()), r6((sh * con).sum()), r6(sh[15]), r6(sh[0])])
        (out / "summary").mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(a.midterm_summary).expanduser(), out / "summary" / f"midterm_{a.midterm_budget}_summary.json")
    rows.sort(key=lambda r: (r["budget"], r["condition"], r["seed"]))
    t = out / "tables"
    hdr = list(rows[0])
    write_csv(t / "runs.csv", hdr, [[r.get(k) for k in hdr] for r in rows])
    metrics = [k for k in hdr if k not in ("budget", "condition", "seed", "source", "epochs", "norm")]
    agg = []
    for b, c in sorted({(r["budget"], r["condition"]) for r in rows}):
        grp = [r for r in rows if (r["budget"], r["condition"]) == (b, c)]
        grp.sort(key=lambda r: r["seed"])
        seeds = ";".join(str(r["seed"]) for r in grp)
        sources = ";".join(f'{r["source"]}:{r["seed"]}' for r in grp)
        for k in metrics:
            n, mean, sd, lo, hi = ci([r[k] for r in grp])
            agg.append([b, c, k, n, seeds, sources, r6(mean), r6(sd), r6(lo), r6(hi)])
    write_csv(t / "conditions.csv", ["budget", "condition", "metric", "n", "seeds", "sources", "mean", "sd", "ci95_lo", "ci95_hi"], agg)
    write_csv(t / "cifar10c_severity.csv", ["budget", "condition", "seed", "corruption", "severity", "seen", "accuracy"], sev)
    write_csv(t / "training_curves.csv", ["budget", "condition", "seed", "epoch", "train_loss", "test_acc_running_bn", "sec"], train_rows)
    write_csv(t / "arm_counts.csv", ["budget", "condition", "seed", "epoch", "arm", "count", "unit"], arm_rows)
    write_csv(t / "exposure_curves.csv", ["budget", "condition", "seed", "epoch", "mean_sigma", "mean_contrast",
                                          "share_arm15_sigma3_c0.2", "share_arm0_sharp"], curves)
    write_csv(t / "teacher_policy.csv", ["budget", "condition", "seed", "epoch", "arm", "mean_prob"], policy)
    write_csv(t / "reward_diag.csv", ["budget", "condition", "seed", "epoch", "step", "lr", "n_batches", "arm", "sigma",
                                      "contrast", "measure", "mean", "sd"], diag)
    write_csv(t / "reward_realized.csv", ["budget", "condition", "seed", "fifth", "arm", "steps", "raw_reward_mean",
                                          "raw_reward_sd"], realized)
    write_csv(t / "arms.csv", ["arm", "sigma", "contrast"], [[i, s_, c_] for i, (s_, c_) in enumerate(arms)])
    write_csv(t / "paired_diffs.csv", ["budget", "pair", "metric", "n", "seeds", "mean_diff", "sd", "ci95_half"], paired(rows))

    if a.checks:
        export_checks(Path(a.checks).expanduser(), src, out, t)
    (out / "summary").mkdir(parents=True, exist_ok=True)
    for f in SUMMARY_FILES:
        if (src / "results" / f).exists():
            shutil.copy2(src / "results" / f, out / "summary" / f)
    shutil.copytree(src / "logs", out / "logs")

    for p in sorted(out.rglob("*")):
        if p.is_file():
            files.append({"path": str(p.relative_to(out)), "bytes": p.stat().st_size,
                          "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    manifest = json.loads(Path(a.manifest_extra).read_text()) if a.manifest_extra else {}
    manifest["runs"] = sorted(f"{r['budget']}/{r['condition']}/{r['seed']}" for r in rows)
    manifest["files"] = files
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"{len(rows)} runs, {len(files)} files -> {out}")


if __name__ == "__main__":
    main()
