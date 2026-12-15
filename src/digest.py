import argparse
import json
import math
from pathlib import Path

import numpy as np

NOISE = ["gaussian_noise", "shot_noise", "impulse_noise", "speckle_noise"]
# Two-sided 95% Student-t critical values t_{0.975, df} for df = 1..10 (exact; fallback 1.96).
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}

PAIRED_COMPARISONS = [
    ("staircase", "shuffled_staircase"),
    ("staircase", "reverse"),
    ("shuffled_staircase", "reverse"),
    ("teacher_pg", "shuffled"),
    ("random", "staircase"),
    ("random", "shuffled_staircase"),
    ("random", "random_image"),
    ("random", "random_blur"),
    ("random", "teacher_rpg"),
    ("random", "teacher_tpg"),
    ("teacher_pg_image", "random_image"),
    ("teacher_rpg_image", "random_image"),
    ("random_contrast", "sharp"),
    ("random_contrast_image", "sharp"),
    ("random_contrast_gn", "sharp_gn"),
]


def t_crit(n):
    if n <= 1:
        return 0.0
    return T95.get(n - 1, 1.96)


def ms(v):
    # Returns [mean, sample_std, ci95_half_width] in percent.
    arr = np.asarray(v, dtype=float)
    n = len(arr)
    mean = 100.0 * float(np.mean(arr))
    std = 100.0 * float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci = t_crit(n) * std / math.sqrt(n) if n > 1 else 0.0
    return [round(mean, 2), round(std, 2), round(ci, 2)]


def extract_series(r):
    # Per-seed arrays (aligned with r["seeds"]) for core metrics.
    cm, n = r["corruption_mean"], len(r["seeds"])
    s = {
        "clean": list(r["clean"]),
        "seen_mean": list(r["seen_mean"]),
        "unseen_mean": list(r["unseen_mean"]),
        "noise": [float(np.mean([cm[c][i] for c in NOISE])) for i in range(n)],
        "contrast": list(cm["contrast"]),
    }
    probes = r.get("probe", [])
    if len(probes) == n and n > 0:
        s["low_freq_pref2"] = [p["hybrid"]["2.0"]["bias"] for p in probes]
        s["high1"] = [p["highpass"]["1.0"] for p in probes]
        s["pgd1"] = [p["pgd10"]["1/255"] for p in probes]
        s["pgd2"] = [p["pgd10"]["2/255"] for p in probes]
    return s


def digest(r):
    # Compact per-condition numbers for the report: [mean, std, ci95] over seeds, in percent.
    row = {k: ms(r[k]) for k in ("clean", "seen_mean", "unseen_mean")}
    cm, n = r["corruption_mean"], len(r["seeds"])
    row["noise"] = ms([np.mean([cm[c][i] for c in NOISE]) for i in range(n)])
    row["contrast"] = ms(cm["contrast"])
    probes = r.get("probe", [])
    if probes:
        for s in ("1.0", "2.0", "3.0"):
            row[f"bias{s[0]}"] = ms([p["hybrid"][s]["bias"] for p in probes])
        row["low2"] = ms([p["lowpass"]["2.0"] for p in probes])
        row["high1"] = ms([p["highpass"]["1.0"] for p in probes])
        # Matched-budget adversarial suite across eps = {1, 2, 4}/255 (preferring matched 2k subset).
        fgsm_key = "fgsm_matched" if "fgsm_matched" in probes[0] else "fgsm"
        for tag, eps in (("1", "1/255"), ("2", "2/255"), ("4", "4/255")):
            row[f"fgsm{tag}"] = ms([p[fgsm_key][eps] for p in probes])
            row[f"pgd{tag}"] = ms([p["pgd10"][eps] for p in probes])
            if "rand10_matched" in probes[0]:
                row[f"rand{tag}"] = ms([p["rand10_matched"][eps] for p in probes])
        if "pgd_clean_fp32" in probes[0]:
            row["pgd_clean"] = ms([p["pgd_clean_fp32"] for p in probes])
    h = np.array(r["arm_hist"], dtype=float)
    share = h / h.sum(2, keepdims=True)
    row["worst"] = np.round(share[:, :, 15].mean(0).reshape(5, -1).mean(1), 2).tolist()
    row["blur"] = np.round((share * (np.arange(16) // 4)).sum(2).mean(0).reshape(5, -1).mean(1), 2).tolist()
    row["n"] = n
    return row


def paired_summary(summary_by_cond):
    out = {}
    for a, b in PAIRED_COMPARISONS:
        if a not in summary_by_cond or b not in summary_by_cond:
            continue
        ra, rb = summary_by_cond[a], summary_by_cond[b]
        common = sorted(set(ra["seeds"]) & set(rb["seeds"]))
        if len(common) < 2:
            continue
        ia = [ra["seeds"].index(s) for s in common]
        ib = [rb["seeds"].index(s) for s in common]
        sa, sb = extract_series(ra), extract_series(rb)
        pair_res = {"n": len(common), "seeds": common}
        for k in sa:
            if k in sb:
                diffs = [sa[k][i] - sb[k][j] for i, j in zip(ia, ib)]
                pair_res[k] = ms(diffs)
        out[f"{a}_vs_{b}"] = pair_res
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="/content/drive/MyDrive/auto-curriculum/results")
    p.add_argument("--paired", action="store_true", help="also output paired seed differences")
    a = p.parse_args()
    out, paired = {}, {}
    for b in ("short", "full"):
        path = Path(a.results) / f"{b}_summary.json"
        if not path.exists():
            continue
        raw = json.loads(path.read_text())
        for c, r in raw.items():
            out[f"{b}:{c}"] = digest(r)
        if a.paired:
            paired[b] = paired_summary(raw)
    payload = {"digest": out, "paired": paired} if a.paired else out
    print(json.dumps(payload, separators=(",", ":")))


if __name__ == "__main__":
    main()
