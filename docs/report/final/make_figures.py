"""Figures and LaTeX tables for the final report.

Reads the exported tables and per-run files in outputs/final/ (see outputs/final/MANIFEST.json for every
column) and writes vector PDFs to figures/ and LaTeX tabular bodies to tables/. Runs no experiments.

Run: .venv/bin/python docs/report/final/make_figures.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import os
import matplotlib
import numpy as np
from scipy.stats import pearsonr, spearmanr, t as student_t

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

SLIDES = bool(os.environ.get("SLIDES"))
FS = 11 if SLIDES else 8
HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "outputs" / "final"
TABLES_IN = DATA / "tables"
FIG = HERE / "figures"
TAB = HERE / "tables"

W = 6.0  # full text width in inches
SIGMAS = [0.0, 0.75, 1.5, 3.0]
CONTRASTS = [1.0, 0.6, 0.35, 0.2]
UNIFORM_SIGMA = sum(SIGMAS) / 4  # 1.3125
SIGMA_RAMP = ["#e3e8f0", "#a7b5cc", "#62789e", "#22304d"]  # sharp (light) to sigma 3 (dark)
CONTRAST_MARKER = ["o", "s", "^", "D"]

# One color per condition across all figures (extends docs/report/make_figures.py COLOR).
COLOR = {
    "sharp": "#222222",
    "staircase": "#2558C2",
    "shuffled_staircase": "#E8702A",
    "reverse": "#8c564b",
    "random": "#2a9d4b",
    "random_blur": "#6a5acd",
    "random_image": "#29a3d6",
    "shuffled": "#7fb2ee",
    "teacher_pg": "#7b3fa0",
    "teacher_spg": "#e68a00",
    "teacher_rpg": "#0f9e9e",
    "teacher_tpg": "#c2185b",
    "teacher_alp": "#8c6d31",
    "teacher_pg_image": "#b48ad0",
    "teacher_rpg_image": "#66c2b8",
    "random_contrast": "#4f7fa8",
    "random_contrast_image": "#8ab4d8",
    "sharp_gn": "#8a8a8a",
    "random_contrast_gn": "#a9c4dc",
}
FAMILY = {  # (label, color, marker) for fig_landscape
    "orders": ("fixed orders and sharp", "#2a9d4b", "o"),
    "uniform": ("uniform mixing", "#1f6fd1", "s"),
    "teachers": ("teachers and shuffled teacher log", "#7b3fa0", "^"),
}
FULL15 = ["sharp", "staircase", "shuffled_staircase", "reverse", "random", "random_blur", "random_image",
          "teacher_pg", "shuffled", "teacher_spg", "teacher_rpg", "teacher_tpg", "teacher_alp", "teacher_pg_image",
          "teacher_rpg_image"]
FAMILY_OF = {c: "orders" for c in FULL15[:4]} | {c: "uniform" for c in FULL15[4:7]} | \
            {c: "teachers" for c in FULL15[7:]}
TEACHERS7 = ["teacher_pg", "teacher_spg", "teacher_rpg", "teacher_tpg", "teacher_alp", "teacher_pg_image",
             "teacher_rpg_image"]
DIAG_RUNS = ["teacher_pg", "teacher_rpg", "teacher_tpg", "random"]
GRAY = "#555555"


# ---------------------------------------------------------------- data

def read(name):
    with open(TABLES_IN / name) as f:
        return list(csv.DictReader(f))


class Data:
    def __init__(self):
        self.cond = {(r["budget"], r["condition"], r["metric"]): r for r in read("conditions.csv")}
        self.paired = {(r["budget"], r["pair"], r["metric"]): r for r in read("paired_diffs.csv")}

        exp = defaultdict(dict)  # (budget, cond) -> {(seed, epoch): row}
        for r in read("exposure_curves.csv"):
            exp[(r["budget"], r["condition"])][(int(r["seed"]), int(r["epoch"]))] = r
        self.exposure = {}
        for key, d in exp.items():
            seeds = sorted({s for s, _ in d})
            epochs = sorted({e for _, e in d})
            self.exposure[key] = {
                col: np.array([[float(d[(s, e)][col]) for e in epochs] for s in seeds])
                for col in ("mean_sigma", "share_arm15_sigma3_c0.2")}

        arm_cnt = defaultdict(lambda: np.zeros((5, 5, 16)))  # (budget, cond) -> [seed, fifth, arm]
        for r in read("arm_counts.csv"):
            if r["budget"] == "full":
                arm_cnt[(r["budget"], r["condition"])][int(r["seed"]), (int(r["epoch"]) - 1) // 20, int(r["arm"])] += int(r["count"])
        self.arm_counts_fifth = arm_cnt

        diag = defaultdict(lambda: defaultdict(lambda: np.full(16, np.nan)))  # (cond, epoch) -> measure -> [16]
        self.diag_lr = {}
        for r in read("reward_diag.csv"):
            diag[(r["condition"], int(r["epoch"]))][r["measure"]][int(r["arm"])] = float(r["mean"])
            self.diag_lr[(r["condition"], int(r["epoch"]))] = float(r["lr"])
        self.diag = diag
        self.diag_epochs = sorted({e for _, e in diag})

        self.bn = defaultdict(list)  # (budget, cond, mode) -> rows
        for r in read("bn_modes.csv"):
            self.bn[(r["budget"], r["condition"], r["bn_mode"])].append(r)

        self.attack = defaultdict(list)  # (cond, attack, eps) -> accuracies over seeds
        for r in read("attack_sweep.csv"):
            assert r["budget"] == "full"
            self.attack[(r["condition"], r["attack"], float(r["eps_over_255"]))].append(float(r["accuracy"]))

        self.forgetting = defaultdict(list)  # (cond, epoch) -> rows over seeds
        fg_path = TABLES_IN / "forgetting_curves.csv"
        if fg_path.exists():
            for r in read("forgetting_curves.csv"):
                self.forgetting[(r["condition"], int(r["epoch"]))].append(r)
        self.forgetting_epochs = sorted({e for _, e in self.forgetting})

    def mean_ci(self, budget, cond, metric):
        """(mean, 95% t half-width) as fractions."""
        r = self.cond[(budget, cond, metric)]
        return float(r["mean"]), float(r["ci95_hi"]) - float(r["mean"])

    def n_sources(self, budget, cond):
        r = self.cond[(budget, cond, "clean")]
        return int(r["n"]), sum(s.startswith("midterm:") for s in r["sources"].split(";"))

    def sigma_curve(self, cond, budget="full"):
        return self.exposure[(budget, cond)]["mean_sigma"].mean(axis=0)

    def mean_sigma_overall(self, cond, budget="full"):
        return float(self.exposure[(budget, cond)]["mean_sigma"].mean())

    def bn_mean(self, budget, cond, mode, metric):
        rows = self.bn[(budget, cond, mode)]
        return float(np.mean([float(r[metric]) for r in rows])), len(rows)

    def attack_mean(self, cond, attack, eps):
        v = self.attack.get((cond, attack, float(eps)))
        return (float(np.mean(v)), len(v)) if v else (None, 0)

    def spearman_pg_loss(self, cond, epoch):
        d = self.diag[(cond, epoch)]
        return float(spearmanr(d["pg"], d["loss_before"]).statistic)


def seed0_sigma_index(cond):
    arms = np.load(DATA / "runs" / "full" / cond / "0" / "arms.npy")
    return arms // 4


# ---------------------------------------------------------------- style helpers

def style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
        "axes.titlesize": FS, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#444444", "axes.linewidth": 0.6, "xtick.color": "#444444", "ytick.color": "#444444",
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True,
        "lines.linewidth": 1.4, "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300,
    })


def save(fig, name):
    if SLIDES:  # larger type for projection, PNG only
        (FIG.parent / "png_slides").mkdir(exist_ok=True)
        fig.savefig(FIG.parent / "png_slides" / name.replace(".pdf", ".png"), dpi=220)
        plt.close(fig)
        return
    fig.savefig(FIG / name)
    (FIG.parent / "png").mkdir(exist_ok=True)
    fig.savefig(FIG.parent / "png" / name.replace(".pdf", ".png"), dpi=220)
    plt.close(fig)


def pct(v):
    return 100 * v


def panel_letter(ax, letter, x=-0.02):
    ax.text(x, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=FS + 1, ha="right", va="bottom")


def spread(values, gap):
    """Push sorted label positions apart by at least `gap`, keeping their mean."""
    values = np.asarray(values, float)
    order = np.argsort(values)
    out = values.copy()
    for k in range(1, len(order)):
        out[order[k]] = max(out[order[k]], out[order[k - 1]] + gap)
    return out - (out.mean() - values.mean())


def axes_at(fig, x, y_top, w, h):
    """Axes from inch coordinates: left x, top edge y_top measured from the figure top."""
    fw, fh = fig.get_size_inches()
    return fig.add_axes([x / fw, (fh - y_top - h) / fh, w / fw, h / fh])


# ---------------------------------------------------------------- figures

def fig_orders(D):
    orders = ["staircase", "shuffled_staircase", "reverse"]
    refs = ["sharp", "random"]
    metrics = [("clean", "Clean\naccuracy (%)"), ("c_unseen", "Unseen\ncorruptions (%)"),
               ("pgd10_1", "PGD-10,\n1/255 (%)")]
    u = 0.3  # inches per row
    top = 0.08
    fig = plt.figure(figsize=(W, 2.3))

    ax = axes_at(fig, 1.05, top, 1.75, 3 * u)
    epochs_per_step = 1 / 97
    for row, c in enumerate(orders):
        s = seed0_sigma_index(c)[::10]
        starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
        ends = np.r_[starts[1:], len(s)]
        for lev in range(4):
            sel = s[starts] == lev
            segs = [(a * 10 * epochs_per_step, (b - a) * 10 * epochs_per_step) for a, b in zip(starts[sel], ends[sel])]
            ax.broken_barh(segs, (row - 0.36, 0.72), facecolor=SIGMA_RAMP[lev], edgecolor="none", lw=0)
        ax.add_patch(Rectangle((0, row - 0.36), 100, 0.72, fill=False, edgecolor="#9a9a9a", lw=0.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(2.5, -0.5)
    ax.set_yticks(range(3), orders)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("epoch (seed 0)")
    ax.grid(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)

    key = axes_at(fig, 1.05, top + 3 * u + 0.5, 1.75, 0.22)
    key.set_axis_off()
    key.set_xlim(0, 1.75)
    key.set_ylim(0, 1)
    key.text(0, 0.5, "blur σ", va="center", ha="left")
    for x0, sig, colr in zip([0.42, 0.72, 1.2, 1.6], SIGMAS, SIGMA_RAMP):  # inches, spaced for label widths
        key.add_patch(Rectangle((x0, 0.2), 0.11, 0.6, facecolor=colr, edgecolor="#9a9a9a", lw=0.5))
        key.text(x0 + 0.14, 0.5, f"{sig:g}", va="center", ha="left")

    ref_rows = {"sharp": 3.45, "random": 4.25}
    for k, (metric, label) in enumerate(metrics):
        dax = axes_at(fig, 3.06 + k * 0.84, top, 0.72, 5.2 * u)
        dax.set_ylim(4.7, -0.5)
        for row, c in enumerate(orders):
            m, h = D.mean_ci("full", c, metric)
            dax.errorbar(pct(m), row, xerr=pct(h), fmt="o", ms=4.5, color=COLOR[c], elinewidth=1, capsize=1.8)
        for c in refs:
            m, h = D.mean_ci("full", c, metric)
            dax.errorbar(pct(m), ref_rows[c], xerr=pct(h), fmt="o", ms=4.5, mfc="white", mec=COLOR[c],
                         color=COLOR[c], elinewidth=0.8, capsize=1.5, mew=1)
        dax.axhline(2.85, color="#bbbbbb", lw=0.5)
        dax.set_yticks([])
        dax.grid(axis="y", visible=False)
        dax.spines["left"].set_visible(False)
        dax.xaxis.set_major_locator(MaxNLocator(3))
        dax.margins(x=0.15)
        dax.set_xlabel(label)
        if k == len(metrics) - 1:
            tr = blended_transform_factory(dax.transAxes, dax.transData)
            for c, y in ref_rows.items():
                dax.text(1.04, y, c, transform=tr, va="center", ha="left", color=GRAY)
    save(fig, "fig_orders.pdf")


def fig_teacher_traj(D):
    fig, axes = plt.subplots(2, 4, figsize=(W, 3.0), sharex=True, sharey=True, layout="constrained")
    ep = np.arange(1, 101)
    stair = D.sigma_curve("staircase")
    for ax, c in zip(axes.flat, TEACHERS7):
        ax.plot(ep, stair, color="#9a9a9a", ls=(0, (4, 2)), lw=1)
        ax.axhline(UNIFORM_SIGMA, color="#777777", ls=":", lw=1)
        ax.plot(ep, D.sigma_curve(c), color=COLOR[c], lw=1.6)
        ax.text(0.0, 1.03, c, transform=ax.transAxes, ha="left", va="bottom")
        ax.set_ylim(0, 3.08)
        ax.set_xlim(1, 100)
        ax.set_yticks([0, 1, 2, 3])
        ax.set_xticks([1, 50, 100])
    for ax in axes[:, 0]:
        ax.set_ylabel("mean σ (px)")
    for ax in (*axes[1, :3], axes[0, 3]):
        ax.set_xlabel("epoch")
        ax.tick_params(labelbottom=True)
    key = axes[1, 3]
    key.set_axis_off()
    for y, (ls, colr, lw, text) in zip([2.6, 1.8, 1.0], [
            ("-", "#444444", 1.6, "teacher\n(mean of 5 seeds)"),
            ((0, (4, 2)), "#9a9a9a", 1, "staircase"),
            (":", "#777777", 1, f"uniform mix\n(mean σ {UNIFORM_SIGMA:.2f})")]):
        key.plot([8, 30], [y, y], ls=ls, color=colr, lw=lw)
        key.text(36, y, text, va="center", ha="left")
    save(fig, "fig_teacher_traj.pdf")


def fig_reward_diag(D):
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.55), layout="constrained", gridspec_kw={"width_ratios": [1, 1.1]})
    d = D.diag[("teacher_pg", 10)]
    for arm in range(16):
        i_s, i_c = divmod(arm, 4)
        a.scatter(d["loss_before"][arm], d["pg"][arm], s=30, marker=CONTRAST_MARKER[i_c], color=SIGMA_RAMP[i_s],
                  edgecolor="#333333", linewidth=0.6, zorder=4 if arm == 0 else 3)
    a.annotate("arm 15 (σ 3, c 0.2)", (d["loss_before"][15], d["pg"][15]), xytext=(1.1, 0.207), ha="right",
               va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=GRAY, shrinkA=1, shrinkB=3))
    a.annotate("arm 0 (sharp)", (d["loss_before"][0], d["pg"][0]), xytext=(0.86, 0.103), ha="left", va="center",
               arrowprops=dict(arrowstyle="-", lw=0.5, color=GRAY, shrinkA=1, shrinkB=3))
    a.set_xlabel("loss before the step")
    a.set_ylabel("prediction gain PG (loss drop)")
    sig_h = [Line2D([], [], ls="", marker="s", ms=6, mfc=colr, mec="#333333", mew=0.6) for colr in SIGMA_RAMP]
    con_h = [Line2D([], [], ls="", marker=m, ms=5, mfc="white", mec="#333333", mew=0.8) for m in CONTRAST_MARKER]
    a.legend(sig_h + con_h, [f"σ {s:g}" for s in SIGMAS] + [f"c {c:g}" for c in CONTRASTS], ncol=2,
             loc="upper left", handletextpad=0.2, borderaxespad=0.2, labelspacing=0.25, columnspacing=0.8)
    a.set_ylim(0.095, None)
    panel_letter(a, "a")

    x = np.arange(len(D.diag_epochs))
    ends = {}
    for c in DIAG_RUNS:
        rho = [D.spearman_pg_loss(c, e) for e in D.diag_epochs]
        b.plot(x, rho, color=COLOR[c], marker="o", ms=3, lw=1.3)
        ends[c] = rho[-1]
    labels_y = spread(list(ends.values()), 0.11)
    for (c, y0), y in zip(ends.items(), labels_y):
        b.annotate(c, (x[-1], y0), xytext=(x[-1] + 0.35, y), textcoords="data", va="center", ha="left",
                   arrowprops=dict(arrowstyle="-", lw=0.4, color="#999999", shrinkA=0, shrinkB=2))
    b.axhline(0, color="#999999", lw=0.6)
    lr_last = D.diag_lr[("teacher_pg", D.diag_epochs[-1])]
    b.text(x[-1] - 0.3, -0.2, f"lr at epoch {D.diag_epochs[-1]}: {lr_last:.1e}", ha="right", va="center",
           color=GRAY)
    b.set_xticks(x, [str(e) for e in D.diag_epochs])
    b.set_xlim(-0.3, x[-1] + 2.6)
    b.set_ylim(-0.3, 1.08)
    b.spines["bottom"].set_bounds(0, x[-1])
    b.set_xlabel("checkpoint epoch (evenly spaced)")
    b.set_ylabel("Spearman ρ(PG, loss before)\nacross the 16 arms")
    panel_letter(b, "b")
    save(fig, "fig_reward_diag.pdf")


def label_points(ax, points, specs, texts=None):
    """Direct labels. points: name -> (x, y); specs: name -> (text x, text y, ha, leader) in data coordinates;
    texts: name -> label text when it is not the name itself."""
    for name, (tx, ty, ha, leader) in specs.items():
        ax.annotate((texts or {}).get(name, name), points[name], xytext=(tx, ty), ha=ha, va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="#999999", shrinkA=1, shrinkB=3) if leader else None)


LANDSCAPE_LABELS = {  # condition -> (text x, text y, ha, leader line) in data coordinates (clean %, C-unseen %)
    "sharp": (94.9, 75.6, "center", False), "staircase": (93.7, 78.9, "left", False),
    "shuffled_staircase": (93.75, 83.4, "left", False), "reverse": (86.8, 71.5, "left", False),
    "random": (92.03, 85.55, "center", False), "random_blur": (93.2, 85.25, "left", True),
    "random_image": (91.0, 82.1, "right", True), "teacher_pg": (86.45, 79.25, "left", False),
    "shuffled": (85.1, 79.0, "right", False), "teacher_spg": (87.55, 80.65, "left", False),
    "teacher_rpg": (92.4, 82.1, "left", True), "teacher_tpg": (90.9, 85.25, "right", True),
    "teacher_alp": (90.0, 83.4, "right", False), "teacher_pg_image": (84.3, 76.8, "left", False),
    "teacher_rpg_image": (94.0, 77.25, "right", False),
}


def fig_landscape(D):
    fig, ax = plt.subplots(figsize=(W, 3.2), layout="constrained")
    points = {}
    for c in FULL15:
        fam = FAMILY[FAMILY_OF[c]]
        (mx, hx), (my, hy) = D.mean_ci("full", c, "clean"), D.mean_ci("full", c, "c_unseen")
        ax.errorbar(pct(mx), pct(my), xerr=pct(hx), yerr=pct(hy), fmt=fam[2], ms=5, color=fam[1], mec="white",
                    mew=0.5, elinewidth=0.9, capsize=0, zorder=3)
        points[c] = (pct(mx), pct(my))
    label_points(ax, points, LANDSCAPE_LABELS)
    handles = [Line2D([], [], ls="", marker=m, ms=5, color=colr, mec="white", mew=0.5) for _, colr, m in FAMILY.values()]
    ax.legend(handles, [lab for lab, _, _ in FAMILY.values()], loc="lower left", bbox_to_anchor=(0.38, 0.0),
              handletextpad=0.3)
    ax.set_xlabel("clean accuracy (%)")
    ax.set_ylabel("unseen corruptions accuracy (%)")
    ax.set_xlim(82.8, 96.2)
    ax.set_ylim(70.3, 86.2)
    save(fig, "fig_landscape.pdf")


def category_axis(ax, rows):
    """rows: (y, label, is_group_header). Group headers become italic gray tick labels."""
    ax.set_yticks([y for y, _, _ in rows], [lab for _, lab, _ in rows])
    for tick, (_, _, header) in zip(ax.get_yticklabels(), rows):
        if header:
            tick.set_fontstyle("italic")
            tick.set_color(GRAY)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)


def fig_contrast(D):
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.45), layout="constrained", gridspec_kw={"width_ratios": [1, 1.15]})
    groups = [("BatchNorm", ["sharp", "random_contrast", "random_contrast_image"]),
              ("GroupNorm", ["sharp_gn", "random_contrast_gn"])]
    y, rows = 0.0, []
    for gname, conds in groups:
        rows.append((y, gname, True))
        y += 0.9
        for c in conds:
            m, h = D.mean_ci("short", c, "c_contrast")
            n, _ = D.n_sources("short", c)
            a.barh(y, pct(m), height=0.66, color=COLOR[c], xerr=pct(h), error_kw=dict(lw=0.8, capsize=1.8))
            a.text(pct(m + h) + 3, y, f"n={n}", va="center", ha="left", color=GRAY)
            rows.append((y, c, False))
            y += 1
        y += 0.2
    category_axis(a, rows)
    a.set_ylim(y - 0.6, -0.5)
    a.set_xlim(0, 100)
    a.set_xticks([0, 25, 50, 75, 100])
    a.set_xlabel("CIFAR-10-C contrast, 30 epochs (%)")
    panel_letter(a, "a", x=-0.62)

    groups = [("30 epochs", "short", ["sharp", "random_contrast", "random_contrast_image", "random", "random_image"]),
              ("100 epochs", "full", ["sharp", "random"])]
    y, rows = 0.0, []
    tr = blended_transform_factory(b.transAxes, b.transData)
    for gname, budget, conds in groups:
        rows.append((y, gname, True))
        y += 0.9
        for c in conds:
            (mc, n), (mt, nt) = D.bn_mean(budget, c, "clean", "c_contrast"), D.bn_mean(budget, c, "test", "c_contrast")
            assert n == nt
            b.plot([pct(mc), pct(mt)], [y, y], color="#bbbbbb", lw=1.6, zorder=2)
            b.plot(pct(mt), y, "o", ms=6.5, mfc="none", mec=COLOR[c], mew=1.2, zorder=3)
            b.plot(pct(mc), y, "o", ms=5, color=COLOR[c], mec="white", mew=0.8, zorder=4)
            b.text(1.02, y, f"n={n}", va="center", ha="left", color=GRAY, transform=tr)
            if len(rows) == 1:  # first data row: name the two markers
                for v, text in ((mc, "clean BN"), (mt, "test-set BN")):
                    b.annotate(text, (pct(v), y), xytext=(0, 7), textcoords="offset points", ha="center",
                               va="bottom", color=GRAY)
            rows.append((y, c, False))
            y += 1
        y += 0.2
    category_axis(b, rows)
    b.set_ylim(y - 0.6, -0.5)
    b.set_xlim(60, 100)
    b.set_xlabel("CIFAR-10-C contrast (%), by BN statistics")
    panel_letter(b, "b", x=-0.62)
    save(fig, "fig_contrast.pdf")


ATTACK_STYLE = {  # attack -> (label, linestyle, marker, filled)
    "fgsm": ("FGSM", (0, (4, 2)), "o", False),
    "pgd10": ("PGD-10", "-", "o", True),
    "pgd50x2": ("PGD-50×2", ":", "s", True),
    "transfer_pgd10": ("transfer PGD-10 (from sharp)", "-.", "^", False),
}
EPS = [1, 2, 4, 8, 16]


def fig_attacks(D):
    conds = ["sharp", "staircase", "shuffled_staircase", "random", "teacher_pg", "reverse"]
    fig, axes = plt.subplots(2, 3, figsize=(W, 3.5), sharex=True, sharey=True, layout="constrained")
    for ax, c in zip(axes.flat, conds):
        clean, _ = D.attack_mean(c, "clean_fp32", 0)
        ax.axhline(pct(clean), color="#aaaaaa", lw=0.8, ls=(0, (1, 1.5)))
        for att, (_, ls, mk, filled) in ATTACK_STYLE.items():
            vals = [D.attack_mean(c, att, e)[0] for e in EPS]
            if vals[0] is None:
                continue
            ax.plot(EPS, [pct(v) for v in vals], ls=ls, marker=mk, ms=3.5, color=COLOR[c], lw=1.1,
                    mfc=COLOR[c] if filled else "white", mew=0.9)
        ax.text(0.0, 1.03, c, transform=ax.transAxes, ha="left", va="bottom")
        ax.set_xscale("log", base=2)
        ax.set_xticks(EPS, [str(e) for e in EPS])
        ax.minorticks_off()
        ax.set_ylim(-3, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
    for ax in axes[:, 0]:
        ax.set_ylabel("accuracy (%)")
    for ax in axes[1, :]:
        ax.set_xlabel("ε (×1/255)")
    handles = [Line2D([], [], ls=ls, marker=mk, ms=3.5, color="#444444", lw=1.1,
                      mfc="#444444" if filled else "white", mew=0.9) for _, ls, mk, filled in ATTACK_STYLE.values()]
    handles.append(Line2D([], [], color="#aaaaaa", lw=0.8, ls=(0, (1, 1.5))))
    fig.legend(handles, [s[0] for s in ATTACK_STYLE.values()] + ["clean"], loc="outside upper center", ncol=3 if SLIDES else 5,
               handlelength=2.6, columnspacing=1.2)
    save(fig, "fig_attacks.pdf")


LFPREF_LABELS = {  # panel metric -> condition -> (text x, text y, ha, leader); unlisted conditions stay unlabeled
    "lf_pref_2": {
        "sharp": (0.08, 4.6, "left", False), "teacher_rpg_image": (0.95, 2.4, "left", True),
        "staircase": (0.66, 47, "center", True), "random_image": (1.6, 34, "left", True),
        "random_blur": (1.6, 28.5, "left", True), "random": (1.6, 23, "left", True),
        "teacher_tpg": (1.6, 17.5, "left", True), "teacher_rpg": (1.6, 12, "left", True),
        "teacher_alp": (1.92, 41.6, "left", False), "teacher_pg": (2.36, 68.0, "right", False),
        "teacher_spg": (2.29, 60.9, "right", False), "teacher_pg_image": (2.62, 55.0, "center", True)},
    "c_unseen": {
        "sharp": (0.08, 74.7, "left", False), "reverse": (0.74, 71.5, "left", False),
        "staircase": (0.74, 78.75, "left", False), "shuffled_staircase": (0.66, 82.55, "center", False),
        "teacher_rpg_image": (0.37, 77.45, "left", False), "random": (1.32, 85.25, "center", False),
        "teacher_alp": (1.9, 83.4, "left", False), "teacher_pg": (2.46, 78.75, "center", False),
        "teacher_spg": (2.29, 81.05, "right", False), "teacher_pg_image": (2.58, 76.05, "center", False)},
}
LFPREF_TEXTS = {  # conditions that sit on (nearly) the same point share one label
    "lf_pref_2": {"staircase": "staircase,\nshuffled_staircase,\nreverse", "teacher_pg": "teacher_pg,\nshuffled"},
    "c_unseen": {"teacher_pg": "teacher_pg, shuffled"},
}


def fig_lfpref(D):
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.7), layout="constrained")
    xs = {c: D.mean_sigma_overall(c) for c in FULL15}
    for ax, (metric, ylab), letter in zip(axes, [("lf_pref_2", "low-frequency preference, σ 2 (%)"),
                                                 ("c_unseen", "unseen corruptions accuracy (%)")], "ab"):
        ys = {c: pct(D.mean_ci("full", c, metric)[0]) for c in FULL15}
        for c in FULL15:
            h = pct(D.mean_ci("full", c, metric)[1])
            ax.errorbar(xs[c], ys[c], yerr=h, fmt="o", ms=4.5, color=COLOR[c], mec="#333333", mew=0.4,
                        elinewidth=0.8, zorder=3)
        label_points(ax, {c: (xs[c], ys[c]) for c in FULL15}, LFPREF_LABELS[metric], LFPREF_TEXTS[metric])
        r = pearsonr([xs[c] for c in FULL15], [ys[c] for c in FULL15]).statistic
        corner = (0.03, 0.96, "left", "top") if metric == "lf_pref_2" else (0.97, 0.04, "right", "bottom")
        note = f"Pearson r = {r:.2f}" if metric == "lf_pref_2" else "non-monotonic\n(peak near σ ≈ 1.3)"
        ax.text(corner[0], corner[1], note, transform=ax.transAxes, ha=corner[2], va=corner[3],
                color=GRAY)
        ax.set_xlabel("mean blur σ over training (px)")
        ax.set_ylabel(ylab)
        ax.set_xlim(-0.15, 3.3)
        if metric == "lf_pref_2":
            ax.set_ylim(0, 74)
        panel_letter(ax, letter)
    save(fig, "fig_lfpref.pdf")


def fig_forgetting(D):
    if not D.forgetting_epochs:
        return
    eps = np.array(D.forgetting_epochs, float)
    panels = [
        ("c_unseen", "Unseen corruptions (%)", "a", True),
        ("c_seen", "Seen corruptions (%)", "b", False),
        ("c_noise", "Noise corruptions (%)", "c", False),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.35), sharex=True, layout="constrained")
    for ax, (metric, ylab, letter, show_clean) in zip(axes, panels):
        ax.axvline(37.5, color="#888888", ls="--", lw=0.9, zorder=1)
        for c in ("staircase", "shuffled_staircase"):
            vals = np.array([[pct(float(r[metric])) for r in D.forgetting[(c, int(e))]] for e in eps])
            m, sd = vals.mean(axis=1), vals.std(axis=1, ddof=1)
            ax.fill_between(eps, m - sd, m + sd, color=COLOR[c], alpha=0.14, lw=0)
            ax.plot(eps, m, color=COLOR[c], marker="o", ms=2.8, lw=1.4, label=c, zorder=3)
            if show_clean:
                cl = np.array([[pct(float(r["clean"])) for r in D.forgetting[(c, int(e))]] for e in eps]).mean(axis=1)
                ax.plot(eps, cl, color=COLOR[c], ls=":", lw=1.0, alpha=0.85, zorder=2)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylab)
        ax.set_xlim(2, 103)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_ylim(42, 97 if show_clean else 85)
        ax.text(39.5, ax.get_ylim()[0] + 2.0, "sharp\nonly", color=GRAY, fontsize=FS - 1, va="bottom", ha="left")
        panel_letter(ax, letter)
    handles = [
        Line2D([], [], color=COLOR["staircase"], marker="o", ms=3, lw=1.4, label="staircase"),
        Line2D([], [], color=COLOR["shuffled_staircase"], marker="o", ms=3, lw=1.4, label="shuffled_staircase"),
        Line2D([], [], color="#555555", ls=":", lw=1.1, label="clean (panel a)"),
        Line2D([], [], color="#888888", ls="--", lw=0.9, label="staircase switch (ep 37.5)"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=2 if SLIDES else 4,
               handlelength=2.2, columnspacing=1.0)
    save(fig, "fig_forgetting.pdf")


# ---------------------------------------------------------------- tables

def tt(name):
    return "\\texttt{" + name.replace("_", "\\_") + "}"


def cell(mean, half, signed=False):
    v, h = round(pct(mean), 1), pct(half)
    if signed:
        s = "0.0" if v == 0 else f"{v:+.1f}"
    else:
        s = f"{v:.1f}"
    return f"${s}{{\\scriptstyle\\,\\pm{h:.1f}}}$"


def write_table(name, spec, header_lines, body):
    lines = ["\\begin{tabular}{" + spec + "}", "\\hline"] + header_lines + ["\\hline"] + body + ["\\hline",
                                                                                                "\\end{tabular}"]
    (TAB / name).write_text("\n".join(lines) + "\n")


def row(cells):
    return " & ".join(cells) + " \\\\"


def group(label, ncols):
    return f"\\multicolumn{{{ncols}}}{{l}}{{\\textit{{{label}}}}} \\\\"


METRIC_COLS = [("clean", "Clean"), ("c_seen", "C-seen"), ("c_unseen", "C-unseen"), ("c_noise", "Noise"),
               ("c_contrast", "C-contr."), ("lf_pref_2", "LF pref."), ("highpass_1", "HP $\\sigma$1"),
               ("pgd10_1", "PGD")]


def tab_full100(D):
    groups = [("Fixed orders and sharp", FULL15[:4]), ("Uniform mixing", FULL15[4:7]),
              ("Teachers and shuffled teacher log", FULL15[7:])]
    ncol = 1 + len(METRIC_COLS)
    body = []
    for label, conds in groups:
        body.append(group(label, ncol))
        body += [row([tt(c)] + [cell(*D.mean_ci("full", c, m)) for m, _ in METRIC_COLS]) for c in conds]
    write_table("tab_full100.tex", "l" + "c" * len(METRIC_COLS),
                [row(["Condition"] + [h for _, h in METRIC_COLS])], body)


SHORT_GROUPS = [
    ("Main", ["sharp", "random"]),
    ("Orders", ["staircase", "shuffled_staircase", "reverse", "staircase_f025", "staircase_f075"]),
    ("Teachers and shuffled teacher log", ["teacher_pg", "shuffled", "teacher_spg", "teacher_rpg", "teacher_tpg",
                                           "teacher_alp", "teacher_pg_image", "teacher_rpg_image"]),
    ("Regime and axis ablations (BatchNorm)", ["random_image", "random_blur", "random_contrast",
                                               "random_contrast_image"]),
    ("GroupNorm", ["sharp_gn", "random_gn", "random_contrast_gn", "teacher_pg_gn"]),
    ("Midterm only", ["teacher_pg_eta0.003", "teacher_pg_eta0.03", "teacher_pg_noiw"]),
]


def tab_short30(D):
    listed = [c for _, cs in SHORT_GROUPS for c in cs]
    present = sorted({c for b, c, _ in D.cond if b == "short"})
    assert sorted(listed) == present, set(listed) ^ set(present)
    ncol = 2 + len(METRIC_COLS)
    body = []
    for label, conds in SHORT_GROUPS:
        body.append(group(label, ncol))
        for c in conds:
            n, mid = D.n_sources("short", c)
            for m, _ in METRIC_COLS:
                assert int(D.cond[("short", c, m)]["n"]) == n, (c, m)
            ncell = f"{n} ({mid})"
            body.append(row([tt(c)] + [cell(*D.mean_ci("short", c, m)) for m, _ in METRIC_COLS] + [ncell]))
    write_table("tab_short30.tex", "l" + "c" * (len(METRIC_COLS) + 1),
                [row(["Condition"] + [h for _, h in METRIC_COLS] + ["$n$ (midterm)"])], body)


PAIRS = ["staircase_vs_shuffled_staircase", "staircase_vs_reverse", "shuffled_staircase_vs_reverse",
         "teacher_pg_vs_shuffled", "random_vs_staircase", "random_vs_shuffled_staircase"]
PAIR_COLS = [("clean", "Clean"), ("c_seen", "C-seen"), ("c_unseen", "C-unseen"), ("pgd10_1", "PGD 1/255"),
             ("lf_pref_2", "LF pref.")]


def tab_paired(D):
    body = []
    for bi, (budget, ep) in enumerate([("full", "100"), ("short", "30")]):
        if bi:
            body.append("\\hline")
        for k, pair in enumerate(PAIRS):
            a, b = pair.split("_vs_")
            n = D.paired[(budget, pair, "clean")]["n"]
            vals = []
            for m, _ in PAIR_COLS:
                r = D.paired[(budget, pair, m)]
                assert r["n"] == n
                vals.append(cell(float(r["mean_diff"]), float(r["ci95_half"]), signed=True))
            body.append(row([f"{ep} ep" if k == 0 else "", f"{tt(a)} $-$ {tt(b)}", n] + vals))
    write_table("tab_paired.tex", "llc" + "c" * len(PAIR_COLS),
                [row(["Budget", "Pair", "$n$"] + [h for _, h in PAIR_COLS])], body)


def tab_bnmodes(D):
    modes = ["clean", "none", "test"]
    groups = [("30 epochs", "short", ["sharp", "random_contrast", "random_contrast_image", "random", "random_image"]),
              ("100 epochs", "full", ["sharp", "staircase", "shuffled_staircase", "reverse", "random", "teacher_pg"])]
    body = []
    for label, budget, conds in groups:
        body.append(group(label, 8))
        for c in conds:
            vals, ns = [], set()
            for metric in ("c_contrast", "c_unseen"):
                for mode in modes:
                    v, n = D.bn_mean(budget, c, mode, metric)
                    vals.append(f"{pct(v):.1f}")
                    ns.add(n)
            assert len(ns) == 1
            body.append(row([tt(c)] + vals + [str(ns.pop())]))
    head = [row(["", "\\multicolumn{3}{c}{C-contrast}", "\\multicolumn{3}{c}{C-unseen}", ""]),
            row(["Condition"] + modes + modes + ["$n$"])]
    write_table("tab_bnmodes.tex", "lccccccc", head, body)


def tab_attacks(D):
    cols = [("fgsm", 1), ("pgd10", 1), ("pgd50x2", 1), ("fgsm", 2), ("pgd10", 2), ("pgd50x2", 2), ("pgd50x2", 8),
            ("transfer_pgd10", 2)]
    body = []
    for c in FULL15:
        vals, ns = [], set()
        for att, eps in cols:
            v, n = D.attack_mean(c, att, eps)
            vals.append("--" if v is None else f"{pct(v):.1f}")
            if v is not None:
                ns.add(n)
        assert len(ns) == 1
        body.append(row([tt(c)] + vals + [str(ns.pop())]))
    head = [row(["", "\\multicolumn{3}{c}{$\\epsilon = 1/255$}", "\\multicolumn{3}{c}{$\\epsilon = 2/255$}",
                 "$8/255$", "$2/255$", ""]),
            row(["Condition", "FGSM", "PGD-10", "PGD-50$\\times$2", "FGSM", "PGD-10", "PGD-50$\\times$2",
                 "PGD-50$\\times$2", "Transfer", "$n$"])]
    write_table("tab_attacks.tex", "l" + "c" * 9, head, body)


def tab_exposure(D):
    body = []
    for c in ["staircase", "shuffled_staircase"] + TEACHERS7:
        e = D.exposure[("full", c)]
        assert e["mean_sigma"].shape[1] == 100
        sig = e["mean_sigma"].mean(axis=0).reshape(5, 20).mean(axis=1)
        share = e["share_arm15_sigma3_c0.2"].mean(axis=0).reshape(5, 20).mean(axis=1)
        arr = D.arm_counts_fifth[("full", c)]
        h_fifths = []
        for fi in range(5):
            ents = []
            for s in range(arr.shape[0]):
                p = arr[s, fi] / max(1.0, arr[s, fi].sum())
                ents.append(-float(np.sum(p[p > 0] * np.log(p[p > 0])) / np.log(16)))
            h_fifths.append(float(np.mean(ents)))
        p4 = (arr[:, 3] / np.maximum(1.0, arr[:, 3].sum(axis=1, keepdims=True))).mean(axis=0)
        top4 = int(np.argmax(p4))
        body.append(row([tt(c)] + [f"{v:.2f}" for v in sig] + [f"{v:.2f}" for v in share]
                        + [f"{min(h_fifths):.2f}", f"{top4} ({round(100 * p4[top4])}\\%)"]))
    head = [row(["", "\\multicolumn{5}{c}{mean $\\sigma$ (px) per fifth}",
                 "\\multicolumn{5}{c}{share of arm 15 per fifth}", "$H_{\\min}$", "Top (f4)"]),
            row(["Condition"] + [str(i) for i in range(1, 6)] * 2 + ["", ""])]
    write_table("tab_exposure.tex", "l" + "c" * 12, head, body)


def tab_h1(D):
    """First-20 vs last-20 epoch arm shares for H1 (5 seeds, 100 epochs)."""
    blurry_low_c = [10, 11, 14, 15]  # sigma >= 1.5, c <= 0.35

    def m_ci(vals):
        v = np.asarray(vals, float)
        m = float(v.mean())
        h = float(student_t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0
        return m, h

    def cond_row(c, verdict):
        arr = D.arm_counts_fifth[("full", c)]  # [seed, fifth, arm]
        p = arr / np.maximum(1.0, arr.sum(axis=2, keepdims=True))
        cells = [tt(c)]
        for fn in (lambda x: x[:, blurry_low_c].sum(axis=1), lambda x: x[:, 15], lambda x: x[:, 0]):
            for fi in (0, 4):
                cells.append(cell(*m_ci(fn(p[:, fi]))))
        return row(cells + [verdict])

    body = [
        group("References", 8),
        row([f"{tt('uniform')} (analytic)", "$25.0$", "$25.0$", "$6.3$", "$6.3$", "$6.3$", "$6.3$", "No"]),
        cond_row("staircase", "Yes"),
        cond_row("shuffled_staircase", "No"),
        group("Teachers", 8),
    ] + [cond_row(c, "No") for c in TEACHERS7]
    head = [
        row(["", "\\multicolumn{2}{c}{Blurry, low-$c$ ($\\mathcal{B}$, \\%)}",
             "\\multicolumn{2}{c}{Arm 15 ($\\sigma=3, c=0.2$, \\%)}",
             "\\multicolumn{2}{c}{Sharp, full-$c$ ($a_0$, \\%)}", ""]),
        row(["Condition", "Ep.\\ 1--20", "Ep.\\ 81--100", "Ep.\\ 1--20", "Ep.\\ 81--100",
             "Ep.\\ 1--20", "Ep.\\ 81--100", "H1"]),
    ]
    write_table("tab_h1.tex", "lccccccc", head, body)


def tab_diag(D):
    body = []
    for e in D.diag_epochs:
        cells = [str(e)]
        for c in DIAG_RUNS:
            d = D.diag[(c, e)]
            cells.append("/".join(str(int(np.argmax(d[m]))) for m in ("pg", "rpg", "tpg")))
            cells.append(f"${D.spearman_pg_loss(c, e):.2f}$")
        body.append(row(cells))
    head = [row(["Epoch"] + [f"\\multicolumn{{2}}{{c}}{{{tt(c)}}}" for c in DIAG_RUNS]),
            row([""] + ["pg/rpg/tpg", "$\\rho$"] * len(DIAG_RUNS))]
    write_table("tab_diag.tex", "r" + "cc" * len(DIAG_RUNS), head, body)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    style()
    D = Data()
    for f in (fig_orders, fig_teacher_traj, fig_reward_diag, fig_landscape, fig_contrast, fig_attacks, fig_lfpref,
              fig_forgetting, tab_full100, tab_short30, tab_paired, tab_bnmodes, tab_attacks, tab_exposure, tab_h1,
              tab_diag):
        f(D)
    print("figures:", " ".join(sorted(p.name for p in FIG.glob("*.pdf"))))
    print("tables: ", " ".join(sorted(p.name for p in TAB.glob("*.tex"))))


if __name__ == "__main__":
    main()
