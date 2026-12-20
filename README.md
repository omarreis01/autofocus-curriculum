# autofocus-curriculum

A newborn sees the world blurry and at low contrast. Studies that train CNNs on a hand-made blurry-to-sharp schedule report more robustness. This project asks: **if the network chooses the blur and contrast of its own training images, based only on how fast it learns, does it start blurry like an infant? And does that make it more robust?**

Senior project (CMPE 492), Boğaziçi University, Department of Computer Engineering, 2026–27.  
Ömer Faruk Çelik, Mustafa Taha Söylemez. Advisor: Suayb S. Arslan.

## Status (December 2026 — Final)

- **Final report:** [`docs/report/final.pdf`](docs/report/final.pdf) (source: [`docs/report/final.tex`](docs/report/final.tex)).
- **Interactive write-up:** [`docs/reports/final-results.html`](docs/reports/final-results.html) · **Presentation slides:** [`docs/slides/project/`](docs/slides/project/deck.json).
- **Exported data:** [`outputs/final/`](outputs/final/MANIFEST.json) — 15 conditions × 5 seeds at 100 epochs, 26 conditions at 30 epochs (5 seeds for 23 conditions, 3 midterm seeds for 3 sensitivity runs), counterfactual 16-arm reward diagnostics, BatchNorm statistics & first-layer feature checks (43 checkpoints), and matched-$\epsilon$ attack sweeps (30 checkpoints), all checksummed in `MANIFEST.json`.
- **Midterm report (archived):** [`docs/report/main-compact.pdf`](docs/report/main-compact.pdf).

## Set-up

- CIFAR-10, ResNet-18 (CIFAR stem, BatchNorm + GroupNorm ablations), SGD with Nesterov momentum 0.9, warmup-cosine LR, 30 or 100 epochs, 5 seeds (0–4).
- 16 arms: 4 blur levels ($\sigma \in \{0, 0.75, 1.5, 3\}$ px) × 4 contrast levels ($c \in \{1, 0.6, 0.35, 0.2\}$). One arm per batch by default, plus per-image mixing variants.
- Teachers: Exp3.S bandit (Graves et al., 2017) with raw (PG), fresh-batch (SPG), relative (RPG), and sharp-transfer (TPG) learning progress rewards, per-image Exp3.S (`teacher_pg_image`, `teacher_rpg_image`), and quantized ALP-GMM (Portelas et al., 2019). Robustness never enters the reward.
- Controls: `sharp`, uniform `random`, hand-made `staircase` (blurry → sharp over first 50%, sharp for final 62.5%), `shuffled_staircase` (identical arm counts in random order), `reverse` (sharp → blurry), `shuffled` (`teacher_pg`'s arm log permuted), and single-axis / GroupNorm ablations.
- Measures: clean accuracy, CIFAR-10-C (`C-seen` = 5 blurs + contrast, `C-unseen` = other 13), hybrid-image **low-frequency preference** ($\sigma = 2$), high-pass accuracy ($\sigma = 1$), and matched-budget $L_\infty$ attacks (FGSM, PGD-10, PGD-50×2, random search, transfer PGD-10).

## Main findings (100 epochs, 5 seeds)

1. **No teacher produced a blurry-to-sharp curriculum under these conditions.** Comparing the first 20 vs last 20 epochs against a formal H1 criterion (`tab_h1`), only `staircase` shifts from blurry/low-contrast (`100% -> 0%`) to sharp/full-contrast (`0% -> 100%`). Raw and fresh-batch prediction gain concentrate on the most degraded arm ($\sigma=3, c=0.2$; 82% share in fifth 2 for `teacher_pg`). Relative gain (`teacher_rpg`) avoids $\sigma=3$ but concentrates on moderate-blur, low-contrast arms (`arm 11`: $\sigma=1.5, c=0.2$, 57% share in fifth 4, normalized entropy 0.51). Transfer progress (`teacher_tpg`) moves sharp → blurry as sharp training loss saturates.
2. **Why (first-order Taylor + counterfactual probes):** For a small plain SGD step, $\mathrm{PG}_a \approx \eta\|\nabla L_a\|^2$ and $\mathrm{TPG}_a \approx \eta\langle \nabla L_{\mathrm{sharp}}, \nabla L_a\rangle$. Counterfactual 1-step per-arm probes at 32 frozen checkpoints (epochs 0–75) confirm $\mathrm{PG}_a$ tracks $\eta\|\nabla L_a\|^2$ ($\rho = 0.97\text{--}1.00$, median $0.997$) and remaining loss $L_a$ ($\rho = 0.84\text{--}1.00$), while BatchNorm backward scaling through the bias-free stem conv amplifies low-contrast stem gradients ($\sim 1/c$), driving `teacher_rpg` onto `arm 11`.
3. **At equal step-count exposure, blurry-to-sharp loses to shuffling — driven by both forgetting and continued mixed-training gains.** Under matched BN statistics, `staircase` trails `shuffled_staircase` by **−4.7 ± 0.7** points on `C-unseen` and **−5.4 ± 0.9** on `C-seen` at equal clean accuracy (93.3 vs 93.4; also −2.9 pts under test-set BN on seeds 0–1; without BN recalibration `none`, `shuffled_staircase` loses this edge, −0.7 pts, because late degraded batches skew its running stats). Evaluating 13 checkpoints across 100-epoch runs (seeds 0–2, `forgetting_curves.csv`) directly confirms both mechanisms: after switching to sharp-only at epoch 37.5, `staircase` actively loses noise (−6.6 pts from ep 38 to ep 60, never regaining its peak) and seen (−2.0 pts) accuracy, while `shuffled_staircase` climbs +6.6 pts unseen and +8.8 pts seen across epochs 38–100.
4. **Constant mixing sits on the clean-vs-robustness frontier.** `shuffled_staircase` (93.4 / 83.4), `random_blur` (92.7 / 83.9), and `random` (92.0 / 84.6) trade clean accuracy for unseen robustness roughly 1:1 without any teacher; unseen gains come primarily from high-frequency corruptions (noise, pixelate, frost).
5. **Contrast & BatchNorm:** With one contrast level per batch, contrast training adds only a modest 2–3.5 points under clean/test BN or GroupNorm, while test-time BN adaptation lifts even sharp-only training from 73.5 to 88.6. Varying contrast *per image* trains amplitude-invariant weights directly (~92 under any BN evaluation), at the cost of higher adversarial sensitivity (PGD-10 drops from 57.5 to 34.4).
6. **No sign of gradient masking:** Matched-budget attacks satisfy `PGD-50×2 ≤ PGD-10 ≤ FGSM ≤ random` everywhere, reach 0–0.2% by 8/255, show weaker transfer attacks, and keep stable rankings for $\epsilon \le 4/255$ (Kendall $\tau = 0.89\text{--}1.00$).

![Clean vs unseen-corruption accuracy at 100 epochs](docs/report/final/png/fig_landscape.png)

100 epochs, mean ± 95% $t$-interval of 5 seeds, accuracy in % (from [`outputs/final/tables/conditions.csv`](outputs/final/tables/conditions.csv)):

| Condition | Clean | C-seen | C-unseen | Noise | C-contr. | LF pref. | HP $\sigma$1 | PGD-10 (1/255) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sharp` | **94.9 ± 0.3** | 73.2 ± 0.6 | 74.7 ± 0.4 | 53.8 ± 1.4 | 76.4 ± 0.7 | 4.6 ± 0.2 | 84.5 ± 0.9 | 44.3 ± 1.1 |
| `staircase` | 93.3 ± 0.3 | 76.6 ± 0.7 | 78.7 ± 0.6 | 64.0 ± 1.7 | 71.6 ± 0.8 | 12.0 ± 1.2 | 74.6 ± 0.6 | 56.5 ± 1.7 |
| `shuffled_staircase` | 93.4 ± 0.1 | 82.0 ± 0.7 | 83.4 ± 0.4 | 73.4 ± 1.4 | 73.2 ± 1.3 | 11.9 ± 0.8 | 76.2 ± 1.0 | **59.8 ± 1.4** |
| `reverse` | 86.1 ± 0.5 | 81.2 ± 0.7 | 71.5 ± 0.8 | 50.5 ± 2.1 | 75.0 ± 1.7 | 11.2 ± 0.6 | 75.0 ± 1.1 | 18.1 ± 0.7 |
| `random` | 92.0 ± 0.3 | 85.0 ± 0.5 | **84.6 ± 0.1** | 77.5 ± 0.3 | 72.3 ± 1.1 | 23.7 ± 1.0 | 66.4 ± 1.4 | 57.5 ± 1.5 |
| `random_blur` | 92.7 ± 0.1 | 85.1 ± 0.4 | 83.9 ± 0.4 | 75.3 ± 1.4 | 69.8 ± 1.0 | 27.7 ± 1.3 | 67.4 ± 1.3 | 58.0 ± 0.4 |
| `random_image` | 91.3 ± 0.2 | **89.5 ± 0.1** | 83.5 ± 0.2 | 75.0 ± 0.9 | 91.0 ± 0.1 | 30.4 ± 1.1 | 84.5 ± 0.6 | 34.4 ± 1.0 |
| `teacher_pg` | 86.1 ± 0.3 | 81.6 ± 0.4 | 79.9 ± 0.3 | 76.5 ± 0.7 | 63.8 ± 0.7 | 67.1 ± 1.3 | 27.8 ± 1.7 | 46.6 ± 1.2 |
| `shuffled` | 85.6 ± 0.4 | 81.0 ± 0.4 | 79.5 ± 0.1 | 76.6 ± 0.5 | 63.0 ± 0.9 | **68.8 ± 1.2** | 26.8 ± 1.9 | 48.3 ± 1.1 |
| `teacher_spg` | 87.1 ± 0.3 | 82.2 ± 0.2 | 80.6 ± 0.3 | 76.6 ± 0.6 | 64.6 ± 0.6 | 60.9 ± 1.4 | 35.1 ± 2.5 | 48.8 ± 1.2 |
| `teacher_rpg` | 92.1 ± 0.3 | 85.8 ± 0.1 | 83.9 ± 0.1 | 74.7 ± 0.5 | 72.4 ± 0.7 | 14.8 ± 1.0 | 69.9 ± 2.4 | 50.5 ± 0.4 |
| `teacher_tpg` | 91.6 ± 0.3 | 85.7 ± 0.1 | 83.9 ± 0.3 | 75.8 ± 1.0 | 72.1 ± 0.4 | 21.7 ± 2.1 | 65.1 ± 3.5 | 49.6 ± 0.5 |
| `teacher_alp` | 90.3 ± 0.2 | 84.5 ± 0.3 | 83.4 ± 0.4 | **77.6 ± 1.2** | 69.3 ± 0.8 | 41.6 ± 0.9 | 52.5 ± 3.1 | 54.0 ± 2.3 |
| `teacher_pg_image` | 83.9 ± 0.3 | 82.3 ± 0.3 | 76.8 ± 0.2 | 71.7 ± 0.7 | 80.7 ± 0.9 | 63.7 ± 0.9 | 51.0 ± 4.7 | 21.6 ± 1.4 |
| `teacher_rpg_image` | 94.3 ± 0.1 | 87.3 ± 0.3 | 77.7 ± 0.6 | 57.4 ± 2.2 | **92.9 ± 0.1** | 7.4 ± 0.1 | **86.2 ± 0.3** | 35.1 ± 1.1 |

Mean blur $\sigma$ chosen per epoch across all seven teachers (dashed: staircase; dotted: uniform 1.31 px):

![Mean blur per epoch across teachers](docs/report/final/png/fig_teacher_traj.png)

## Code

| Path | Contents |
|---|---|
| `src/degrade.py` | Blur and contrast on the GPU |
| `src/teacher.py`, `src/teacher_alp.py` | Exp3.S (PG, SPG, RPG, TPG, per-image) and ALP-GMM teachers |
| `src/schedule.py` | Fixed schedules: sharp, random, staircase, shuffled_staircase, reverse, shuffled |
| `src/train.py`, `src/eval.py` | Training and CIFAR-10-C evaluation (clean/none/test BN modes) |
| `src/probe.py` | Low-frequency preference, high/low-pass filters, matched-$\epsilon$ attacks & sweep |
| `src/diagnose_rewards.py`, `src/bn_contrast.py` | Counterfactual 16-arm reward probes & first-BN contrast diagnostics |
| `src/collect.py`, `src/digest.py`, `src/export_outputs.py` | Result aggregation & self-describing `outputs/final/` export |
| `configs/short`, `configs/full` | One JSON config per condition and seed (30 / 100 epochs) |
| `colab/` | Multi-GPU pod & evaluation-check launchers (`run_pod.py`, `run_checks.sh`) |
| `docs/report/final/make_figures.py` | Rebuilds all report/slide figures and LaTeX tables from `outputs/final/` |
| `docs/experiments.md` | Full experiment log |

Run local tests (CPU, 75 cases):

```bash
python -m pytest -q tests
```
