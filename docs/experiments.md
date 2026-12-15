# Experiment log

Each trial: what we tried, why, the result, the evidence. Newest at the bottom. Plan: `docs/plans/genis-deneyler.md`.

| # | Date | Trial | Why | Result | Evidence |
|---|---|---|---|---|---|
| 1 | 11-03 | Sharp, 30 ep, seed 0 (F1 acceptance) | Is the pipeline correct? | Clean 93.2% (target ~93) | Drive `results/sharp/0/eval.json` |
| 2 | 11-03 | Speed: eager vs `torch.compile` | Which mode to use | 2.0 vs 1.7 s/epoch, compile costs 30 s → eager | notebook output |
| 3 | 11-03 | Pilot: 7 conditions, seed 0 | Do all conditions run? | Ran; mixed conditions get 13–60% clean → suspected BN | report v1 |
| 4 | 11-03 | BN recalibration (clean train, 100 batches) | Test the BN-mismatch hypothesis | Confirmed: random 60→89, teacher_spg 16→87 clean; sharp unchanged | `results/short/pilot_bn_recal.json` |
| 5 | 11-04 | F5: 7 conditions × 3 seeds × 30 ep | Main comparison | random best robustness (81.4/82.2); teacher goes to the hardest arm; order gain small (+0.3–0.6) | `results/short_summary.json`, report v2 |
| 6 | 11-08 | F6: 7 × 3 × 100 ep | Does it hold with the full budget? | Same ranking as F5. Clean/seen/unseen: sharp 94.8/73.5/75.0, staircase 93.1/77.0/78.8, reverse 86.0/80.9/71.9, random 92.2/85.3/84.4, shuffled 85.4/80.9/79.5, teacher_pg 86.2/81.5/79.7, teacher_spg 87.1/82.5/80.7 | `results/full_summary.json` |
| 7 | 11-08 | A1 teacher_rpg (PG ÷ loss) | Is hard-first caused by the PG scale? | Yes: hardest-arm share 1–3% (PG: 71–74%); 90.0/81.1/82.4 ≈ random | `short_summary.json` |
| 8 | 11-08 | A2 η 0.003 / 0.03 | η sensitivity | Only speed changes; both still hard-first | same |
| 9 | 11-08 | A4 no importance weighting | Update detail | Slow drift (14% late); 88.8/81.6/81.7 | same |
| 10 | 11-08 | A3 ALP-GMM (quantized to 16 arms) | Different teacher | Near uniform, slightly harder; 89.0/82.1/82.0 ≈ random | same |
| 11 | 11-08 | B1 random arm per image | Does contrast become real? | Yes: contrast corruption 88.9 (per batch 69.3); C-seen 86.9 best; PGD 1/255 low (37.0) | same |
| 12 | 11-08 | B2 GroupNorm (sharp, random, teacher_pg) | BN dependence | GN sharp contrast 87.6 (BN 73.8); clean −3 pts; teacher still hard-first | same |
| 13 | 11-08 | B3 random_blur / random_contrast | Which axis? | Blur: 82.1/81.9; contrast only ≈ sharp (68.2/73.6) | same |
| 14 | 11-08 | B4 staircase 25% / 75% | Schedule length | Longer blur phase → more robust, less clean (75%: 88.5/78.9/80.3) | same |
| 15 | 11-08 | C1 shape bias (hybrids σ=2), low/high-pass | Shape vs texture | Follows blur exposure, not order: sharp 6, random 23, teacher_pg 54, shuffled 60 (100 ep: 67 vs 69) | `*/probe.json` |
| 16 | 11-08 | C2 FGSM, PGD-10 | Adversarial | Blur helps PGD 1/255 (sharp 34.8 → random 59.5); FGSM likely gradient-masked, not used | same |
| 17 | 11-08 | OOM at 12 parallel runs (GN, per-image) | — | 3 runs re-run at 6 parallel from checkpoint | `logs/finish.log` |
| 18 | 12-15 | Final suite on RunPod (1x H100 SXM, 12 runs in parallel, `colab/run_pod.py`) | Advisor feedback: more seeds, shuffled staircase, new teachers | 139 runs (100 ep: 15 conditions x 5 seeds; 30 ep: new conditions x 5 seeds, midterm conditions seeds 3-4). 51 short reruns of midterm seeds skipped to fit the budget | `outputs/final/` |
| 19 | 12-15 | Replication of the midterm (seeds 0-2, new hardware) | Is the pipeline stable? | Within 0.5 pt on clean / C-seen / C-unseen for all 7 main conditions at 100 ep | `outputs/final/tables/runs.csv` |
| 20 | 12-15 | `shuffled_staircase` (staircase arms and counts, random order), 5 seeds | Does order matter at equal exposure? | Yes: 100 ep C-unseen 83.4 vs staircase 78.7 (paired 4.7 +/- 0.7), C-seen +5.4 +/- 0.9, clean equal, low-frequency preference equal | `outputs/final/tables/paired_diffs.csv` |
| 21 | 12-15 | Transfer-progress teachers (`teacher_tpg`, `teacher_rtpg` configs) and per-image teachers | Does a different progress signal give a blurry-first order? | No. TPG moves sharp -> blurry (mean sigma 0.82 -> 2.43 by fifth); per-image RPG converges to sharp images (80-94% arm 0) | `outputs/final/tables/exposure_curves.csv` |
| 22 | 12-15 | Counterfactual 16-arm reward diagnostics at saved checkpoints (seed 3: teacher_pg, teacher_rpg, teacher_tpg, random) | Why does PG choose the most degraded arm? | Raw PG is highest on arm 15 at almost every checkpoint (epochs 0-75); rank correlation of PG with the arm's current loss 0.84-1.00 | `outputs/final/tables/reward_diag.csv` |
| 23 | 12-15 | FGSM, PGD-10 and random search at the same eps on the same 2000 images | Gradient masking? | For every condition and eps: PGD < FGSM < random; PGD reaches 0-6% at 4/255 | `outputs/final/tables/runs.csv` |
| 24 | 12-15 | Per-image contrast (`random_contrast_image`) and GroupNorm contrast (`random_contrast_gn`), 30 ep, 5 seeds | Contrast: training or normalisation? | Contrast corruption 92.3 (per image, BN) and 89.5 (per batch, GN) vs 76.1 (per batch, BN) | `outputs/final/tables/conditions.csv` |
| 25 | 12-15 | BN statistics at evaluation (training stats / clean recalibration / each test set's own stats), 43 checkpoints | Contrast: training or normalisation? | 30 ep contrast corruption, clean-recal -> test stats: sharp 73.5 -> 88.6, contrast per batch 76.1 -> 92.1, per image 92.3 -> 92.0. Order effect persists under test stats (staircase 85.7 vs shuffled staircase 88.6 unseen, seeds 0-1) | `outputs/final/tables/bn_modes.csv` |
| 26 | 12-15 | First-BN feature check (clean vs contrast/blur, batch vs fixed statistics) | Mechanism for contrast | Batch statistics keep feature size at contrast 0.2 (ratio 0.99); fixed statistics pass it through (0.88); per-image contrast 0.92 | `outputs/final/tables/bn_contrast.csv` |
| 27 | 12-15 | Attack sweep eps 1-16/255: FGSM, PGD-10, PGD-50 x2 restarts, transfer from sharp; 15 conditions x seeds 0-1 | Gradient masking? | PGD-50 <= PGD-10 <= FGSM everywhere; PGD 0% by 8/255; ranking PGD-10 vs PGD-50 Kendall tau 0.89-0.98; transfer far weaker than white-box (missing for random, random_blur, random_image, reverse) | `outputs/final/tables/attack_sweep.csv` |
