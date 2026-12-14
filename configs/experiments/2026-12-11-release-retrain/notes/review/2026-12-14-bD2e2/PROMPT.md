# Review request: promoting CFT arm bD2 epoch 2 (abD2e2-orc3) toward release candidate

Campaign dir (read-only): /pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain
Read: LOG.md (last ~60 lines), notes/EXPERIMENTS.md, notes/review/2026-12-13-cft-plan/{SYNTHESIS.md,B-epochs.md},
eval/diag/out/enso/e1.md, notes/review/2026-12-13-enso/README.md (esp. "Thermocline, WWV, recharge"), eval/results/a3e6-orc3.md, rc3.md.
User priorities: ENSO first, OHU second; one change per experiment; clean reproducible release.

Facts: bD2 = a3e6 atmosphere fine-tuned 4 epochs against the frozen deterministic ocean De50 (B4's original partner),
seed 200; deployed with the stochastic Se50 ocean (orc3). The 10-yr 6-seed screens wander by 0.2-0.4 in Nino SD
between epochs for every arm (bD2: 1.13/1.26/0.96/1.14). I chose e2 (best screen) and ran a 40-yr 1990 ensemble
(8 members, same seeds as a3e6-orc3): SD 1.12 [1.02,1.37] vs 0.95 [0.85,1.15]; paired +0.185 +- 0.065 (t=2.9).
Skew -0.21 (good), acf12 -0.46 (more biennial, like rc3). Promoted to full tier-2 + 78-start S2D (running).

Questions:
1. Epoch selection: picking e2 because its noisy 10-yr screen was highest is a selection effect. How large could the
   optimism be, and what should be done (e.g., also run e4 / bS2e2 40-yr, which is running, and compare)?
2. Is the paired 40-yr evidence enough to call it an ENSO improvement given E3SM's own 1990 SD 1.54 and LE 1.20?
3. What release-criteria / guard checks must the tier-2 + S2D pass before it replaces a3e6-orc3 (include OHU, trends,
   spurious ice, damping band (it is 1.85 at e2, near 1.8), CO2 ERF, biennial tendency)?
4. Any reason to prefer the De50-trained atmosphere less (train/deploy ocean mismatch) than an Se50-trained one?
Answer concretely, <500 words, file:line where possible, AGREE/DISAGREE on the promotion.
