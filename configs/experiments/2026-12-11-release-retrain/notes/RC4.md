# rc4 (named by the user 2026-12-18)

rc4 = eval system `axS1e4-orc3`. Run and result files keep that token.

| part | file | sha256 |
|---|---|---|
| atmosphere | runs/cpl-cft-B-a2m3e6-Se50-s100/atm-ema4.tar | 9ace8908d09060b4657c64ccf3788a6412fe75060b4a4824f0b92e7fa0da4371 |
| ocean | torchcmp/rc3/checkpoints/ocean.tar (unchanged from rc3, Se50) | ccee00d1169fad13873755cd21e694f96ae44d3a61a4804ebcfbdeabbfdb1112 |

Lineage: atm-2m-s3 epoch 6 -> coupled fine-tune recipe B against the frozen stochastic Se50 ocean, seed 100, epoch 4
(configs/cpl-cft-B-a2m3e6-Se50-s100.yaml). Inference settings are rc3's (ramp [2, 8]).

Status: rules 1-5 of the promotion rule (notes/EXPERIMENTS.md) pass, rule 4 in-sample only. Open when it was named: held-out S2D
(0051/0151/0251 vs rc3) and rule 6 (manuscript numbers). If held-out Niño3.4 ACC L4-9 is significantly below rc3 for May or Nov,
rule 4 fails: report it to the user and reconsider the promotion. Report the held-out result whichever way it goes.
