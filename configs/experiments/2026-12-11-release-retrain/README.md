# 2026-12-11 release retrain (from scratch)
Goal (user 12-09/12-11): retrain the release configuration from scratch: atm ~10 epochs, ocean 50-100 epochs, a few seeds,
minor fine-tuning, lots of inference. Previous campaign: ../2026-10-30-e3sm-hist-v2026.10.0 (LOG.md, notes/; runs/ archived to HPSS).
- stage/   member staging from CFS e3smdata -> /pscratch/sd/m/mahf708/e3sm-members/<case>/run/ (STAGE-VERIFY.txt per case).
           0301 is the CFS run (to 2065), NOT the old scratch 0301 the release was trained on.
- pool/    standing GPU pools + OPERATING.md (how anyone takes over).
- LOG.md   append-only log for this campaign.
- NEW-CAMPAIGN.md  readiness checklist (what is ready, what must be done before training), pool cost warning, cost estimate.
