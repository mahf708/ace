 ● Disabled tools: bash, create, dynamic_workflows_manage, edit, fetch_copilot_cli_documentation,
   github-mcp-server-actions_get, github-mcp-server-actions_list, github-mcp-server-get_commit,
   github-mcp-server-get_copilot_space, github-mcp-server-get_file_contents,
   github-mcp-server-get_job_logs, github-mcp-server-issue_read, github-mcp-server-list_branches,
   github-mcp-server-list_commits, github-mcp-server-list_copilot_spaces,
   github-mcp-server-list_issues, github-mcp-server-list_pull_requests,
   github-mcp-server-pull_request_read, github-mcp-server-search_code,
   github-mcp-server-search_issues, github-mcp-server-search_pull_requests,
   github-mcp-server-search_repositories, github-mcp-server-search_users, image_generation,
   lexical_code_search, list_agents, list_bash, read_agent, read_bash, run_dynamic_workflow,
   semantic_code_search, session_store_sql, skill, sql, stop_bash, task, web_fetch, web_search,
   write_agent

I’ll compare the proposed gates with the original release criteria and screening history, then inspect the retraining configs for risks.

 YM Read final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retra too large, no…
         in/configs/ocn-s1.yaml

 MD Read ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0/HANDOFF.md too large, not read

 YM Read final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/  438 lines …
         configs/atm-s1.yaml

 MD Read final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/R 8 lines r…
         EADME.md

 PY Read final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/ 184 lines …
         make_configs.py

 MD Read final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-retrain/ 57 lines re…
         LOG.md

 PY Read ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0/scripts/campai L1:180 (180 lines …
         gn_score.py

 / Search "**/AGENTS.md" in final-hist-v2026.10.0-ace-repo/configs/experiments/2026… 1 file found 5s

 MD Read ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0/drafts/s2d-gate  too large, not re…
         s.md

 MD Read ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0/notes/MODEL-STRE  too large, not r…
         NGTHS.md

 MD Read ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0/drafts/roadmap.md 77 lines read

 MD Read ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0/notes/PREREG-S2D-SHORTL 38 lines …
         IST-20261128.md

 MD Read ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0/notes/STATUS-20261208 97 lines re…
         .md

 / Search "0\.043|rc3|B4e3|Se50|S2D|leak|0301|shortlist|selection bias" (ace/config… 100 lines found

 / Search "^##? |criteria|0\.043|release|S2D" (ace/configs/experiments/2026-10-30-e3… 38 lines found

 / Search "subset:|start_time:|stop_time:|0301|validation:|inference:|sample_with_re… 93 lines found

 / Search "**/selection.yaml" in ace/configs/experiments/2026-10-30-e3sm-hist-v2026.1… 3 files found

 MD Read ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0/HANDOFF.md L135:157 (23 lines read)

 / Search "^#|ACC|spread|RMSE|P[0-7]|bootstrap|bias|start|lead" (ace/configs/experi… 105 lines found

 / Search "^#|B4e3|Se50|rc3|damping|L6|bias|ENSO|heat|sea.ice|trend|AMOC|energy|col… 100 lines found

 / Search "E3SM_TREND|OHU|ohu|sst|depth|period|trend" (ace/configs/experiments/2026-… 32 lines found

 / Search "release.*B4e3|B4e3.*release|B4e3.*Se50|0301c|0\.043 \[|E3SM.*25.member|25… 55 lines found

 YM Read ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0/configs/selection.yam 57 lines re…
         l

 YM Read final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-re  L1:120 (120 line…
         train/configs/ocn-s1.yaml

 YM Read ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0/notes/provenance/B4e3  141 lines r…
         +Se50.yaml

 YM Read final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-re L470:555 (86 lin…
         train/configs/ocn-s1.yaml

The old record distinguishes the S2D release from the forced-response criteria, and its later evaluations expose several important caveats. I’m checking the exact reference and inference settings before summarizing the recommendations.

 PY Read ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0/scripts/select  L1:115 (115 lines …
         ion/metrics.py

 MD Read final-hist-v2026.10.0-ace-repo/configs/experiments/2026-12-11-release-re  L1:140 (70 lines…
         train/NEW-CAMPAIGN.md

 / Search "B4e3\+Se50|B4 e3 \+ S|B4e3 \+ S|release \(B4|rc3|OHU 1\.|0\.099|guard" (a… 40 lines found

 / Search "rc3|release.*277|277.*release|B4e3.*OHU|B4e3.*fresh|B4e3.*1\.4|B4e3.*1\.5… 60 lines found

 / Search "277|guard|heating|freeze" in *rc3* (ace/configs/experiments/2026-10-30-e3s… 5 lines found

 / Search "**/*rc3*" in ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0 6 files found

 MD Read ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0/notes/ENS25  L1:120 (108 lines rea…
         .md

 MD Read ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0/LOG.md L3390:3407 (18 lines read)

 / Search "sample|split|weights|0\.09|guard|strict|0301|torch" in *.md (final-hist-v… 28 lines found

 / Search "class ConcatDataset|sample_with_replacement|ConcatDataset\(" in *.py (fin… 29 lines found

 PY Read final-hist-v2026.10.0-ace-repo/fme/ace/data_loading/getters.py L45:75 (31 lines read)

 PY Read final-hist-v2026.10.0-ace-repo/fme/core/dataset/concat.py L1:50 (49 lines read)

 / Search "constant_unaccounted_heating|max_sst_for_sea_ice|freezing_excess_ramp" in… 15 lines found

 / Search "OHU|heat|trend|0\.09|1\.4" in *R28* (ace/configs/experiments/2026-10-30… No matches found

**Recommendation:** retain the old gates as a comparability table, not as the sole release decision. Separate **S2D** and **forced-response** claims; rc3 was selected for the former and did not pass the latter on fresh evaluations.

Paths below use `N` and `O` as defined in the question.

### 1. Gates and uncertainty

- **Trends:** 0101, 0201 and CFS-0301 are now training members; historical scores against them are **in-sample**, not independent generalization tests. Compare both to 0101 for continuity and to the 25-member LE mean, keeping same-machine and different-build references separate. The original 0.043 K/decade SD came from five members; later LE estimates varied by window and definition. The LE does not cover 2040–59 (`O/LOG.md`, 11-05 and 11-25).
- Preserve the original `O/configs/selection.yaml` starts and counts for the old score: 8 noise members each for 1950, 1990 and 2040, plus 4 for 0201. The five/three **training seeds are not rollout replicates**. Report uncertainty across both. With eight failure-free rollouts, the approximate 95% upper bound on failure probability is still 31%.
- **OHU:** specify the old scorer’s full-depth, level-area-weighted OHC change between first and last annual means, per Earth area (`O/scripts/selection/metrics.py`). The 25% ratio depends on the reference and can hide incorrect vertical heat placement.
- **Probes:** L6 is a useful shortcut screen, not proof of causal CO2 response. The damping band was derived from regressions, not an identical fixed-SST perturbation; the E3SM +4 K comparison supports it only approximately (`O/HANDOFF.md`, §3). Repeat probes across stochastic draws and report margins, not just threshold crossings.
- **Stability:** global annual biases can conceal regional collapse, spurious ice or seasonal failures. Require finite outputs and completion at every prescribed start and length, plus regional/seasonal monitors. The old scorer requires complete tier-2 coverage; a trimmed screen cannot establish qualification (`O/scripts/campaign_score.py`).
- **S2D is not yet a gate:** specify May/November starts, leads, target, ACC, fair CRPS, spread/RMSE, persistence and E3SM baselines, and paired start-year uncertainty. The old shortlist changed its spread definition after seeing scores and actually verified against HadISST, contrary to its initial wording (`O/notes/PREREG-S2D-SHORTLIST-20261128.md`).

### 2. Highest-value additions

1. **Almost free from existing rollouts:** TOA–surface–OHC closure and corrector increments, depth-resolved uptake, regional SST/T2m and precipitation, seasonal Arctic/Antarctic ice, Niño3.4 amplitude, spectrum and phase locking. Check unphysical open-ocean ice. rc3’s 1950-start ensemble had only one-quarter of the LE’s 1979–2014 September ice decline (`O/notes/ENS25.md`).
2. **Short additional runs:** piControl drift, coupled-versus-standalone/replay and lagged-input leak checks; raw versus corrected fields (`O/drafts/roadmap.md`). Include uninterrupted runs, not only restarts.
3. **For finalists:** matched S2D hindcasts with spread-skill/reliability and independent start years; then AMOC on a consistent coarsened definition, extremes and teleconnections. The old AMOC estimate is definition-sensitive (`O/notes/MODEL-STRENGTHS.md`).

### 3. Selection and fine-tuning

Before reading coupled results, freeze checkpoint type, eligible epochs, pairing matrix, screening thresholds, rank metric, tie-breaks, rollout seeds and all failure handling. A practical budget: EMA atmosphere epoch 10 and ocean epoch 50 for all 15 pairs; only consider epoch 100 under a **predeclared** trigger and rule. Use short screens solely to eliminate clear failures; rank survivors on fixed selection starts.

Lock **one** pair and its inference settings before checking fresh noise seeds and previously unused members such as 0051/0151/0251, subject to data availability. They are new to this retrain, though not necessarily unseen in the old campaign. Keep held-out results out of subsequent tuning; a changed winner needs another holdout.

To decide whether fine-tuning helps, preregister a paired comparison of the same selected parent atmospheres and stochastic oceans, with and without the three-epoch fine-tune, on common starts and independent rollout noise. Report effects and uncertainty across training seeds; do not infer necessity from one winning pair.

### 4. Success bar

“**One combo inside rc3’s spread**” rewards searching and confuses rollout noise with retraining variability: rc3 has one trained pair, not a distribution of independently trained rc3 models. Require the **locked pair** to pass the complete safety and intended-use gates on held-out runs, and demonstrate prespecified **non-inferiority margins** versus matched rc3 for key S2D metrics, with paired uncertainty. Report all 15 pairs and the fraction passing; five-by-three seeds remain too few for a precise reliability claim.

Old fresh rc2-era B4e3+Se50 evaluations failed forced-response windows and OHU (`O/notes/provenance/B4e3+Se50.yaml`); measure rc3 anew rather than assuming it passes or applying those numbers unchanged.

### 5. Config risks

- `N/configs/atm-s1.yaml` and `ocn-s1.yaml` train through 2039; validation uses 0101 in 2045, overlapping the proposed future assessment window. Reserve other members and disclose shared forcing/time exposure.
- `N/make_configs.py` splits CFS-0301 around a missing record; check segment-boundary alignment and sampling weights. Concatenation samples by available items, not equally by member. `strict: false` also warrants metadata/unit checks.
- Ocean training now includes the `[2,8]` freezing ramp, unlike Se50 training; it is an intentional recipe change. Also verify copied normalization statistics, whose ocean source member is undocumented (`O/notes/provenance/B4e3+Se50.yaml`).
- `N/NEW-CAMPAIGN.md` says rc3 has a 277 K guard; **public rc3 instead ships the ramp with the guard unset** (`O/release-staging/public-rc3-verify_configs.txt`). Match the actual shipped settings for the reference. `N/LOG.md` also records non-bitwise-equivalent PyTorch versions, so compare distributions under the same new environment.

