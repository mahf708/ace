# Atmospheric rivers (ARs) and their predictors: plan, written before any result

2026-12-19. Exploratory analysis for the paper. Reviewed by codex and agy, whose corrections are included (predictors frozen at the start date;
benchmark fitted around 1 May and 1 November; target year left out). Script: `eval/diag/ar_predictors.py`.

**Already known when this was written:** December's AR climatology and MJO composites (rc3 weights, no ice limiter), and the raw weekly Brier
skill of the rc3 and E3SMv3 hindcasts. So parts A and C repeat known comparisons with the released setup. Part B and the benchmark in D are new.

**Data.** Daily AR masks, one detector (`s2s_lib.detect_ars`), each climate's own monthly 85th percentile as threshold: ERA5 1979-2019;
E3SMv3 0101, 0201, 0301; rc3 with the ice limiter, 4 free runs (moisture transport from daily means, own pooled thresholds). Free runs are
compared over 1990-2009. Hindcasts: rc3, 78 starts (1 May, 1 November 1980-2018), 10 members, weeks 1-6. The daily masks of the E3SMv3
hindcasts no longer exist, so for these only the stored Brier scores can be given.

**Regions.** Coastal land: US West Coast, Western Europe, East Asia (November-March); Chile, New Zealand and South Australia (May-September).

**A. Climatology.** Landfall frequency, AR area, transport inside ARs, pattern correlation.

**B. Predictors in free runs.** Target: fraction of coastal cell-days with an AR in week w = 1..6 after a start date. Starts every 5 days, such
that all six weeks lie inside the season; 19 seasons per 20-year run. Predictors known the day before the start: AR frequency of the last 7 days
(persistence); RMM1 and RMM2 of the last day (MJO); Nino3.4, 5-month mean ending with the previous calendar month (ENSO). Separate linear
regression for each region and week. Base model: seasonal cycle (two harmonics). Skill = 1 - SSE(with predictor) / SSE(base), every season
predicted by a fit without it. Computed per 20-year run, so ERA5, E3SMv3 and rc3 have the same sample size. Season-block bootstrap (1000).

**C. Maps.** Seasonal AR frequency regressed on seasonal Nino3.4; composites on MJO phases 2-3 and 6-7 (lag 0 and 7-14 days). Pattern
correlation and amplitude. Noise level: each E3SMv3 member against the mean of the other two.

**D. Hindcasts.** Regions in season only (39 starts each). Correlation of the ensemble-mean weekly AR frequency with ERA5, weeks 1-6 and weeks
3-4 together. Brier skill raw and fair (corrected for ensemble size), against climatology without the target year. Benchmark: the regressions of B
fitted on ERA5 1979-2019 with starts within 30 days of the hindcast date, target season left out. Paired bootstrap over years for hindcast minus
benchmark.

**Rules.** Report every region and week, not the best ones. A predictor counts as useful only if the 90% interval of its skill excludes zero.
Five regions x six weeks x several predictors is 100+ tests: isolated hits are not findings. The headline is the mean over the five regions.

## Results (12-19)

Scores: eval/results/ar-predictors.md; check of the statistical benchmark: eval/results/ar-benchmark-check.json. The manuscript has them in Section 6, Figure 9, Text S11 and Table S6, labelled exploratory.

- **Threshold flaw, fixed.** The first hindcast masks used thresholds from 6-hourly transport, the free runs thresholds from daily means. The daily files had been deleted, so the 78 hindcasts were repeated with the same seeds and configuration (32-suite-s2sb) and detected again with the thresholds of the free runs. No correlation of the mean over coasts changed by more than 0.01.
- **The repeats are the same runs.** 77 of 78 are identical to the stored masks with the old thresholds. 2005-05 agrees at first and then drifts apart, as rounding differences do (days 1-5 equal; its members are unrelated by day 30). The check in `redetect` states this and allows it for one run only.
- **December's MJO composites at lags of 7-14 days** clipped days past the end of the record and so counted the last day repeatedly (0.3636 stored; 0.4076 without clipping). With the clipping the stored values are reproduced exactly; we use the unclipped ones.
- **Hindcasts:** correlation of weekly landfall with ERA5 0.82 / 0.40 / 0.17 in weeks 1-3, near zero later; weeks 3-4 together 0.23 [0.13, 0.34]. Clearly better than a regression on past ARs, the MJO and Nino3.4 only in week 1; the regression is better in weeks 4 and 5 on these dates, but its skill falls to 0.10 when all starts within 30 days count.
- **Predictors** reduce the squared error by about 3% in week 1 and at most 1% later, in rc3, E3SMv3 and ERA5 alike.
