# Does the coupled response of rc3 depend on the ocean heat correction?

Written 12-19 00:34 and committed (e6225932a) before any run started. Proposed by agy (12-19 00:26). The ocean alone takes up forced heat only with the correction (eval/results/suite-ocn.md:
0.58 W m-2 with it, -0.10 without, E3SM 0.40, 1979-2014), and a 1000 m profile lowers its SST trend from 0.194 to 0.165 K per decade. The same question has not been
asked of the coupled model. Robustness check for the paper and input to the repair plan; the release keeps the shipped setting whatever comes out.

Runs (eval/make_corr.py), 28 in all, about 22 node-hours, only on nodes that would be idle:
- `corr-{ctl,x2}-{off,e1000}-rc3-m5..8`: 35 years, CO2 x1 and x2. The shipped arm is segment a of suite-x2-rc3-m5..8 with pi-rc3-m5, m6 and suite-ctl-rc3-m7, m8.
- `corr-hist-{e250,off,e1000}-rc3-m1..4`: from 1974, scored over 1979-2014. e250 is run again because the main ensemble starts in 1950.

Reading rules:
1. 2x CO2, years 1-35, same fit as the paper: if intercept, slope and effective sensitivity with e1000 each lie within 15% of the shipped arm, the diagnosis
   "similar sensitivity from a too strong intercept and damping" does not depend on the assumed depth profile.
2. `off` is a test of the model without a closed heat budget, not an alternative. Its TOA imbalance and ocean heat uptake need not agree; report both.
3. 1979-2014: T2m and SST trend and full-depth heat uptake of e1000 and off against e250 (4 members each, difference with its standard error). The slow warming of
   the coupled model is attributed to the profile only if e1000 changes the T2m trend by more than twice the standard error.
4. Four members give a trend difference no better than about 0.02 K per decade (member s.d. 0.027), so "no change" can only exclude larger effects.

## Results (12-19 04:03, eval/results/corr.{md,json}; 28 runs, all complete)

1. Holds. With e1000 the 2x CO2 fit over years 1-35 changes by +3% (intercept 8.45 / 8.23 W m-2), +2% (slope -2.18 / -2.13) and +0.3% (sensitivity 3.88 / 3.87 K): all within 15%.
   The diagnosis in the paper does not depend on the assumed depth profile. Transient warming does: T2m +2.66 / +3.01 K and SST +1.63 / +2.01 K in the last 15 years, because the ocean takes up more heat (2.61 / 1.55 W m-2).
2. `off`: SST hardly warms at 2x (+0.42 K) and the ocean takes up no heat (-0.03 W m-2) with +4.81 W m-2 at the top. The correction is what carries forced heat into the ocean, as in the ocean-alone runs.
   Its control loses 1.43 W m-2 at the top without the ocean noticing. Not an alternative setting.
3. 1979-2014: e1000 minus e250 T2m trend -0.024 +/- 0.017 K per decade (1.4 standard errors): the slow warming is not attributed to the profile. `off` is slower still (-0.039 +/- 0.019).
   So neither choice makes the model warm faster; the shipped 250 m setting gives the fastest warming of the three. Heat uptake is the same for e250 and e1000 (0.46, 0.45 W m-2; E3SM about 0.40 in the ocean-alone reference).
4. e1000 also has a less balanced control (net TOA -0.53, uptake -0.37 W m-2; shipped -0.16, +0.05). The shipped setting stays.
