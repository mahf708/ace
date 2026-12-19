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
