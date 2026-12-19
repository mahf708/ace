# CO2, SST and sea ice changed one at a time inside the training range (rc3 atmosphere alone)

Written 12-19 00:28 and committed (690cd1dda) before the first run started at 00:30:59. Proposed independently by codex and agy (12-19 00:26); agy's version used 2055-64, where CO2 is above
the training range, so the warm decade here is 2030-39. Exploratory: it can change wording in the paper and the repair plan, not the release.

**inr** (eval/make_inrange.py, 24 runs of 10 years): `base` 1950-59 ocean, ice and CO2 of E3SM 0101; `all` the same from 2030-39 on the 1950s dates;
`co2`, `sstice`, `sst` change only CO2, only SST and ice, only SST; `uni` adds the mean open-sea warming everywhere. Means over years 2-10, paired by seed.
E3SM reference only for `all` (0101 itself, one realization, 2031-39 minus 1951-59; it also contains the other forcings, above all aerosol).

Reading rules:
1. Along the path: `all` minus `base` against 0101 for land T2m, sea T2m and net TOA.
2. Parts: are `co2` + `sstice` equal to `all`? The interaction counts as present if it is larger than twice its standard error and more than 10% of `all`.
3. If `all` is close to 0101 in land T2m (within 15%) while `co2` gives more than a third of the land warming, the network reaches the right total with the
   wrong split. E3SM's own share of fast land warming is known from piClim-histGHG and -histall (1.35 to 2 times smaller than rc3's), not from this set.
4. Per K of SST, air over sea and land: `sst` against `uni`. If they agree, the weak air warming in the +4 K runs (3.21 K) is not an artefact of a uniform step.
   `sstice` minus `sst` is the part of the ice.
5. "The errors do not need a CO2 concentration outside the training range" stands on 1.65x in the coupled runs. It is strengthened only if `co2` here gives
   too much land warming per unit forcing, and has to be narrowed if it does not.

**pat** (12 runs of 5 years, controls suite-amip-p0 and -p4): +4 K between 25S and 25N only (`tr4`, taper to 35), outside only (`ex4`), and everywhere but not
above the 99th percentile (by area) of open-sea SST in 2030-39 (`cap4`; the 99.9th percentile, 32.4 C, is set by marginal seas and hardly limits the warm pool;
changed before any run). Surface damping per K of global-mean SST change, years 2-5.

6. If `cap4` and `ex4` keep about 1.9 W m-2 K-1 and `tr4` is clearly lower, the loss of damping above +1 K comes from tropical SST warmer than any in training.
   If `cap4` is as low as `p4` (1.56), it does not.

Scorer eval/inrange.py, written before any run finished; on suite-amip-p4 minus p0 it gives the published damping (1.562) and net TOA (1.510) of results/suite-sst.json.
Reference for rule 1, E3SM 0101, 2031-39 minus 1951-59: land T2m +2.20 +/- 0.06 K, sea (50S-50N) +1.17 +/- 0.03 K, net TOA +1.07 +/- 0.29 W m-2.
Mean open-sea SST change of the patterns: `tr4` 2.21 K, `ex4` 1.79 K (sum 4.00), `cap4` 3.63 K.
