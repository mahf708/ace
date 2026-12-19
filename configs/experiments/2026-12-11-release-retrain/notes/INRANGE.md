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

## Results (12-19 02:41, eval/results/inrange.{md,json}); reading checked by codex and agy (02:45)

1. Along the path (0101, 2031-39 minus 1951-59; rc3 first): land T2m 2.23 / 2.20 K, sea 1.17 / 1.17 K, global 1.66 / 1.66 K, net TOA 0.96 / 1.07 +/- 0.29. Holds.
   (One realization, inside the training years, and it contains the other forcings that the runs lack except through CO2.)
2. Parts add up: TOA interaction 0.07 +/- 0.02, 7% of the total, below the 10% of the rule. "Approximately additive".
3. CO2 alone (314 to 460 ppm) gives 0.95 K, 43% of the land warming: right total, wrong split. Per unit forcing 0.330 K per W m-2; matched fixed-SST runs at
   x1.25 and x1.5: rc3 0.353 and 0.356, E3SM 0.144 and 0.138. CO2 alone also warms the air over the sea by 0.34 K; SST alone warms it by only 0.77 K per K.
   So two errors offset inside the training range: too much direct CO2 warming, too little warming from SST.
4. Sea: `sst` and `uni` agree (0.84 K each). Land does not (1.21 / 0.97 K), so part of the land deficit in uniform +4 K runs comes from the pattern.
5. Strengthened: the land error per unit forcing is present at CO2 values inside the training range.
6. `cap4` 0.59, `ex4` 0.59, `tr4` 2.61, `p4` 1.56 W m-2 K-1. The proposed explanation (loss of damping from tropical SST warmer than in training) is rejected.
   The cap removes the increment from water above 27.55 C, i.e. 0.37 K of the mean or about 9% of the ocean, not "the hottest 1%". The sign is that of the known
   pattern effect, but no E3SM run with these patterns exists, so the size can't be judged.

## Follow-up (proposed by codex and agy, written 12-19 before the runs)

`hot4`: only the part that `cap4` leaves out, added to p0. `cap4m4`: the change of `cap4`, added to suite-amip-m4 (all water at least 4 K colder), against m4. 8 runs of 5 years.
7. Surface heat loss from `hot4` (W m-2, not per K) against p4 minus cap4 = 4.12. Within 20%: the strong damping belongs to the warm water alone and the parts add up.
   Otherwise it needs the surrounding ocean to warm as well.
8. `cap4m4` per K against `cap4` (0.59) and against p0 minus m4 (1.96). Below 1.0: the weak damping is how the network answers this pattern also where SST
   is inside the training range. Above 1.6: the weak damping belongs to SST near and above the top of the training range. In between: undecided.

## Results of the follow-up (12-19 03:09, 8 runs)

7. `hot4` gives 12.96 +/- 0.21 W m-2 K-1 on a mean change of 0.37 K, i.e. 4.75 W m-2 against 4.12 for p4 minus cap4 (15% more, within the 20% of the rule):
   the strong damping belongs to the warm water alone, and the parts add up approximately.
8. `cap4m4` 0.79 +/- 0.01 against 0.59 for `cap4` and 1.96 for p0 minus m4: below 1.0. The weak damping is how the network answers this pattern also where all SST
   is inside the training range. Leaving the training range adds only 0.2.
Conclusion: rc3 has a strong pattern dependence, of the sign known for climate models (warming of the warmest water damps strongly, warming elsewhere weakly). Its size can't be judged without
E3SM runs with the same patterns. For the repair plan: damping targets on uniform steps alone leave the pattern dependence unconstrained; add at least one patterned pair if E3SM runs become available.
