# Where in the column, and when, do the CO2 and SST responses of rc3 go wrong?

Written 12-19 02:11, before any run. Proposed by agy (12-19 00:26). Exploratory: input to the repair plan, possibly one sentence in the paper. No stored CO2 or SST run kept temperature or water above the surface layer fields.

Runs (eval/make_vert.py), atmosphere alone, preindustrial SST and ice: 16 of 5 years (CO2 x1, x1.65, x2, x4; SST +1, +2, +4 K; +4 K with x4; 2 seeds) and 16 of 30 days with 6-hourly output (x1, x2, x4, +4 K; 4 seeds).
About 2 node-hours on idle nodes. T_0 to T_7 and STW_0 to STW_7 are the 8 layers, 0 at the top.

Check before reading: annual global T2m and net TOA of years 1-5 equal the stored runs with the same seed.

Reading rules:
1. CO2 at fixed SST, years 2-5: physics says the upper layers (T_0) cool and the troposphere warms little over a fixed ocean. Report dT per layer over ocean and land at x2 and x4. If the lower layers over the ocean warm by more than
   half of the land warming, the network moves heat that the fixed ocean should hold back.
2. The signs of shortwave and longwave flip only at x4 (coupled +13.0 longwave, -10.2 shortwave). If total water in layers 1-4 rises much more than in proportion to CO2 from x2 to x4, cloud or water vapour is the likely carrier. We have no
   separate cloud variable, so this stays a hint.
3. SST +4 K: compare dT per layer with a moist-adiabatic profile only in sign: upper troposphere should warm more than the surface layer in the tropics. If it warms less, the weak air warming (3.2 K) starts in the free troposphere.
4. Timing: the day on which 50% and 90% of the years 2-5 change in T2m over ocean, net TOA and T per layer is reached. Mostly within 5 days: a post-training loss on short rollouts sees the error. Mostly after 30 days: it does not.
5. E3SMv3 has no matching run with these fields here, so no size of an error is claimed from this set, only structure and timing.

## Results (12-19 02:53, eval/results/vert.{md,json}); check passed, months 1-60 equal the stored runs exactly

1. CO2 at fixed SST: the top layer cools (-5 K at x2, -15 K at x4), the right sign. At x2 the lowest layer warms by 0.62 K over ocean and 1.61 K over land (38%), below the half of the rule.
   At x4 2.87 against 5.52 K (52%), just above it. Air at 2 m: 34% and 35%.
2. Total water in layers 1-4 rises by 37, 17, 12, 9% at x2 and by 152, 61, 57, 32% at x4: 3.5 to 4.7 times as much for twice the forcing. Cloud or water vapour is therefore the likely carrier of the
   wrong shortwave and longwave signs at x4 (a hint, there is no separate cloud variable). In the atmosphere alone the global shortwave change is +1.15 at x2 and -0.65 W m-2 at x4.
   At x4 the tropical warming alternates between layers (3.94, 1.60, 0.39, 2.48, 1.41, 2.86 K for layers 2-7), which no physical adjustment gives.
3. SST +4 K: the tropical upper troposphere warms by 7.15 K (layer 2) against 3.47 K in the lowest layer and 3.18 K at 2 m, the right sign and nearly proportional from +1 to +4 K.
   The weak air warming does not start in the free troposphere; it is in the lowest layers, which follow the SST by only 0.8 K per K.
4. Timing: at x2 and x4 net TOA and air over the ocean reach 90% of their change within 3 to 6 days, land takes more than 30 days. After +4 K of SST, air over the ocean takes 23 days and net TOA more than 30.
   So a loss on short rollouts (5 to 10 days) sees the direct CO2 errors. The SST response needs 20 to 30 days or fixed-SST means as targets.

For the repair plan: train the CO2 targets on short rollouts, the SST damping on monthly or longer means, and check the layer profile at x4 for alternating signs.
