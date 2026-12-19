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
