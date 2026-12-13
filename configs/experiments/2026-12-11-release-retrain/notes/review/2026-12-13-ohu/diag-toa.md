# Quick diagnostic: where does the excess heat enter? (12-13 ~15:00, notes/review/2026-12-13-ohu/fluxdiag.py)

Tier-2 ensembles, atmosphere annual global means (eval/runs/ens-<SYS>-<start>-m*/atmosphere/annual_diagnostics.nc),
emulator minus E3SM, ensemble mean over members and the 40 years (2040 start: years with E3SM data).

| system | start | dTS y1-10 | dTS last10 | dN_TOA (W m-2) | dOLR | dFSUTOA |
|---|---|---|---|---|---|---|
| rc3 | 1950 | +0.02 | +0.08 | +0.04 | +0.11 | -0.15 |
| rc3 | 1990 | +0.01 | -0.09 | +0.13 | +0.00 | -0.13 |
| rc3 | 2040 | -0.03 | -0.09 | +0.48 | -1.06 | +0.58 |
| rc3 | 0201 | -0.09 | +0.05 | +0.15 | -0.01 | -0.15 |
| a3e6-orc3 | 1950 | +0.07 | +0.14 | -0.08 | +0.52 | -0.43 |
| a3e6-orc3 | 1990 | +0.11 | +0.00 | -0.02 | +0.54 | -0.53 |
| a3e6-orc3 | 2040 | +0.06 | +0.00 | +0.21 | -0.50 | +0.29 |
| a3e6-orc3 | 0201 | +0.00 | +0.12 | -0.02 | +0.52 | -0.50 |
| a3e6-o1e50 | 1950 | +0.05 | +0.18 | -0.02 | +0.49 | -0.47 |
| a3e6-o1e50 | 1990 | +0.07 | -0.04 | +0.16 | +0.40 | -0.56 |
| a3e6-o1e50 | 2040 | +0.03 | +0.00 | +0.36 | -0.55 | +0.19 |
| a3e6-o1e50 | 0201 | +0.04 | +0.03 | +0.04 | +0.56 | -0.59 |

Global surface net (FSNS+FLDS-FLUS-LHFLX-SHFLX) excess tracks dN_TOA within ~0.02 W m-2 in every row, so the
atmosphere passes the TOA excess to the surface and the OHC corrector passes it into the ocean: the excess OHU
enters at the TOA. 1990 start: dN +0.13 / -0.02 / +0.16 vs OHU (W m-2 ocean) 0.59 / 0.54 / 0.74 (E3SM 0.49), consistent
in sign and roughly in size (1/0.7 ocean area factor).
The largest excess is the 2040 start (SSP forcing, out of the training range), with OLR too low by 0.5-1.1 W m-2 at
nearly unbiased TS. The a3e6 atmosphere has compensating mean biases (OLR +0.5, reflected SW -0.5).
Caveats: global means only; a TS bias pattern (e.g. cold SO, warm tropics) can change N at zero global dTS.
