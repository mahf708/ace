# Mini-S2D rc3 (2026-12-12 21:58)

12 May starts 1982-2015 every 3 yr, 3 members (IC samples 0-2), 12 months (eval/s2d/make_mini.py)

May Nino3.4 ACC vs HadISST (n=12, members 3): L1-3 0.947, L4-9 0.8872 (cv 0.8872); spread/skill median L3-12 1.617 (about members' own climatology 1.0677), L4-9 1.6142; member offsets L4-9 [-0.4619, 0.7848, -0.3229] K

Full set on the same 12 starts: members 0-2 L4-9 0.8787 / all 10 0.899; all 36 May starts (L4-9, leads 1-12) 0.7312; full-pipeline headline 0.7291; spread/skill members 0-2 1.0697 (own clim 0.9249), all 10 1.0435 (own clim 0.8025)
Mini minus full (members 0-2), L4-9: {'diff': 0.0085, 'lo95': -0.026, 'hi95': 0.0527, 'lower90': -0.0153, 'p_diff_ge_m0.02': 0.944, 'boot_sd': 0.0216, 'n_starts': 12, 'n_boot': 1000}

Cost: 2.3233 GPU-h (697.0 s per start); footprint per start 231.3384 MB before the janitor, 10.1924 MB at scoring; kept 18136 bytes.
