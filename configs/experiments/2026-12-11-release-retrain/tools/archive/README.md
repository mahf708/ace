# Data and figure sources: SamudrACE emulator of E3SMv3 (Part 4 overview)

DRAFT, not yet published. Authors, license and DOI are to be completed (see `zenodo-draft.json`).

This archive holds the series, hindcast results, evaluation statistics and plotting code behind the figures and
numbers of the paper. Raw model output is not included because of its size. Model weights, forcing, initial
conditions and inference configurations are at https://huggingface.co/mahf708/e3smv3-lr-hist-samudrace (tag `rc3`);
they run with https://github.com/E3SM-Project/ace at commit `190f4ab3f`.

## Contents

| Path | Contents |
| --- | --- |
| `data/samudrace_ensemble_1950-2063.nc` | 25 emulator realizations from one 1950 state, monthly |
| `data/samudrace_long_1940-2064.nc` | 8 emulator realizations from 1940, monthly |
| `data/e3smv3_member0101.nc` | E3SMv3 member 0101 (in-sample) on the emulator grid, monthly |
| `data/e3smv3_members.nc` | E3SMv3 members 0201 (in-sample) and 0051c, 0151c, 0251c, 0301c (out-of-sample), monthly |
| `data/e3smv3_large_ensemble.nc` | 25-member E3SMv3 large ensemble, annual and monthly, 1940-2024 |
| `data/hindcast_fields.nc` | 78 starts x 24 months x 10 members: Nino3.4 and global indices; ensemble-mean fields on a 2-degree grid |
| `data/hindcast_indices.nc` | the same hindcasts: sea ice, upper-ocean temperature, SST indices |
| `data/hindcast_skill*.nc` | skill scores of the hindcasts (`init_set = max` uses every available start, as in the paper) |
| `evidence/` | statistics behind the figures and quoted numbers (JSON, TSV, CSV, NPZ) |
| `figures/` | the figures of the paper |
| `scripts/make_overview_figures.py` | redraws the figures from `evidence/` |
| `analysis_code/` | the scripts that made the statistics, for reference; their paths refer to the original system |
| `MANIFEST.tsv` | size and SHA-256 of every file |

## Redraw the figures

Python 3 with numpy and matplotlib, from the top folder: `python scripts/make_overview_figures.py`.
This overwrites the files in `figures/`. Supporting Figure S2 (extremes) is included as an image only;
`evidence/extremes_summary.txt` holds an earlier version of its statistics, in which the December-February
year-to-year variability was computed with a different December (the figure has the corrected values).

## Conventions

- Temperatures are absolute (K), not anomalies. Precipitation is in mm per day.
- A first or last month can be incomplete, because emulator runs start on 6 January. Use 1951-2063 (or 1941-2063)
  for whole years if this matters.
- `region` and `surface` give latitude bands and all, land or ocean surface. `box` applies to the ocean layers.
- Sea-ice area in the emulator and member files covers the cells of the ocean emulator. The large-ensemble file
  counts all sea cells of the atmosphere grid, so the two are not directly comparable.
- Ocean heat content: `temp_area` x 1026 kg m-3 x 3996 J kg-1 K-1 x layer thickness, summed over layers.
- Member 0201 ends in early 2056.
- Hindcast values are as the model made them, with no correction for drift or mean bias. Remove the mean over starts for
  each start month and lead before comparing with observations.
- In the hindcasts, lead 1 is the start month. The May 2011 start has seven members.
