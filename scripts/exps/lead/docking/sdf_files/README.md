# Lead Initial Ligand SDF Manifest

This directory contains the initial-ligand SDF files for the lead optimization targets listed in the repository README. Filenames follow the runner convention:

```text
{target}_{start_mol_idx}.sdf
```

`start_mol_idx` is the zero-based row index within each target subset of `scripts/exps/lead/docking/actives.csv`. The SMILES, docking score (`DS`), QED, SA, and optional `TOTAL` fields remain in `actives.csv`; this file maps those rows to the corresponding 3D SDF inputs.

| Target | start_mol_idx | SDF | actives.csv row | DS | QED | SA | TOTAL | Notes |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `parp1` | 0 | `parp1_0.sdf` | 2 | 7.3 | 0.887904 | 0.821199 | 0.266138 | Original lead benchmark target. |
| `parp1` | 1 | `parp1_1.sdf` | 3 | 7.8 | 0.757893 | 0.806268 | 0.238315 | Original lead benchmark target. |
| `parp1` | 2 | `parp1_2.sdf` | 4 | 8.2 | 0.437997 | 0.787381 | 0.141397 | Original lead benchmark target. |
| `fa7` | 0 | `fa7_0.sdf` | 5 | 6.4 | 0.284101 | 0.856974 | 0.077910 | Original lead benchmark target. |
| `fa7` | 1 | `fa7_1.sdf` | 6 | 6.7 | 0.185947 | 0.734454 | 0.045751 | Original lead benchmark target. |
| `fa7` | 2 | `fa7_2.sdf` | 7 | 8.5 | 0.155731 | 0.815895 | 0.054000 | Original lead benchmark target. |
| `5ht1b` | 0 | `5ht1b_0.sdf` | 8 | 4.5 | 0.438407 | 0.674521 | 0.066536 | Original lead benchmark target. |
| `5ht1b` | 1 | `5ht1b_1.sdf` | 9 | 7.6 | 0.766586 | 0.745887 | 0.217279 | Original lead benchmark target. |
| `5ht1b` | 2 | `5ht1b_2.sdf` | 10 | 9.8 | 0.716197 | 0.590311 | 0.207162 | Original lead benchmark target. |
| `braf` | 0 | `braf_0.sdf` | 11 | 9.3 | 0.235316 | 0.812044 | 0.088855 | Original lead benchmark target. |
| `braf` | 1 | `braf_1.sdf` | 12 | 9.4 | 0.345647 | 0.833981 | 0.135484 | Original lead benchmark target. |
| `braf` | 2 | `braf_2.sdf` | 13 | 9.8 | 0.254537 | 0.846402 | 0.105566 | Original lead benchmark target. |
| `jak2` | 0 | `jak2_0.sdf` | 14 | 7.7 | 0.724980 | 0.790099 | 0.220530 | Original lead benchmark target. |
| `jak2` | 1 | `jak2_1.sdf` | 15 | 8.0 | 0.711670 | 0.767782 | 0.218563 | Original lead benchmark target. |
| `jak2` | 2 | `jak2_2.sdf` | 16 | 8.6 | 0.482175 | 0.766927 | 0.159011 | Original lead benchmark target. |
| `hsp90` | 0 | `hsp90_0.sdf` | 17 | 7.9 | 0.859026 | 3.411623 |  | Expanded README target; prepared from the CT5-bound structure with bond orders assigned from the `actives.csv` SMILES. |
| `mdm2` | 0 | `mdm2_0.sdf` | 18 | 9.5 | 0.381224 | 4.011901 |  | Expanded README target; prepared from the Y30-bound structure with bond orders assigned from the `actives.csv` SMILES. |
| `renin` | 0 | `renin_0.sdf` | 19 | 9.8 | 0.141932 | 4.276391 |  | Expanded README target; curated during receptor preparation. |
| `bromo` | 0 | `bromo_0.sdf` | 20 | 8.3 | 0.485544 | 3.333060 |  | Expanded README target; extracted from the JQ1 residue in `../proteins/bromo_jq1.pdb` with bond orders assigned from the `actives.csv` SMILES. |
| `cyclo` | 0 | `cyclo_0.sdf` | 21 | 8.2 | 0.458344 | 4.751052 |  | Expanded README target; extracted from the JV2 residue in `../proteins/cyclo_jv2.pdb` with bond orders assigned from the `actives.csv` SMILES. |
| `il1beta` | 0 | `il1beta_0.sdf` | 22 | 9.1 | 0.447816 | 3.683796 |  | Expanded README target; extracted from the T9C residue in `../proteins/il1beta_t9c.pdb` with bond orders assigned from the `actives.csv` SMILES. |
| `baz2b` | 0 | `baz2b_0.sdf` | 23 | 6.3 | 0.865358 | 1.994126 |  | Expanded README target; curated during receptor preparation. |
| `baz2a` | 0 | `baz2a_0.sdf` | 24 | 7.6 | 0.768242 | 2.223389 |  | Expanded README target; curated during receptor preparation. |
| `crebbp` | 0 | `crebbp_0.sdf` | 25 | 7.6 | 0.794594 | 1.748011 |  | Expanded README target; curated during receptor preparation. |
| `thrombin` | 0 | `thrombin_0.sdf` | 26 | 7.2 | 0.183565 | 4.015757 |  | Expanded README target; curated during receptor preparation. |
| `baz2a` | 1 | `baz2a_1.sdf` | 27 | 7.8 | 0.550196 | 2.677560 |  | Expanded README target; curated during receptor preparation. |
| `baz2b` | 1 | `baz2b_1.sdf` | 28 | 6.5 | 0.757777 | 2.442547 |  | Expanded README target; curated during receptor preparation. |
| `baz2a` | 2 | `baz2a_2.sdf` | 29 | 6.5 | 0.654072 | 2.108489 |  | Expanded README target; normalized into this directory from `../baz2a_2.sdf`. |
| `baz2b` | 2 | `baz2b_2.sdf` | 30 | 6.8 | 0.775025 | 2.882412 |  | Expanded README target; curated during receptor preparation. |
| `crebbp` | 1 | `crebbp_1.sdf` | 31 | 9.3 | 0.439118 | 2.203398 |  | Expanded README target; curated during receptor preparation. |
| `crebbp` | 2 | `crebbp_2.sdf` | 32 | 8.2 | 0.801180 | 3.052055 |  | Expanded README target; curated during receptor preparation. |

Completeness check: this directory has one SDF for every target/start-molecule row in `actives.csv` and for every target listed under "Docking Targets" in the repository README.
