# Lead Optimization Final-Model Hit SMILES

`lead_optimization_hits.csv` contains the generated lead-optimization hit SMILES for the final model comparisons only. It intentionally excludes hyperparameter sweep files such as `admet_controlled_l*`, `admet_controlled_t*`, `controlled_t*`, and non-final synth variants.

Included model groups:

- `base_viable_reference`: base model hits from `{target}_id{idx}_base_hits.csv`
- `viable_controlled`: final viable/ADMET model hits from `{target}_id{idx}_controlled_hits.csv`
- `base_tractable_reference`: base model hits for the tractable comparison from `{target}_id{idx}_synth_base_hits.csv`; legacy files named `{target}_id{idx}synth_base_hits.csv` are included when that is the available filename
- `tractable_controlled`: final tractable/AiZynth model hits from `{target}_id{idx}_synth_controlled_t025_15_hits.csv`

Column notes:

- `target` and `start_mol_idx` map each generated SMILES to the lead optimization target and initial ligand used by `scripts/exps/lead/run.py`.
- `active_csv_row` and `active_smiles` identify the starting ligand in `scripts/exps/lead/docking/actives.csv`.
- `source_file` and `source_row` identify the exact analysis hit row used to build the consolidated table.
- `dock_score` is column `x` from the source hit file.
- `secondary_score` is column `y`; use `secondary_score_name` to distinguish ADMET from AIZynth/source-analysis scores.

Rows: 7360 generated hit SMILES
Source files with nonzero hit rows: 93

## Rows By Model Group

| Model group | Rows |
| --- | ---: |
| `base_viable_reference` | 1908 |
| `viable_controlled` | 1370 |
| `base_tractable_reference` | 1871 |
| `tractable_controlled` | 2211 |

## Target And Initial Ligand Coverage

| Target | start_mol_idx | actives.csv row | base viable rows | viable rows | base tractable rows | tractable rows | active SMILES |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `parp1` | 0 | 2 | 159 | 84 | 159 | 129 | `CN(C)Cc3ccc2c(CNC(=O)c1cccn12)c3` |
| `parp1` | 1 | 3 | 25 | 51 | 25 | 66 | `COc1[nH]c3cccc2C(=O)NCCc1c23` |
| `parp1` | 2 | 4 | 155 | 93 | 155 | 179 | `O/N=C/c1cn3CCNC(=O)c2cccc1c23` |
| `fa7` | 0 | 5 | 88 | 173 | 88 | 153 | `CC(C)CCN(Cc2ccc1ccc(C(N)=N)cc1c2)C(=O)c3cccc4ccccc34` |
| `fa7` | 1 | 6 | 17 | 40 | 17 | 3 | `N[C@H](Cc1ccccc1)C(=O)N2CCC[C@H]2C(=O)N[C@H](CCl)CCCN=C(N)N` |
| `fa7` | 2 | 7 | 5 | 10 | 5 | 2 | `CC(C)Nc3ccc(c1cc(N)cc(C(O)=O)c1)n(CC(=O)NCc2ccc(C(N)=N)cc2)c3=O` |
| `5ht1b` | 0 | 8 | 147 | 140 | 147 | 263 | `Cc1nc(-c2ccc(-c3ccc(C(=O)N4CCc5cc6c(cc54)[C@]4(CC[N@H+](C)CC4)CO6)cc3)c(C)c2)no1` |
| `5ht1b` | 1 | 9 | 24 | 107 | 24 | 23 | `FC(F)(F)c1cccc(N2CC[NH2+]CC2)c1` |
| `5ht1b` | 2 | 10 | 1 | 11 | 1 | 1 | `C1=CC2=NC=C(CCCN3CC[NH+](CCc4ccccc4)CC3)[C@H]2C=C1n1cnnc1` |
| `braf` | 0 | 11 | 86 | 0 | 86 | 116 | `CCN(CC)CCNC(=O)c3cnn4c(c2cccc(NC(=O)Nc1ccc(Cl)c(C(F)(F)F)c1)c2)ccnc34` |
| `braf` | 1 | 12 | 189 | 3 | 189 | 214 | `FC(F)(F)c4cc(NC(=O)Nc3ccc(Oc2ccnc(C(=O)NCCN1CCOCC1)c2)cc3)ccc4Cl` |
| `braf` | 2 | 13 | 116 | 0 | 116 | 90 | `FC(F)(F)c4cc(NC(=O)Nc3ccc(Oc2ccnc(C(=O)Nc1cccnc1)c2)cc3)ccc4Cl` |
| `jak2` | 0 | 14 | 0 | 3 | 0 | 0 | `OCCCCc2nc1ccccc1c4ncnc3[nH]cc2c34` |
| `jak2` | 1 | 15 | 0 | 0 | 0 | 0 | `COC(=O)CC2Nc1ccccc1c3ccnc4[nH]cc2c34` |
| `jak2` | 2 | 16 | 5 | 2 | 5 | 1 | `Oc5ccc(C2NC(=O)c1ccccc1c3ccnc4[nH]cc2c34)c(F)c5` |
| `hsp90` | 0 | 17 | 28 | 27 | 0 | 0 | `c1c2OCCOc2ccc1C1=C(C)N=N[C@@H]1c1cc(CC)c(O)cc1O` |
| `mdm2` | 0 | 18 | 0 | 0 | 0 | 0 | `CC(C)(C)NC(=O)[C@@H](C1=C2C=CC(Cl)=CC2N=C1C(=O)O)N(C=O)[C@H2]c1ccc(OCc2ccc(Cl)cc2)cc1` |
| `renin` | 0 | 19 | 0 | 0 | 0 | 0 | `c1ccc(cc1)C[C@@H](C(=O)N[C@H](C(=O)N[C@H](CC1CCCCC1)[C@H]([C@H](CC(C)C)O)O)Cc1csc(N)n1)NS(=O)(=O)N1CCOCC1` |
| `bromo` | 0 | 20 | 0 | 0 | 0 | 0 | `Cc1nnc2[C@H](CC(=O)OC(C)(C)C)N=C(c3ccc(Cl)cc3)c3c(C)c(C)sc3-n12` |
| `cyclo` | 0 | 21 | 9 | 6 | 0 | 0 | `CSc1ccccc1[C@@H]1N(CCC1)C(=O)CNC(=O)NCc1cc2[C@H]3C[C@H]([C@@H](CO3)O)Nc2cc1` |
| `il1beta` | 0 | 22 | 0 | 0 | 0 | 0 | `Cc1ccc2c(c1)NC(=O)[C@@]2([C@@H]1C=NN=C1)c1cc(ccc1O)c1ccc(cc1C(=O)O)C(=O)O` |
| `baz2b` | 0 | 23 | 209 | 232 | 209 | 237 | `CNC(=O)c1ccccc1OC1CCOCC1` |
| `baz2a` | 0 | 24 | 48 | 4 | 48 | 73 | `Fc1ccc(cc1)CNS(=O)(=O)c1cc2c(cc1C)n(c(=O)n2C)C` |
| `crebbp` | 0 | 25 | 109 | 5 | 109 | 151 | `CCOc1ccc(cc1NC(=O)c1cccc(c1)C(=O)O)C(=O)C` |
| `thrombin` | 0 | 26 | 12 | 46 | 12 | 22 | `NC(=NCCC[C@@H](C(=O)N1CC[C@H](C[C@@H]1C(=O)O)C)NS(=O)(=O)c1cccc2c1NC[C@H](C2)C)N` |
| `baz2a` | 1 | 27 | 26 | 0 | 26 | 27 | `N#Cc1ccc(cc1)c1n(cnc1c1cnn(c1)C)CCc1cnn(c1)C` |
| `baz2b` | 1 | 28 | 228 | 186 | 228 | 179 | `Fc1ccc(cc1)C(=O)NCCCNC(=O)C1=CCC(=O)N(C1)C` |
| `baz2a` | 2 | 29 | 117 | 124 | 117 | 203 | `NCCNC(=O)c1ccc(=O)n(c1)C` |
| `baz2b` | 2 | 30 | 40 | 22 | 40 | 56 | `C[C@@H](c1cnc2c(c1)scc2)Nc1cccnc1C` |
| `crebbp` | 1 | 31 | 8 | 0 | 8 | 1 | `CCOc1ccc(cc1NC(=O)c1cc(NC(=O)C)cc(c1)NC(=O)c1ccco1)C(=O)C` |
| `crebbp` | 2 | 32 | 57 | 1 | 57 | 22 | `COC(=O)c1cccc(c1)C(=O)NC1=NCN=C2C1=NC=N2` |

Note: final tractable/AiZynth files are present for the 25 target/start-ligand pairs used by `lead_synth_base_vs_controlled_*`; they are not present for `hsp90`, `mdm2`, `renin`, `bromo`, `cyclo`, or `il1beta` in the local analysis outputs.

## Source Files

- `scripts/exps/lead/analysis/5ht1b_id0_base_hits.csv`
- `scripts/exps/lead/analysis/5ht1b_id0_controlled_hits.csv`
- `scripts/exps/lead/analysis/5ht1b_id0_synth_base_hits.csv`
- `scripts/exps/lead/analysis/5ht1b_id0_synth_controlled_t025_15_hits.csv`
- `scripts/exps/lead/analysis/5ht1b_id1_base_hits.csv`
- `scripts/exps/lead/analysis/5ht1b_id1_controlled_hits.csv`
- `scripts/exps/lead/analysis/5ht1b_id1_synth_base_hits.csv`
- `scripts/exps/lead/analysis/5ht1b_id1_synth_controlled_t025_15_hits.csv`
- `scripts/exps/lead/analysis/5ht1b_id2_base_hits.csv`
- `scripts/exps/lead/analysis/5ht1b_id2_controlled_hits.csv`
- `scripts/exps/lead/analysis/5ht1b_id2_synth_base_hits.csv`
- `scripts/exps/lead/analysis/5ht1b_id2_synth_controlled_t025_15_hits.csv`
- `scripts/exps/lead/analysis/baz2a_id0_base_hits.csv`
- `scripts/exps/lead/analysis/baz2a_id0_controlled_hits.csv`
- `scripts/exps/lead/analysis/baz2a_id0_synth_base_hits.csv`
- `scripts/exps/lead/analysis/baz2a_id0_synth_controlled_t025_15_hits.csv`
- `scripts/exps/lead/analysis/baz2a_id1_base_hits.csv`
- `scripts/exps/lead/analysis/baz2a_id1_synth_base_hits.csv`
- `scripts/exps/lead/analysis/baz2a_id1_synth_controlled_t025_15_hits.csv`
- `scripts/exps/lead/analysis/baz2a_id2_base_hits.csv`
- `scripts/exps/lead/analysis/baz2a_id2_controlled_hits.csv`
- `scripts/exps/lead/analysis/baz2a_id2_synth_base_hits.csv`
- `scripts/exps/lead/analysis/baz2a_id2_synth_controlled_t025_15_hits.csv`
- `scripts/exps/lead/analysis/baz2b_id0_base_hits.csv`
- `scripts/exps/lead/analysis/baz2b_id0_controlled_hits.csv`
- `scripts/exps/lead/analysis/baz2b_id0_synth_base_hits.csv`
- `scripts/exps/lead/analysis/baz2b_id0_synth_controlled_t025_15_hits.csv`
- `scripts/exps/lead/analysis/baz2b_id1_base_hits.csv`
- `scripts/exps/lead/analysis/baz2b_id1_controlled_hits.csv`
- `scripts/exps/lead/analysis/baz2b_id1_synth_base_hits.csv`
- `scripts/exps/lead/analysis/baz2b_id1_synth_controlled_t025_15_hits.csv`
- `scripts/exps/lead/analysis/baz2b_id2_base_hits.csv`
- `scripts/exps/lead/analysis/baz2b_id2_controlled_hits.csv`
- `scripts/exps/lead/analysis/baz2b_id2_synth_base_hits.csv`
- `scripts/exps/lead/analysis/baz2b_id2_synth_controlled_t025_15_hits.csv`
- `scripts/exps/lead/analysis/braf_id0_base_hits.csv`
- `scripts/exps/lead/analysis/braf_id0_synth_base_hits.csv`
- `scripts/exps/lead/analysis/braf_id0_synth_controlled_t025_15_hits.csv`
- `scripts/exps/lead/analysis/braf_id1_base_hits.csv`
- `scripts/exps/lead/analysis/braf_id1_controlled_hits.csv`
- `scripts/exps/lead/analysis/braf_id1_synth_base_hits.csv`
- `scripts/exps/lead/analysis/braf_id1_synth_controlled_t025_15_hits.csv`
- `scripts/exps/lead/analysis/braf_id2_base_hits.csv`
- `scripts/exps/lead/analysis/braf_id2_synth_base_hits.csv`
- `scripts/exps/lead/analysis/braf_id2_synth_controlled_t025_15_hits.csv`
- `scripts/exps/lead/analysis/crebbp_id0_base_hits.csv`
- `scripts/exps/lead/analysis/crebbp_id0_controlled_hits.csv`
- `scripts/exps/lead/analysis/crebbp_id0_synth_base_hits.csv`
- `scripts/exps/lead/analysis/crebbp_id0_synth_controlled_t025_15_hits.csv`
- `scripts/exps/lead/analysis/crebbp_id1_base_hits.csv`
- `scripts/exps/lead/analysis/crebbp_id1_synth_base_hits.csv`
- `scripts/exps/lead/analysis/crebbp_id1_synth_controlled_t025_15_hits.csv`
- `scripts/exps/lead/analysis/crebbp_id2_base_hits.csv`
- `scripts/exps/lead/analysis/crebbp_id2_controlled_hits.csv`
- `scripts/exps/lead/analysis/crebbp_id2_synth_base_hits.csv`
- `scripts/exps/lead/analysis/crebbp_id2_synth_controlled_t025_15_hits.csv`
- `scripts/exps/lead/analysis/cyclo_id0_base_hits.csv`
- `scripts/exps/lead/analysis/cyclo_id0_controlled_hits.csv`
- `scripts/exps/lead/analysis/fa7_id0_base_hits.csv`
- `scripts/exps/lead/analysis/fa7_id0_controlled_hits.csv`
- `scripts/exps/lead/analysis/fa7_id0_synth_base_hits.csv`
- `scripts/exps/lead/analysis/fa7_id0_synth_controlled_t025_15_hits.csv`
- `scripts/exps/lead/analysis/fa7_id1_base_hits.csv`
- `scripts/exps/lead/analysis/fa7_id1_controlled_hits.csv`
- `scripts/exps/lead/analysis/fa7_id1_synth_base_hits.csv`
- `scripts/exps/lead/analysis/fa7_id1_synth_controlled_t025_15_hits.csv`
- `scripts/exps/lead/analysis/fa7_id2_base_hits.csv`
- `scripts/exps/lead/analysis/fa7_id2_controlled_hits.csv`
- `scripts/exps/lead/analysis/fa7_id2_synth_base_hits.csv`
- `scripts/exps/lead/analysis/fa7_id2_synth_controlled_t025_15_hits.csv`
- `scripts/exps/lead/analysis/hsp90_id0_base_hits.csv`
- `scripts/exps/lead/analysis/hsp90_id0_controlled_hits.csv`
- `scripts/exps/lead/analysis/jak2_id0_controlled_hits.csv`
- `scripts/exps/lead/analysis/jak2_id2_base_hits.csv`
- `scripts/exps/lead/analysis/jak2_id2_controlled_hits.csv`
- `scripts/exps/lead/analysis/jak2_id2_synth_base_hits.csv`
- `scripts/exps/lead/analysis/jak2_id2_synth_controlled_t025_15_hits.csv`
- `scripts/exps/lead/analysis/parp1_id0_base_hits.csv`
- `scripts/exps/lead/analysis/parp1_id0_controlled_hits.csv`
- `scripts/exps/lead/analysis/parp1_id0_synth_base_hits.csv`
- `scripts/exps/lead/analysis/parp1_id0_synth_controlled_t025_15_hits.csv`
- `scripts/exps/lead/analysis/parp1_id1_base_hits.csv`
- `scripts/exps/lead/analysis/parp1_id1_controlled_hits.csv`
- `scripts/exps/lead/analysis/parp1_id1_synth_base_hits.csv`
- `scripts/exps/lead/analysis/parp1_id1_synth_controlled_t025_15_hits.csv`
- `scripts/exps/lead/analysis/parp1_id2_base_hits.csv`
- `scripts/exps/lead/analysis/parp1_id2_controlled_hits.csv`
- `scripts/exps/lead/analysis/parp1_id2_synth_base_hits.csv`
- `scripts/exps/lead/analysis/parp1_id2_synth_controlled_t025_15_hits.csv`
- `scripts/exps/lead/analysis/thrombin_id0_base_hits.csv`
- `scripts/exps/lead/analysis/thrombin_id0_controlled_hits.csv`
- `scripts/exps/lead/analysis/thrombin_id0_synth_base_hits.csv`
- `scripts/exps/lead/analysis/thrombin_id0_synth_controlled_t025_15_hits.csv`

Completeness check: all 31 `actives.csv` target/start-ligand pairs were checked for final base and viable-controlled source files. Some source files contain zero hit rows, so those target/start-ligand pairs are documented in the coverage table but do not add rows to `lead_optimization_hits.csv`. The 25 pairs with final tractable source files were checked for both base-tractable and tractable-controlled rows.
