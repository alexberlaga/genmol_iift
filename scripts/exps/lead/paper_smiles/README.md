# Lead Optimization Final-Model Hit SMILES

`lead_optimization_hits.csv` is a self-contained upload table of generated lead-optimization hit SMILES. It does not rely on local analysis files or row references.

Included final model groups:

- `base_viable_reference`: base model hits for the viable comparison
- `viable_controlled`: final viable/ADMET controlled model hits
- `base_tractable_reference`: base model hits for the tractable comparison
- `tractable_controlled`: final tractable/AiZynth controlled model hits

Excluded: hyperparameter sweeps and intermediate variants such as `admet_controlled_l*`, `admet_controlled_t*`, `controlled_t*`, and non-final synth settings.

CSV columns:

- `target`: lead optimization target/oracle
- `start_mol_idx`: zero-based initial ligand index for that target
- `initial_ligand_smiles`: starting ligand SMILES
- `model_group`: one of the four final groups listed above
- `model`: `base`, `viable`, or `tractable`
- `objective`: `viable` or `tractable`
- `experiment`: final experiment label
- `smiles`: generated hit SMILES
- `dock_score`: lead target docking score from the hit table
- `secondary_score`: ADMET or AIZynth-related score, depending on `secondary_score_name`
- `secondary_score_name`: score interpretation

Rows: 7360 generated hit SMILES

## Rows By Model Group

| Model group | Rows |
| --- | ---: |
| `base_viable_reference` | 1908 |
| `viable_controlled` | 1370 |
| `base_tractable_reference` | 1871 |
| `tractable_controlled` | 2211 |

## Target And Initial Ligand Coverage

| Target | start_mol_idx | base viable rows | viable rows | base tractable rows | tractable rows | initial ligand SMILES |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `parp1` | 0 | 159 | 84 | 159 | 129 | `CN(C)Cc3ccc2c(CNC(=O)c1cccn12)c3` |
| `parp1` | 1 | 25 | 51 | 25 | 66 | `COc1[nH]c3cccc2C(=O)NCCc1c23` |
| `parp1` | 2 | 155 | 93 | 155 | 179 | `O/N=C/c1cn3CCNC(=O)c2cccc1c23` |
| `fa7` | 0 | 88 | 173 | 88 | 153 | `CC(C)CCN(Cc2ccc1ccc(C(N)=N)cc1c2)C(=O)c3cccc4ccccc34` |
| `fa7` | 1 | 17 | 40 | 17 | 3 | `N[C@H](Cc1ccccc1)C(=O)N2CCC[C@H]2C(=O)N[C@H](CCl)CCCN=C(N)N` |
| `fa7` | 2 | 5 | 10 | 5 | 2 | `CC(C)Nc3ccc(c1cc(N)cc(C(O)=O)c1)n(CC(=O)NCc2ccc(C(N)=N)cc2)c3=O` |
| `5ht1b` | 0 | 147 | 140 | 147 | 263 | `Cc1nc(-c2ccc(-c3ccc(C(=O)N4CCc5cc6c(cc54)[C@]4(CC[N@H+](C)CC4)CO6)cc3)c(C)c2)no1` |
| `5ht1b` | 1 | 24 | 107 | 24 | 23 | `FC(F)(F)c1cccc(N2CC[NH2+]CC2)c1` |
| `5ht1b` | 2 | 1 | 11 | 1 | 1 | `C1=CC2=NC=C(CCCN3CC[NH+](CCc4ccccc4)CC3)[C@H]2C=C1n1cnnc1` |
| `braf` | 0 | 86 | 0 | 86 | 116 | `CCN(CC)CCNC(=O)c3cnn4c(c2cccc(NC(=O)Nc1ccc(Cl)c(C(F)(F)F)c1)c2)ccnc34` |
| `braf` | 1 | 189 | 3 | 189 | 214 | `FC(F)(F)c4cc(NC(=O)Nc3ccc(Oc2ccnc(C(=O)NCCN1CCOCC1)c2)cc3)ccc4Cl` |
| `braf` | 2 | 116 | 0 | 116 | 90 | `FC(F)(F)c4cc(NC(=O)Nc3ccc(Oc2ccnc(C(=O)Nc1cccnc1)c2)cc3)ccc4Cl` |
| `jak2` | 0 | 0 | 3 | 0 | 0 | `OCCCCc2nc1ccccc1c4ncnc3[nH]cc2c34` |
| `jak2` | 1 | 0 | 0 | 0 | 0 | `COC(=O)CC2Nc1ccccc1c3ccnc4[nH]cc2c34` |
| `jak2` | 2 | 5 | 2 | 5 | 1 | `Oc5ccc(C2NC(=O)c1ccccc1c3ccnc4[nH]cc2c34)c(F)c5` |
| `hsp90` | 0 | 28 | 27 | 0 | 0 | `c1c2OCCOc2ccc1C1=C(C)N=N[C@@H]1c1cc(CC)c(O)cc1O` |
| `mdm2` | 0 | 0 | 0 | 0 | 0 | `CC(C)(C)NC(=O)[C@@H](C1=C2C=CC(Cl)=CC2N=C1C(=O)O)N(C=O)[C@H2]c1ccc(OCc2ccc(Cl)cc2)cc1` |
| `renin` | 0 | 0 | 0 | 0 | 0 | `c1ccc(cc1)C[C@@H](C(=O)N[C@H](C(=O)N[C@H](CC1CCCCC1)[C@H]([C@H](CC(C)C)O)O)Cc1csc(N)n1)NS(=O)(=O)N1CCOCC1` |
| `bromo` | 0 | 0 | 0 | 0 | 0 | `Cc1nnc2[C@H](CC(=O)OC(C)(C)C)N=C(c3ccc(Cl)cc3)c3c(C)c(C)sc3-n12` |
| `cyclo` | 0 | 9 | 6 | 0 | 0 | `CSc1ccccc1[C@@H]1N(CCC1)C(=O)CNC(=O)NCc1cc2[C@H]3C[C@H]([C@@H](CO3)O)Nc2cc1` |
| `il1beta` | 0 | 0 | 0 | 0 | 0 | `Cc1ccc2c(c1)NC(=O)[C@@]2([C@@H]1C=NN=C1)c1cc(ccc1O)c1ccc(cc1C(=O)O)C(=O)O` |
| `baz2b` | 0 | 209 | 232 | 209 | 237 | `CNC(=O)c1ccccc1OC1CCOCC1` |
| `baz2a` | 0 | 48 | 4 | 48 | 73 | `Fc1ccc(cc1)CNS(=O)(=O)c1cc2c(cc1C)n(c(=O)n2C)C` |
| `crebbp` | 0 | 109 | 5 | 109 | 151 | `CCOc1ccc(cc1NC(=O)c1cccc(c1)C(=O)O)C(=O)C` |
| `thrombin` | 0 | 12 | 46 | 12 | 22 | `NC(=NCCC[C@@H](C(=O)N1CC[C@H](C[C@@H]1C(=O)O)C)NS(=O)(=O)c1cccc2c1NC[C@H](C2)C)N` |
| `baz2a` | 1 | 26 | 0 | 26 | 27 | `N#Cc1ccc(cc1)c1n(cnc1c1cnn(c1)C)CCc1cnn(c1)C` |
| `baz2b` | 1 | 228 | 186 | 228 | 179 | `Fc1ccc(cc1)C(=O)NCCCNC(=O)C1=CCC(=O)N(C1)C` |
| `baz2a` | 2 | 117 | 124 | 117 | 203 | `NCCNC(=O)c1ccc(=O)n(c1)C` |
| `baz2b` | 2 | 40 | 22 | 40 | 56 | `C[C@@H](c1cnc2c(c1)scc2)Nc1cccnc1C` |
| `crebbp` | 1 | 8 | 0 | 8 | 1 | `CCOc1ccc(cc1NC(=O)c1cc(NC(=O)C)cc(c1)NC(=O)c1ccco1)C(=O)C` |
| `crebbp` | 2 | 57 | 1 | 57 | 22 | `COC(=O)c1cccc(c1)C(=O)NC1=NCN=C2C1=NC=N2` |

Note: final tractable/AiZynth rows are present only for target/start-ligand pairs with final tractable outputs in the local paper analysis set. Pairs without generated hits are still shown in the coverage table with zero rows.
