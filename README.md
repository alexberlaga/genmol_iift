> **Current repository note:** this README contains a current GenMol IIFT workflow guide below, followed by legacy upstream GenMol documentation. For this repository, start at [GenMol IIFT Workflows](#genmol-iift-workflows).

<h1 align="center">GenMol: A Drug Discovery Generalist with Discrete Diffusion</h1>

This is the official code repository for the paper titled [GenMol: A Drug Discovery Generalist with Discrete Diffusion](https://arxiv.org/abs/2501.06158) (ICML 2025).

<p align="center">
    <img width="750" src="assets/concept.png"/>
</p>


## Contribution
+ We introduce GenMol, a model for unified and versatile molecule generation by building masked discrete diffusion that generates SAFE molecular sequences.
+ We propose fragment remasking, an effective strategy for exploring chemical space using molecular fragments as the unit of exploration.
+ We propose molecular context guidance (MCG), a guidance scheme for GenMol to effectively utilize molecular context information.
+ We validate the efficacy and versatility of GenMol on a wide range of drug discovery tasks.

## 🚀 News

#### 2025/10/15
We introduce GenMol V2, trained with an extended SAFE syntax, demonstrating improved performance in *de novo* and fragment-constrained generation. Please refer to the section below: [GenMol V2: GenMol with Extended SAFE Syntax](#-genmol-v2-genmol-with-extended-safe-syntax).

## Table of Contents
- [Installation](#installation)
- [GenMol V1](#genmol-v1)
  - [Training](#training)
  - [Training with User-defined Dataset](#optional-training-with-user-defined-dataset)
  - [*De Novo* Generation](#de-novo-generation)
  - [Fragment-constrained Generation](#fragment-constrained-generation)
  - [Goal-directed Hit Generation (PMO Benchmark)](#goal-directed-hit-generation-pmo-benchmark)
  - [Goal-directed Lead Optimization](#goal-directed-lead-optimization)
- [GenMol V2: GenMol with Extended SAFE Syntax](#-genmol-v2-genmol-with-extended-safe-syntax)
  - [Summary](#summary)
  - [Introduction](#introduction)
  - [Benchmarks](#benchmarks)
  - [Training](#training-1)
  - [*De Novo* Generation](#de-novo-generation-1)
  - [Fragment-constrained Generation](#fragment-constrained-generation-1)
- [License](#license)
- [Citation](#citation)

## 📦 Installation
Clone this repository:
```bash
git clone https://github.com/NVIDIA-Digital-Bio/genmol.git
cd genmol
```

Run the following command to install the dependencies:
```bash
bash env/setup.sh
```

<details>
<summary>Troubleshooting: ImportError: libXrender.so.1</summary>

Run the following command:
```bash
apt update && apt install -y libsm6 libxext6 && apt-get install -y libxrender-dev
```
</details>

<details>
<summary>Troubleshooting: ImportError: cannot import name '_CONFIG_FOR_DOC' from 'transformers.models.gpt2.modeling_gpt2'</summary>

Run the following command:
```bash
#!/bin/bash

# Use CONDA_PREFIX which points to current active environment
if [ -z "$CONDA_PREFIX" ]; then
    echo "Error: No conda environment is currently active"
    exit 1
fi

# Comment out all lines in the safe package __init__.py
sed -i 's/^/# /' "$CONDA_PREFIX/lib/python3.10/site-packages/safe/__init__.py"

# Import required packages
echo "from .converter import SAFEConverter, decode, encode" >> "$CONDA_PREFIX/lib/python3.10/site-packages/safe/__init__.py"

echo "Fixed safe package in environment: $CONDA_PREFIX"
```
</details>

## 🔬 GenMol V1
### Training
We provide the pretrained [checkpoint](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/clara/resources/genmol_v1). Place `model.ckpt` in the checkpoints directory and set the correct information in ./configs/base.yaml.

(Optional) To train GenMol from scratch, run the following command:
```bash
torchrun --nproc_per_node ${num_gpu} scripts/train.py hydra.run.dir=${save_dir} wandb.name=${exp_name}
```
Other hyperparameters can be adjusted in `configs/base.yaml`.<br>
The training used 8 NVIDIA A100 GPUs and took ~5 hours.

We suggest the use of [SAFE dataset V2](https://huggingface.co/datasets/datamol-io/safe-drugs) to train GenMol (Note V2 removes some invalid molecules/corrupted SAFE strings. The original data that was used by GenMol is available here [SAFE dataset V1](https://huggingface.co/datasets/datamol-io/safe-gpt/tree/b83175cd7394).

### (Optional) Training with User-defined Dataset
To use your own training dataset, first convert your SMILES dataset into SAFE by running the following command:
```bash
python scripts/preprocess_data.py ${input_path} ${data_path}
```
`${input_path}` is the path to the dataset file with a SMILES in each row. For example,
```
CCS(=O)(=O)N1CC(CC#N)(n2cc(-c3ncnc4[nH]ccc34)cn2)C1
NS(=O)(=O)c1cc2c(cc1Cl)NC(C1CC3C=CC1C3)NS2(=O)=O
...
```
`${data_path}` is the path of the processed dataset.

Then, set `data` in `base.yaml` to `${data_path}`.

### *De Novo* Generation
Run the following command to perform *de novo* generation:
```bash
python scripts/exps/denovo/run.py
```

<details>
<summary>Troubleshooting: _pickle.UnpicklingError: invalid load key, '<'</summary>

If you see this error, it is likely coming from `/miniconda3/envs/genmol/lib/python3.10/site-packages/tdc/chem_utils/oracle/oracle.py`, line 347, in readFragmentScores `_fscores = pickle.load(f)`

The root cause is a corrupted or incompletely downloaded pkl file for the SA score. The fix is simple: grab the correct files from the official RDKit repository:
https://github.com/rdkit/rdkit/tree/master/Contrib/SA_Score/fpscores.pkl.gz

Extract the downloaded file into the `genmol/oracle` directory.
</details>

The experiment in the paper used 1 NVIDIA A100 GPU.

### Fragment-constrained Generation
Run the following command to perform fragment-constrained generation:
```bash
python scripts/exps/frag/run.py
```

The experiment in the paper used 1 NVIDIA A100 GPU.

### Goal-directed Hit Generation (PMO Benchmark)

We provide the fragment vocabularies in the folder `scripts/exps/pmo/vocab`.

(Optional) Place [zinc250k.csv](https://www.kaggle.com/datasets/basu369victor/zinc250k) in the `data` folder, then run the following command to construct the fragment vocabularies and label the molecules with property labels:
```bash
python scripts/exps/pmo/get_vocab.py
```

Run the following command to perform goal-directed hit generation:
```bash
python scripts/exps/pmo/run.py -o ${oracle_name}
```

For a quick sanity check reward, you can optimize the nitrogen-to-carbon ratio (N/C).
First build the vocabulary from your own molecule CSV:
```bash
python scripts/exps/pmo/build_nitrogen_carbon_vocab.py --input_csv data/zinc250k.csv
```
Then run PMO with:
```bash
python scripts/exps/pmo/run.py -o nitrogen_carbon_ratio
```
This reward increases when generated molecules contain more nitrogen atoms per carbon atom.
The generated molecules will be saved in `scripts/exps/pmo/main/genmol/results`.

Run the following command to evaluate the result:
```bash
python scripts/exps/pmo/eval.py ${file_name}
# e.g., python scripts/exps/pmo/eval.py scripts/exps/pmo/main/genmol/results/albuterol_similarity_0.csv
```

The experiment in the paper used 1 NVIDIA A100 GPU and took ~2-4 hours for each task.

### Goal-directed Lead Optimization
Run the following command to perform goal-directed lead optimization:
```bash
python scripts/exps/lead/run.py -o ${oracle_name} -i ${start_mol_idx} -d ${sim_threshold}
```
The generated molecules will be saved in `scripts/exps/lead/results`.

Run the following command to evaluate the result:
```bash
python scripts/exps/lead/eval.py ${file_name}
# e.g., python scripts/exps/lead/eval.py scripts/exps/lead/results/parp1_id0_thr0.4_0.csv
```

The experiment in the paper used 1 NVIDIA A100 GPU and took ~10 min for each task.

## 🚀 GenMol V2: GenMol with Extended SAFE Syntax (Angle-Brackets for Inter-Fragment Attachment Points)
### Summary: 
GenMol V2 introduces Extended SAFE Syntax, which uses *angle-brackets* for Inter-Fragment Attachment Points. This change improves performance for specific tasks, particularly one-step linker design.

### Introduction:
Following SAFE-GPT, GenMol performs two-step linker design in fragment-constrained generation, i.e., two molecules are respectively generated given each of two fragments and then combined later as a single molecule. However, users may prefer one-step generation that can condition the context of both fragments at the same time.

While GenMol shows versatile performance on various tasks, it shows low validity in some tasks, especially in one-step linker design. We attribute this to the standard SAFE syntax, which considers the `intra-fragment` (linked atoms are in the same fragment) and `inter-fragment` (links between two fragments) attachment points are not easy to distinguish. 

To this end, we propose an extended SAFE syntax that uses angle-brackets to distinguish intra-fragment attachment points from inter-fragment attachment points.

For example, a SAFE string
```
X1XXX1X2.X2X3XXXX3X4.X5XX5X4
```
has 1, 3, 5 as its intra-fragment attachment points, while 2 and 4 are inter-fragment attachment points. With the extended syntax it becomes:
```
X1XXX1X<1>.X<1>X1XXXX1X<2>.X1XX1X<2>
```
In this way, the links within a fragment (i.e., 1, 2, ...) are independent to links crossing fragments (i.e., <1>, <2>, ...) and the model can learn how to complete a SAFE more efficiently.

GenMol V2 trained with the extended SAFE syntax actually shows significantly improved performance on *de novo* and fragment-constrained generation! On goal-directed hit generation and lead optimization, GenMol V2 performs slightly worse than GenMol. This is because GenMol performs fragment remasking in these tasks, which changes only a small part of the entire molecular sequence, and therefore does not benefit from the extended SAFE syntax.

### Benchmarks

<h4 align="center">Table. De Novo Generation</h4>

| Model | Validity (%) | Uniqueness (%) | Quality (%) | Diversity |
| --- | --- | --- | --- | --- |
| GenMol | 100.0 | 99.7 | 84.6 | 0.818 |
| GenMol V2 | 100.0 | 97.8 | 89.7 | 0.830 |

<h4 align="center">Table. Fragment-constrained Generation</h4>

| Model | Task | Validity (%) | Uniqueness (%) | Quality (%) | Diversity | Distance |
| --- | --- | --- | --- | --- | --- | --- |
| GenMol | Linker design (1-step) | 16.7 | 93.9 | 4.3 | 0.529 | 0.573 |
| | Linker design | 100.0 | 83.7 | 21.9 | 0.547 | 0.563 |
| | Motif extension | 82.9 | 77.5 | 30.1 | 0.617 | 0.682 |
| | Scaffold decoration | 96.6 | 82.7 | 31.8 | 0.591 | 0.651 |
| | Superstructure generation | 97.5 | 83.6 | 34.8 | 0.599 | 0.762 |
| GenMol V2 | Linker design (1-step) | 81.8 | 87.1 | 28.6 | 0.566 | 0.545 |
| | Linker design | 100.0 | 76.6 | 18.4 | 0.512 | 0.539 |
| | Motif extension | 99.4 | 84.5 | 49.0 | 0.626 | 0.659 |
| | Scaffold decoration | 99.2 | 90.5 | 39.7 | 0.571 | 0.604 |
| | Superstructure generation | 99.7 | 89.8 | 39.0 | 0.551 | 0.769 |

<h4 align="center">Table. Goal-directed Hit Generation</h4>

| Model | PMO Sum Score |
| --- | --- |
| GenMol | 18.362 |
| GenMol V2 | 17.943 |

<h4 align="center">Table. Goal-directed Lead Optimization</h4>

| Model | Success rate (%) |
| --- | --- |
| GenMol | 86.7 |
| GenMol V2 | 80.0 |

### Training
We provide the trained GenMol V2 [checkpoint](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/clara/resources/genmol_v2?version=1.0). Place `model_v2.ckpt` in the checkpoints directory and set the correct information in ./configs/base.yaml.

(Optional) To train GenMol V2 from scratch, run the following command:
```bash
torchrun --nproc_per_node ${num_gpu} scripts/train.py hydra.run.dir=${save_dir} wandb.name=${exp_name} loader.global_batch_size=1024 training.use_bracket_safe=true
```
The training used 8 NVIDIA A100 GPUs.

### *De Novo* Generation
Run the following command to perform *de novo* generation using GenMol V2:
```bash
python scripts/exps/denovo/run.py -c scripts/exps/frag/hparams_v2.yaml
```

### Fragment-constrained Generation
Run the following command to perform fragment-constrained generation using GenMol V2:
```bash
python scripts/exps/frag/run.py -c scripts/exps/frag/hparams_v2.yaml
```

## License
Copyright @ 2025, NVIDIA Corporation. All rights reserved.<br>
The source code is made available under Apache-2.0.<br>
The model weights are made available under the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).

## 📝 Citation
If you find this repository and our paper useful, we kindly request to cite our work.
```BibTex
@article{lee2025genmol,
  title     = {GenMol: A Drug Discovery Generalist with Discrete Diffusion},
  author    = {Lee, Seul and Kreis, Karsten and Veccham, Srimukh Prasad and Liu, Meng and Reidenbach, Danny and Peng, Yuxing and Paliwal, Saee and Nie, Weili and Vahdat, Arash},
  journal   = {International Conference on Machine Learning},
  year      = {2025}
}
```
<h1 align="center">GenMol IIFT Workflows</h1>

This repository is a GitHub-ready GenMol/IIFT workspace for running:

- de novo molecule generation
- PMO-style hit identification
- docking-based lead optimization
- offline IIFT control-head training
- hybrid PMO and lead optimization with online IIFT control-head updates

The code builds on the original GenMol repository and adds control rewards, ADMET/synthesizability controls, expanded docking targets, fork-pinned dependencies, and Git hygiene rules so a new user can run the workflows without local scratch data.

> Start here. The upstream GenMol README is preserved later in this file as historical reference, but the instructions in this top section describe the current staged repository.

## What Is Included

Staged for GitHub:

- Core package code in `src/genmol`
- IIFT/control code in `src/genmol/iift`
- Hugging Face cache/offline helper in `src/genmol/utils/hf_setup.py`
- Base, IIFT, and reward-specific configs in `configs/`
- De novo, PMO, lead, hybrid PMO, hybrid lead, and IIFT scripts in `scripts/`
- PMO fragment vocabularies in `scripts/exps/pmo/vocab` and `scripts/exps/pmo/vocab2`
- Lead active compounds, receptor PDBQT files, and docking boxes in `scripts/exps/lead/docking`
- Small support data tables in `data/ames.tab`, `data/dili.tab`, and `data/herg.tab`
- Reproducible environment definitions in `env/`

Intentionally not staged:

- Model checkpoints: `model.ckpt`, `*.ckpt`, `*.pt`
- Large optional datasets: `data/zinc250k.csv`
- Generated outputs: `oracle/`, `ckpt/`, `checkpoints/`, PMO result folders, lead result folders, hybrid result folders
- Local notebooks, `.ipynb_checkpoints`, scratch scripts, SLURM logs, backup PDB/SDF files, and temporary docking files
- Local Chemprop and AiZynth model assets

## Layout

```text
configs/                         Hydra configs for base and IIFT/control runs
data/                            Small support data tables
env/                             Environment files and install helpers
scripts/train.py                 Base GenMol training
scripts/train_iift.py            Offline IIFT/control-head training
scripts/hybrid_pmo.py            PMO with optional online IIFT updates
scripts/hybrid_lead.py           Lead optimization with optional online IIFT updates
scripts/exps/denovo/run.py       De novo generation
scripts/exps/pmo/run.py          PMO hit-identification run
scripts/exps/lead/run.py         Docking-based lead optimization
src/genmol/                      Installable GenMol package
```

## Environment Setup

Use Python 3.10 or newer. The recommended environment is:

```bash
conda env create -f env/github.yml
conda activate genmol-iift
```

This environment uses the forked dependencies requested for reproducibility:

- `git+https://github.com/alexberlaga/astartes.git`
- `git+https://github.com/alexberlaga/transformers.git`

Alternative install:

```bash
conda create -n genmol-iift python=3.10
conda activate genmol-iift
pip install -r env/requirements.txt
pip install -e .
```

The files `pyproject.toml`, `env/requirements.txt`, `env/requirements.yaml`, and `env/github.yml` all point at those forked dependencies.

System packages may be needed for RDKit/OpenBabel:

```bash
apt update
apt install -y libsm6 libxext6 libxrender-dev
```

## Required External Assets

Large assets are not committed.

Download the GenMol V1 checkpoint from NVIDIA NGC:

```text
https://catalog.ngc.nvidia.com/orgs/nvidia/teams/clara/resources/genmol_v1
```

Place it at `model.ckpt`, `checkpoints/model.ckpt`, or another path passed with `--model_path`.

The SAFE tokenizer/model cache is handled by `src/genmol/utils/hf_setup.py`. If `datamol-io/safe-gpt` is cached locally, scripts force Hugging Face offline mode. If it is missing and internet is available, Hugging Face downloads it. To use a shared cache:

```bash
export HF_HOME=/path/to/huggingface/cache
```

Optional external assets:

- `data/zinc250k.csv`: only needed to rebuild PMO vocabularies.
- Chemprop toxicity model: set `GENMOL_CHEMPROP_MODEL=/absolute/path/to/best.pt`.
- AiZynthFinder config/model/stock files: set `GENMOL_AIZYNTH_CONFIG=/absolute/path/to/config.yml`.

## De Novo Generation

Base run:

```bash
python scripts/exps/denovo/run.py \
  --config hparams.yaml \
  --out oracle/result.csv
```

The config is `scripts/exps/denovo/hparams.yaml`; set `model_path` there or edit/pass the checkpoint path as needed.

Controlled run:

```bash
python scripts/exps/denovo/run.py \
  --config hparams.yaml \
  --control_path path/to/control.pt \
  --out oracle/controlled_result.csv
```

The runner batches generation to reduce memory pressure and reports validity, uniqueness, diversity, and quality.

## PMO Hit Identification

Base PMO run:

```bash
python scripts/exps/pmo/run.py \
  --model_path model.ckpt \
  --oracle drd2 \
  --output_dir scripts/exps/pmo/main/genmol/results \
  --max_oracle_calls 10000 \
  --seed 1
```

Controlled PMO run:

```bash
python scripts/exps/pmo/run.py \
  --model_path model.ckpt \
  --oracle drd2 \
  --control_path path/to/control.pt \
  --output_dir scripts/exps/pmo/main/genmol/results \
  --seed 1
```

Evaluate:

```bash
python scripts/exps/pmo/eval.py scripts/exps/pmo/main/genmol/results/drd2_1.csv
```

Supported PMO oracles include `albuterol_similarity`, `amlodipine_mpo`, `celecoxib_rediscovery`, `deco_hop`, `drd2`, `fexofenadine_mpo`, `gsk3b`, `isomers_c7h8n2o2`, `isomers_c9h10n2o2pf2cl`, `jnk3`, `median1`, `median2`, `mestranol_similarity`, `nitrogen_carbon_ratio`, `osimertinib_mpo`, `perindopril_mpo`, `qed`, `ranolazine_mpo`, `scaffold_hop`, `sitagliptin_mpo`, `thiothixene_rediscovery`, `troglitazone_rediscovery`, `valsartan_smarts`, and `zaleplon_mpo`.

## Hybrid PMO With Online IIFT

`scripts/hybrid_pmo.py` alternates PMO exploration with control-head updates. It uses `scripts/exps/pmo/vocab2`.

```bash
python scripts/hybrid_pmo.py \
  --model_path model.ckpt \
  --oracle drd2 \
  --control_oracle admet \
  --output_dir scripts/hybrid_pmo_results/drd2_admet_hybrid \
  --max_oracle_calls 10000 \
  --hybrid_iift \
  --hybrid_start_iter 25 \
  --hybrid_lr 1e-4 \
  --hybrid_temperature 1.0
```

Important flags: `--control_path`, `--control_oracle`, `--hybrid_iift`, `--hybrid_lr`, `--hybrid_buffer_size`, `--hybrid_inner_iter`, `--hybrid_inner_batch_size`, `--hybrid_temperature`, `--hybrid_ess_threshold`, `--hybrid_min_keep_rate`, and `--hybrid_max_keep_rate`.

Outputs include sample CSVs, `hybrid_metrics.jsonl`, and a final `control.pt` when `--hybrid_iift` is enabled.

## Lead Optimization

Lead optimization uses `scripts/exps/lead/docking/docking.py`, `actives.csv`, receptor PDBQT files, `vina_boxes.json`, and `qvina02`.

Base run:

```bash
python scripts/exps/lead/run.py \
  --model_path model.ckpt \
  --oracle_name parp1 \
  --start_mol_idx 0 \
  --sim_thr 0.4 \
  --seed 0
```

Controlled run:

```bash
python scripts/exps/lead/run.py \
  --model_path model.ckpt \
  --oracle_name parp1 \
  --start_mol_idx 0 \
  --sim_thr 0.4 \
  --control_path path/to/control.pt \
  --control_oracle admet
```

Use `--control_filter` to require the control reward threshold for population updates. Use `--raw` to skip QED/SA/control filtering and only require docking improvement plus similarity.

Results are written under `scripts/exps/lead/results/`.

## Hybrid Lead Optimization With Online IIFT

```bash
python scripts/hybrid_lead.py \
  --model_path model.ckpt \
  --oracle_name parp1 \
  --start_mol_idx 0 \
  --sim_thr 0.4 \
  --control_oracle admet \
  --hybrid_iift \
  --hybrid_lr 1e-4 \
  --hybrid_temperature 1.0 \
  --num_iter 10 \
  --num_gen 100
```

Important flags: `--control_path`, `--control_filter`, `--raw`, `--hybrid_iift`, `--hybrid_lr`, `--hybrid_buffer_size`, `--hybrid_inner_iter`, `--hybrid_inner_batch_size`, `--hybrid_temperature`, and `--hybrid_save_every`.

Outputs are written under `scripts/hybrid_lead_results/`.

## Offline IIFT Control-Head Training

Train a control head against a reward oracle:

```bash
python scripts/train_iift.py \
  --config-name admet \
  iift.ckpt_path=model.ckpt \
  iift.out_dir=ckpt/tmp/admet
```

Reward-specific configs are staged under `configs/`, including `admet.yaml`, `drd2.yaml`, `fastsolv.yaml`, `logp.yaml`, `nontox.yaml`, `nontox_chemprop.yaml`, and `synth.yaml` plus temperature/lambda variants.

Important fields: `iift.ckpt_path`, `iift.device`, `iift.lr`, `iift.num_steps`, `iift.buffer_size`, `iift.inner_iter`, `iift.inner_batch_size`, `iift.batch_size`, `iift.temperature`, `iift.oracle`, and `iift.out_dir`.

Pass trained control heads into de novo, PMO, or lead workflows with `--control_path`.

## Control Rewards

Reward code lives in `src/genmol/iift/rewards.py`.

Available controls include `admet`, `nitrogen_carbon_ratio`, `crippen_logP`, `ames_nontoxicity`, `fastsolv_logS`, `tox_chemprop`, `nontox_chemprop`, `synth`, and TDC PMO rewards such as `drd2`, `gsk3b`, `jnk3`, and `qed`.

Notes:

- `admet` uses `admet-ai`.
- `synth` uses AiZynthFinder and requires external AiZynth assets.
- `tox_chemprop` and `nontox_chemprop` require an external Chemprop model.
- `ames_nontoxicity` downloads or loads a Hugging Face model.
- `fastsolv_logS` requires `fastsolv`.

## Docking Targets

Lead optimization starts from `scripts/exps/lead/docking/actives.csv`. Staged target inputs include the original `parp1`, `fa7`, `5ht1b`, `braf`, and `jak2` targets plus `baz2a`, `baz2b`, `bromo`, `crebbp`, `cyclo`, `hsp90`, `il1beta`, `mdm2`, `renin`, and `thrombin`.

Docking boxes are read from:

```text
scripts/exps/lead/docking/vina_boxes.json
```

For a new target, add a receptor PDBQT, rows in `actives.csv`, and a box entry in `vina_boxes.json`.

## RBFE Code

`scripts/exps/lead/docking/rbfe.py` contains experimental OpenFE/OpenMM relative binding free energy utilities. It is staged as part of the lead-optimization environment, but it requires heavier dependencies and prepared structures. Use docking-only lead optimization first unless RBFE is specifically needed.

## Outputs and Git Hygiene

Generated outputs are ignored, including `oracle/`, `checkpoints/`, `ckpt/`, PMO/lead result directories, hybrid result directories, and `out_files/`.

Do not run `git add .` after experiments. Stage intentional files explicitly:

```bash
git status --short
git diff --cached --stat
git add README.md path/to/intentional/file.py
```

Keep these local unless deliberately publishing them elsewhere:

```text
model.ckpt
*.ckpt
*.pt
data/zinc250k.csv
AiZynth model/stock files
Chemprop model checkpoints
```

## Verification Used Before Staging

The staged code was checked with:

```bash
git diff --cached --check
/scratch/beagle3/berlaga/envs/genmol/bin/python -m py_compile \
  scripts/train_iift.py \
  scripts/hybrid_pmo.py \
  scripts/hybrid_lead.py \
  scripts/exps/denovo/run.py \
  scripts/exps/pmo/run.py \
  scripts/exps/pmo/main/genmol/run.py \
  scripts/exps/pmo/get_vocab.py \
  scripts/exps/lead/run.py \
  scripts/exps/lead/docking/docking.py \
  scripts/exps/lead/docking/rbfe.py \
  src/genmol/iift/genmol_control.py \
  src/genmol/iift/iift.py \
  src/genmol/iift/resampling.py \
  src/genmol/iift/rewards.py \
  src/genmol/utils/hf_setup.py
```

Full molecular workflows were not run during staging because they require GPU time and external model assets.

## Citations

If you use this repository, cite the original GenMol work and the OpenReview manuscript associated with these workflow additions.

Original GenMol:

```bibtex
@article{lee2025genmol,
  title     = {GenMol: A Drug Discovery Generalist with Discrete Diffusion},
  author    = {Lee, Seul and Kreis, Karsten and Veccham, Srimukh Prasad and Liu, Meng and Reidenbach, Danny and Peng, Yuxing and Paliwal, Saee and Nie, Weili and Vahdat, Arash},
  journal   = {International Conference on Machine Learning},
  year      = {2025}
}
```

OpenReview manuscript:

```text
Berlaga, Alex; Roman, Maria; Snyder, Scott; Ferguson, Andrew L.
https://openreview.net/pdf/e145e70aee57378abb5a86bc109ff76a35a860e0.pdf
```

## Legacy Upstream README

The remainder of this file is the original upstream GenMol README retained for background. For this staged repository, prefer the current guide above.
