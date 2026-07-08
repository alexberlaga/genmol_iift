<h1 align="center">GenMol IIFT Workflows</h1>

This repository is a GitHub-ready GenMol/IIFT workspace for running:

- de novo molecule generation
- PMO-style hit identification
- docking-based lead optimization
- offline IIFT control-head training
- hybrid PMO and lead optimization with online IIFT control-head updates

The code builds on the original GenMol repository and adds control rewards, ADMET/synthesizability controls, expanded docking targets, fork-pinned dependencies, and Git hygiene rules so a new user can run the workflows without local scratch data.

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
