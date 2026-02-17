# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import os
import sys
from collections import defaultdict

REPO_ROOT = os.path.realpath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
SRC_ROOT = os.path.join(REPO_ROOT, 'src')
if REPO_ROOT not in sys.path:
    sys.path.append(REPO_ROOT)
if SRC_ROOT not in sys.path:
    sys.path.append(SRC_ROOT)

import pandas as pd
from rdkit import Chem, RDLogger
from tqdm import trange

from genmol.utils.utils_chem import cut
from scripts.exps.pmo.custom_rewards import NitrogenCarbonRatioOracle

RDLogger.DisableLog('rdApp.*')


def build_vocab(input_csv: str, output_csv: str, top_k: int = 10000, smiles_col: str = 'smiles'):
    df = pd.read_csv(input_csv)
    if smiles_col not in df.columns:
        raise ValueError(f"Column '{smiles_col}' not found in {input_csv}")

    scorer = NitrogenCarbonRatioOracle()

    frag2cnt = defaultdict(int)
    frag2score = defaultdict(float)

    for i in trange(len(df), desc='Building N/C vocab'):
        smiles = df[smiles_col].iloc[i]
        try:
            frags = cut(smiles)
        except Exception:
            continue

        if not frags:
            continue

        score = scorer(smiles)
        for frag in frags:
            frag2cnt[frag] += 1
            frag2score[frag] += score

    rows = []
    for frag, total_score in frag2score.items():
        mol = Chem.MolFromSmiles(frag)
        if mol is None:
            continue
        rows.append(
            {
                'frag': frag,
                'score': total_score / frag2cnt[frag],
                'size': mol.GetNumAtoms(),
            }
        )

    out_df = pd.DataFrame(rows)
    out_df = out_df.sort_values(by='score', ascending=False).iloc[:top_k]

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    out_df.to_csv(output_csv, index=False)


def parse_args():
    parser = argparse.ArgumentParser(description='Build PMO vocab for nitrogen/carbon ratio reward')
    parser.add_argument('--input_csv', required=True, help='CSV containing molecule SMILES')
    parser.add_argument('--output_csv', default='scripts/exps/pmo/vocab/nitrogen_carbon_ratio.csv')
    parser.add_argument('--top_k', type=int, default=10000)
    parser.add_argument('--smiles_col', default='smiles')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    build_vocab(
        input_csv=args.input_csv,
        output_csv=args.output_csv,
        top_k=args.top_k,
        smiles_col=args.smiles_col,
    )
