# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import os, sys
sys.path.append(os.path.realpath("."))

import argparse
import yaml
from time import time
import pandas as pd
from tdc import Oracle, Evaluator
import torch

from genmol.sampler import Sampler

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", default="hparams.yaml")
    parser.add_argument("--control_path", type=str, default=None,
                        help="Path to saved GenMolControlHead state_dict (control.pt)")
    parser.add_argument("--out", type=str, default="oracle/result.csv")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.realpath(__file__)), args.config)))

    num_samples = cfg["num_samples"]
    evaluator = Evaluator("diversity")
    oracle_qed = Oracle("qed")
    oracle_sa = Oracle("sa")

    sampler = Sampler(cfg["model_path"])

    # --- LOAD GUIDANCE HEAD ---
    if args.control_path is not None:
        if sampler.model.guidance_head is None:
            raise ValueError("Model has no guidance_head. Enable guidance.enabled=true when training base model.")
        sd = torch.load(args.control_path, map_location="cpu")
        sampler.model.guidance_head.load_state_dict(sd, strict=True)
        sampler.model.use_guidance = True
        sampler.model.guidance_head.eval()

    t_start = time()
    samples = sampler.de_novo_generation(
        num_samples,
        softmax_temp=cfg["softmax_temp"],
        randomness=cfg["randomness"],
        min_add_len=cfg["min_add_len"],
    )
    valid_samples = [s for s in samples if s]
    df = pd.DataFrame({"smiles": valid_samples, "qed": oracle_qed(valid_samples), "sa": oracle_sa(valid_samples)})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"Validity:\t{len(df['smiles']) / num_samples}")
    df_u = df.drop_duplicates("smiles")
    print(f"Uniqueness:\t{len(df_u['smiles']) / len(samples)}")
    print(f"Diversity:\t{evaluator(df_u['smiles'])}")
    df_q = df_u[(df_u["qed"] >= 0.6) & (df_u["sa"] <= 4)]
    print(f"Quality:\t{len(df_q) / num_samples}")
