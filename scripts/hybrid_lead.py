import sklearn
import os
import sys
sys.path.append(os.path.realpath('.'))
from genmol.utils.hf_setup import configure_hf_offline_mode
configure_hf_offline_mode(["datamol-io/safe-gpt"])

from time import time
import random
import argparse
import json
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import DataStructs, AllChem, QED, RDConfig
from scripts.exps.lead.docking.docking import DockingVina
from genmol.sampler import Sampler
from genmol.utils.utils_chem import cut
import torch
from genmol.iift.rewards import get_oracle
sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
import sascorer
import math
from train_iift import finetuning_genmol_control_loss
from genmol.iift.resampling import resample_batch_adaptive

ROOT_DIR = os.path.dirname(os.path.realpath(__file__))

def _append_to_buffer(dataset_tensors, x_new, buffer_size: int, pad_token_id: int):
    """
    dataset_tensors: (N, L1) token ids or None
    x_new: (K, L2) token ids
    """
    if x_new is None or x_new.shape[0] == 0:
        return dataset_tensors

    if dataset_tensors is None:
        return x_new

    old_len = dataset_tensors.shape[1]
    new_len = x_new.shape[1]

    if old_len != new_len:
        max_len = max(old_len, new_len)

        if old_len < max_len:
            pad = torch.full(
                (dataset_tensors.shape[0], max_len - old_len),
                pad_token_id,
                dtype=dataset_tensors.dtype,
            )
            dataset_tensors = torch.cat([dataset_tensors, pad], dim=1)

        if new_len < max_len:
            pad = torch.full(
                (x_new.shape[0], max_len - new_len),
                pad_token_id,
                dtype=x_new.dtype,
            )
            x_new = torch.cat([x_new, pad], dim=1)

    print('x new size', x_new.shape[0], 'buffer_size', dataset_tensors.shape[0], 'max_buffer_size', buffer_size)

    if dataset_tensors.shape[0] < buffer_size:
        return torch.cat([dataset_tensors, x_new], dim=0)

    k = x_new.shape[0]
    if k >= buffer_size:
        return x_new[-buffer_size:]
    return torch.cat([dataset_tensors[k:], x_new], dim=0)
    
def _compute_rewards_aligned(samples, oracle_control, device="cpu"):
    B = len(samples)
    rewards = torch.full((B,), float("-inf"), device=device)

    valid_idx = []
    valid_samples = []
    for i, s in enumerate(samples):
        if s is None:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        valid_idx.append(i)
        valid_samples.append(s)

    if not valid_idx:
        return rewards

    r = oracle_control(valid_samples)
    r = torch.tensor(r, dtype=torch.float32, device=device)
    rewards[valid_idx] = r
    return rewards

class GenMolOpt():
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.device = torch.device(args.device)

        script_dir = os.path.dirname(os.path.abspath(__file__))
        df = pd.read_csv(os.path.join(script_dir, 'exps', 'lead', 'docking', 'actives.csv'))
        df = df[df['target'] == self.args.oracle_name]

        self.start_smiles = df['smiles'].iloc[self.args.start_mol_idx]
        start_mol = Chem.MolFromSmiles(self.start_smiles)
        self.start_fp = AllChem.GetMorganFingerprintAsBitVect(start_mol, 2, 2048)
        self.start_prop = df['DS'].iloc[self.args.start_mol_idx]

        print(f'Start SMILES:\t{self.start_smiles}')
        print(f'Start DS:\t{self.start_prop}')

        self.predictor = DockingVina(self.args.oracle_name)
        self.population = [(self.start_prop, frag) for frag in cut(self.start_smiles)]
        print(f'Initial population: {len(self.population)} frags')

        self.sampler = Sampler(self.args.model_path)
        self.sampler.model.to(self.device)

        self.oracle_control = get_oracle(self.args.control_oracle)

        if self.args.control_path is not None:
            if self.sampler.model.guidance_head is None:
                raise ValueError(
                    "Model has no guidance_head. Enable guidance.enabled=true when training/loading base model."
                )
            sd = torch.load(self.args.control_path, map_location="cpu")
            self.sampler.model.guidance_head.load_state_dict(sd, strict=True)
            self.sampler.model.use_guidance = True
            self.sampler.model.guidance_head.eval()
            print('using control path')

        self.dataset_tensors = None
        self.optimizer = None
        self.scheduler = None

        if self.args.hybrid_iift:
            self._setup_hybrid_training()

        fname_suffix = f'thr{self.args.sim_thr}_{self.args.seed}_{self.args.control_oracle}'
        if self.args.control_path is not None:
            if self.args.suffix is None:
                fname_suffix += f'_controlled'
            else:
                fname_suffix += f'_controlled_{self.args.suffix}'
        if self.args.raw:
            fname_suffix += "_raw"
        elif self.args.control_filter:
            fname_suffix += "_filtered"
        if self.args.hybrid_iift:
            fname_suffix += f"_hybrid_{self.args.hybrid_temperature}"

        self.fname = f'hybrid_lead_results/{self.args.oracle_name}_id{self.args.start_mol_idx}_{fname_suffix}.csv'
        print(f'\033[92m{self.fname}\033[0m')
        self.fname = os.path.join(ROOT_DIR, self.fname)

        if not os.path.exists(os.path.dirname(self.fname)):
            os.mkdir(os.path.dirname(self.fname))

        self.metrics_path = None
        self.control_out_dir = None
        if self.args.hybrid_iift:
            self.control_out_dir = os.path.join(
                ROOT_DIR,
                'hybrid_lead_results',
                f'{self.args.oracle_name}_id{self.args.start_mol_idx}_{fname_suffix}_control_{self.args.hybrid_temperature}'
            )
            os.makedirs(self.control_out_dir, exist_ok=True)
            self.metrics_path = os.path.join(self.control_out_dir, 'hybrid_metrics.jsonl')

    def _setup_hybrid_training(self):
        model = self.sampler.model

        if model.guidance_head is None:
            raise ValueError("No guidance_head found. Enable guidance.enabled=true in the GenMol model.")

        for p in model.backbone.parameters():
            p.requires_grad = False
        model.backbone.eval()

        model.use_guidance = True
        model.guidance_head.train()

        self.optimizer = torch.optim.AdamW(
            model.guidance_head.parameters(),
            lr=float(self.args.hybrid_lr),
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=int(self.args.num_iter),
            eta_min=float(self.args.hybrid_lr) / 100.0,
        )

    def reward_vina(self, smiles_list):
        reward = -np.array(self.predictor.predict(smiles_list))
        reward = np.clip(reward, 0, None)
        return reward

    def reward_qed(self, mols):
        return [QED.qed(m) for m in mols]

    def reward_sa(self, mols):
        return [(10 - sascorer.calculateScore(m)) / 9 for m in mols]

    def reward_sim(self, mols):
        mol_fps = [AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048) for mol in mols]
        return DataStructs.BulkTanimotoSimilarity(self.start_fp, mol_fps)

    def reward_control(self, mols):
        return self.oracle_control(mols)

    def reward(self, smiles_list):
        mols = []
        s_list = []
        for s in smiles_list:
            if s is not None:
                mol = Chem.MolFromSmiles(s)
                if mol is not None:
                    mols.append(mol)
                    s_list.append(s)

        rv = self.reward_vina(s_list)
        rq = self.reward_qed(mols)
        rs = self.reward_sa(mols)
        rsim = self.reward_sim(mols)
        r_control = self.reward_control(s_list)
        return s_list, rv, rq, rs, rsim, r_control

    def attach(self, frag1, frag2):
        rxn = AllChem.ReactionFromSmarts('[*:1]-[1*].[1*]-[*:2]>>[*:1]-[*:2]')
        mols = rxn.RunReactants((Chem.MolFromSmiles(frag1), Chem.MolFromSmiles(frag2)))
        idx = np.random.randint(len(mols))
        return mols[idx][0]

    def _control_threshold(self):
        if self.args.control_oracle == "admet":
            return np.log(0.6)
        if self.args.control_oracle == "synth":
            return np.log(2.0)
        return np.log(1.0)

    def _is_good_sample(self, rv, rq, rs, rsim, rc):
        if self.args.raw:
            return (rv > self.start_prop and rsim >= self.args.sim_thr)

        if self.args.control_filter:
            return (
                rv > self.start_prop
                and rq >= 0.6
                and rs >= 6 / 9
                and rsim >= self.args.sim_thr
                and rc >= self._control_threshold()
            )

        return (
            rv > self.start_prop
            and rq >= 0.6
            and rs >= 6 / 9
            and rsim >= self.args.sim_thr
        )

    

    def update_population(self, smiles_list, prop_list, raw, control_filter):
        rv_list, rq_list, rs_list, rsim_list, rcontrol_list = prop_list

        for rv, rq, rs, rsim, rc, smiles in zip(rv_list, rq_list, rs_list, rsim_list, rcontrol_list, smiles_list):
            if raw:
                cond = (rv > self.start_prop and rsim >= self.args.sim_thr)
            elif control_filter:
                cond = (rv > self.start_prop and rq >= 0.6 and rs >= 6/9 and rsim >= self.args.sim_thr and rc >= self._control_threshold())
            else:
                cond = (rv > self.start_prop and rq >= 0.6 and rs >= 6/9 and rsim >= self.args.sim_thr)

            if cond:
                frags = {frag for frag in cut(smiles)}
                self.population.extend([(rv, frag) for frag in frags])

        self.population.sort(reverse=True)

    def generate(self):
        for _ in range(1000):
            frag1, frag2 = random.sample([frag for prop, frag in self.population], 2)
            smiles = Chem.MolToSmiles(self.attach(frag1, frag2))
            if smiles is None:
                continue
            smiles = self.sampler.mask_modification(smiles, min_len=50, gamma=self.args.gamma)
            if smiles is not None:
                smiles = sorted(smiles.split('.'), key=len)[-1]
            return smiles

    def _tokenize_smiles(self, smiles_list):
        if len(smiles_list) == 0:
            return None

        toks = self.sampler.model.tokenizer(
            smiles_list,
            padding=True,
            truncation=True,
            return_tensors='pt',
        )
        input_ids = toks['input_ids']

        if input_ids.ndim != 2:
            raise ValueError(f'Unexpected token shape: {input_ids.shape}')

        return input_ids.cpu()

    def _resample_training_smiles(self, smiles_list):
        rewards = _compute_rewards_aligned(
            smiles_list,
            oracle_control=self.oracle_control,
            device=self.device,
        )

        if bool(self.args.hybrid_only_reward):
            log_iw = rewards / float(self.args.hybrid_temperature)
        else:
            log_iw = rewards / float(self.args.hybrid_temperature)

        valid_pool = torch.isfinite(log_iw)
        pool_idx = torch.where(valid_pool)[0]

        if pool_idx.numel() == 0:
            return [], rewards, None, None

        keep_mask_local, keep_rate, ess_ratio = resample_batch_adaptive(
            log_iw[pool_idx].squeeze(),
            ess_threshold=float(self.args.hybrid_ess_threshold),
            min_keep_rate=float(self.args.hybrid_min_keep_rate),
            max_keep_rate=float(self.args.hybrid_max_keep_rate),
        )

        kept_idx = pool_idx[keep_mask_local]
        kept_smiles = [smiles_list[i] for i in kept_idx.tolist()]

        return kept_smiles, rewards, float(keep_rate), float(ess_ratio)

    def _finetune_on_buffer(self):
        if self.dataset_tensors is None or self.dataset_tensors.shape[0] == 0:
            return []

        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(self.dataset_tensors),
            batch_size=int(self.args.hybrid_inner_batch_size),
            shuffle=True,
            drop_last=False,
        )
        it = iter(loader)

        inner_losses = []
        for _ in range(int(self.args.hybrid_inner_iter)):
            try:
                x_train = next(it)[0]
            except StopIteration:
                it = iter(loader)
                x_train = next(it)[0]

            self.optimizer.zero_grad(set_to_none=True)
            loss = finetuning_genmol_control_loss(
                x_train,
                model=self.sampler.model,
                device=self.device,
            )
            loss.backward()

            if self.args.hybrid_clip_gradient:
                torch.nn.utils.clip_grad_norm_(
                    self.sampler.model.guidance_head.parameters(),
                    float(self.args.hybrid_clip_value),
                )

            self.optimizer.step()
            inner_losses.append(loss.item())

        return inner_losses

    def _save_control(self, i):
        if not self.args.hybrid_iift:
            return

        if (i + 1) % self.args.hybrid_save_every != 0:
            return

        control_path = os.path.join(self.control_out_dir, f'control_iter_{i+1}.pt')
        torch.save(self.sampler.model.guidance_head.state_dict(), control_path)

    def record(self, smiles_list, prop_list):
        with open(self.fname, 'a') as f:
            for i in range(len(smiles_list)):
                row = f'{smiles_list[i]},'
                for props in prop_list:
                    row += f'{props[i]},'
                row += '\n'
                f.write(row)

    def run(self):
        t_start = time()

        for i in range(self.args.num_iter):
            smiles_list = [self.generate() for _ in range(self.args.num_gen)]
            smiles_list = [s for s in smiles_list if s is not None]

            smiles_list, rv, rq, rs, rsim, rcontrol = self.reward(smiles_list)
            reward_list = (rv, rq, rs, rsim, rcontrol)

            self.update_population(smiles_list, reward_list, self.args.raw, self.args.control_filter)
            self.record(smiles_list, reward_list)

            n_kept = 0
            inner_losses = []
            keep_rate = None
            ess_ratio = None

            if self.args.hybrid_iift:
                train_smiles, rewards_tensor, keep_rate, ess_ratio = self._resample_training_smiles(smiles_list)
                n_kept = len(train_smiles)

                if n_kept > 0:
                    x_new = self._tokenize_smiles(train_smiles)
                    self.dataset_tensors = _append_to_buffer(
                        self.dataset_tensors,
                        x_new,
                        buffer_size=int(self.args.hybrid_buffer_size),
                        pad_token_id=self.sampler.model.tokenizer.pad_token_id,
                    )
                    inner_losses = self._finetune_on_buffer()

                metrics = {
                    'iter': i + 1,
                    'generated': len(smiles_list),
                    'accepted_for_training': n_kept,
                    'buffer_size': int(self.dataset_tensors.shape[0]) if self.dataset_tensors is not None else 0,
                    'top_ds': float(self.population[0][0]),
                    'keep_rate': keep_rate,
                    'ess_ratio': ess_ratio,
                    'reward_mean': float(torch.nanmean(rewards_tensor).item()) if torch.isfinite(rewards_tensor).any() else None,
                    'reward_max': float(torch.max(rewards_tensor[torch.isfinite(rewards_tensor)]).item()) if torch.isfinite(rewards_tensor).any() else None,
                    'mean_inner_loss': float(np.mean(inner_losses)) if len(inner_losses) > 0 else None,
                    'std_inner_loss': float(np.std(inner_losses)) if len(inner_losses) > 0 else None,
                    'lr': float(self.scheduler.get_last_lr()[0]),
                }
                with open(self.metrics_path, 'a') as f:
                    f.write(json.dumps(metrics) + '\n')

                self._save_control(i)
                self.scheduler.step()

            if self.args.hybrid_iift:
                if len(inner_losses) > 0:
                    print(
                        f'[Iter {i+1:03d}] Top DS: {self.population[0][0]:.4f} | '
                        f'accepted: {n_kept} | keep_rate: {keep_rate:.3f} | ess: {ess_ratio:.3f} | '
                        f'buffer: {self.dataset_tensors.shape[0]} | inner_loss: {np.mean(inner_losses):.4f}'
                    )
                else:
                    print(
                        f'[Iter {i+1:03d}] Top DS: {self.population[0][0]:.4f} | '
                        f'accepted: {n_kept} | keep_rate: {keep_rate if keep_rate is not None else "NA"} | '
                        f'no finetune'
                    )
            else:
                print(f'[Iter {i+1:03d}] Top DS: {self.population[0][0]}')

        if self.args.hybrid_iift:
            torch.save(
                self.sampler.model.guidance_head.state_dict(),
                os.path.join(self.control_out_dir, 'control.pt')
            )

        print(f'{time() - t_start:.2f} sec elapsed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-o', '--oracle_name',      type=str)
    parser.add_argument('-i', '--start_mol_idx',    type=int,   default=0, choices=[0, 1, 2])
    parser.add_argument('-d', '--sim_thr',          type=float, default=0.4)
    parser.add_argument('-s', '--seed',             type=int,   default=0)
    parser.add_argument('-m', '--model_path',       type=str,   default='model.ckpt')
    parser.add_argument('--num_gen',                type=int,   default=100)
    parser.add_argument('--num_iter',               type=int,   default=10)
    parser.add_argument('--gamma',                  type=float, default=0)
    parser.add_argument('--control_path',           type=str,   default=None)
    parser.add_argument('--suffix',                 type=str,   default=None)
    parser.add_argument('--control_scale',          type=float, default=1.0)
    parser.add_argument('-co', '--control_oracle',  type=str,   default='admet')
    parser.add_argument('--raw',                    action='store_true')
    parser.add_argument('--control_filter',         action='store_true')

    parser.add_argument('--device',                 type=str,   default='cuda')

    # hybrid IIFT-on-lead flags
    parser.add_argument('--hybrid_iift',            action='store_true')
    parser.add_argument('--hybrid_lr',              type=float, default=1e-4)
    parser.add_argument('--hybrid_buffer_size',     type=int,   default=256)
    parser.add_argument('--hybrid_inner_iter',      type=int,   default=64)
    parser.add_argument('--hybrid_inner_batch_size',type=int,   default=64)
    parser.add_argument('--hybrid_topk',            type=int,   default=0)
    parser.add_argument('--hybrid_save_every',      type=int,   default=1)
    parser.add_argument('--hybrid_clip_gradient',   action='store_true')
    parser.add_argument('--hybrid_clip_value',      type=float, default=0.1)
    parser.add_argument('--hybrid_temperature',      type=float, default=1.0)
    parser.add_argument('--hybrid_only_reward',      action='store_true')
    parser.add_argument('--hybrid_ess_threshold',    type=float, default=0.95)
    parser.add_argument('--hybrid_min_keep_rate',    type=float, default=0.3)
    parser.add_argument('--hybrid_max_keep_rate',    type=float, default=0.95)

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    GenMolOpt(args).run()