import os
import sys
import random
import argparse
import json
from time import time

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from tdc import Oracle

from genmol.utils.hf_setup import configure_hf_offline_mode
configure_hf_offline_mode(["datamol-io/safe-gpt"])

REPO_ROOT = os.path.realpath(os.path.join(os.path.dirname(__file__), '..'))
SRC_ROOT = os.path.join(REPO_ROOT, 'src')

if REPO_ROOT not in sys.path:
    sys.path.append(REPO_ROOT)
if SRC_ROOT not in sys.path:
    sys.path.append(SRC_ROOT)

from genmol.sampler import Sampler
from genmol.utils.utils_chem import cut
from genmol.iift.resampling import resample_batch_adaptive
from genmol.iift.rewards import get_oracle
from train_iift import finetuning_genmol_control_loss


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

    if dataset_tensors.shape[0] < buffer_size:
        return torch.cat([dataset_tensors, x_new], dim=0)

    k = x_new.shape[0]
    if k >= buffer_size:
        return x_new[-buffer_size:]
    return torch.cat([dataset_tensors[k:], x_new], dim=0)


def _compute_rewards_aligned(samples, oracle, device="cpu"):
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

    r = oracle(valid_samples)
    r = torch.tensor(r, dtype=torch.float32, device=device)
    rewards[valid_idx] = r
    print(torch.mean(rewards).item())
    return rewards


class HybridPMO:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)

        self.oracle = Oracle(name=args.oracle)
        self.control_oracle = get_oracle(args.control_oracle)
        self.sampler = Sampler(args.model_path)
        self.sampler.model.to(self.device)

        
            
        model = self.sampler.model
        if model.guidance_head is None:
            raise ValueError("No guidance_head found. Enable guidance.enabled=true in the base checkpoint.")
        
        if self.args.control_path is not None:
            sd = torch.load(self.args.control_path, map_location="cpu")
            model.guidance_head.load_state_dict(sd, strict=True)
            model.use_guidance = True
            print('using control path')

        for p in model.backbone.parameters():
            p.requires_grad = False

        
            
        model.backbone.eval()
        model.use_guidance = True
        model.guidance_head.train()

        self.optimizer = torch.optim.AdamW(
            model.guidance_head.parameters(),
            lr=float(args.hybrid_lr),
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=int(args.max_oracle_calls),
            eta_min=float(args.hybrid_lr) / 100.0,
        )

        self._set_size_bounds()
        self._set_initial_population()

        self.iter = 0
        self.dataset_tensors = None
        self.freeze_population = False
        self.pmo_phase_iters = int(args.hybrid_start_iter)
        self.alpha = float(args.alpha)
        self.population_update_interval = int(args.population_update_interval)

        os.makedirs(args.output_dir, exist_ok=True)
        if args.hybrid_iift:
            if args.control_path is not None:
                self.samples_path = os.path.join(
                    args.output_dir,
                    f"{args.oracle}_controlled_{args.hybrid_temperature}.csv"
                )
            else:
                self.samples_path = os.path.join(
                    args.output_dir,
                    f"{args.oracle}_{args.hybrid_temperature}.csv"
                )
        elif args.control_path is not None:
            self.samples_path = os.path.join(
                args.output_dir,
                f"{args.oracle}_controlled.csv"
            )
        else:
            self.samples_path = os.path.join(
                args.output_dir,
                f"{args.oracle}_base.csv"
            )
        self.metrics_path = os.path.join(args.output_dir, "hybrid_metrics.jsonl")
        self.control_out_dir = os.path.join(
            args.output_dir,
            f"{args.oracle}_{args.hybrid_start_iter}_control_{args.hybrid_temperature}"
        )
        os.makedirs(self.control_out_dir, exist_ok=True)

    def _set_size_bounds(self):
        if self.args.oracle in {
            'albuterol_similarity',
            'isomers_c7h8n2o2',
            'isomers_c9h10n2o2pf2cl',
            'median1',
            'qed',
            'sitagliptin_mpo',
            'zaleplon_mpo',
        }:
            self.min_mol_size = 10
            self.max_mol_size = 30
        elif self.args.oracle in {'gsk3b', 'jnk3'}:
            self.min_mol_size = 30
            self.max_mol_size = 80
        else:
            self.min_mol_size = self.args.min_mol_size
            self.max_mol_size = self.args.max_mol_size

    def _set_initial_population(self):
        vocab_path = os.path.join(
            REPO_ROOT,
            'scripts', 'exps', 'pmo', 'vocab2',
            f'{self.args.oracle}.csv'
        )
        if not os.path.exists(vocab_path):
            raise FileNotFoundError(
                f"Vocabulary file not found: {vocab_path}. "
                "Create it with scripts/exps/pmo/get_vocab.py or the appropriate vocab builder."
            )

        df = pd.read_csv(vocab_path)
        df = df.iloc[:self.args.init_population_size]
        self.population = list(zip(df['score'], df['frag']))

    def attach(self, frag1, frag2):
        rxn = AllChem.ReactionFromSmarts('[*:1]-[1*].[1*]-[*:2]>>[*:1]-[*:2]')
        mols = rxn.RunReactants((Chem.MolFromSmiles(frag1), Chem.MolFromSmiles(frag2)))
        idx = np.random.randint(len(mols))
        return mols[idx][0]

    def update_population(self, smiles, prop):
        if self.freeze_population:
            return
        population = {frag for _, frag in self.population}
        num_updates = 0
        if len(self.population) < self.args.max_population_size or prop > self.population[-1][0]:
            frags = cut(smiles)
            self.population.extend([(prop, frag) for frag in frags if frag not in population])
            self.population.sort(reverse=True)
            self.population = self.population[:self.args.max_population_size]
            num_updates += 1
        return num_updates

    def generate(self):
        for _ in range(1000):
            if len(self.population) < 2:
                smiles = self.sampler.de_novo_generation()[0]
            else:
                frag1, frag2 = random.sample([frag for _, frag in self.population], 2)
                smiles = Chem.MolToSmiles(self.attach(frag1, frag2))
                if smiles is None:
                    continue

                if self.iter > self.args.warmup:
                    smiles = self.sampler.mask_modification(smiles, gamma=self.args.gamma)
                    if smiles is not None:
                        smiles = max(smiles.split('.'), key=len)

            if smiles is None:
                continue

            mol_ = Chem.MolFromSmiles(smiles)
            if mol_ is None:
                continue

            if self.min_mol_size <= mol_.GetNumAtoms() <= self.max_mol_size:
                return smiles

    def generate_batch(self):
        smiles_list = []
        for _ in range(self.args.num_gen):
            smiles = self.generate()
            if smiles is not None:
                smiles_list.append(smiles)
        return smiles_list

    def record(self, smiles_list, target_props, reward_props):
        write_header = not os.path.exists(self.samples_path)
        with open(self.samples_path, 'a') as f:
            if write_header:
                f.write('smiles,target_oracle,control_oracle\n')
            for smiles, target_prop, reward_prop in zip(smiles_list, target_props, reward_props):
                f.write(f'{smiles},{target_prop},{reward_prop}\n')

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
            oracle=self.control_oracle,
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

        return kept_smiles, rewards, float(keep_rate), float(ess_ratio), kept_idx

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
        if (i + 1) % self.args.hybrid_save_every != 0:
            return
        control_path = os.path.join(self.control_out_dir, f'control_iter_{i+1}.pt')
        torch.save(self.sampler.model.guidance_head.state_dict(), control_path)

    def run(self):
        t_start = time()

        total_calls = 0
        outer_iter = 0

        while total_calls < self.args.max_oracle_calls:
            self.iter = outer_iter
            # self.freeze_population = outer_iter >= self.pmo_phase_iters
            self.freeze_population = False
            smiles_list = self.generate_batch()
            if len(smiles_list) == 0:
                outer_iter += 1
                continue

            target_props = [self.oracle(smiles) for smiles in smiles_list]
            control_props = self.control_oracle(smiles_list)
            total_calls += len(target_props)


            num_updates = 0
            do_population_update = ((outer_iter + 1) % self.population_update_interval == 0)

            if do_population_update:
                for smiles, tprop, cprop in zip(smiles_list, target_props, control_props):
                    prop = tprop + self.alpha * np.exp(cprop)
                    num_updates += self.update_population(smiles, prop)

            print('num updates', num_updates)

            self.record(smiles_list, target_props, control_props)

            inner_losses = []
            keep_rate, ess_ratio = None, None
            rewards_tensor = torch.full((len(smiles_list),), float("nan"), device=self.device)
            n_kept = 0
            

            if self.args.hybrid_iift and outer_iter >= self.pmo_phase_iters:
                kept_smiles, rewards_tensor, keep_rate, ess_ratio, kept_idx = self._resample_training_smiles(smiles_list)
                n_kept = len(kept_smiles)

                if n_kept > 0:
                    x_new = self._tokenize_smiles(kept_smiles)
                    self.dataset_tensors = _append_to_buffer(
                        self.dataset_tensors,
                        x_new,
                        buffer_size=int(self.args.hybrid_buffer_size),
                        pad_token_id=self.sampler.model.tokenizer.pad_token_id,
                    )
                    reward_kept = float(torch.nanmean(rewards_tensor[kept_idx]).item())
                    reward_kept_max = float(torch.max(rewards_tensor[kept_idx]).item())
                    inner_losses = self._finetune_on_buffer()
                else:
                    reward_kept = None
                    reward_kept_max = None

            metrics = {
                'outer_iter': outer_iter + 1,
                'oracle_calls': total_calls,
                'generated': len(smiles_list),
                'accepted_for_training': n_kept,
                'buffer_size': int(self.dataset_tensors.shape[0]) if self.dataset_tensors is not None else 0,
                'population_best': float(self.population[0][0]),
                'population_floor': float(self.population[-1][0]),
                'population_frozen': self.freeze_population,
                'keep_rate': keep_rate,
                'ess_ratio': ess_ratio,
                'reward_mean': float(torch.nanmean(rewards_tensor).item()) if torch.isfinite(rewards_tensor).any() else None,
                'reward_max': float(torch.max(rewards_tensor[torch.isfinite(rewards_tensor)]).item()) if torch.isfinite(rewards_tensor).any() else None,
                'inner_loss_mean': float(np.mean(inner_losses)) if len(inner_losses) > 0 else None,
                'inner_loss_std': float(np.std(inner_losses)) if len(inner_losses) > 0 else None,
                'lr': float(self.scheduler.get_last_lr()[0]),
            }
            with open(self.metrics_path, 'a') as f:
                f.write(json.dumps(metrics) + '\n')

            if self.args.hybrid_iift and outer_iter >= self.pmo_phase_iters:
                self._save_control(outer_iter)
                self.scheduler.step()

            pop_best = float(self.population[0][0])
            pop_floor = float(self.population[-1][0])
            buffer_size = int(self.dataset_tensors.shape[0]) if self.dataset_tensors is not None else 0

            reward_mean = (
                float(torch.nanmean(rewards_tensor).item())
                if torch.isfinite(rewards_tensor).any() else float("nan")
            )

            if len(inner_losses) > 0:
                print(
                    f'[Iter {outer_iter+1:03d}] '
                    f'calls={total_calls} | '
                    f'pop_update={do_population_update} | '
                    f'num_updates={num_updates} | '
                    f'pop_best={pop_best:.4f} | '
                    f'pop_floor={pop_floor:.4f} | '
                    f'accepted={n_kept}/{len(smiles_list)} | '
                    f'keep_rate={keep_rate:.3f} | '
                    f'ess={ess_ratio:.3f} | '
                    f'buffer={buffer_size} | '
                    f'loss={np.mean(inner_losses):.4f}±{np.std(inner_losses):.4f} | '
                    f'reward_mean={reward_mean:.4f} | '
                    f'lr={self.scheduler.get_last_lr()[0]:.2e}'
                )
            else:
                print(
                    f'[Iter {outer_iter+1:03d}] '
                    f'calls={total_calls} | '
                    f'pop_update={do_population_update} | '
                    f'num_updates={num_updates} | '
                    f'pop_best={pop_best:.4f} | '
                    f'pop_floor={pop_floor:.4f} | '
                    f'accepted={n_kept}/{len(smiles_list)} | '
                    f'no finetune | '
                    f'buffer={buffer_size} | '
                    f'reward_mean={reward_mean:.4f} | '
                    f'lr={self.scheduler.get_last_lr()[0]:.2e}'
                )

            outer_iter += 1
            
        torch.save(
            self.sampler.model.guidance_head.state_dict(),
            os.path.join(self.control_out_dir, 'control.pt')
        )

        print(f'[{time() - t_start:.2f} sec] Completed')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--oracle', type=str, required=True, choices=[
        'albuterol_similarity',
        'amlodipine_mpo',
        'celecoxib_rediscovery',
        'deco_hop',
        'drd2',
        'fexofenadine_mpo',
        'gsk3b',
        'isomers_c7h8n2o2',
        'isomers_c9h10n2o2pf2cl',
        'jnk3',
        'median1',
        'median2',
        'mestranol_similarity',
        'nitrogen_carbon_ratio',
        'osimertinib_mpo',
        'perindopril_mpo',
        'qed',
        'ranolazine_mpo',
        'scaffold_hop',
        'sitagliptin_mpo',
        'thiothixene_rediscovery',
        'troglitazone_rediscovery',
        'valsartan_smarts',
        'zaleplon_mpo',
    ])
    parser.add_argument('-co', '--control_oracle', type=str, default='admet')
    parser.add_argument('--seed', type=int, default=2)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--output_dir', type=str, default='hybrid_pmo')
    parser.add_argument('--max_oracle_calls', type=int, default=10000)

    parser.add_argument('--init_population_size', type=int, default=100)
    parser.add_argument('--max_population_size', type=int, default=100)
    parser.add_argument('--warmup', type=int, default=0)
    parser.add_argument('--gamma', type=float, default=0.0)
    parser.add_argument('--alpha', type=float, default=0.25)
    parser.add_argument('--num_gen', type=int, default=100)
    parser.add_argument('--control_path',           type=str,   default=None)

    parser.add_argument('--min_mol_size', type=int, default=10)
    parser.add_argument('--max_mol_size', type=int, default=80)

    parser.add_argument('--hybrid_iift', action='store_true')
    parser.add_argument('--hybrid_lr', type=float, default=1e-5)
    parser.add_argument('--hybrid_buffer_size', type=int, default=256)
    parser.add_argument('--hybrid_inner_iter', type=int, default=64)
    parser.add_argument('--hybrid_inner_batch_size', type=int, default=64)
    parser.add_argument('--hybrid_save_every', type=int, default=1)
    parser.add_argument('--hybrid_clip_gradient', action='store_true')
    parser.add_argument('--hybrid_clip_value', type=float, default=0.1)
    parser.add_argument('--hybrid_temperature', type=float, default=1.0)
    parser.add_argument('--hybrid_only_reward', action='store_true')
    parser.add_argument('--hybrid_ess_threshold', type=float, default=0.95)
    parser.add_argument('--hybrid_min_keep_rate', type=float, default=0.15)
    parser.add_argument('--hybrid_max_keep_rate', type=float, default=0.7)
    parser.add_argument('--hybrid_start_iter', type=int, default=5)
    parser.add_argument('--population_update_interval', type=int, default=1)

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    HybridPMO(args).run()


if __name__ == "__main__":
    main()