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


import os
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import warnings
warnings.filterwarnings('ignore')

import itertools
import pickle
import torch
import random
import numpy as np
import safe as sf
from rdkit import Chem
from genmol.utils.utils_chem import safe_to_smiles, filter_by_substructure, mix_sequences, Slicer
from genmol.utils.bracket_safe_converter import BracketSAFEConverter, bracketsafe2safe
from genmol.model import GenMol


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))


def load_model_from_path(path):
    model = GenMol.load_from_checkpoint(path)
    model.backbone.eval()
    if model.ema:
        model.ema.store(itertools.chain(model.backbone.parameters()))
        model.ema.copy_to(itertools.chain(model.backbone.parameters()))
    return model


class Sampler:
    def __init__(self, path):
        self.model = load_model_from_path(path)
        self.slicer = Slicer()
        self.dot_index = self.model.tokenizer('.')['input_ids'][1]
        self.pad_index = self.model.tokenizer.pad_token_id
        self.mdlm = self.model.mdlm
        self.mdlm.to_device(self.model.device)
        self._logc = 0.0
        self._logc_stats = []

    def _decode_samples(self, x, fix=True):
        samples = self.model.tokenizer.batch_decode(x, skip_special_tokens=True)
        if self.model.config.training.get('use_bracket_safe'):
            samples = [safe_to_smiles(bracketsafe2safe(s), fix=fix) for s in samples]
        else:
            samples = [safe_to_smiles(s, fix=fix) for s in samples]
        return [sorted(s.split('.'), key=len)[-1] if s else None for s in samples]

    def _apply_reward_accept_reject(self,
                                    samples,
                                    reference_samples,
                                    reward_fn,
                                    reward_temp,
                                    log_rnd_discrete,
                                    logc=None,
                                    logc_quantile=0.9):
        if reference_samples is None or reward_fn is None:
            return samples, torch.full_like(log_rnd_discrete, float('nan'))

        if len(reference_samples) != len(samples):
            raise ValueError('`reference_samples` must have the same batch size as proposals.')

        logc_eff = self._logc if logc is None else float(logc)
        accepted = []
        log_alpha = torch.full_like(log_rnd_discrete, float('-inf'))
        weighted_scores = []

        for idx, (proposal, reference) in enumerate(zip(samples, reference_samples)):
            if proposal is None:
                accepted.append(reference)
                continue

            reward_proposal = float(reward_fn([proposal])[0])
            reward_reference = float(reward_fn([reference])[0])
            reward_delta = reward_proposal - reward_reference
            log_alpha_i = (reward_delta / reward_temp) + float(log_rnd_discrete[idx]) - logc_eff
            alpha = min(1.0, np.exp(log_alpha_i))
            accept = random.random() < alpha
            accepted.append(proposal if accept else reference)
            log_alpha[idx] = log_alpha_i
            weighted_scores.append((reward_delta / reward_temp) + float(log_rnd_discrete[idx]))

        if weighted_scores:
            self._logc_stats.extend(weighted_scores)
            self._logc = float(np.quantile(np.asarray(self._logc_stats), logc_quantile))
        return accepted, log_alpha
        
    @torch.no_grad()
    def generate(self,
                 x,
                 softmax_temp=1.2,
                 randomness=2,
                 fix=True,
                 gamma=0,
                 w=2,
                 reward_fn=None,
                 reward_temp=1.0,
                 reference_samples=None,
                 logc=None,
                 logc_quantile=0.9,
                 return_details=False,
                 **kwargs):
        x = x.to(self.model.device)
        num_steps = max(self.mdlm.get_num_steps_confidence(x), 2)
        attention_mask = x != self.pad_index
        
        log_rnd_discrete = torch.zeros(x.shape[0], device=x.device)
        step_transition_logps = []

        for i in range(num_steps):
            t_step = 1.0 - (i / max(num_steps - 1, 1))
            t = torch.full((x.shape[0],), t_step, device=x.device, dtype=torch.float32)
            mask_positions = x == self.model.mask_index
            base_logits = self.model(x, attention_mask, t=t, mask_positions=mask_positions)
            logits = base_logits
            x_prev = x.clone()
            if gamma and w:
                x_poor = x.clone()
                context_tokens = (x_poor[0] != self.model.bos_index).to(int) * \
                    (x_poor[0] != self.model.eos_index).to(int) * \
                    (x_poor[0] != self.model.mask_index).to(int) * \
                    (x_poor[0] != self.pad_index).to(int)
                context_token_ids = context_tokens.nonzero(as_tuple=True)[0].tolist()
                # mask 100 * gamma % of the context (given fragments) tokens
                num_mask_poor = min(int(context_tokens.sum() * gamma), len(context_token_ids))
                if num_mask_poor > 0:
                    mask_idx_poor = random.sample(context_token_ids, num_mask_poor)
                    x_poor[:, mask_idx_poor] = self.model.mask_index
                mask_positions_poor = x_poor == self.model.mask_index
                logits_poor = self.model(x_poor, attention_mask=attention_mask, t=t, mask_positions=mask_positions_poor)
                logits = w * logits + (1 - w) * logits_poor

            x = self.mdlm.step_confidence(logits, x, i, num_steps, softmax_temp, randomness)
            sampled_idx = (x_prev == self.model.mask_index) & (x != x_prev)

            step_delta = torch.zeros(x.shape[0], device=x.device)
            if sampled_idx.any():
                sampled_rows, sampled_cols = sampled_idx.nonzero(as_tuple=True)
                sampled_tokens = x[sampled_rows, sampled_cols]

                guided_log_probs = torch.log_softmax(logits / softmax_temp, dim=-1)
                base_log_probs = torch.log_softmax(base_logits / softmax_temp, dim=-1)

                guided_token_logps = guided_log_probs[sampled_rows, sampled_cols, sampled_tokens]
                base_token_logps = base_log_probs[sampled_rows, sampled_cols, sampled_tokens]
                step_delta.index_add_(0, sampled_rows, guided_token_logps - base_token_logps)

            log_rnd_discrete += step_delta
            step_transition_logps.append(step_delta.detach().cpu())

        samples = self._decode_samples(x, fix=fix)
        log_alpha = torch.full_like(log_rnd_discrete, float('nan'))
        if reward_fn is not None and reference_samples is not None:
            samples, log_alpha = self._apply_reward_accept_reject(
                samples,
                reference_samples,
                reward_fn,
                reward_temp,
                log_rnd_discrete,
                logc=logc,
                logc_quantile=logc_quantile,
            )

        samples = [s for s in samples if s]
        if return_details:
            return samples, {
                'log_rnd_discrete': log_rnd_discrete.detach().cpu(),
                'step_log_rnd_discrete': step_transition_logps,
                'log_alpha': log_alpha.detach().cpu(),
                'logc': self._logc,
            }
        return samples

    def _insert_mask(self, x, num_samples, min_add_len=18, **kwargs):
        with open(os.path.join(ROOT_DIR, 'data/len.pk'), 'rb') as f:
            seq_len_list = pickle.load(f)
        
        x = x[0]
        x_new = []
        for _ in range(num_samples):
            add_seq_len = max(random.choice(seq_len_list) - len(x), min_add_len)
            x_new.append(torch.hstack([x[:-1],
                                      torch.full((add_seq_len,), self.model.mask_index),
                                      x[-1:]]))
        pad_len = max([len(xx) for xx in x_new])
        x_new = [torch.hstack([xx,torch.full((pad_len - len(xx),), self.pad_index)]) for xx in x_new]
        return torch.stack(x_new)
    
    @torch.no_grad()
    def de_novo_generation(self, num_samples=1, softmax_temp=0.8, randomness=0.5, min_add_len=40, **kwargs):
        # Prepare Fully Masked Inputs
        x = torch.hstack([torch.full((1, 1), self.model.bos_index),
                          torch.full((1, 1), self.model.eos_index)])
        x = self._insert_mask(x, num_samples, min_add_len=min_add_len)
        x = x.to(self.model.device)
        return self.generate(x, softmax_temp, randomness)
    
    def fragment_linking_onestep(self, fragment, num_samples=1, softmax_temp=1.2, randomness=2, gamma=0, min_add_len=30, **kwargs):
        if self.model.config.training.get('use_bracket_safe'):
            encoded_fragment = BracketSAFEConverter(slicer=None).encoder(fragment, allow_empty=True)
        else:
            encoded_fragment = sf.SAFEConverter(slicer=None).encoder(fragment, allow_empty=True)
        
        x = self.model.tokenizer([encoded_fragment + '.'],
                                 return_tensors='pt',
                                 truncation=True,
                                 max_length=self.model.config.model.max_position_embeddings)['input_ids']
        x = self._insert_mask(x, num_samples, min_add_len=min_add_len)
        samples = self.generate(x, softmax_temp, randomness, gamma=gamma)
        samples = filter_by_substructure(samples, fragment)
        return samples
    
    def fragment_linking(self, fragment, num_samples=1, softmax_temp=1.2, randomness=2, gamma=0, min_add_len=30, **kwargs):
        encoded_fragment = sf.SAFEConverter(slicer=None).encoder(fragment, allow_empty=True)
        prefix, suffix = encoded_fragment.split('.')

        x = self.model.tokenizer([prefix + '.'],
                                 return_tensors='pt',
                                 truncation=True,
                                 max_length=self.model.config.model.max_position_embeddings)['input_ids']
        x = self._insert_mask(x, num_samples, min_add_len=min_add_len)
        prefix_samples = self.generate(x, softmax_temp, randomness, gamma=gamma)

        x = self.model.tokenizer([suffix + '.'],
                                 return_tensors='pt',
                                 truncation=True,
                                 max_length=self.model.config.model.max_position_embeddings)['input_ids']
        x = self._insert_mask(x, num_samples, min_add_len=min_add_len)
        suffix_samples = self.generate(x, softmax_temp, randomness, gamma=gamma)
        
        samples = filter_by_substructure(mix_sequences(prefix_samples, suffix_samples,
                                                      *fragment.split('.'), num_samples), fragment)
        return samples
        
    def fragment_completion(self, fragment, num_samples=1, apply_filter=True, softmax_temp=1.2, randomness=2, gamma=0, **kwargs):
        if '*' not in fragment:     # superstructure generation
            cores = sf.utils.list_individual_attach_points(Chem.MolFromSmiles(fragment), depth=3)
            fragment = random.choice(cores)
            
        encoded_fragment = sf.SAFEConverter(ignore_stereo=True).encoder(fragment, allow_empty=True) + '.'
        x = self.model.tokenizer([encoded_fragment],
                                 return_tensors='pt',
                                 truncation=True,
                                 max_length=self.model.config.model.max_position_embeddings)['input_ids']
        x = self._insert_mask(x, num_samples)
        samples = self.generate(x, softmax_temp, randomness, gamma=gamma)

        if apply_filter:
            return filter_by_substructure(samples, fragment)
        return samples

    def mask_modification(self, smiles, min_len=30, **kwargs):
        encoded_smiles = sf.SAFEConverter(slicer=self.slicer, ignore_stereo=True).encoder(smiles, allow_empty=True)
        x = self.model.tokenizer([encoded_smiles],
                                  return_tensors='pt',
                                  truncation=True,
                                  max_length=self.model.config.model.max_position_embeddings)['input_ids']
        if x.shape[-1] < min_len:
            return self.addmask(smiles, num_edit=min_len-x.shape[-1]+1, **kwargs)
        return self.remask(smiles, input_ids=x, **kwargs)

    def addmask(self, smiles, num_edit=3, **kwargs):
        try:
            samples = self.fragment_completion(smiles, mask_len=num_edit, apply_filter=False, **kwargs)
        except:
            return smiles
        if samples:
            return samples[0]
        return smiles
    
    def remask(self, smiles, input_ids=None, **kwargs):
        x = input_ids
        if x is None:
            encoded_smiles = sf.SAFEConverter(slicer=self.slicer, ignore_stereo=True).encoder(smiles, allow_empty=True)
            x = self.model.tokenizer([encoded_smiles],
                                     return_tensors='pt',
                                     truncation=True,
                                     max_length=self.model.config.model.max_position_embeddings)['input_ids']
        
        # fragment mask replacement
        special_token_idx = [0] + (x[0] == self.dot_index).nonzero(as_tuple=True)[0].tolist() + [len(x[0]) - 1]
        frag_idx = random.randint(0, len(special_token_idx) - 2)
        mask_start_idx = special_token_idx[frag_idx] + 1
        mask_end_idx = special_token_idx[frag_idx + 1]
        num_insert_mask = random.randint(5, 15)
        num_insert_mask = min(num_insert_mask,
                              self.model.config.model.max_position_embeddings - x.shape[-1] + mask_end_idx - mask_start_idx)
        x = torch.hstack([x[:, :mask_start_idx],
                          torch.full((1, num_insert_mask), self.model.mask_index),
                          x[:, mask_end_idx:]])
        reward_fn = kwargs.get('reward_fn', None)
        if reward_fn is not None:
            kwargs['reference_samples'] = [smiles]
            samples = self.generate(x, return_details=False, **kwargs)
        else:
            samples = self.generate(x, **kwargs)
        if samples:
            return samples[0]
        return smiles
