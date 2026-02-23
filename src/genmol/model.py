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


import itertools
import hydra.utils
import lightning as L
import torch
from transformers import BertForMaskedLM
from transformers.models.bert.configuration_bert import BertConfig
from bionemo.moco.interpolants import MDLM
from bionemo.moco.distributions.time import UniformTimeDistribution
from genmol.utils.utils_moco import AntitheticUniformTimeDistribution
from bionemo.moco.schedules.noise.continuous_noise_transforms import LogLinearExpNoiseTransform
from bionemo.moco.distributions.prior import DiscreteMaskedPrior

from genmol.utils.ema import ExponentialMovingAverage
from genmol.iift.genmol_control import GenMolControlHead
from genmol.utils.utils_data import get_tokenizer
from genmol.utils.utils_save import clean_checkpoint, fast_forward_info

class GenMol(L.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.save_hyperparameters()
        self.config = config
        # set up tokenizer
        self.tokenizer = get_tokenizer()
        self.mask_index = self.tokenizer.mask_token_id
        self.bos_index = self.tokenizer.bos_token_id
        self.eos_index = self.tokenizer.eos_token_id
        # set up backbone   
        self.backbone = BertForMaskedLM(BertConfig.from_dict(dict(self.config.model)))
        self.guidance_head = None
        guidance_cfg = self.config.get('guidance')
        self.use_guidance = bool(guidance_cfg and guidance_cfg.get('enabled', False))
        self.freeze_backbone = bool(self.config.training.get('freeze_backbone', False))
        if self.use_guidance:
            guidance_input = guidance_cfg.get('input_type', 'hidden_states')
            guidance_in_dim = self.config.model.hidden_size if guidance_input == 'hidden_states' else self.tokenizer.vocab_size
            self.guidance_head = GenMolControlHead(
                input_dim=guidance_in_dim,
                vocab_size=self.tokenizer.vocab_size,
                hidden_dim=guidance_cfg.get('hidden_dim', 512),
                time_embed_dim=guidance_cfg.get('time_embed_dim', 64),
                nblocks=guidance_cfg.get('nblocks', 4),
                rank=guidance_cfg.get('rank', 64),
                dropout=guidance_cfg.get('dropout', 0.1),
                max_period=guidance_cfg.get('max_period', 10000),
            )
            self.guidance_input_type = guidance_input

        if self.freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        # set up mdlm
        if self.config.training.antithetic_sampling:
            time_distribution = AntitheticUniformTimeDistribution(sampling_eps = self.config.training.sampling_eps)
        else:
            time_distribution = UniformTimeDistribution()
        prior = DiscreteMaskedPrior(num_classes = self.tokenizer.vocab_size, mask_dim = self.mask_index)
        noise_schedule = LogLinearExpNoiseTransform()
        self.mdlm = MDLM(time_distribution=time_distribution,
                          prior_distribution=prior,
                          noise_schedule = noise_schedule)
        # set up ema
        if self.config.training.ema > 0:
            self.ema = ExponentialMovingAverage(self.backbone.parameters(), decay=self.config.training.ema)
        else:
            self.ema = None

    def on_load_checkpoint(self, checkpoint):
        if self.ema:
            self.ema.load_state_dict(checkpoint['ema'])
        self.fast_forward_epochs, self.fast_forward_batches = fast_forward_info(checkpoint)
        
    def on_save_checkpoint(self, checkpoint):
        if self.ema:
            checkpoint['ema'] = self.ema.state_dict()
        clean_checkpoint(checkpoint, self.trainer.accumulate_grad_batches)
        if 'sampler' not in checkpoint.keys():
            checkpoint['sampler'] = {}
        if hasattr(self.trainer.train_dataloader.sampler, 'state_dict'):
            sampler_state_dict = self.trainer.train_dataloader.sampler.state_dict()
            checkpoint['sampler']['random_state'] = sampler_state_dict.get('random_state', None)
        else:
            checkpoint['sampler']['random_state'] = None

    def configure_optimizers(self):
        trainable_parameters = [p for p in self.parameters() if p.requires_grad]
        if not trainable_parameters:
            raise ValueError('No trainable parameters found. Enable guidance head or unfreeze backbone.')
        optimizer = torch.optim.AdamW(
            trainable_parameters,
            lr=self.config.optim.lr,
            betas=(self.config.optim.beta1, self.config.optim.beta2),
            eps=self.config.optim.eps,
            weight_decay=self.config.optim.weight_decay)

        scheduler = hydra.utils.instantiate(
            {'_target_': 'transformers.get_constant_schedule_with_warmup',
             'num_warmup_steps': 2500},
             optimizer=optimizer)
        scheduler_dict = {
            'scheduler': scheduler,
            'interval': 'step',
            'name': 'lr'}
        return [optimizer], [scheduler_dict]

    def on_train_start(self):
        if self.freeze_backbone:
            self.backbone.eval()
        else:
            self.backbone.train()
        if self.ema:
            self.ema.move_shadow_params_to_device(self.device)
        
    def optimizer_step(self, *args, **kwargs):
        super().optimizer_step(*args, **kwargs)
        if self.ema and not self.freeze_backbone:
            self.ema.update(itertools.chain(self.backbone.parameters()))

    def _apply_guidance(self, logits, hidden_states, t, mask_positions):
        if not self.use_guidance or self.guidance_head is None or t is None:
            return logits

        if self.guidance_input_type == 'hidden_states':
            head_input = hidden_states
        else:
            head_input = logits

        delta = self.guidance_head(head_input, t)
        if mask_positions is None:
            return logits + delta

        mask_positions = mask_positions.unsqueeze(-1).to(dtype=delta.dtype)
        return logits + delta * mask_positions

    def forward(self, x, attention_mask=None, t=None, mask_positions=None):
        with torch.amp.autocast('cuda', dtype=torch.float32):
            outputs = self.backbone(
                x,
                attention_mask,
                output_hidden_states=self.use_guidance and self.guidance_input_type == 'hidden_states',
            )
        logits = outputs['logits']
        hidden_states = outputs.hidden_states[-1] if outputs.hidden_states is not None else None
        return self._apply_guidance(logits, hidden_states, t, mask_positions)
    
    def training_step(self, batch, batch_idx):
        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']
        # sample time
        t = self.mdlm.sample_time(input_ids.shape[0])
        # forward process to add mask tokens
        xt = self.mdlm.forward_process(input_ids, t)
        # forward model pass
        backbone_context = torch.no_grad() if self.freeze_backbone else torch.enable_grad()
        with backbone_context:
            with torch.amp.autocast('cuda', dtype=torch.float32):
                outputs = self.backbone(
                    xt,
                    attention_mask,
                    output_hidden_states=self.use_guidance and self.guidance_input_type == 'hidden_states',
                )
        logits = outputs['logits']
        hidden_states = outputs.hidden_states[-1] if outputs.hidden_states is not None else None
        logits = self._apply_guidance(logits, hidden_states, t, mask_positions=(xt == self.mask_index))
        # compute loss
        if self.config.training.global_mean_loss:
            loss = self.mdlm.loss(logits, input_ids, xt, t, mask=attention_mask, global_mean=True)
        else:
            loss = self.mdlm.loss(logits, input_ids, xt, t, mask=attention_mask).mean()
        self.log(name='train_loss',
                 value=loss.item(),
                 on_step=True,
                 on_epoch=False,
                 prog_bar=True,
                 sync_dist=True)
        return loss
