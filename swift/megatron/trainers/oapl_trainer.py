# Copyright (c) ModelScope Contributors. All rights reserved.
#
# Bryonics — OAPL (Optimal Advantage-based Policy Optimization with Lagged
# inference policy), ported from the KARL paper §4.2 and the verl/OAPL fork
# (`/tmp/OAPL/verl/trainer/oapl/core_algos.py`).
#
# OAPL is an OFFLINE, critic-free sequence-level regression loss. For a rollout
# (x, y) with scalar reward r and the group of rewards {r_i} for prompt x:
#
#   V*(x)     = β1 · log( mean_i exp(r_i / β1) )       # closed-form, no critic model
#   advantage = r − V*(x)
#   residual  = β2 · (Σlogπ(y|x) − Σlogπ_ref(y|x)) − advantage
#   loss      = mean( residual² )                      # KARL Eq. 1
#
# V* is precomputed per-row in data-prep (prepare_oapl_dataset.py) and arrives
# as the `v_star` column; `reward` is the per-row scalar. The dataset is raw
# pre-tokenized JSONL — `template.encode` is bypassed (rlhf_type=oapl is added
# to the GRPO/GKD pre-encode-skip + identity_data_collator paths), so this
# trainer's get_batch bridges raw rows into a Megatron tensor batch.
#
# Structurally cribbed from MegatronDPOTrainer: ref forward under
# null_ref_context(), policy forward, concat [ref, policy], split in loss_func.
import torch
from functools import partial
from megatron.core import mpu

from swift.megatron.utils import get_padding_to
from swift.utils import get_current_device, get_logger
from .rlhf_mixin import MegatronRLHFTrainer

logger = get_logger()


class MegatronOAPLTrainer(MegatronRLHFTrainer):

    def __init__(self, args, template):
        super().__init__(args, template)
        self.beta1 = getattr(args, 'beta1', 0.5)
        self.beta2 = getattr(args, 'beta2', 0.001)

    def get_batch(self, data_iterator, vp_stage=None):
        """Bridge raw pre-tokenized rows -> Megatron tensor batch.

        `identity_data_collator` (selected for rlhf_type=oapl in rlhf_mixin.py)
        yields a raw Python list of dict rows: {input_ids, labels, reward,
        v_star}. The `reward`/`v_star` scalars must be pulled out BEFORE the
        template collator runs — it does not preserve unknown keys.
        """
        raw_rows = next(data_iterator)
        # 1. extract OAPL scalars first — the collator drops unknown keys.
        rewards = [float(r['reward']) for r in raw_rows]
        v_stars = [float(r['v_star']) for r in raw_rows]
        # 2. ensure each row has `length` — packing_row (base.py:660) needs it.
        #    AddLengthPreprocessor adds it in the normal flow; we bypass
        #    pre-encoding, and ms-swift's loader can strip it, so inject it
        #    defensively from input_ids here.
        for r in raw_rows:
            if 'length' not in r:
                r['length'] = len(r['input_ids'])
        # 3. collate/pad input_ids+labels. padding_to is REQUIRED: with TP>1 +
        #    --sequence_parallel ms-swift pads to a TP-compatible multiple.
        collated = self.template.data_collator(raw_rows, padding_to=get_padding_to(self.args))
        # 3. _prepare_batch pops `num_samples` from `collated` itself (the
        #    template collator added it for use_megatron); don't double-supply.
        batch = self._prepare_batch(collated, vp_stage)
        # 4. attach OAPL scalars as per-example tensors AFTER _prepare_batch
        #    (they are per-example, not per-token — must not be CP-sliced).
        device = get_current_device()
        batch['reward'] = torch.tensor(rewards, dtype=torch.float32, device=device)
        batch['v_star'] = torch.tensor(v_stars, dtype=torch.float32, device=device)
        return batch

    def loss_func(self, output_tensor: torch.Tensor, *, labels, packed_seq_params, reward, v_star):
        # forward_step returned concat([ref, policy]) — DPO's exact order, ref first.
        n = output_tensor.shape[0] // 2
        ref_part = output_tensor[:n].detach()
        policy_part = output_tensor[n:]
        num_samples = labels.shape[0] if packed_seq_params is None else packed_seq_params.num_samples

        # Σlogπ over response tokens (labels != -100); get_logps handles the
        # masked sum + the padding_free/CP branches. Pass num_samples (=N),
        # NOT 2N — OAPL has one sequence per row, unlike DPO's chosen+rejected.
        policy_logps = self.get_logps(policy_part, labels, packed_seq_params, num_samples)
        ref_logps = self.get_logps(ref_part, labels, packed_seq_params, num_samples)

        # KARL Eq. 1 — verbatim from verl/OAPL core_algos.compute_policy_loss.
        advantage = reward - v_star                              # r − V*(x)
        log_prob_ratio = policy_logps - ref_logps                # Σlogπ − Σlogπ_ref
        residual = self.beta2 * log_prob_ratio - advantage       # β2·ratio − advantage
        loss = (residual ** 2).mean()

        pos = reward > 0
        neg = ~pos
        metric = {
            'loss': loss.detach().clone(),
            'oapl/residual': residual.detach().mean(),
            'oapl/advantage': advantage.detach().mean(),
            'oapl/log_prob_ratio': log_prob_ratio.detach().mean(),
            'logps/policy': policy_logps.detach().mean(),
            'logps/ref': ref_logps.detach().mean(),
            'oapl/advantage_pos': advantage[pos].detach().mean() if pos.any() else loss.new_tensor(0.0),
            'oapl/advantage_neg': advantage[neg].detach().mean() if neg.any() else loss.new_tensor(0.0),
        }
        metric = self._all_reduce_metric(metric)
        # fix megatron-lm bug — same as MegatronDPOTrainer / MegatronKTOTrainer.
        loss = loss / mpu.get_context_parallel_world_size()
        return loss, metric

    def forward_step(self, data_iterator, model):
        unwrapped_model = model.module.module
        input_tensor = unwrapped_model.get_input_tensor()
        vp_stage = unwrapped_model.vp_stage
        data = self.get_batch(data_iterator, vp_stage)
        data.pop('loss_scale', None)
        # OAPL scalars — pop before model(**data); loss_func reads them via partial.
        reward = data.pop('reward')
        v_star = data.pop('v_star')

        # ref forward — in LoRA mode null_ref_context() disables the adapter,
        # so the reference IS the base GLM-4.5-Air weights (no separate model).
        with torch.no_grad(), self.null_ref_context() as ref_models:
            ref_model = ref_models[vp_stage or 0]
            if input_tensor is not None:
                ref_model.set_input_tensor(input_tensor[:input_tensor.shape[0] // 2].detach())
            ref_output_tensor = ref_model(**data)

        # policy forward
        if input_tensor is not None:
            unwrapped_model.set_input_tensor(input_tensor[input_tensor.shape[0] // 2:])
        output_tensor = model(**data)

        # concat order [ref, policy] — MegatronDPOTrainer.forward_step:94.
        return torch.concat([ref_output_tensor, output_tensor], dim=0), partial(
            self.loss_func,
            labels=data.get('labels'),
            packed_seq_params=data.get('packed_seq_params'),
            reward=reward,
            v_star=v_star,
        )
