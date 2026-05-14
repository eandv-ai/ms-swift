# Copyright (c) ModelScope Contributors. All rights reserved.
from dataclasses import dataclass
from typing import Literal, Optional

from .sft_args import MegatronSftArguments


@dataclass
class MegatronRLHFArguments(MegatronSftArguments):
    rlhf_type: Literal['dpo', 'kto', 'grpo', 'gkd', 'rm', 'oapl'] = 'dpo'
    loss_scale: str = 'last_round'
    truncation_strategy: Optional[Literal['delete', 'left', 'right', 'split', None]] = None

    calculate_per_token_loss: bool = False

    def __post_init__(self):
        if self.rlhf_type == 'oapl':
            # OAPL (Bryonics) ships raw pre-tokenized rows carrying
            # input_ids/labels/reward/v_star. These aren't RowPreprocessor
            # standard_keys, so they'd be dropped unless we keep all columns.
            # MUST be set before super().__post_init__() so downstream
            # dataset-loading kwargs inherit the safe value.
            self.remove_unused_columns = False
        if self.rlhf_type == 'rm':
            self.task_type = 'seq_cls'
            self.num_labels = 1
        self._init_truncation_strategy()
        super().__post_init__()

    def _init_truncation_strategy(self):
        if self.truncation_strategy is not None:
            return
        if self.rlhf_type == 'grpo':
            self.truncation_strategy = 'left'
        else:
            self.truncation_strategy = 'delete'
