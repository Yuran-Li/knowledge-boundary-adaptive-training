"""Run the existing FSDP trainer with per-step gradient and allocator diagnostics."""
import json

import torch
from verl.trainer import fsdp_sft_trainer as training

class LoggedTrainer(training.FSDPSFTTrainer):
    def _build_model_optimizer(self):
        super()._build_model_optimizer()
        clip = self.fsdp_model.clip_grad_norm_

        def measured_clip(*args, **kwargs):
            norm = clip(*args, **kwargs)
            if not torch.isfinite(norm):
                raise FloatingPointError(f'Non-finite gradient norm {norm}')
            print(json.dumps(dict(rank=torch.distributed.get_rank(),gradient_norm=norm.item(),
                                  peak_cuda_bytes=torch.cuda.max_memory_allocated())),flush=True)
            return norm
        self.fsdp_model.clip_grad_norm_ = measured_clip

if __name__=='__main__':
    training.FSDPSFTTrainer = LoggedTrainer
    training.main()
