"""Use the completed SFT arm's resolved configuration and native FSDP optimizer."""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from transformers import AutoModelForCausalLM
from verl.trainer import fsdp_sft_trainer as native

from objective import chunk_sums, losses

ARM = Path(__file__).resolve().parent
EXP = ARM.parent
MODE = sys.argv[1]
assert MODE in ("smoke", "resume", "formal")
OUT = ARM / MODE
LAMBDA = 0.1


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Trainer(native.FSDPSFTTrainer):
    def __init__(self, *args, **kwargs):
        self.rank_device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(self.rank_device)
        super().__init__(*args, **kwargs)
        # TensorDict must also receive an indexed device when moving the batch.
        self.device_name = self.rank_device

    def _build_model_optimizer(self):
        super()._build_model_optimizer()
        self.reference = AutoModelForCausalLM.from_pretrained(
            self.config.model.partial_pretrain, torch_dtype=torch.float32,
            attn_implementation="flash_attention_2", local_files_only=True
        ).eval().requires_grad_(False)
        # FSDP computes with BF16 parameters and FP32 buffers in the original arm.
        device = self.rank_device
        for param in self.reference.parameters():
            param.data = param.data.to(device=device, dtype=torch.bfloat16)
        self.reference.to(device)
        self.seen = 0
        clip = self.fsdp_model.clip_grad_norm_
        def record_clip(*args, **kwargs):
            norm = clip(*args, **kwargs)
            self.norm = norm.item()
            if not torch.isfinite(norm):
                raise FloatingPointError("nonfinite student gradient")
            return norm
        self.fsdp_model.clip_grad_norm_ = record_clip
        rank = dist.get_rank()
        frozen = [json.loads(line)["id"] for line in (EXP/"manifests/training.jsonl").open()]
        expected = [r["question_id"] for r in csv.DictReader((EXP/"runs/sft_pilot/sampler_membership.csv").open()) if int(r["rank"])==rank]
        assert [frozen[i] for i in self.train_sampler] == expected

    def _compute_loss_and_backward(self, batch, do_backward=True, n_micro_batches=1):
        inputs = {k:batch[k] for k in ("input_ids", "attention_mask", "position_ids")}
        ids, mask = inputs["input_ids"], batch["loss_mask"]
        assert ids.device == mask.device == self.reference.get_input_embeddings().weight.device == self.rank_device
        assert not self.reference.training and not (mask.bool() & ~inputs["attention_mask"].bool()).any()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                reference = self.reference(**inputs, use_cache=False).logits
            student = self.fsdp_model(**inputs, use_cache=False).logits
        ce, kl = losses(student, reference, ids, mask)
        total = (ce + LAMBDA*kl) / n_micro_batches
        if do_backward:
            if self.seen == 1 and self.resume_global_step == 0:
                if abs(kl.item()) > 1e-5:
                    raise ArithmeticError(f"nonzero pre-update KL: {kl.item()}")
            if MODE != "formal":
                with torch.no_grad():
                    native_ce = torch.nn.functional.cross_entropy(student[:, :-1].flatten(0,1).float(),
                        ids[:, 1:].flatten(), reduction="none")
                    native_ce = (native_ce * mask[:, 1:].flatten()).sum()/mask[:, 1:].sum()
                    torch.testing.assert_close(ce, native_ce, atol=2e-6, rtol=2e-6)
                if self.seen + self.resume_global_step == 2 and self.parts[2].item()==0:
                    # Compare the real backward at supervised positions to CE-only
                    # and CE+KL derivatives without running FSDP backward twice.
                    rows, cols = mask[:, 1:].nonzero(as_tuple=True)
                    count = rows.numel() * n_micro_batches
                    rows, cols = rows[:8], cols[:8]
                    probe = student[rows, cols].detach().requires_grad_()
                    c, k = chunk_sums(probe, reference[rows, cols], ids[rows, cols+1])
                    ce_only = torch.autograd.grad(c / count, probe, retain_graph=True)[0]
                    combined = torch.autograd.grad((c + LAMBDA*k) / count, probe)[0]
                    def check_backward(grad):
                        measured = grad[rows, cols]
                        torch.testing.assert_close(measured, combined, atol=1.e-9, rtol=.012)
                        assert (measured != ce_only).any() and (combined != ce_only).any()
                    student.register_hook(check_backward)
            total.backward()
            assert all(p.grad is None for p in self.reference.parameters())
            self.parts += torch.stack((ce.detach(),kl.detach(),torch.ones_like(ce)))
        return total

    def training_step(self, batch):
        self.seen += 1
        self.parts = torch.zeros(3, device=self.device_name)
        prior_lr = self.optimizer.param_groups[0]["lr"]
        metric = super().training_step(batch)
        dist.all_reduce(self.parts)
        ce, kl = (self.parts[:2]/self.parts[2]).tolist()
        assert abs(metric["train/loss"]-(ce+LAMBDA*kl)) < 3e-5
        peak = torch.tensor(torch.cuda.max_memory_allocated(),device=self.device_name)
        dist.all_reduce(peak,op=dist.ReduceOp.MAX)
        if dist.get_rank()==0:
            step = self.resume_global_step + self.seen
            row = dict(step=step, ce=ce, kl=kl, weighted_kl=LAMBDA*kl, total=metric["train/loss"],
                       gradient_norm=self.norm, lr=prior_lr, next_lr=self.lr_scheduler.get_last_lr()[0],
                       peak_allocated_bytes=peak.item(), seconds=metric["train/time(s)"])
            with (OUT/"steps.jsonl").open("a") as f:
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
        return metric


if __name__ == "__main__":
    assert digest(EXP/"manifests/training.jsonl")=="401e52ccb32a250fe8f450505aa1cb8444fc99902cdfda9950ae642a0b802f4b"
    hashes=json.loads((EXP/"logs/input_hashes.json").read_text())
    cfg=OmegaConf.load(EXP/"configs/sft_pilot.yaml")
    for path in map(Path,[cfg.data.train_files,cfg.data.val_files]):
        assert digest(path)==hashes[path.name]
    OUT.mkdir(exist_ok=True)
    cfg.trainer.default_local_dir=str(OUT/"checkpoints")
    if MODE!="formal":
        cfg.trainer.total_training_steps=2
        cfg.trainer.save_freq=1
    if MODE=="resume":
        cfg.trainer.resume_mode="resume_path"
        cfg.trainer.resume_from_path=str(ARM/"smoke/checkpoints/global_step_1")
    if int(os.environ["RANK"])==0:
        OmegaConf.save(cfg,OUT/"resolved.yaml")
    native.FSDPSFTTrainer=Trainer
    native.run_sft(cfg)
