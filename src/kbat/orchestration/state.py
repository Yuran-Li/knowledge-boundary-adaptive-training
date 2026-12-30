"""In-memory CPU state contract. No file loading, cross-backend restore or service calls."""

import copy, random
from dataclasses import dataclass, field
import torch
import numpy as np
from ..common import digest, check
from ..baseline.state import schedule

STATIC = "static_candidate"
LEGACY = "legacy_dynamic"


def identity(recipe, source):
    check(bool(source), "missing candidate source identity")
    return dict(
        schema=1,
        backend=STATIC,
        method=recipe.method,
        method_id=recipe.method_id,
        scientific_id=recipe.scientific_id,
        source=source,
    )


def checksum(obj):
    if torch.is_tensor(obj):
        return digest(
            [
                str(obj.dtype),
                list(obj.shape),
                digest(obj.detach().cpu().numpy().tobytes()),
            ]
        )
    if isinstance(obj, np.ndarray):
        return digest([str(obj.dtype), list(obj.shape), digest(obj.tobytes())])
    if isinstance(obj, dict):
        return digest([(str(k), checksum(v)) for k, v in obj.items()])
    if isinstance(obj, (tuple, list)):
        return digest([checksum(v) for v in obj])
    return digest(obj)


@dataclass
class Cursor:
    version: str
    ema: torch.Tensor
    updates: int = 0
    history: list = field(default_factory=list)

    @property
    def consumed(self):
        return len(self.history)

    def snapshot(self, identity, student, opt, cfg):
        check(identity["backend"] == STATIC, "backend")
        state = copy.deepcopy(
            dict(
                identity=identity,
                student=student.state_dict(),
                ema=self.ema,
                optimizer=opt.state_dict(),
                version=self.version,
                updates=self.updates,
                cursor=self.consumed,
                history=self.history,
                schedule=schedule(cfg, self.updates),
                rng=(torch.get_rng_state(), np.random.get_state(), random.getstate()),
            )
        )
        return dict(state=state, checksum=checksum(state))

    @classmethod
    def restore(cls, packet, expected, student, opt, cfg):
        check(
            isinstance(packet, dict) and set(packet) == {"state", "checksum"},
            "candidate checkpoint required",
        )
        state = packet["state"]
        check(
            expected["backend"] == STATIC and state["identity"] == expected,
            "backend/method/source identity",
        )
        check(checksum(state) == packet["checksum"], "checkpoint drift")
        s = copy.deepcopy(state)
        n, u = s["cursor"], s["updates"]
        check(
            len(s["history"]) == n
            and 0 <= u <= n <= 64
            and u == sum(bool(v["N"]) for v in s["history"]),
            "cursor",
        )
        check(
            s["schedule"] == schedule(cfg, u)
            and s["optimizer"]["param_groups"][0]["lr"] == s["schedule"]["lr"],
            "scheduler",
        )
        check(
            s["ema"].numel()
            == sum(p.numel() for p in student.parameters() if p.requires_grad),
            "EMA shape",
        )
        student.load_state_dict(s["student"], strict=True)
        opt.load_state_dict(s["optimizer"])
        torch.set_rng_state(s["rng"][0])
        np.random.set_state(s["rng"][1])
        random.setstate(s["rng"][2])
        return cls(s["version"], s["ema"], u, s["history"])


def adamw(params, cfg):
    check(all(p.device.type == "cpu" for p in params), "CPU candidate only")
    return torch.optim.AdamW(
        params,
        lr=cfg["lr"],
        betas=tuple(cfg["adamw_betas"]),
        weight_decay=cfg["weight_decay"],
        eps=cfg["eps"],
        foreach=False,
    )
