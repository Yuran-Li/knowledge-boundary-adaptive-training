"""Immutable scientific view of the resolved five-method plan. No runtime discovery."""

from dataclasses import dataclass
from ..common import digest, check
from ..grpo import ORIGINAL, STANDARD
from ..router_b import POLICIES, VERSION, decide

ORIGINAL_I = "isdpo"
MATCHED_I = "isdpo-kbat"
I_METHODS = (ORIGINAL_I, MATCHED_I)


@dataclass(frozen=True)
class Recipe:
    method: str
    method_id: str
    scientific_id: str
    mixed: str
    policy: str
    teacher: str
    zero: str
    advantage: str
    direction: str
    reuse: str

    @classmethod
    def resolve(cls, plan):
        """Validate the bridge from records.config. No user-defined overrides."""
        method = plan["method"]
        cfg, meta = plan["recipe"], plan["components"]
        check(
            method in ("grpo", "m1", "m1-f", *I_METHODS) and meta["recipe"] == method,
            "method",
        )
        expected = (
            "I-SDPO"
            if method in I_METHODS
            else {"grpo": "GRPO-only", "m1": "M1", "m1-f": "M1-F"}[method]
        )
        check(
            meta["policy"] == expected and meta["router"] == VERSION, "router binding"
        )
        zero, direction, advantage = POLICIES[expected]
        mixed = ORIGINAL if method == ORIGINAL_I else STANDARD
        if method == MATCHED_I:
            advantage = POLICIES["GRPO-only"][2]
        check(
            (meta["mixed"], meta["advantage"], meta["zero"])
            == (mixed, advantage, zero),
            "method binding",
        )
        check(
            plan["scientific_id"]
            == digest(
                [plan["model"], method, cfg, plan["guard"], mixed, plan["order"]]
            ),
            "scientific_id",
        )
        if method in I_METHODS:
            check(
                plan["model"] == "qwen3-4b" and plan["evaluation"]["suite"] == "level1",
                "I-SDPO scope",
            )
            check(
                (
                    cfg["loss_k"],
                    cfg["cap"],
                    cfg["ema_new"],
                    cfg["is_max"],
                    cfg["entropy_beta"],
                    cfg["sdpo_lambda"],
                )
                == (128, None, 0.05, 2, 1, 1),
                "SDPO binding",
            )
        return cls(
            method,
            cfg["method_id"],
            plan["scientific_id"],
            mixed,
            expected,
            meta["teacher"],
            zero,
            advantage,
            direction,
            (
                "check_each_batch"
                if method == ORIGINAL_I
                else "shared_first" if method == MATCHED_I else "baseline_bind"
            ),
        )

    def validate_strategy(self):
        expected = {
            "grpo": "GRPO-only",
            "m1": "M1",
            "m1-f": "M1-F",
            ORIGINAL_I: "I-SDPO",
            MATCHED_I: "I-SDPO",
        }.get(self.method)
        teacher = {"SKIP_ZERO": "none", "OPSD": "B0+solution", "SDPO": "EMA+solution"}.get(self.zero)
        if self.method == "m1-f" and self.method_id.startswith("online-f2/"):
            mode = self.method_id.split("/")[1].split("-")[0]
            if mode in ("full_dag", "shared_static", "adaptive_f2", "shared_matched"):
                teacher = "B0+" + mode
        check(
            expected
            and self.policy == expected
            and self.zero in ("SKIP_ZERO", "OPSD", "SDPO")
            and (self.zero, self.direction) == POLICIES[expected][:2]
            and self.mixed == (ORIGINAL if self.method == ORIGINAL_I else STANDARD)
            and self.teacher == teacher,
            "unregistered training strategy",
        )

    def route(self, rewards):
        tags = tuple(map(str, rewards))
        # Matched Mixed uses standard GRPO. Only eight explicit failures can distil.
        if self.method == MATCHED_I and tags != ("0",) * 8:
            return decide(tags, "GRPO-only")
        return decide(tags, self.policy)

    def describe(self, cfg):
        sd = self.method in I_METHODS
        distill = self.zero in ("OPSD", "SDPO")
        teacher_input = "problem + wrapper + verified_solution" if distill else None
        if "online_f2" in cfg and distill and self.teacher != "B0+solution":
            teacher_input = "problem + wrapper + " + cfg["online_f2"]["mode"]
        return dict(
            **vars(self),
            teacher_input=teacher_input,
            support=cfg["loss_k"] if distill else None,
            term_cap=cfg["cap"] if distill else None,
            ema=cfg.get("ema_new"),
            entropy_beta=cfg.get("entropy_beta"),
            is_max=cfg.get("is_max"),
            reference="frozen B0" if self.mixed == STANDARD else None,
            reduction=cfg.get("online_f2", cfg)["normalization"],
            sdpo_global_token_normalization=sd,
            models=["qwen3-4b"] if sd else ["qwen3-4b", "gemma3-4b-it"],
            suites=["level1"] if sd else ["level1", "level2"],
            sampling=cfg["sampling"]
        )
