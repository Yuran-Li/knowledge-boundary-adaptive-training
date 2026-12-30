"""Only the signed Phase 2 projection shipped by the approved offline kit."""

from ..common import check, digest, local, read, sha, lines
from ..baseline import core
from ..baseline.prefix import prefix

RUN = "qwen1024-phase2-native-minimal-b-g8-8k-level1-v1"
ARMS = ("M1-1024", "M1-F-1024", "GRPO-only-1024")
TRAIN = "d1448c04af2d723df9e6c4431b9516e409c3e3c062d322497143c411a465d32a"
REWARDS = "2f5ca3f464101c9b1df54467227798da04b0ca25b88efb93bb9d2cee33b70ef5"


class History:
    def __init__(self, root):
        self.base = local(root, f"runs/research/{RUN}/worktree/runs/train")
        self.files = {
            str(p.relative_to(self.base)): sha(
                local(self.base, p.relative_to(self.base))
            )
            for arm in ARMS
            for p in self.arm(arm).rglob("*")
            if p.is_file()
        }
        check(
            len(self.files) == 456 and digest(self.files) == TRAIN,
            "historical training closure",
        )
        bank = local(root, "@phase2-rewards.jsonl")
        check(sha(bank) == REWARDS, "historical reward bank")
        self.bank = {r["visible"]: r for r in lines(bank)}
        check(
            len(self.bank) == 33446 and sha(bank) == REWARDS, "historical reward keys"
        )
        self.identity = digest([TRAIN, REWARDS])

    def arm(self, arm):
        check(arm in ARMS, "historical arm")
        return local(self.base, RUN + "-" + arm)

    def path(self, arm, name):
        p = local(self.arm(arm), name)
        check(
            sha(p) == self.files[str(p.relative_to(self.base))],
            "history changed after admission",
        )
        return p

    def lookup(self, n, arm, version):
        rec = read(self.path(arm, f"commit-{n:03}.json"))
        check(rec["step"] == n, "historical step")
        if rec["before"] != version:
            return dict(commit=rec)
        # No other payloads are authorized by this projection.
        check(n == 1 and arm == ARMS[0], "matching policy without signed answers")
        bound = read(self.path(arm, "bound-001.json"))
        row = self.path(arm, "step-001.json")

        def entries(suffix):
            return {
                k: read(self.path(arm, "online/step-001/" + k + suffix))
                for k in bound["keys"]
            }

        return dict(
            commit=rec,
            bound=bound,
            row=read(row),
            row_sha=sha(row),
            claims=entries(".claim"),
            records=entries(".json"),
        )

    def seed(self, svc, answers):
        """Reproduce the I scorer's bank lookup for precisely the visible views."""
        from .device import immutable

        targets = {
            x["id"]: [x["verified_gold"], x["aliases"]]
            for x in lines(
                core.private() / "data/train" / svc.cfg["dataset"] / "answers.jsonl"
            )
        }
        rule = core.cfg(core.Q)["reward"]
        for cap in (8192, 4096):
            for j, ids in enumerate(answers):
                row = svc.rows[svc.batch["index"][j // 8]]
                text, eos, held = prefix(core.Q, svc.tok, ids, cap)
                key = digest(
                    [
                        rule,
                        row["problem"],
                        targets[row["id"]],
                        text,
                        eos,
                        held,
                        digest(ids[:cap]),
                    ]
                )
                if key in self.bank:
                    item = self.bank[key]
                    check(
                        item["rule"] == rule and item["visible"] == key,
                        "reward identity",
                    )
                    immutable(svc.root / "reward_cache" / (key + ".json"), item)
