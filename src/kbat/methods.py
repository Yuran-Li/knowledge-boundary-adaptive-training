"""Guidance and supervision policies. The sampler never receives a row."""

from dataclasses import dataclass
from .common import check
from .prompts import render


def full(solution):
    return solution


GUIDANCE = {"full": full}


@dataclass(frozen=True)
class Method:
    online: bool
    guide: object = None
    max_new_tokens: int = 4096
    max_prompt_length: int = 262144

    def encode(self, tok, row):
        q, s = row["problem"], row["verified_solution"]
        enc = lambda t: tok.encode(t, add_special_tokens=False)
        x = enc(render(tok, q))
        check(len(x) <= self.max_prompt_length, "prompt exceeds max_prompt_length")
        if self.online:
            context = enc(
                render(tok, q + "\n\nAdditional guidance:\n\n" + self.guide(s))
            )
            check(
                len(context) + self.max_new_tokens <= 262144
                and len(x) + self.max_new_tokens <= 8192,
                "context limit",
            )
        else:
            context = enc(s + tok.eos_token + "\n")
            check(
                context[-2:] == [151645, 198]
                and context.count(151645) == 1
                and len(x) + len(context) <= 262144,
                "SFT EOS",
            )
        return x, context

    def supervision(self, context, sample):
        check((sample is not None) == self.online, "trajectory source")
        return (sample if self.online else context), 1.0


def method(cfg):
    check(not cfg["guidance"] or cfg["guidance"] in GUIDANCE, "unknown guidance")
    return Method(
        cfg["objective"] == "reverse_kl",
        GUIDANCE[cfg["guidance"]] if cfg["guidance"] else None,
        (cfg.get("sampling") or {}).get("max_new_tokens", 4096),
        cfg.get("max_prompt_length", 262144),
    )
