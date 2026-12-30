"""Offline adapter for the opt-in CPU example. No tokenizer, sampling or grading service."""

import contextlib
import copy
from types import SimpleNamespace
import torch
from ..common import check, digest
from ..isdpo import inputs
from ..isdpo.objective import flat, fingerprint
from ..science.batch import Routing
from .interfaces import logical_ranks
from ..science.recipes import I_METHODS
from .iteration import consume
from .state import Cursor, adamw, identity


class ToyStudent(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter = torch.nn.Parameter(torch.linspace(-0.25, 0.25, 257))
        self.dropout = torch.nn.Dropout(0.05)
        self.disabled = False

    def get_base_model(self):
        return self

    def get_output_embeddings(self):
        # Include a stop token in the logits without allocating a real embedding.
        return lambda h: torch.nn.functional.pad(h, (0, 151936 - 257), value=-15.0)

    @contextlib.contextmanager
    def disable_adapter(self):
        self.disabled = True
        try:
            yield
        finally:
            self.disabled = False

    def model(self, input_ids, use_cache):
        h = input_ids.float().unsqueeze(-1) * torch.sin(torch.arange(257.0) / 9) / 40
        if not self.disabled:
            h = h + self.dropout(self.adapter)
        return SimpleNamespace(last_hidden_state=h)


def initial(cfg):
    net = ToyStudent()
    params = list(net.parameters())
    v = flat(params)
    return net, adamw(params, cfg), Cursor(fingerprint(v), v.clone())


class Simulation:
    def __init__(self, recipe, plan, skip=False):
        self.recipe, self.plan = recipe, plan
        self.lookups = []
        self.tags = list(("1" * 128) if skip else "10UUUUUU00000000".ljust(128, "U"))

    def apply_chat_template(self, messages, **kwargs):
        return messages[-1]["content"]

    def encode(self, text, **kwargs):
        return [2, len(text) % 37 + 1]

    buffer = None
    profile = {}

    def run(self, source, net, opt, cursor):
        check(self.recipe.method in I_METHODS, "static I-SDPO only")
        expected = identity(self.recipe, source)
        cursor.bind(expected, net)
        fp = self.synchronize(cursor.consumed + 1, cursor.version, net)
        report, _ = consume(self.recipe, self.plan, net, opt, cursor, self, fp)
        self.packet = cursor.snapshot(expected, net, opt, self.plan["recipe"])
        return report

    def read_batch(self, step):
        cfg = self.plan["recipe"]
        batch = dict(step=step, index=list(range(16)))
        pairs = [
            inputs.encode(
                self, dict(problem="x" * (i + 1), verified_solution="demo"), cfg
            )
            for i in batch["index"]
        ]
        roster = [
            dict(step=step, slot=j, seed=s.seed, prompt_sha=digest(s.prompt))
            for j, s in enumerate(inputs.slots(cfg, pairs, step, self.fp))
        ]
        return batch, pairs, roster

    def bind(self, batch, pairs, items, bound):
        self.batch, self.pairs, self.items, self.bound = batch, pairs, items, bound

    def execute(self, op, parts, calc):
        return logical_ranks(parts, calc)

    def record_probabilities(self, items, delivery, lp, sources):
        check(lp.keys() == sources.keys(), "synthetic probability sources")
        return {}

    def synchronize(self, step, version, student):
        self.net = copy.deepcopy(
            student
        ).eval()  # immutable behavior snapshot for replay
        self.fp = fingerprint(flat(list(student.parameters())))
        check(version == self.fp, "stale synthetic adapter")
        self.behavior_version = self.fp
        return self.fp

    def sample(self, s, step):
        r = dict(
            key=s.key,
            seed=s.seed,
            prompt_sha=digest(s.prompt),
            cap=8192,
            adapter_sha=self.fp,
            lora_id=step,
            token_ids=[4, 151645],
            finish="stop",
        )
        return dict(record=r, sha=digest(r))

    def reuse(self, step, arm):
        self.lookups.append(arm)
        if step != 1:
            return dict(commit=dict(before="unrelated"))
        claims = {
            s.key: dict(
                seed=s.seed, version=self.fp, prompt=digest(s.prompt), step=step
            )
            for s in self.items
        }
        row = dict(keys=self.bound["keys"])
        return dict(
            commit=dict(before=self.fp, row=digest(row)),
            row=row,
            row_sha=digest(row),
            bound=self.bound,
            claims=claims,
            records={s.key: self.sample(s, step) for s in self.items},
        )

    def siblings(self, step):
        return ()

    def generate(self, step, adapter, missing):
        check(adapter == self.fp, "stale rollout")
        out = {}
        for j, x in missing.items():
            sample = self.sample(x, step)
            raw = dict(
                key=x.key,
                adapter=adapter,
                ids=digest(sample["record"]["token_ids"]),
                prompt=digest(x.prompt),
                lp=[-6.0, -21.0],
                source="vllm_v1_raw",
            )
            out[j] = dict(sample=sample, claimed=True, raw=raw)
        return out

    def score(self, step, slots, rollout):
        self.delivery = rollout
        request = dict(
            step=step,
            version=self.fp,
            batch=self.batch,
            keys=[s.key for s in slots],
            fp=self.fp,
        )
        self.route = Routing.bind(self.recipe, self.pairs, rollout.answers, self.tags)
        return self.route.receipt() | dict(
            version=self.plan["recipe"]["reward_version"],
            rule=self.plan["scorer"],
            request=digest(request),
            auto=self.auto_sha(step),
            rewards=self.tags,
        )

    def auto_sha(self, step):
        return digest([step, self.tags])

    def prefill(self, rank, adapter_sha, requests):
        check(
            not torch.is_grad_enabled() and adapter_sha == self.fp, "prefill contract"
        )
        self.net.eval()

        def logits(seq):
            h = self.net.model(torch.tensor([seq]), use_cache=False).last_hidden_state[
                0
            ]
            return self.net.get_output_embeddings()(h)

        return [inputs.prefill_logprobs(x, y, logits) for x, y in requests]

    def acknowledge(self, step, version, gate):
        return (step, version) == (gate["step"], gate["before"])
