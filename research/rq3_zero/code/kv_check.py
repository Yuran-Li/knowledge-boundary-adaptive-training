"""CPU equivalence tests on random, miniature Qwen3 layers; no pretrained weights."""

import gc
import random
import weakref
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

import g0
import objective as op
import probe_bench
import probe_kv
import zero
from tiny import same, reject
from tools import flat, hidden, isolated, seed
from verify import Toy


def network():
    seed()
    cfg = Qwen3Config(
        vocab_size=163,
        hidden_size=48,
        head_dim=12,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=96,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg)
    net = get_peft_model(
        model,
        LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.05,
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "v_proj"],
        ),
    )
    # Constrain the readout on a tiny synthetic sequence. Attention and rotary
    # embeddings are real; different adapter modes still traverse the backbone.
    with torch.no_grad(), isolated(net):
        net.eval()
        for name, p in net.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.025)
        x, u, y = [3], [4], [0, 6, 7, 8, 9, 10]
        vectors, desired = [], []
        for prompt, teacher in ((x, False), (u, True)):

            def collect():
                h = hidden(net, prompt, y)
                a = torch.zeros(len(y), cfg.vocab_size)
                a[0, 1 if teacher else 0] = 10
                if teacher:
                    a[1, 6] = 9
                    a[3, 8] = 8
                    a[5, 10] = 8
                vectors.append(h)
                desired.append(a)
                h = hidden(net, prompt + [1], [2] * 7)
                a = torch.zeros(7, cfg.vocab_size)
                a[:, 2] = 7
                vectors.append(h)
                desired.append(a)

            if teacher:
                with net.disable_adapter():
                    collect()
            else:
                collect()
        weights = (
            torch.linalg.pinv(torch.cat(vectors).double()) @ torch.cat(desired).double()
        )
        net.get_output_embeddings().weight.copy_(weights.T)
    return net.train()


class Fixture(Toy):
    def __init__(self, plan, arm):
        super().__init__(plan, arm)
        self.probe_engine = plan.probe_engine

    def batch(self, n):
        rows = super().batch(n)
        for r in rows:
            r.update(y=[0, 6, 7, 8, 9, 10], mask=[1] * 6, N=6)
        return rows


def compare_probe(net, row, spec):
    def run(mode):
        obs = []
        before = torch.get_rng_state(), random.getstate(), np.random.get_state()
        teacher, w, counters = zero.prepare(
            net, row, 128, 4, spec, obs, probe_engine=mode
        )
        after = torch.get_rng_state(), random.getstate(), np.random.get_state()
        assert torch.equal(before[0], after[0]) and before[1] == after[1]
        assert (
            np.array_equal(before[2][1], after[2][1]) and before[2][2:] == after[2][2:]
        )
        assert net.training and not w.requires_grad and not teacher.requires_grad
        (p,) = obs
        return p, counters, w

    a, x, wa = run("reference")
    b, y, wb = run("kv")
    assert a.signals == b.signals and a.meta == b.meta and a.steps == b.steps
    assert a.suffixes == b.suffixes and a.scores == b.scores
    quiet = dict(row, mask=[0, 0, 1, 0, 0, 0], N=1)
    _, qw, counters = zero.prepare(net, quiet, 128, 4, spec, probe_engine="kv")
    assert counters["decoded"] == counters["kv_prefills"] == 0 and qw[2] == 1
    assert torch.equal(wa, wb) and torch.equal(a.w3, b.w3) and torch.equal(a.w4, b.w4)
    assert x["B"] and x["positive"] and x["negative"] and len(a.meta) < row["N"]
    assert len(a.meta) == y["kv_prefills"] and y["kv_incremental"] == 6 * len(a.meta)
    # Treat the synthetic negative anchor as EOS for this isolated test only.
    assert 1 not in op.EOS
    op.EOS.add(1)
    try:
        clipped = dict(row, mask=[1, 0, 0, 0, 0, 0], N=1)
        for mode in ("reference", "kv"):
            _, weight, stop = zero.prepare(
                net, clipped, 128, 4, spec, probe_engine=mode
            )
            assert (
                stop["empty_anchor_eos"] == 1
                and stop["decoded"] == 0
                and weight[0] == 1
            )
    finally:
        op.EOS.remove(1)
    assert a.steps[0][0] != row["y"][0] and a.steps[1][0] == row["y"][1]
    return a.signals, dict(triggers=len(a.meta), B=x["B"], scored=x["scored"])


class EOSFixture:
    training = False

    def parameters(self):
        yield torch.tensor(0)

    def get_base_model(self):
        return self

    def get_output_embeddings(self):
        # Token 1 terminates immediately, 2 on the second prediction, 3 never.
        def head(h):
            last = h[:, 0].long()
            tok = torch.where(last == 1, 151645, torch.where(last == 2, 1, 3))
            return torch.nn.functional.one_hot(tok, 151646).float()

        return head

    def model(
        self,
        input_ids,
        use_cache,
        past_key_values=None,
        attention_mask=None,
        position_ids=None,
        cache_position=None,
    ):
        if not use_cache:
            return SimpleNamespace(last_hidden_state=input_ids[..., None])
        assert not torch.is_grad_enabled()
        if past_key_values is None:
            assert attention_mask is position_ids is cache_position is None
            attention_mask = input_ids.new_ones(input_ids.shape)
            position_ids = attention_mask.cumsum(1) - 1
            cache_position = torch.arange(input_ids.shape[1])
        start = 0 if past_key_values is None else past_key_values.width
        assert cache_position.tolist() == list(range(start, attention_mask.shape[1])), (
            start,
            cache_position.tolist(),
            attention_mask.shape,
        )
        assert torch.equal(position_ids[:, -1], attention_mask.sum(1) - 1)
        assert not start or input_ids.shape[1] == 1

        class Cache:
            def batch_select_indices(self, idx):
                self.rows = len(idx)

        kv = past_key_values or Cache()
        if start:
            assert kv.rows == len(input_ids)
        kv.rows, kv.width = attention_mask.shape
        return SimpleNamespace(
            last_hidden_state=input_ids[..., None], past_key_values=kv
        )


def branches(net):
    def jobs():
        return [(i, a, 1.0, []) for i, a in enumerate([1, 2, 3, 1])]

    x, y = jobs(), jobs()
    d = EOSFixture()
    stats = Counter()
    op.decode(d, [4], [3] * 4, x, Counter())
    probe_kv.cached(d, [4], [3] * 4, y, stats)
    assert x == y and [len(j[-1]) for j in y] == [0, 1, 7, 0]
    assert stats["decoded"] == 11 and stats["empty_first_eos"] == 2
    assert g0.cached is probe_kv.cached
    with torch.no_grad(), isolated(net), net.disable_adapter():
        net.eval()
        real = net.get_base_model().model
        refs = []
        calls = []
        prefill_reference = []

        def hook(m, args, kw, output):
            # Match the complete right-padded prefill tensor and every
            # last-valid hidden vector. The shorter rows include real ID 0.
            if len(calls) < 14:
                ids = kw["input_ids"]
                lengths = [2, 3, 5, 7]
                if ids.shape == (4, 7):
                    assert set(kw) == {"input_ids", "use_cache"}
                    selected = output.last_hidden_state[
                        range(4), [x - 1 for x in lengths]
                    ]
                    if not kw["use_cache"]:
                        prefill_reference.extend([ids.clone(), selected.clone()])
                    else:
                        assert same(prefill_reference, [ids, selected])
                elif kw["use_cache"]:
                    step = len(calls) % 7
                    assert kw["attention_mask"].tolist() == [
                        [1] * x + [0] * (7 - x) + [1] * step for x in lengths
                    ]
                    assert kw["position_ids"].tolist() == [
                        [x + step - 1] for x in lengths
                    ]
            if kw.get("use_cache"):
                refs.append(weakref.ref(output.past_key_values))
                calls.append(tuple(kw["input_ids"].shape))

        handle = real.register_forward_hook(hook, with_kwargs=True)

        def decode(tokens, mode, prompt):
            group = [(t, a, 1.0, []) for t, a in [(0, 1), (1, 6), (3, 8), (5, 10)]]
            mode(net, prompt, tokens, group, Counter())
            return group

        try:
            y0 = [0, 6, 7, 8, 9, 10]
            expected = decode(y0, op.decode, [4])
            for tail in [[10], [14, 7]]:
                assert expected == decode(y0[:5] + tail, probe_kv.cached, [4])
            assert calls == ([(4, 7)] + [(4, 1)] * 6) * 2, calls
            # Longest submitted input occupies exactly 96 physical positions.
            assert decode(y0, op.decode, [4] * 84) == decode(
                y0, probe_kv.cached, [4] * 84
            )
            reject(lambda: decode(y0, probe_kv.cached, [4] * 85))
            # Exercise real DynamicCache compaction with a controlled EOS readout.
            for mode in (op.decode, probe_kv.cached):
                batches = []

                def endings(m, args, output):
                    batches.append(len(output))
                    if len(batches) > 2:
                        return output
                    logits = torch.zeros(len(output), 151646)
                    for i, tok in enumerate(
                        [151645, 1, 3, 151645] if len(batches) == 1 else [151645, 3]
                    ):
                        logits[i, tok] = 1
                    return logits

                hook_head = net.get_output_embeddings().register_forward_hook(endings)
                try:
                    group = decode(y0, mode, [4])
                    assert [len(j[-1]) for j in group] == [0, 1, 7, 0]
                    assert batches == [4, 2, 1, 1, 1, 1, 1]
                    if mode is op.decode:
                        reference = group
                    else:
                        assert group == reference
                finally:
                    hook_head.remove()

            def missing(m, args, output):
                output.past_key_values = None

            missing_handle = real.register_forward_hook(missing)
            try:
                reject(lambda: decode(y0, probe_kv.cached, [4]))
            finally:
                missing_handle.remove()

            def fail(m, args, kw):
                if kw.get("past_key_values") is not None:
                    raise RuntimeError("injected failure after prefill")

            failing = real.register_forward_pre_hook(fail, with_kwargs=True)
            try:
                reject(lambda: decode(y0, probe_kv.cached, [4]))
            finally:
                failing.remove()
            assert expected == decode(y0, probe_kv.cached, [4])
        finally:
            handle.remove()
        gc.collect()
        assert refs and all(ref() is None for ref in refs)
    return dict(mixed_eos=[0, 1, 7, 0], expired_references=len(refs), max_context=96)


def validate(plan, folder):
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    ref = zero.Plan(plan.root)
    kv = zero.Plan(plan.root, probe_engine="kv")
    reject(lambda: zero.Plan(plan.root, probe_engine="auto"))
    assert all(zero.Data(kv, k).probe_engine == "reference" for k in ("F0", "F1", "F2"))
    result = dict(branches=branches(network()), arms={})
    for arm in ("F3", "F4", "F3-Clip"):
        a = zero.Engine(Fixture(ref, arm), network(), folder / "ref")
        b = zero.Engine(Fixture(kv, arm), network(), folder / "kv")
        row = a.data.batch(1)[0]
        before, counts = compare_probe(a.net, row, a.spec)
        assert (
            a.ident["probe_engine"] == "reference" and b.ident["probe_engine"] == "kv"
        )
        raw = []
        for e in (a, b):
            with torch.random.fork_rng(devices=[]):
                zero.backward(e.net, row, 128, e.spec, probe_engine=e.probe_engine)
                raw.append(flat([p.grad for p in e.ps]))
                e.net.zero_grad(set_to_none=True)
        assert torch.equal(*raw) and raw[0].norm() > 0
        grads = []
        for e in (a, b):

            def capture(*args, **kwargs):
                grads.append(flat([p.grad for p in e.ps]).clone())

            handle = e.opt.register_step_pre_hook(capture)
            try:
                e.run(through=1)
            finally:
                handle.remove()
        after, _ = compare_probe(b.net, row, b.spec)
        assert before != after
        assert a.state.history[0]["loss"] == b.state.history[0]["loss"]
        assert torch.equal(grads[0], grads[1]) and torch.equal(flat(a.ps), flat(b.ps))
        assert same(a.opt.state_dict(), b.opt.state_dict()) and same(
            a.state.streams, b.state.streams
        )
        wrong = zero.Engine(Fixture(ref, arm), network(), folder / "kv")
        reject(lambda: wrong.run(resume=True, through=2))
        resumed = zero.Engine(Fixture(kv, arm), network(), folder / "kv")
        resumed.run(resume=True, through=2)
        a.run(resume=True, through=2)
        assert same(a.opt.state_dict(), resumed.opt.state_dict())
        assert torch.equal(flat(a.ps), flat(resumed.ps)) and same(
            a.state.streams, resumed.state.streams
        )
        result["arms"][arm] = dict(
            **counts,
            loss_delta=0,
            raw_grad_delta=0,
            grad_delta=0,
            update_delta=0,
            resumed_delta=0,
            mode_mismatch_rejected=True
        )
    datasets = {p.probe_engine: Fixture(p, "F4") for p in (ref, kv)}
    _, diffs = probe_bench.paired_update(network(), datasets, folder / "paired")
    assert diffs == dict(grad=0, theta=0, loss=0, streams_equal=True)
    result["diagnostic_update"] = diffs
    assert not torch.cuda.is_initialized()
    return result
