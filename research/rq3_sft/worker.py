"""Two logical examples using the Zero replica transport, one writer and AdamW."""

import os
import sys
import signal
import ctypes
import time
import contextlib
from pathlib import Path

if __name__ == "__main__":
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != int(
        sys.argv[1]
    ):
        raise SystemExit(1)
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import expert
import torch
import parallel
import f4
from tools import flat, parameters, check


def run_groups(net, shared, version, assignments, spec, chunk, denom, source):
    check(source == expert.pin(), "replica code")
    ps = parameters(net)
    rng = torch.cuda if ps[0].is_cuda else torch
    state = rng.get_rng_state()
    net.train()
    out = []
    try:
        for rank, row, stream in assignments:
            check(row["rank"] == rank and rank in (0, 1), "rank")
            net.zero_grad(set_to_none=True)
            rng.set_rng_state(parallel.decode(stream))
            stats = expert.backward(net, row, spec, chunk, denom)
            check(
                all((p.grad is not None) == p.requires_grad for p in net.parameters()),
                "LoRA grads",
            )
            shared[rank].copy_(flat([p.grad for p in ps]))
            out.append(
                dict(
                    rank=rank,
                    key=row["key"],
                    stream=parallel.wire(rng.get_rng_state()),
                    stats=stats,
                )
            )
    finally:
        net.zero_grad(set_to_none=True)
        rng.set_rng_state(state)
    return out


class Team(parallel.Team):
    # Reuse the sealed socketpair, memfd, parent death handling and version barrier.
    __enter__ = f4.bind(parallel.Team.__enter__, __file__=__file__)

    def compute(self, e, parts, n):
        check(
            self.ready
            and self.count in (1, 2)
            and self.count == len(self.workers) + 1
            and [len(x) for x in parts] == [1, 1, 0, 0],
            "expert pair",
        )
        if self.version != e.state.version:
            self.install(e.ps, e.state.version)
        rows = [parts[i][0] for i in (0, 1)]
        denom = sum(r["N"] for r in rows)

        def work(indices):
            return (
                [(i, rows[i], parallel.wire(e.state.streams[i])) for i in indices],
                e.data.spec,
                e.cfg["logits_chunk"],
                denom,
                expert.pin(),
            )

        start = time.monotonic()
        if self.workers:
            self.workers[0][1].send(("run", self.version, *work([1])))
        replies = run_groups(
            self.net, self.shared, self.version, *work([0] if self.workers else [0, 1])
        )
        if self.workers:
            replies += self.receive(
                self.workers[0], "result", self.version, start + self.timeout
            )[2]
        streams = list(e.state.streams)
        for i, (v, r) in enumerate(zip(replies, rows, strict=True)):
            check(
                v["rank"] == i
                and v["key"] == r["key"]
                and v["stats"]["valid"] == r["N"],
                "worker receipt",
            )
            streams[i] = parallel.decode(v["stream"])
        self.profile = dict(
            seconds=time.monotonic() - start, devices=list(self.devices)
        )
        self.rows = [
            dict(qid=r["qid"], key=r["key"], N=r["N"], rank=r["rank"]) for r in rows
        ]
        return list(self.shared[:2]), streams, [v["stats"] for v in replies]


if __name__ == "__main__":
    with contextlib.closing(parallel.Channel(int(sys.argv[2]))) as pipe:
        f4.bind(parallel.serve, __file__=__file__, run_groups=run_groups)(
            pipe, int(sys.argv[3]), int(sys.argv[4])
        )
