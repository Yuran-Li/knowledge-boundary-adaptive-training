"""The frozen RQ2 topological order and RQ3 Zero disclosure contract."""

from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property

from ..baseline import core
from ..common import check, digest, read, sha


@dataclass(frozen=True)
class Graph:
    qid: str
    question: str
    solution_sha: str
    nodes: tuple
    version: str

    @classmethod
    def load(cls, row, path, expected):
        check(sha(path) == expected, "DAG fingerprint")
        obj = read(path)
        check(obj["qid"] == row["id"] and obj["dag"]["status"] == "OK", "DAG identity")
        nodes = obj["dag"]["nodes"]
        for node in nodes:
            check(
                node["ref"]
                and all(
                    0 <= a < b <= len(row["verified_solution"])
                    and row["verified_solution"][a:b] == t
                    for a, b, t in node["ref"]
                ),
                "DAG reference",
            )
        return cls(
            row["id"],
            row["problem"],
            digest(row["verified_solution"].encode()),
            tuple(nodes),
            expected,
        )

    def __post_init__(self):
        check(
            self.version and self.qid and self.question and "<|" not in self.question,
            "DAG metadata",
        )
        check(
            self.nodes and len(self.parents) == len(self.nodes), "duplicate/empty DAG"
        )
        for n in self.nodes:
            check(
                isinstance(n["id"], str)
                and n["id"]
                and len(n["parents"]) == len(self.parents[n["id"]])
                and self.parents[n["id"]] <= self.parents.keys(),
                "parent",
            )
            check(
                n["claim"].strip() and "<|" not in n["claim"] and n["criterion"],
                "unsafe node",
            )
        check(len(self.order) == len(self.nodes), "invalid topology")

    @cached_property
    def parents(self):
        return {n["id"]: frozenset(n["parents"]) for n in self.nodes}

    @cached_property
    def depth(self):
        depths = {}
        while len(depths) < len(self.parents):
            layer = [
                k
                for k, p in self.parents.items()
                if k not in depths and p <= depths.keys()
            ]
            check(layer, "cycle")
            for k in layer:
                depths[k] = 1 + max((depths[p] for p in self.parents[k]), default=0)
        return depths

    @cached_property
    def order(self):
        return tuple(self.depth)

    @cached_property
    def signature(self):
        return digest(
            [self.qid, self.question, self.solution_sha, self.nodes, self.version]
        )

    def reveal(self, labels):
        check(
            labels.keys() == self.parents.keys()
            and set(labels.values()) <= {"YES", "NO", "PARTIAL"},
            "incomplete judgment",
        )
        r = set()
        for k in self.order:
            if labels[k] == "YES" and self.parents[k] <= r:
                r.add(k)
        return frozenset(r), frozenset(
            k for k in self.order if k not in r and self.parents[k] <= r
        )

    def render(self, visible):
        check(
            visible
            and set(visible) <= self.parents.keys()
            and all(self.parents[k] <= set(visible) for k in visible),
            "nonclosed disclosure",
        )
        ids = {k: i + 1 for i, k in enumerate(k for k in self.order if k in visible)}
        text = {n["id"]: n["claim"].strip() for n in self.nodes}
        return "\n".join(
            f"[{i}] {text[k]}"
            + (
                " (requires "
                + ", ".join(f"[{j}]" for j in sorted(ids[p] for p in self.parents[k]))
                + ")"
                if self.parents[k]
                else ""
            )
            for k, i in ids.items()
        )

    def static(self):
        # Fixed before replay: expose all roots, independent of student outcomes.
        return frozenset(k for k, p in self.parents.items() if not p)


def load_bank(rows, manifest, *, complete=True, graph_root=None):
    """One entry per frozen question. Relative graph paths and per-source checksums."""
    from ..common import local

    index = read(manifest)
    check(index["schema"] == "rq2-dag/1", "bank schema")
    byid = {r["id"]: r for r in rows}
    check(
        len(byid) == len(rows) and index["graphs"].keys() <= byid.keys(),
        "foreign graph",
    )
    if complete:
        check(
            len(rows) == 1024 and index["graphs"].keys() == byid.keys(), "missing DAGs"
        )
    bank = {}
    for q, item in index["graphs"].items():
        row = byid[q]
        check(
            item["source"] == digest([row["problem"], row["verified_solution"]]),
            "source mismatch",
        )
        bank[q] = Graph.load(
            row, local(graph_root or manifest.parent, item["file"]), item["sha"]
        )
    return bank


class Prompts:
    def __init__(self, tok, wrapper):
        self.tok = tok
        self.wrapper = wrapper
        self.cache = {}

    def encode(self, text):
        return core.encode(self.tok, core.Q, text)

    def get(self, g, s):
        key = g.signature, frozenset(s)
        if key not in self.cache:
            text = g.render(s)
            length = len(self.tok.encode(text, add_special_tokens=False).ids)
            self.cache[key] = (self.encode(g.question + self.wrapper + text), length)
        return self.cache[key]


def matched(g, sets, weights, prompts):
    """Equal-weight L1 deviations for ordinary and supervision-weighted exposure."""
    check(len(sets) == len(weights) == 8 and min(weights) > 0, "matched G8")
    candidates = set(map(frozenset, sets))
    if len(candidates) == 1:
        g.render(sets[0])
        return frozenset(sets[0])
    dims = {s: (len(s), prompts.get(g, s)[1]) for s in candidates}
    scales = len(g.order), prompts.get(g, g.order)[1]

    def score(s):
        cost = Fraction()
        for ws in ([1] * 8, weights):
            for j, scale in enumerate(scales):
                cost += Fraction(
                    abs(
                        sum(
                            w * (dims[s][j] - dims[frozenset(v)][j])
                            for w, v in zip(ws, sets)
                        )
                    ),
                    sum(ws) * scale,
                )
        return cost, tuple(i for i, k in enumerate(g.order) if k in s)

    return min(candidates, key=score)
