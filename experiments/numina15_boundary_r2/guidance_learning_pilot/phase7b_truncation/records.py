"""Token-level checks and compact per-response audit rows. No inference imports."""

from shared import *
import re
from collections import Counter
from score import budgets


def boxes(s):
    # Balanced, complete boxes only. Whitespace removed, no algebraic canonicalization.
    for m in re.finditer(r"\\boxed\s*\{", s):
        depth = 1
        for i in range(m.end(), len(s)):
            if s[i - 1] == "\\":
                continue
            depth += int(s[i] == "{") - int(s[i] == "}")
            if not depth:
                val = "".join(s[m.end() : i].split())
                if val:
                    yield val
                break


def repeat(ids, text):
    # Exact bytes of uint32 tokens, on token boundaries only. Sample tail
    # anchors every 32 tokens. A positive requires three disjoint 128-token copies.
    ids = ids[:-1] if ids[-1] in EOS else ids
    raw = bytes_ids(ids)
    total = max(0, len(ids) - 7)
    uniq = len({raw[i : i + 32] for i in range(0, 4 * total, 4)})
    tail = raw[-4096:]
    flag = False
    for start in range(0, len(tail) - 511, 128):
        key = tail[start : start + 512]
        i = n = 0
        while n < 3:
            j = tail.find(key, i)
            if j < 0:
                break
            if j % 4:
                i = j + 1
                continue
            i = j + 512
            n += 1
        if n >= 3:
            flag = True
            break
    b = list(boxes(text))
    return dict(
        dup8=1 - uniq / total if total else 0,
        tail128=flag,
        box_count=len(b),
        same_box=len(set(b)) < len(b),
    )


def base_file(a, plan):
    path = ROOT / f"original-{a}.json"
    if path.exists():
        cache = read(path)
        assert cache["plan"] == sha(ROOT / "preflight.json")
        return cache["data"]
    data = []
    for dom in DOMAINS:
        for p in sorted((ARMS[a] / "evaluation" / a / dom).glob("*.jsonl")):
            gpath = p.with_suffix(".grades")
            assert plan["raw"][str(p.relative_to(ARMS[a]))] == [sha(p), sha(gpath)]
            for r, g in zip(rows(p), rows(gpath), strict=True):
                ids = r["token_ids"]
                data.append(
                    dict(
                        **g,
                        arm=a,
                        domain=dom,
                        region=r["region"],
                        original_seed=r["seed"],
                        original_length=len(ids),
                        raw_finish=r["finish_reason"],
                        eos=ids[-1] in EOS,
                        **repeat(ids, r["text"]),
                    )
                )
    assert len(data) == 10800
    save(path, dict(plan=sha(ROOT / "preflight.json"), data=data))
    return data


def original(plan):
    return {
        (r["arm"], r["id"], r["sample_index"]): r
        for a in ARMS
        for r in base_file(a, plan)
    }


def suffix_meta(name, plan, raw_sha, grade_sha, tok):
    suffix = ROOT / "suffix" / f"{name}.json"
    grades = ROOT / "graded" / suffix.name
    assert sha(suffix) == raw_sha and sha(grades) == grade_sha
    gs = read(grades)
    assert gs["source"] == raw_sha
    for r, y, g in zip(
        inputs(name, plan), read(suffix)["items"], gs["items"], strict=True
    ):
        verify_output(r, y)
        assert (r["id"], y["j"]) == (g["id"], g["j"])
        assert set(map(int, g["scores"])) == set(budgets(y).values())
        full = full_text(tok, r, y)
        n = len(y["ids"])
        assert (
            hashlib.sha256(full.encode()).hexdigest() == g["scores"][str(n)]["text_sha"]
        )
        yield (
            (y["arm"], r["id"], y["j"]),
            dict(
                new_seed=y["seed"],
                eos=y["ids"][-1] in EOS,
                raw_finish=y["finish"],
                added=n,
                scores=g["scores"],
                **repeat(r["token_ids"] + y["ids"], full),
            ),
        )


def gather(plan):
    base = original(plan)
    assert len(base) == 21600
    inf = read(ROOT / "inference.json")["digests"]
    grades = read(ROOT / "scoring.json")["digests"]
    assert inf.keys() == grades.keys() == plan["shards"].keys()
    tok = tokenizer()
    suffix = {}
    for name in inf:
        for key, value in suffix_meta(name, plan, inf[name], grades[name], tok):
            assert key not in suffix
            suffix[key] = value
    assert len(suffix) == plan["count"] and set(suffix) == {
        k for k, r in base.items() if not r["eos"]
    }
    for k, r in base.items():
        r.update(
            added=0, new_seed=None, total=r["original_length"], continued=k in suffix
        )
        r["failure"] = r["grade"] == "grading_failure"
        r["truncated"] = not r["eos"]
        caps = {4096: r}
        if k in suffix:
            s = suffix[k]
            scores = s.pop("scores")
            for cap in BUDGETS[1:]:
                added = min(cap - 4096, s["added"])
                g = scores[str(added)]
                assert (r["grade"] == "ungradable_reference") == (
                    g["grade"] == "ungradable_reference"
                )
                eos = s["eos"] and s["added"] == added
                row = dict(r, **s) if cap == 8192 else dict(r)
                row.update(
                    {
                        j: g[j]
                        for j in ("parseable", "grade", "reward", "extracted_answer")
                    }
                )
                row.update(
                    total=4096 + added,
                    added=added,
                    raw_finish=g["finish"],
                    eos=eos,
                    truncated=not eos,
                    new_seed=s["new_seed"],
                    failure=g["grade"] == "grading_failure",
                )
                caps[cap] = row
        else:
            caps.update({cap: r for cap in BUDGETS[1:]})
        yield k, caps


if __name__ == "__main__":
    data = original(read(ROOT / "preflight.json"))
    print(len(data), Counter((k[0], r["eos"]) for k, r in data.items()))
