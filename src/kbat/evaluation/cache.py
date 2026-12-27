import sqlite3, orjson, zstandard, os, contextlib
from ..common import ROOT, read, sha, check, digest, local
from .protocol import CONFIG, score_key, validate


class Cache:
    def __init__(self, sandbox=None, *, baseline=None):
        self.gemma = baseline == "gemma3-4b-it"
        if baseline:
            check(
                not sandbox and baseline in ("qwen3-4b", "gemma3-4b-it"),
                "cache namespace",
            )
            sandbox = ROOT / "cache/kbat1024" / baseline
        self.banks = {}
        self.records = {}
        self.conflicts = set()
        self.seals = {}
        self.path = local(
            sandbox or ROOT, "live.sqlite" if sandbox else "cache/eval/live.sqlite"
        )
        if sandbox and not baseline:
            check(
                (ROOT / "runs/integration") in sandbox.resolve().parents
                and sandbox.resolve() == sandbox.absolute(),
                "sandbox path",
            )
        pins = (
            {}
            if baseline
            else (
                read(CONFIG / "banks.json")
                if not sandbox
                else (
                    read(sandbox / "banks.json")
                    if (sandbox / "banks.json").exists()
                    else {}
                )
            )
        )
        for name, pin in pins.items():
            p = local(sandbox or ROOT / "cache/eval", f"{name}/v1")
            if not p.exists():
                continue
            seal = local(p, "seal.json")
            check(sha(seal) == pin, "cache seal " + name)
            d = read(seal)
            for k, v in d["files"].items():
                check(sha(local(p, k)) == v, "cache digest " + k)
            self.seals[name] = pin
            self.banks[name] = (p / "answers.zst").open("rb")
            with (p / "slots.jsonl").open("rb") as stream:
                count = 0
                for line in stream:
                    z = orjson.loads(line)
                    key = z["key"]
                    if (
                        key in self.records
                        and self.records[key]["output"] != z["output"]
                    ):
                        self.conflicts.add(key)
                    self.records[key] = dict(z, bank=name)
                    count += 1
                check(count == d["count"], "bank count")
        self.dec = zstandard.ZstdDecompressor()
        self.live = {}
        self.scores = {}
        if self.path.exists():
            with contextlib.closing(
                sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
            ) as db:
                for k, status, owner, content, checksum in db.execute(
                    "select key,status,owner,content,checksum from generation"
                ):
                    self.live[k] = (status, owner, content)
                    if (
                        k in self.records
                        or status not in ("done", "inflight")
                        or (
                            status == "done"
                            and (not content or digest(content) != checksum)
                        )
                    ):
                        self.conflicts.add(k)
                self.scores = {
                    k: orjson.loads(s)
                    for k, s in db.execute("select key,data from scores")
                }

    def close(self):
        for f in self.banks.values():
            f.close()

    @contextlib.contextmanager
    def transaction(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute(
                "create table if not exists generation(key text primary key,status text,owner text,content blob,checksum text)"
            )
            db.execute(
                "create table if not exists scores(key text primary key,data blob)"
            )
            db.execute("begin immediate")
            yield db

    def claim(self, key, owner):
        if key in self.records or key in self.conflicts:
            return False
        with self.transaction() as db:
            return (
                db.execute(
                    "insert or ignore into generation values (?,'inflight',?,NULL,NULL)",
                    (key, owner),
                ).rowcount
                == 1
            )

    def register(self, keys, owner):
        """Record externally assigned slots as one transaction. Never auto-expire."""
        check(
            keys and not (set(keys) & (self.records.keys() | self.conflicts)),
            "external scope",
        )
        with self.transaction() as db:
            for k in keys:
                db.execute(
                    "insert or ignore into generation values (?,'inflight',?,NULL,NULL)",
                    (k, owner),
                )
                check(
                    db.execute(
                        "select status,owner from generation where key=?", (k,)
                    ).fetchone()
                    == ("inflight", owner),
                    "external claim conflict",
                )

    def finish(self, key, owner, y, cap):
        validate(y, cap, gemma=self.gemma)
        with self.transaction() as db:
            check(
                db.execute(
                    "update generation set status='done',content=?,checksum=? where key=? and owner=? and status='inflight'",
                    (orjson.dumps(y), digest(orjson.dumps(y)), key, owner),
                ).rowcount
                == 1,
                "claim mismatch",
            )

    def put_score(self, key, g):
        with self.transaction() as db:
            db.execute(
                "insert or ignore into scores values (?,?)", (key, orjson.dumps(g))
            )
            check(
                orjson.loads(
                    db.execute(
                        "select data from scores where key=?", (key,)
                    ).fetchone()[0]
                )
                == g,
                "score conflict",
            )

    def answer(self, rec):
        if "bank" not in rec:
            return orjson.loads(self.live[rec["key"]][2])
        start, size = rec["span"]
        f = self.banks[rec["bank"]]
        payload = self.dec.decompress(os.pread(f.fileno(), size, start))
        check(digest(payload) == rec["output"], "answer digest")
        return orjson.loads(payload)

    def lookup(self, key, r, cfg, prefix=None):
        if key in self.conflicts:
            return "conflict", None
        rec = self.records.get(key)
        if not rec:
            if key not in self.live:
                return "missing", None
            status, owner, data = self.live[key]
            if status != "done":
                return status, None
            y = orjson.loads(data)
            eos = validate(y, r["cap"])
            rec = dict(
                key=key,
                output=digest(data),
                tokens=len(y["token_ids"]),
                eos=eos,
                truncated=not eos,
                finish=y["finish_reason"],
            )
        sk = score_key(key, rec["output"], r, cfg, prefix)
        if sk == rec.get("score_key"):
            return "hit", rec
        if sk in self.scores:
            base = {
                k: v
                for k, v in rec.items()
                if k
                not in (
                    "review",
                    "raw_correct",
                    "status",
                    "correct",
                    "parsed",
                    "score_key",
                )
            }
            return "hit", dict(base, **self.scores[sk], score_key=sk)
        return "score_only", {
            k: v
            for k, v in rec.items()
            if k
            not in ["correct", "raw_correct", "review", "parsed", "status", "score_key"]
        } | dict(score_key=sk)
