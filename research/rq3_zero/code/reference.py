import hashlib, json, numpy as np, math
from fractions import Fraction


def hash_value(v):
    if not isinstance(v, bytes):
        v = json.dumps(v, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(v).hexdigest()


def scalar(g, n, a, y, qa, pa, py, L, single=False):
    if abs(g) < 2 or not n:
        return False, 1.0, 1.0
    r = L / (2.5 if g < 0 else 1)
    old = r * math.exp(1 - r)
    const = np.float32 if single else float
    B = bool(
        g <= -2
        and a != y
        and qa >= const(math.log(0.5))
        and pa <= const(math.log(0.2))
        and py > pa
        and 0 <= L < 2.5
    )
    return B, old, 1.0 if B else old


def audit_row(row, ref, step, slot, q, chunk):
    n = row["N"]
    assert (
        row["qid"] == q
        and row["arm"] == "F4"
        and row["slot"] == slot % 8
        and row["rank"] == slot % 4
    )
    assert n == len(row["y"]) == sum(row["mask"])
    h = hashlib.sha256()
    count = 0
    for start in range(0, len(row["y"]), chunk):
        piece = row["y"][start : start + chunk]
        i = np.arange(start, start + len(piece), dtype="<i4")
        h.update(
            np.column_stack([i, i + len(row["x"]) - 1, i + len(row["u"]) - 1, piece])
            .astype("<i4")
            .tobytes()
        )
        count += len(piece)
    observed = dict(
        step=step,
        rank=slot % 4,
        slot=slot % 8,
        arm="F3",
        key=row["key"],
        u=hash_value(row["u"]),
        x=hash_value(row["x"]),
        mask=hash_value(bytes(row["mask"])),
        y=hash_value(row["y"]),
        align=h.hexdigest(),
        N=n,
        denom=16 * n,
    )
    assert observed == ref
    return Fraction(count, observed["denom"])


def formula(s, t, j):
    x = np.asarray(s, dtype=float)[j]
    v = np.asarray(t, dtype=float)[j]
    logp = x - np.logaddexp.reduce(x)
    logq = v - np.logaddexp.reduce(v)
    q = np.exp(logq)
    raw = q * (logq - logp)
    active = np.where(raw > 0.06, 0, q)
    grad = np.zeros_like(s, dtype=float)
    grad[j] = np.exp(logp) * sum(active) - active
    return math.fsum(np.minimum(raw, 0.06)), grad, int(sum(raw > 0.06))


def analytic(x, t, ids, cap):
    X = np.array(x, dtype="d")[ids]
    T = np.array(t, dtype="d")[ids]
    lq = T - np.logaddexp.reduce(T)
    lp = X - np.logaddexp.reduce(X)
    q = np.exp(lq)
    p = np.exp(lp)
    r = q * (lq - lp)
    g = np.zeros(len(x))
    if cap is None:
        g[ids] = p - q
    else:
        active = np.where(r > cap, 0, q)
        g[ids] = p * math.fsum(active) - active
    return math.fsum(r if cap is None else np.minimum(cap, r)), g, int((r > 0.06).sum())
