"""Pre-clipping, loss-minimizing gradients. All scalar probes share one starting state."""

import math

import torch

from ..objectives import unpack


def coefficients(m, z, lam):
    if min(m, z, lam) < 0 or not math.isfinite(lam):
        raise ValueError("negative exposure")
    a, b = (m / (m + z), z / (m + z)) if m + z else (0.0, 0.0)
    result = dict(
        pure=(float(m > 0), 0.0),
        native_joint=(a, lam * b),
        separate=(float(m > 0), lam * float(z > 0)),
        preserve_grpo=(float(m > 0), lam * b),
        diluted=(a, 0.0),
    )
    if m:
        result["rescaled"] = (1.0, lam * z / m)
    return result


def geometry(gg, dd, gd, a, b):
    """Gram calculation in double precision. D regressor is never pre-clipped."""
    norm = math.sqrt(max(0.0, a * a * gg + 2 * a * b * gd + b * b * dd))
    pg = a * gg + b * gd
    pd = a * gd + b * dd
    return dict(
        norm=norm,
        cos=pg / (norm * math.sqrt(gg)) if norm and gg else None,
        distance=math.sqrt(
            max(0.0, (a - 1) ** 2 * gg + b * b * dd + 2 * (a - 1) * b * gd)
        ),
        R_G=pg / gg if gg else None,
        R_D=pd / dd if dd else None,
        ratio=b * math.sqrt(dd / gg) / a if a and gg else None,
        reversed=int(pg < 0),
        dG=-pg,
        dD=-pd,
    )


def moment_step(x, g, m, v, n, group):
    """Isolated next parameter delta. Never alias or update the source tensors."""
    b1, b2 = group["betas"]
    lr = group["lr"]
    m1 = m.lerp(g, 1 - b1)
    v1 = v.mul(b2).addcmul_(g, g, value=1 - b2)
    denom = v1.sqrt().div_(math.sqrt(1 - b2 ** (n + 1))).add_(group["eps"])
    return (
        x.mul(1 - lr * group["weight_decay"])
        .addcdiv_(m1, denom, value=-lr / (1 - b1 ** (n + 1)))
        .sub_(x)
    )


def dot(x, y):
    # Avoid allocating a full 1 GiB FP64 reduction buffer for each projection.
    if x.ndim == 1 and x.numel() > 2**19:
        return math.fsum(
            float((a * b).sum(dtype=torch.float64))
            for a, b in zip(x.split(2**19), y.split(2**19), strict=True)
        )
    return float((x * y).sum(dtype=torch.float64))


def norm(x):
    return math.sqrt(dot(x, x))


def clip(t, ps):
    for p, v in zip(ps, unpack(t, ps), strict=True):
        p.grad = v
    before = float(torch.nn.utils.clip_grad_norm_(ps, 0.1, error_if_nonfinite=True))
    return before, min(1.0, 0.1 / (before + 1e-6))


def simulate(t, ps, m, v, step, group):
    # Fresh per-parameter result and immutable optimizer inputs for every counterfactual.
    return torch.cat(
        [
            moment_step(x, g, u, w, step, group).flatten()
            for x, g, u, w in zip(ps, unpack(t, ps), m, v, strict=True)
        ]
    )


def effective(delta, ps, scale):
    chunks = unpack(delta, ps)
    sq = 0.0
    for i in range(0, len(ps), 2):
        a, b = ps[i : i + 2]
        da, db = chunks[i : i + 2]
        # d(BA)=[B,dB] @ [dA; A+dA]. Use rank-space traces.
        l = torch.cat([b, db], 1)
        r = torch.cat([da, a + da], 0)
        sq += dot(l.T @ l, r @ r.T)
    return math.sqrt(max(0.0, sq)) * scale


def compare(gs, ps, m, v, step, group, row, grid, effective_lora=True):
    G = gs["G"]
    gg = dot(G, G)
    ref = G.clone()
    _, sg = clip(ref, ps)
    base = simulate(ref, ps, m, v, step, group)
    bn = norm(base)
    base_g = dot(base, G)
    ref_sq = dot(ref, ref)
    assert gg > 0 and bn > 0
    baseline = effective(base, ps, 2.0) if effective_lora else None
    geometry_rows = []
    stats = []
    for method, D in gs.items():
        if method == "G":
            continue
        base_d = dot(base, D)
        dd = dot(D, D)
        gd = dot(G, D)
        cos = gd / math.sqrt(gg * dd)
        tag = dict(
            source=row["source"],
            step=row["step"],
            method=method,
            M=row["M"],
            Z=row["Z"],
            state="historical" if row["source"] == "m1f" else "B0_zero_moments",
        )
        geometry_rows.append(
            dict(
                **tag,
                norm_G=math.sqrt(gg),
                norm_D=math.sqrt(dd),
                relative=math.sqrt(dd / gg),
                dot=gd,
                cos=cos,
                negative=int(cos < 0),
                projection=gd / gg,
                signed_length=gd / math.sqrt(gg),
                orthogonal=math.sqrt(max(0, dd - gd**2 / gg)),
                orthogonal_energy=1 - cos * cos,
            )
        )
        for equal in [False, True]:
            if equal and len(gs) == 2:
                continue
            for lam in grid if not equal else [1.0]:
                for method0, (a, b) in coefficients(row["M"], row["Z"], lam).items():
                    if equal and method0 not in (
                        "native_joint",
                        "separate",
                        "preserve_grpo",
                    ):
                        continue
                    if method0 in ("pure", "diluted") and lam != 1.0:
                        continue
                    b *= math.sqrt(gg / dd) if equal else 1.0
                    raw = geometry(gg, dd, gd, a, b)
                    g = G.mul(a).add_(D, alpha=b)
                    # Audit the actual vector before native FP32 clipping. The optimizer
                    # still consumes the original clip_grad_norm_ result, including its
                    # CPU reduction roundoff. Do not change the numerical check tolerance.
                    verified = float(torch.linalg.vector_norm(g, dtype=torch.float64))
                    tol = 1e-5 * max(1.0, raw["norm"])
                    assert abs(verified - raw["norm"]) <= tol
                    before, shrink = clip(g, ps)
                    assert (shrink < 1.0) == (verified + 1e-6 > 0.1)
                    if abs(before - raw["norm"]) > tol:
                        print(
                            "CPU_norm_drift",
                            row["source"],
                            row["step"],
                            method,
                            method0,
                            lam,
                            equal,
                            before,
                            verified,
                            raw["norm"],
                            flush=True,
                        )
                    delta = (
                        base
                        if (a == 1 and b == 0)
                        else simulate(g, ps, m, v, step, group)
                    )
                    dn = norm(delta)
                    assert dn > 0 and torch.isfinite(delta).all()
                    lora = (
                        effective(delta, ps, 2.0)
                        if effective_lora and lam == 1.0 and not equal
                        else None
                    )
                    shared_dot = dot(delta, base)
                    delta_g = dot(delta, G)
                    stats.append(
                        dict(
                            **tag,
                            scheme=method0,
                            lam=lam,
                            equal=int(equal),
                            a=a,
                            b=b,
                            **raw,
                            clip_scale=shrink,
                            clip=int(shrink < 1),
                            clipped_norm=norm(g),
                            clip_R_G=dot(g, G) / gg,
                            clip_R_D=dot(g, D) / dd,
                            clip_rel_G=dot(g, ref) / ref_sq,
                            clip_distance=norm(g - ref),
                            adam_norm=dn,
                            adam_ratio=dn / bn,
                            adam_cos=shared_dot / (dn * bn),
                            adam_distance=norm(delta - base),
                            adam_R_G=shared_dot / bn**2,
                            adam_dG=delta_g,
                            adam_dD=dot(delta, D),
                            base_dG=base_g,
                            base_dD=base_d,
                            adam_retention=delta_g / base_g if base_g else None,
                            effective_lora=lora,
                            base_effective=baseline,
                        )
                    )
                    del delta, g
    return geometry_rows, stats
