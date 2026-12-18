"""Synthetic arithmetic checks and internal consistency of the exploratory output."""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from diagnose import levels, limits, sample_means


def synthetic():
    vectors = [
        np.array([0.0, 0.009, 0.01, 0.049, 0.05, 0.08, 0.2, 0.75]),
        np.full(8, 0.9),
        np.zeros(12),
        np.array([0.001, 0.004, 0.06]),
    ]
    for arrays in [[v] for v in vectors] + [vectors]:
        lmt = limits(
            pd.DataFrame(
                [
                    dict(
                        bins=np.histogram(v, bins=np.linspace(0, 1, 11))[0],
                        tokens=len(v),
                        minimum=min(v),
                        maximum=max(v),
                        mean_weight=v.mean(),
                    )
                    for v in arrays
                ]
            )
        )
        w = np.concatenate(arrays)
        assert lmt["sd_lower"] <= w.std() <= lmt["sd_upper"]
        for cutoff in [1, 5]:
            pct = 100 * (w < cutoff / 100).mean()
            assert (
                lmt[f"lt{cutoff:02}_lower_pct"] <= pct + 1e-10
                and pct <= lmt[f"lt{cutoff:02}_upper_pct"] + 1e-10
            )
    assert levels(np.arange(9)).tolist() == [0, 1, 2, 2, 3, 3, 3, 3, 4]
    a = np.array([[1.0, 10.0], [2.0, 20.0], [4.0, 40.0]])
    rng = np.random.default_rng(42)
    assert np.allclose(sample_means(a), a[rng.integers(3, size=(10000, 3))].mean(1))


def verify(path):
    def read(name):
        return pd.read_csv(path / (name + ".csv"))

    f = read("questions")
    t = f[f.direct]
    assert f.id.is_unique and f.P.sum() == 402 and len(t) == 456
    assert np.allclose(t.uniform_ce + t.selection, t.weighted_ce)
    assert (t.filter(regex="^bin_").sum(axis=1) == t.tokens).all()
    assert (t.selection > 0).sum() == 454
    exclusive = f[f.P & f.A_exclusive_observed.eq(True)]
    assert len(exclusive) == 23 and (exclusive.A_route == "SFT").sum() == 17
    assert len(exclusive[exclusive.direct & (exclusive.A_route == "SFT")]) == 15
    for _, row in read("acquisition_pairs").iterrows():
        assert row.both + row.only_first + row.only_second + row.neither == row.n
        assert np.isclose(row.jaccard, row.both / (row.n - row.neither))
    for _, g in read("acquisition_transitions").groupby(["sample", "first", "second"]):
        assert len(g) == 5 and g.iloc[:, -5:].values.sum() == g.n.iloc[0]
    s = read("retention_states")
    assert (s.correct + s.wrong + s.unparsed == s.draws).all()
    z = read("forgetting")
    assert (z.gain - z.lost == z.net).all() and (
        z.net_wrong + z.net_unparsed == z.net
    ).all()
    for r in z.itertuples():
        domain = s[s.domain == r.domain].set_index("arm")
        assert domain.at[r.end, "correct"] - domain.at[r.start, "correct"] == r.net
    for f in path.glob("*.md"):
        raw = f.read_text()
        assert "{{" not in raw
        for loc in re.findall(r"\]\(([^)]+)\)", raw):
            assert (path / loc).is_file(), loc
    for n in range(1, 4):
        for ext, sig in [("png", b"\x89PNG"), ("pdf", b"%PDF")]:
            assert (path / f"figures/Figure_{n:02}.{ext}").read_bytes().startswith(sig)


if __name__ == "__main__":
    synthetic()
    if len(sys.argv) > 1:
        verify(Path(sys.argv[1]))
    print("Diagnostic checks passed")
