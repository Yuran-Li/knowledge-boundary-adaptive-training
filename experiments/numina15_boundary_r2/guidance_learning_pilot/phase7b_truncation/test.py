"""CPU-only guardrails, including EOS at the cap and recovery collisions."""

from shared import *


def reject(fn, *args):
    try:
        fn(*args)
    except (AssertionError, FileExistsError):
        return
    raise ValueError("accepted invalid fixture")


def main():
    import test_analysis

    test_analysis.main()
    from score import budgets

    assert list(budgets({"ids": [7] * 2050}).values()) == [1024, 2048, 2050, 2050]
    assert list(budgets({"ids": [7] * 4096}).values()) == [1024, 2048, 3072, 4096]
    assert list(budgets({"ids": [151645]}).values()) == [1] * 4

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "response.json"
        with (
            lock(p.with_suffix(".lock")) as first,
            lock(p.with_suffix(".lock")) as second,
        ):
            assert first and not second
        save(p, [1])
        reject(save, p, [2])
        assert read(p) == [1]
    r = dict(
        prompt_ids=[151644, 1],
        token_ids=[5] * 4096,
        finish_reason="length",
        id="q",
        checkpoint="C2",
        sample_index=2,
        continuation_seed=seed("q", 2),
    )
    x = prefix(r)
    assert x == [151644, 1] + [5] * 4096
    y = dict(
        id="q",
        j=2,
        arm="C2",
        seed=seed("q", 2),
        ids=[151645],
        finish="stop",
        prefix_sha=hashlib.sha256(bytes_ids(x)).hexdigest(),
    )
    verify_output(r, y)
    for k, v in [
        ("j", 1),
        ("arm", "G2"),
        ("ids", [151645, 2]),
        ("seed", 1),
        ("prefix_sha", ""),
    ]:
        reject(verify_output, r, dict(y, **{k: v}))
    reject(check_end, [2] * 4095, "length")
    reject(check_end, [2] * 4097, "length")
    reject(prefix, dict(r, finish_reason="stop"))
    reject(prefix, dict(r, token_ids=[5] * 4095 + [151645]))
    assert seed("q", 2) == seed("q", 2) != seed("q", 3)
    print("CPU prefix, end, adapter key, seed, atomic collision and lock tests passed")


if __name__ == "__main__":
    main()
