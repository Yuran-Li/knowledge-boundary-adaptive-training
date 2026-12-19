"""No model load or grading. Analytic checks for the four-cell estimator."""

from analyze import contrasts, value, mask, transitions, recovery, outcome, np
from records import repeat


def main():
    from sensitivity import interval

    d = interval([(11, 11), (9, 9), (12, 14), (10, 13)])
    assert (d["gap4096"], d["gap8192_min"], d["gap8192_max"]) == (-2, -4, 1)
    assert (d["recovery_min"], d["recovery_max"]) == (-2, 3)

    a = np.tile([10, 7, 20, 19], (4, 1))
    c = contrasts(a)
    assert (
        c["gap4096"] == -3
        and c["gap8192"] == -1
        and c["recovery_lo"] == c["recovery_hi"] == 2
    )
    mixed = np.array([[0, 1, 0, 1], [1, 0, 1, 0]])
    m = contrasts(mixed)
    assert (
        m["recovery_hi"] == m["recovery_lo"] == 0
        and m["gap8192_lo"] < 0 < m["gap8192_hi"]
    )
    assert (
        value(3, 8, "joint") == 6 / 56
        and value(7, 8, "repeat")
        and not value(3, 4, "all")
    )
    assert not repeat(list(range(512)), r"\boxed{x^{12}}")["tail128"]
    r = repeat([1, 2, 3, 4] * 256, r"\boxed{x^{12}} \boxed{ x^{12} }")
    assert r["tail128"] and r["same_box"] and r["dup8"] > 0.98

    def make(s, t):
        return dict(
            reward=s,
            truncated=t,
            eos=not t,
            parseable=False,
            tail128=bool(t),
            added=100,
            continued=t,
            grade="grading_failure" if s is None else "ok",
        )

    w = make(0, True)
    y = make(1, False)
    u = make(None, True)
    d = {
        ("G2", "a", 0): {4096: w, 8192: y},
        ("C2", "a", 0): {4096: y, 8192: y},
        ("G2", "b", 0): {4096: y, 8192: y},
        ("C2", "b", 0): {4096: w, 8192: u},
    }
    assert mask(d, ["a", "b"], 1, [4096, 8192]) == (["a"], {"grading_failure": 1})
    l, r = list(transitions(d, "group", [("a", 0), ("b", 0)]))
    assert l["wrong_to_correct"] == 1 and r["unknown"] == 1 and r["rescue_pct"] is None
    assert outcome(u) == "unknown" and outcome(make(1, True)) == "correct_cap"
    z = recovery("test", "C2", [(y, w), (w, y), (w, u)])
    assert (
        z["net"] == 0
        and z["again"] == 2
        and z["correct_to_wrong"] == 1
        and z["final_correct_pct"] == 50
    )
    print("Paired DID, score masks, bilateral flows and repetition fixtures passed")


if __name__ == "__main__":
    main()
