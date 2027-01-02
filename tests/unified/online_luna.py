"""Exercise signed-client boundary with injected synthetic transport only."""

import json
import os
import runpy
import tempfile
from pathlib import Path
from unittest.mock import patch

root = Path(__file__).resolve().parents[2]
agent = runpy.run_path(str(root / "scripts/online_final_luna.py"))
Queue = agent["Queue"]
parse = agent["parse_graph"]
row = dict(id="test", problem="fixture", verified_solution="one\ntwo\n")


def mock_reply(parents):
    data = dict(
        status="OK",
        review="checked",
        nodes=[dict(id="A", parents=parents, premise="a", result="b", lines=[0, 1])],
    )
    return dict(
        model=agent["MODEL"],
        choices=[dict(finish_reason="stop", message=dict(content=json.dumps(data)))],
        usage={"prompt_tokens": 50, "completion_tokens": 100},
    )


def test(w):
    events = []

    def post(dest, key, body):
        body = json.loads(body)
        assert body["store"] is False and "tools" not in body
        events.append(body)
        return mock_reply(["A"] if len(events) == 1 else [])

    def client(old):
        return (
            {
                "post": post,
                "payload": lambda *args: json.dumps(dict(stream=False, messages=[])),
            },
            None,
            None,
            lambda x: dict(estimated_usd="0.001", input_tokens=50, output_tokens=100),
        )

    with patch.dict(agent["PILOT"], client=client):
        q = Queue(w, None, {"client": ""})

        def go():
            return q.call(
                w / "calls" / "test",
                "test",
                agent["dag_input"](row),
                "fixture",
                lambda a: parse(row, a),
                "dag",
            )

        assert go() == "OK" and go() == "OK" and len(events) == 2
        p = w / "calls/test"
        d = agent["read"](p / "result.json")["result"]
        assert d["dag"]["nodes"][0]["ref"] == [[0, 3, "one"], [4, 7, "two"]]
        assert agent["expenses"](w / "calls")["usage_usd"] == 0.002
        (p / "1.receipt.json").unlink()
        try:
            go()
        except ValueError:
            pass
        else:
            raise AssertionError("missing raw response")
        (p / "result.json").unlink()
        assert go() == "UNSETTLED" and len(events) == 2
        try:
            q.call(p, "wrong", {}, "fixture", lambda x: x, "dag")
        except ValueError:
            pass
        else:
            raise AssertionError("foreign identity")
    print(
        "PASS synthetic invalid edge, technical retry, spans, identity, cost, no replay on completed/unknown transport"
    )


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    with tempfile.TemporaryDirectory() as d:
        test(Path(d))
