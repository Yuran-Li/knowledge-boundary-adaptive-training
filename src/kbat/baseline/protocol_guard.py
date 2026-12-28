"""Authenticate the native scorer, router implementation and live input closure."""
from ..common import ROOT, check, digest, read, sha, local
from ..evaluation.score import distribution
from .core import asset, cfg, private, integrity


def verify(model):
    integrity()
    lock = read(ROOT / "configs/research/native-b-v1.json")
    for name, expected in lock["source"].items():
        check(sha(local(ROOT, name)) == expected, "Native-Minimal/B changed: " + name)
    pin = asset(model + "/reward_pin.json")
    rule = read(pin)
    check(sha(pin) == lock["pin"] and digest(rule) == cfg(model)["reward"] == lock["rule"],
          "reward rule fingerprint mismatch")
    check((rule["route"], rule["name"], rule["config"]["lib"]) == ("B", "Native-Minimal", "mv080"),
          "unexpected reward or router")
    for name, expected in lock["distributions"].items():
        check(sha(distribution(name, private()) / "distribution.json") == expected, name)
    root = private() / "data/train" / cfg("common")["dataset"]
    for name, expected in lock["data"].items():
        check(sha(local(root, name)) == expected, "training identity mismatch: " + name)
    check(cfg("common")["route"] == "B" and cfg("common")["reward_version"] == rule["name"],
          "protocol drift")
    return digest(lock)
