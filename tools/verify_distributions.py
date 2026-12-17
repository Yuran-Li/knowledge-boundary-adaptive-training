"""Offline verification of the two Math-Verify paths. No grader inputs or evaluation."""
from pathlib import Path
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROBE = r"""
import base64, csv, hashlib, importlib.metadata as md, json, sys
from pathlib import Path
expected, override = sys.argv[1:]
if override:
    sys.path.insert(0, override)
import math_verify
dist = md.distribution("math-verify")
root = Path(dist.locate_file("")).resolve()
if dist.version != expected or (override and root != Path(override).resolve()):
    raise RuntimeError("wrong distribution or package directory")
if Path(math_verify.__file__).resolve().parent != root/"math_verify":
    raise RuntimeError("shadowed math_verify")
lock = json.load(sys.stdin)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
for path, checksum in lock["files"].items():
    if sha(root/path) != checksum:
        raise RuntimeError("wheel payload mismatch: " + path)
if any(str(p.relative_to(root)) not in lock["files"] for p in (root/"math_verify").rglob("*.py")):
    raise RuntimeError("unexpected package source")
record = root/("math_verify-"+expected+".dist-info")/"RECORD"
for name, value, size in csv.reader(record.open()):
    if not value:
        continue
    digest = hashlib.sha256((root/name).read_bytes()).digest()
    if value != "sha256="+base64.urlsafe_b64encode(digest).decode().rstrip("="):
        raise RuntimeError("invalid RECORD")
print("Math-Verify", expected, "wheel payload OK; RECORD", sha(record),
      "server match" if sha(record)==lock["server_record_sha256"] else "different installer metadata")
"""


def main():
    lock = json.loads((ROOT/"configs/math_verify.lock.json").read_text())
    omni = json.loads(Path(os.environ["KBAT_OMNI_GRADER"]).read_text())["grader_config"]
    if os.getenv("PYTHONPATH") or os.getenv("PYTHONHOME"):
        sys.exit("Unset PYTHONPATH and PYTHONHOME before validation")
    for version, python, flags, extra in (
        ("0.8.0", os.environ["KBAT_VERIFY_PYTHON"], "-IB", os.environ["KBAT_VERIFIER"]),
        ("0.9.0", omni["math_verify_python"], "-B", ""),
    ):
        subprocess.run([python, flags, "-c", PROBE, version, extra], cwd=ROOT,
                       input=json.dumps(lock[version]), text=True, check=True)


if __name__ == "__main__":
    main()
