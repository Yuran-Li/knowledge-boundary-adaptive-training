"""Offline Student handoff and both independent suites without decoding."""

import os, sys, tempfile, struct
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research import records
from research.scientific_config import resolve
from src.kbat import handoff
from src.kbat.baseline import core, models
from src.kbat.common import digest, read, sha, write
from src.kbat.unified import launch
from src.kbat.unified.evaluation import compile_inputs, ISD_REVISIONS


def fixture(root, method):
    """Use the native exporter and a sparse, zero-filled LoRA with the fixed header."""
    recipe, p = resolve(method)
    folder = root / ("checkpoint-64-1" if method in ISD_REVISIONS else "final")
    folder.mkdir()
    ref = core.asset(core.Q + "/grpo/model.json")
    cfg = read(ref.parent / handoff.CONFIG)
    cfg["base_model_name_or_path"] = handoff.BASE["id"]
    write(folder / handoff.CONFIG, cfg)
    with (ref.parent / handoff.WEIGHT).open("rb") as src, (
        folder / handoff.WEIGHT
    ).open("wb") as dst:
        n = struct.unpack("<Q", src.read(8))[0]
        assert 0 < n < 16000000
        src.seek(0)
        dst.write(src.read(8 + n))
        dst.truncate(os.fstat(src.fileno()).st_size)
    path = folder / "model.json"
    private = method in ISD_REVISIONS
    run = records.ISD + "-" + records.ARM if private else "fixture"
    opts = (
        dict(code=ISD_REVISIONS[method])
        if private
        else dict(
            profile=core.profile(core.Q), binding=models.bind(core.Q, method, run, 48)
        )
    )
    with patch.object(
        handoff, "validate_base", return_value=core.snapshot(core.Q)
    ), patch.object(models, "destination", return_value=root):
        files = {k: sha(folder / k) for k in (handoff.WEIGHT, handoff.CONFIG)}
        write(
            root / "step-064.json",
            dict(step=64, updates=48, post_version="v", sync_sha=files[handoff.WEIGHT]),
        )
        write(
            root / "commit-064.json",
            dict(step=64, updates=48, version="v", row=sha(root / "step-064.json")),
        )
        if not private:
            write(root / "final-files.json", files)
        done = handoff.export(
            path,
            adapter=folder,
            run_id=run,
            method_id=recipe.method_id,
            config_sha=digest(p["recipe"]),
            steps=64,
            source="training",
            **opts
        )
    if not private:
        done = dict(
            path=str(path),
            manifest_sha=sha(path),
            weight_id=done["weight_id"],
            updates=48,
            version="v",
        )
    write(root / "complete.json", done)
    return path


def main():
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    compiled = compile_inputs(core.Q)
    expected = None
    for method in launch.METHODS:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            path = fixture(root, method)
            a = NS(action="plan", suite="level2", model_manifest=path, platform="lab")
            doc = launch.external_student(a, "test")
            assert doc["identity"]["method"] == method
            assert doc["weight_id"] == read(path)["weight_id"]
            tasks = launch.requests(doc, compiled)
            assert len(tasks) == 24048 and doc["spec"] == core.cfg("level2")
            assert all(t["budgets"] == [4096, 8192] for t in tasks)
            assert doc["identity"]["run_id"] == "level2-" + doc["weight_id"]
            a.suite = "level1"
            pilot = launch.external_student(a, "test")
            first_level = launch.requests(pilot, compiled)
            assert len(first_level) == 1480 and pilot["spec"] == core.cfg("level1")
            assert pilot["identity"]["run_id"] == "level1-" + doc["weight_id"]
            assert first_level == [
                t for t in tasks if (t["id"], t["draw"]) in compiled[1]
            ]
            a.g3_fixed = True
            try:
                launch.external_student(a, "test")
            except ValueError as e:
                assert "G3" in str(e)
            else:
                raise AssertionError("Level 1 cannot request G3")
            a.suite = "level2"
            sample = launch.external_student(a, "test")
            assert sample["identity"]["run_id"] != doc["identity"]["run_id"]
            assert sample["weight_id"] == doc["weight_id"]
            fixed = launch.fixed_slots(tasks)
            assert len(fixed) == 48 and len({t["id"] for t in fixed}) == 6
            assert fixed == launch.fixed_slots(launch.requests(sample, compiled))
            first = tasks[0]
            for damaged in (
                tasks[:-1],
                [first | dict(draw=7)] + tasks[1:],
                [first | dict(request=first["request"] | dict(seed=-1))] + tasks[1:],
            ):
                try:
                    launch.fixed_slots(damaged)
                except ValueError:
                    continue
                raise AssertionError("unverified selection")
            # The same fixture weights must give identical generation keys and scoring plans.
            if expected is None:
                expected = tasks
            assert tasks == expected
            write(
                root / "complete.json",
                read(root / "complete.json") | dict(manifest_sha="bad"),
            )
            try:
                launch.external_student(a, "test")
            except ValueError as e:
                assert "completed Qwen" in str(e)
            else:
                raise AssertionError("unbound Student")
            print(
                method,
                "1480/24048 requests, G3 and corrupt receipt checks passed",
                flush=True,
            )


if __name__ == "__main__":
    main()
