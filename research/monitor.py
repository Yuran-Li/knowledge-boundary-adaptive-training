"""Read-only lifecycle observations. Output JSON lines, with no action dispatcher."""

import argparse, json, shutil, sys, time
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from research import bridge, journal as j, puller
from src.kbat.common import check, digest
from src.kbat.unified import epochs


def capacity(path, remaining, observed, reserve):
    free = shutil.disk_usage(path).free
    forecast = free - max(observed) * remaining if observed else None
    return dict(
        free_bytes=free,
        estimated_free_bytes=forecast,
        reserve_bytes=reserve,
        low=free < reserve or forecast is not None and forecast < reserve,
    )


def server(job, store, reserve, publication=None):
    export = None
    end = epochs.BATCHES
    if job:
        job = j.direct(job)
        o = j.get(job / "launch.json")
        run = j.name(o["name"])
        root = job / "runs" / run
        attempt = root / "attempts" / j.name(j.get(root / "current.json")["token"])
        request = j.get(attempt / "request.json")
        check(
            request["token"] == attempt.name and request["name"] == run,
            "attempt mismatch",
        )
        status = j.get(attempt / "status.json")
        data, _ = bridge.locations(o)
        info = o.get("continuity")
        n = len(list(data.glob("commit-???.json")))
        exported = None
        identity = None
        if info:
            identity = info["identity_sha"]
            export = j.direct(info["export"])
            head = j.pointer(export, "HEAD")
            m = j.loadpoint(export, head) if head else None
            check(not m or digest(m["identity"]) == identity, "export identity")
            exported = m["batch"] if m else 0
        files = sorted(data.glob("state-???.pt"))[-3:]
        live = dict(
            point=head if info else None,
            supervisor=status.get("pid"),
            worker=status.get("worker"),
            heartbeat=status.get("heartbeat"),
            state=status.get("status"),
            pause_requested=(attempt / "PAUSE_REQUEST").exists(),
            export_error=(attempt / "export-status.json").exists()
            and bool(j.get(attempt / "export-status.json").get("error")),
        )
    else:
        data = j.direct(store)
        m = j.get(data / "recovery.json")
        run = m["identity"]["run_id"]
        identity = digest(m["identity"])
        end = epochs.total(m["identity"])
        files = sorted(
            data.glob("step-*/state.pt"), key=lambda p: int(p.parent.name[5:])
        )[-3:]
        n = len(list(data.glob("step-*/commit.json")))
        exported = m["generation"]
        check(
            n >= exported
            and digest(j.get(data / f"step-{exported:03}/commit.json")) == m["head"],
            "invalid recovery head",
        )
        if publication:
            export = j.direct(publication)
            doc = j.parse(j.raw(export / "index.json", 64 << 20))
            index = doc["manifest"]
            check(
                index["identity"] == m["identity"]
                and index["generation"] <= exported
                and doc["seal"] == digest([index, doc["files"]]),
                "unrelated publication",
            )
        live = dict(
            point=doc.get("point") if publication else None,
            publication_identity=(
                digest([doc["scope"], index["identity"]])
                if publication and doc.get("scope")
                else None
            ),
            published=index["generation"] if publication else None,
            state="HANDOFF" if (data / "model.json").exists() else "CHECKPOINT",
            pause_requested=(data / "PAUSE").exists(),
        )
    sizes = []
    for path in files:
        step = int(path.stem[-3:] if job else path.parent.name[5:])
        adapter = data / "online" / f"step-{step+1:03}" / "adapter_model.safetensors"
        sizes.append(
            j.file(path).stat().st_size
            + (j.file(adapter).stat().st_size if adapter.exists() else 0)
        )
    same = export is not None and export.stat().st_dev == data.stat().st_dev
    estimate = capacity(data, max(0, end - n) * (2 if same else 1), sizes, reserve)
    estimate.update(same_device_export=same, observed_bytes=max(sizes, default=None))
    if export and not same:
        live["export_capacity"] = capacity(export, max(0, end - n), sizes, reserve)
    return dict(
        at=time.time(),
        run=run,
        identity=identity,
        native=bool(job),
        committed=n,
        total_batches=end,
        epoch=(n - 1) // epochs.BATCHES + 1 if n else 0,
        exported=exported,
        capacity=estimate,
        **live,
    )


def sample(a):
    host = (
        server(a.job, a.store, a.reserve_gib << 30, a.publication)
        if a.job or a.store
        else None
    )
    alerts = []
    report = dict(at=time.time(), alerts=alerts)
    if host:
        report["server"] = host
        if host["capacity"]["low"]:
            alerts.append("LOCAL_SPACE_RISK")
        if host.get("export_capacity", {}).get("low"):
            alerts.append("EXPORT_SPACE_RISK")
        if host.get("published") is not None and host["published"] < host["committed"]:
            alerts.append("PUBLICATION_BEHIND")
        if host.get("export_error"):
            alerts.append("EXPORT_ERROR")
        if host.get("heartbeat") and time.time() - host["heartbeat"] > 180:
            alerts.append("STALE_SUPERVISOR")
    if a.config:
        c, d = puller.settings(a.config)
        if host:
            expected = (
                host["identity"]
                if host["native"]
                else digest(
                    [
                        dict(instance=c["instance"], generation=c["generation"]),
                        j.get(a.store / "recovery.json")["identity"],
                    ]
                )
            )
            check(
                c["run"] == host["run"]
                and expected == c["identity"]
                and (host["native"] == (c.get("format", "native") == "native"))
                and (not a.publication or expected == host["publication_identity"]),
                "unrelated observations",
            )
        if not d.exists():
            s = dict(alerts=["NEVER_STARTED"], verified=0, terminal="ARCHIVE_PENDING")
        else:
            s = puller.status(d, c)
        alerts.extend(s["alerts"])
        if s.get("daemon", {}).get("state") in (None, "STOPPED", "PAUSED"):
            alerts.append("PULLER_NOT_RUNNING")
        report["lab"] = {
            k: s.get(k)
            for k in (
                "observed",
                "point",
                "verified",
                "last_success",
                "rate",
                "eta",
                "remaining",
                "retries",
                "terminal",
                "observed_at",
                "daemon",
            )
        }
        latest = host["committed"] if host else s.get("observed")
        gap = latest - s["verified"] if latest is not None else None
        report.update(
            unverified_batches=gap,
            gap_source="committed" if host else "last_observed_export",
            recoverable_through=s["verified"],
        )
        if gap is not None and gap > 4 and "LAG_OVER_4" not in alerts:
            alerts.append("LAG_OVER_4")
        if gap or alerts:
            report["risk"] = "Local work beyond the last verified batch may be lost"
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    which = p.add_mutually_exclusive_group()
    which.add_argument("--job", type=Path)
    which.add_argument("--store", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--publication", type=Path)
    p.add_argument("--follow", action="store_true")
    p.add_argument("--interval", type=int, default=60)
    p.add_argument("--reserve-gib", type=int, default=64)
    a = p.parse_args()
    check(
        a.interval >= 1
        and a.reserve_gib >= 0
        and (not a.publication or a.store)
        and (a.job or a.store or a.config),
        "observation source and bounds required",
    )
    while True:
        try:
            print(json.dumps(sample(a), allow_nan=False), flush=True)
        except (ValueError, OSError, KeyError, TypeError) as error:
            print(
                json.dumps(
                    dict(alerts=["OBSERVATION_FAILED"], error=type(error).__name__)
                ),
                flush=True,
            )
            if not a.follow:
                return 3
        if not a.follow:
            return 0
        time.sleep(a.interval)


if __name__ == "__main__":
    sys.exit(main())
