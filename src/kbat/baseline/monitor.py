import time, threading, json
from ..common import write


def as_text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else value


class Monitor:
    def __init__(self, stage, folder, ids):
        self.folder, self.ids = folder, ids
        self.stage = stage
        self.stopper = threading.Event()
        self.data = {}
        self.err = None

    def __enter__(self):
        import pynvml as nv

        nv.nvmlInit()
        self.nv = nv
        self.cards = {
            str(i): nv.nvmlDeviceGetHandleByIndex(i) for i in map(int, self.ids)
        }
        self.file = self.folder / (
            "nvml-" + self.stage + "-" + str(time.time_ns()) + ".jsonl"
        )
        self.log = self.file.open("x")
        self.started = time.time()
        self.tick()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self

    def tick(self):
        nv = self.nv
        row = {}
        for k, h in self.cards.items():
            m = nv.nvmlDeviceGetMemoryInfo(h)
            if k not in self.data:
                self.data[k] = dict(
                    uuid=as_text(nv.nvmlDeviceGetUUID(h)),
                    name=as_text(nv.nvmlDeviceGetName(h)),
                    total=m.total,
                    peak=0,
                    min_free=m.total,
                    driver=as_text(nv.nvmlSystemGetDriverVersion()),
                )
            d = self.data[k]
            d.update(peak=max(d["peak"], m.used), min_free=min(d["min_free"], m.free))
            row[k] = m.used
        print(json.dumps([time.time(), row]), file=self.log, flush=True)

    def loop(self):
        try:
            while not self.stopper.wait(0.4):
                self.tick()
        except Exception as ex:
            self.err = ex

    def __exit__(self, *args):
        self.stopper.set()
        self.thread.join()
        self.tick()
        self.log.close()
        self.nv.nvmlShutdown()
        if self.err:
            raise self.err
        write(
            self.file.with_suffix(".json"),
            dict(start=self.started, end=time.time(), cards=self.data),
        )
