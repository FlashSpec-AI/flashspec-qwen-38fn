DRAFT_PARTS = DRAFT_DETAIL = STEP_DETAIL = ()
import time
from contextlib import contextmanager
class StepEvents:
    def __init__(self, torch):
        self.torch = torch
        self.row = None
        self.depth = {}
        self.restore = []

    @contextmanager
    def measure(self, name):
        if self.row is None or self.depth.get(name, 0):
            yield
            return
        self.depth[name] = 1
        a, b = [self.torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record()
        start = time.perf_counter()
        try:
            yield
        finally:
            b.record()
            self.row.setdefault(name, []).append((a, b))
            if name == 'av_control_ms':
                self.row['av_control_cpu_ms'] = self.row.get('av_control_cpu_ms', 0) + (time.perf_counter() - start) * 1000
            self.depth[name] = 0

    def wrap(self, obj, method, name):
        old = getattr(obj, method, None)
        if not callable(old):
            return False
        def call(*args, **kwargs):
            with self.measure(name):
                return old(*args, **kwargs)
        setattr(obj, method, call)
        self.restore.append((obj, method, old))
        return True

    def close(self):
        for obj, method, old in reversed(self.restore):
            setattr(obj, method, old)

    @staticmethod
    def resolve(row):
        out = {name: sum(a.elapsed_time(b) for a, b in row.get(name, []))
               for name in ('draft_ms', 'verify_target_ms', 'av_control_ms', 'total_step_ms')}
        out.update({name: (sum(a.elapsed_time(b) for a, b in row[name])
                           if name in row else None) for name in (*DRAFT_PARTS, *DRAFT_DETAIL, *STEP_DETAIL)})
        out.update({key: row.get(key) for key in ('actual_num_tokens', 'actual_num_logits')})
        out['av_control_cpu_ms'] = row.get('av_control_cpu_ms', 0)
        return out
