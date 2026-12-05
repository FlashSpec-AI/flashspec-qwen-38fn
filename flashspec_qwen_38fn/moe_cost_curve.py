"""Shared routed profiling helpers."""
from typing import Any
import numpy as np
def _locate_model_runner(llm: Any) -> Any:
    """Walk vLLM V1 in-process LLM engine to find the GPUModelRunner."""
    engine = getattr(llm, "llm_engine", llm)
    engine_core = getattr(engine, "engine_core", None)
    if engine_core is not None:
        inner = getattr(engine_core, "engine_core", engine_core)
        executor = getattr(inner, "model_executor", None)
    else:
        executor = getattr(engine, "model_executor", None)
    if executor is None:
        raise RuntimeError("Could not locate model_executor (ensure VLLM_ENABLE_V1_MULTIPROCESSING=0)")
    driver_worker = getattr(executor, "driver_worker", None)
    if driver_worker is None:
        workers = getattr(executor, "workers", None)
        if workers:
            driver_worker = workers[0]
    if driver_worker is None:
        raise RuntimeError("Could not locate driver_worker on executor")
    worker = getattr(driver_worker, "worker", driver_worker)
    runner = getattr(worker, "model_runner", None)
    if runner is None:
        raise RuntimeError("Could not locate model_runner on worker")
    return runner

def speculative_profile_shapes(max_reqs: int, max_tokens: int, stride: int):
    """Actual decode shapes, spanning width and request count independently."""
    requests = sorted({max_reqs, *(2**i for i in range(max_reqs.bit_length()))})
    depths = sorted({stride, *(2**i for i in range(stride.bit_length()))})
    return [(c, c * q) for c in requests for q in depths if c * q <= max_tokens]

def build_routed_verify_table(samples, base):
    """Interpolate real-token cost at fixed concurrency, preserving the eager tail."""
    from collections import defaultdict

    import numpy as np

    points = defaultdict(lambda: defaultdict(list))
    for c, b, ms in samples:
        if c > 0 and b >= c and np.isfinite(ms) and ms > 0:
            points[c][b].append(ms)
    if not points:
        raise RuntimeError("MoE profile returned no routed verification timings")
    cs = sorted(points)
    bs = np.arange(base.max_batch_tokens + 1)
    rows = []
    for c in cs:
        xs = sorted(points[c])
        ys = np.maximum.accumulate([np.median(points[c][b]) for b in xs])
        row = np.interp(bs, xs, ys)
        # Mixed/prefill steps can land beyond the largest probed decode width.
        # Anchor the existing eager tail at the last same-concurrency observation.
        original = base.verify_costs_range(c, 0, len(bs))
        row[xs[-1]:] += original[xs[-1]:] - original[xs[-1]]
        rows.append(row)
    axis = np.arange(base.max_num_reqs + 1)
    table = np.stack([np.interp(axis, cs, col) for col in np.asarray(rows).T], axis=1)
    return table, {str(c): {str(b): round(float(np.median(v)), 3) for b, v in points[c].items()}
                   for c in cs}
