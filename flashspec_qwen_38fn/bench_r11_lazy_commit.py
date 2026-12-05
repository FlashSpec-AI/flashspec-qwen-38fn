"""VM-only R11 bitwise gate and post-conv verify+state-commit timings.
No provisioning. Reference is locked R7B (FP32 / H16 / HV48 / K=V128).
"""

import argparse
import json
import statistics
from pathlib import Path

from . import round7_recoverssm as r7
from . import round11_lazy_commit as r
from .bench_recoverssm_r7b import bitwise


def context(states, replays, p, n):
    import torch

    C = r7.upstream_modules()
    conv = [
        torch.zeros(s.shape[0], 10240, p + 2, device=s.device, dtype=torch.bfloat16) for s in states
    ]
    return C.from_tensors(conv, states, replays, spec_query_len=p, max_num_reqs=n)


def gate(c, p=8, graph=False, padding=False, physical_blocks=None):
    import torch

    torch.manual_seed(1100 + c + p)
    nb = physical_blocks or c + 1
    n = c + 2 if padding else c
    lengths = [p if i == 0 else 1 + i % p for i in range(c)] + ([0, p] if padding else [])
    ids = torch.tensor(
        list(range(1, c + 1)) + ([0, 0] if padding else []), device="cuda", dtype=torch.int32
    )
    cu = torch.tensor(
        [0] + list(__import__("itertools").accumulate(lengths)), device="cuda", dtype=torch.int32
    )
    t = sum(lengths)

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device="cuda", dtype=dtype) * 0.1

    x, a, b, gate = rand(t, 10240), rand(t, 48), rand(t, 48), rand(t, 48, 128)
    alog, bias, weight = rand(48, dtype=torch.float32), rand(48), rand(128)
    initial = rand(nb, 48, 128, 128, dtype=torch.float32)
    states = [initial.clone() for _ in range(4)]
    records = [torch.full((nb, 48, p, 257), float("nan"), device="cuda") for _ in range(3)]
    ref = context([states[0]], [records[0]], p, n)
    cuda = r.Group(context([states[1]], [records[1]], p, n), double_buffer=False)
    lazy = r.Group(context([states[2]], [records[2]], p, n), max_num_seqs=c)
    scratch = r.Group(context([states[3]], [records[2]], p, n), max_num_seqs=c)
    scratch.alternate = lazy.alternate
    scratch.alt_ptrs = lazy.alt_ptrs
    scratch.alt_strides = lazy.alt_strides
    for slot in range(1, c + 1):
        lazy.pool.bind(slot, c + 1 - slot)
    scratch.slot_to_alt.copy_(lazy.slot_to_alt)
    null_alt = lazy.alternate[0][0].clone()
    outs = [torch.zeros_like(gate) for _ in range(3)]
    accepted = torch.ones(n, device="cuda", dtype=torch.int32)
    old = r7.register_op()
    new = r.register()

    def verify(i):
        args = (x, a, b, alog, bias, ids[:, None], cu, states[i], records[i])
        tail = (gate, weight, outs[i], 128**-0.5, 1e-6, "sigmoid")
        if i == 2:
            new(*args, lazy.alternate[0], lazy.pending, lazy.bank, lazy.slot_to_alt, *tail)
        else:
            old(*args, *tail)

    for i in range(3):
        verify(i)
    graphs = []
    if graph:
        for i in range(3):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                verify(i)
            graphs.append(g)
        # Compile/fake mutation contract, independent of CUDA Graph capture.
        compiled = torch.compile(lambda: verify(2), fullgraph=True)
        compiled()
        bitwise(states[2], initial, "compile first-step base")
        bitwise(outs[2], outs[0], "compiled output")
    for step in range(1, 9):
        before = states[0].clone()
        x.copy_(rand(t, 10240))
        accepted.copy_(
            torch.tensor([min(step, v) for v in lengths], device="cuda", dtype=torch.int32)
        )
        for i in range(3):
            if graph:
                graphs[i].replay()
            else:
                verify(i)
        bitwise(outs[1], outs[0], "CUDA output")
        bitwise(outs[2], outs[0], "lazy output / next-step output")
        bitwise(states[2], before, "prologue committed previous prefix")
        ref.commit(accepted, ids, cu, commit_conv=False)
        cuda.commit(ids, accepted)
        lazy.publish(ids, accepted)
        scratch.ctx.checkpoints[0].copy_(states[2])
        scratch.pending.copy_(lazy.pending)
        scratch.bank.copy_(lazy.bank)
        scratch.flush()
        bitwise(states[1], states[0], "CUDA commit state")
        bitwise(states[3], states[0], "lazy logical state")
        bitwise(states[2][0], initial[0], "null base")
        bitwise(lazy.alternate[0][0], null_alt, "null alternate row")
        if step in (3, 6):
            # Simulate entry to chunked prefill/fallback and release/reuse.
            before_pending = lazy.pending.clone()
            lazy.flush_slot(1)
            bitwise(lazy.pending[2:], before_pending[2:], "single flush preserves other pending")
            bitwise(states[2][1], states[0][1], "single slot flush")
            lazy.pool.release(1)
            lazy.pool.bind(1, lazy.alt_rows - 1)
            lazy.flush()
            bitwise(states[2], states[0], "boundary flush")
            for slot in range(1, c + 1):
                lazy.pool.bind(slot, (slot + step - 1) % c + 1)
            scratch.slot_to_alt.copy_(lazy.slot_to_alt)
            lazy.flush()
            bitwise(states[2], states[0], "idempotent flush")
    lazy.flush()
    bitwise(states[2], states[0], "final flush")
    return {
        "c": c,
        "physical_blocks": nb,
        "alt_rows": lazy.alt_rows,
        "p": p,
        "padding": padding,
        "graph": graph,
        "max_abs": 0.0,
        "accepted": "1..8 clamped to query length",
    }


def timing(c, mode, layers):
    import torch

    torch.manual_seed(1100)
    p = 8
    nb = c + 1
    states = [torch.randn(nb, 48, 128, 128, device="cuda") * 0.1 for _ in range(layers)]
    records = [torch.empty(nb, 48, p, 257, device="cuda") for _ in states]
    contexts = [context(states[i : i + 6], records[i : i + 6], p, c) for i in range(0, layers, 6)]
    groups = (
        [r.Group(ctx, double_buffer=mode == "lazy") for ctx in contexts] if mode != "triton" else []
    )
    ids = torch.arange(1, nb, device="cuda", dtype=torch.int32)
    cu = torch.arange(0, c * p + 1, p, device="cuda", dtype=torch.int32)
    counts = torch.full((c,), 3, device="cuda", dtype=torch.int32)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.1

    x, a, b, gate = rand(c * p, 10240), rand(c * p, 48), rand(c * p, 48), rand(c * p, 48, 128)
    alog = torch.zeros(48, device="cuda")
    bias = rand(48)
    weight = rand(128)
    out = torch.empty_like(gate)
    old, new = r7.register_op(), r.register()
    for g in groups:
        for slot in range(1, nb):
            g.pool.bind(slot, slot)

    def step():
        for i, (s, rec) in enumerate(zip(states, records)):
            args = (x, a, b, alog, bias, ids[:, None], cu, s, rec)
            tail = (gate, weight, out, 128**-0.5, 1e-6, "sigmoid")
            if mode == "lazy":
                g = groups[i // 6]
                new(*args, g.alternate[i % 6], g.pending, g.bank, g.slot_to_alt, *tail)
            else:
                old(*args, *tail)
        for i, ctx in enumerate(contexts):
            if mode == "triton":
                ctx.commit(counts, ids, cu, commit_conv=False)
            elif mode == "cuda":
                groups[i].commit(ids, counts)
            else:
                groups[i].publish(ids, counts)

    for _ in range(3):
        step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    samples = []
    for _ in range(20):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    commit_samples = []
    for _ in range(20):
        if mode == "lazy":
            for g in groups:
                g.pending[1 : c + 1].fill_(3)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for i, ctx in enumerate(contexts):
            if mode == "triton":
                ctx.commit(counts, ids, cu, commit_conv=False)
            elif mode == "cuda":
                groups[i].commit(ids, counts)
            else:
                groups[i].flush()
        end.record()
        end.synchronize()
        commit_samples.append(start.elapsed_time(end))
    return {
        "c": c,
        "mode": mode,
        "layers": layers,
        "p50_ms": statistics.median(samples),
        "samples_ms": samples,
        "scope": "post-conv verify + state fold/publish; excludes unchanged conv compaction and boundary flush",
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "commit_or_boundary_flush_p50_ms": statistics.median(commit_samples),
    }


def physical_flush_timing(nb=960):
    """Six aliased KV groups, six layers each; disjoint dirty slots per group.

    Reserve real nb-sized state/record tensors, rather than timing c+1 compact
    buffers. Only the alternate records with identical KV mappings are shared.
    """
    import torch

    nb_layers = 6
    p = 8
    states = [torch.zeros(nb, 48, 128, 128, device="cuda") for _ in range(nb_layers)]
    records = [torch.zeros(nb, 48, p, 257, device="cuda") for _ in states]
    first = context(states, records, p, 64)
    C = type(first)
    contexts = [first] + [
        C.from_tensors(first.conv_states, states, records, spec_query_len=p, max_num_reqs=64)
        for _ in range(5)
    ]
    cache = {}
    groups = [r.Group(ctx, cache, max_num_seqs=64) for ctx in contexts]
    for i, g in enumerate(groups):
        for row in range(1, 65):
            g.pool.bind(i * 64 + row, row)
    for alternate in cache.values():
        alternate.zero_()
    results = []
    for dirty in (0, 1, 8, 16, 32, 64):
        rows = max(1, dirty)
        ids = [
            torch.arange(1 + i * 64, 1 + i * 64 + rows, device="cuda", dtype=torch.int32)
            for i in range(6)
        ]
        counts = torch.full((rows,), 3 if dirty else 0, device="cuda", dtype=torch.int32)
        cu = torch.arange(0, rows * p + 1, p, device="cuda", dtype=torch.int32)

        def prepare_flush(dirty=dirty):
            for i, g in enumerate(groups):
                g.pending.zero_()
                g.bank.fill_(1)
                if dirty:
                    g.pending[1 + i * 64 : 1 + i * 64 + dirty].fill_(3)

        def flush():
            for g in groups:
                g.flush()

        def reference(ids=ids, counts=counts, cu=cu):
            for ctx, si in zip(contexts, ids):
                ctx.commit(counts, si, cu, commit_conv=False)

        reference()
        prepare_flush()
        flush()
        gf, gr = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(gf):
            flush()
        with torch.cuda.graph(gr):
            reference()
        samples = []
        ref_samples = []
        single_samples = []
        for graph, values in ((gf, samples), (gr, ref_samples)):
            for _ in range(20):
                if graph is gf:
                    prepare_flush()
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                values.append(start.elapsed_time(end))
        if dirty:
            for _ in range(20):
                prepare_flush()
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                for i, g in enumerate(groups):
                    g.flush_slot(1 + i * 64)
                end.record()
                end.synchronize()
                single_samples.append(start.elapsed_time(end))
            flush()
        assert all(not torch.count_nonzero(g.pending).item() for g in groups)
        results.append(
            {
                "physical_blocks": nb,
                "groups": 6,
                "layers_per_group": 6,
                "dirty_per_group": dirty,
                "p50_ms": statistics.median(samples),
                "samples_ms": samples,
                "triton_p50_ms": statistics.median(ref_samples),
                "single_slot_per_group_p50_ms": statistics.median(single_samples)
                if single_samples
                else None,
                "scope": "all-group flush including pending clear",
            }
        )
    return results


def flush_gate(rows, max_empty_ms=1.0):
    import math

    if len(rows) != 6 or {r["dirty_per_group"] for r in rows} != {0, 1, 8, 16, 32, 64}:
        return False
    return all(
        r["physical_blocks"] == 960
        and math.isfinite(r["p50_ms"])
        and r["p50_ms"] > 0
        and (
            r["p50_ms"] <= max_empty_ms
            if r["dirty_per_group"] == 0
            else r["p50_ms"] <= r["triton_p50_ms"] * 1.02 + 0.05
            if r["dirty_per_group"] >= 8
            else True
        )
        and (
            r["dirty_per_group"] == 0
            or (
                r.get("single_slot_per_group_p50_ms") is not None
                and math.isfinite(r["single_slot_per_group_p50_ms"])
                and r["single_slot_per_group_p50_ms"] <= 0.5
            )
        )
        for r in rows
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=36)
    parser.add_argument("--max-empty-flush-ms", type=float, default=1.0)
    args = parser.parse_args()
    args.out.unlink(missing_ok=True)
    import torch
    import vllm

    assert r7.PIN in vllm.__version__
    assert args.layers in (6, 36)
    r7.register_op()
    r7.upstream_modules()
    r.register()
    cases = [
        gate(c, graph=g, padding=pad)
        for c in (1, 8, 16, 32, 64)
        for g in (False, True)
        for pad in (False, True)
    ]
    times = [
        timing(c, m, args.layers) for c in (1, 8, 16, 32, 64) for m in ("triton", "cuda", "lazy")
    ]
    cases.extend(gate(8, graph=g, padding=True, physical_blocks=960) for g in (False, True))
    physical = physical_flush_timing()
    result = {
        "passed": True,
        "digest": r.digest(),
        "torch": torch.__version__,
        "vllm": vllm.__version__,
        "cases": cases,
        "timings": times,
        "physical_flush": physical,
        "flush_performance_pass": flush_gate(physical, args.max_empty_flush_ms),
        "max_empty_flush_ms": args.max_empty_flush_ms,
        "performance_pass": all(
            next(t["p50_ms"] for t in times if t["c"] == c and t["mode"] == "cuda")
            < next(t["p50_ms"] for t in times if t["c"] == c and t["mode"] == "triton")
            for c in (1, 8, 16, 32, 64)
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(args.out)


if __name__ == "__main__":
    main()
