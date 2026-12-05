"""GPU-only R8 cold-L2 pilot. No provisioning. Default wall cap 30 minutes.

48 real layers per sweep; an additional 256 MiB flush precedes each cold
measurement OUTSIDE CUDA Event timing. Hot repeats explicitly omit that flush.
FP32 reference decodes native E2M1 + E4M3 MMA scale layout, with TF32 disabled.
"""

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path

from .round8_moe_ext import VERSIONS, error_band, source_fingerprint

FLUSH_BYTES = 256 * 1024 * 1024
LAYERS = 48


def scale_offset(row, block, columns):
    return (
        ((row // 128) * ((columns // 16 + 3) // 4) + block // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + block % 4
    )


def dequant_weight(packed, scales, torch):
    rows, half = packed.shape
    columns = half * 2
    codes = (
        torch.stack((packed.view(torch.uint8) & 15, packed.view(torch.uint8) >> 4), -1)
        .reshape(rows, columns)
        .long()
    )
    lut = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device=packed.device
    )
    r = torch.arange(rows, device=packed.device)[:, None]
    b = torch.arange(columns // 16, device=packed.device)[None, :]
    offsets = scale_offset(r, b, columns)
    sf = scales.view(torch.uint8).flatten()[offsets].view(torch.float8_e4m3fn).float()
    return lut[codes] * sf.repeat_interleave(16, dim=1)


def quant_dequant(x, gs, torch):
    """FP32 dequantized NVFP4 activation, before global alpha; ties-to-even."""
    z = x.float().reshape(-1, 16)
    sf = (z.abs().amax(-1, keepdim=True) * gs / 6).to(torch.float8_e4m3fn).float()
    factor = torch.where(sf != 0, gs / sf, 0)
    v = z * factor
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=x.device)
    distance = (v.abs()[..., None] - levels).abs()
    # Even E2M1 codes win exact halfway ties.
    idx = distance.argmin(-1)
    even = distance[..., ::2].argmin(-1) * 2
    idx = torch.where(
        distance.gather(-1, even[..., None]).squeeze(-1) == distance.amin(-1), even, idx
    )
    return (levels[idx] * v.sign() * sf).reshape_as(x)


def fp32_reference(p, x, ids, weights, torch, *, unquantized=False):
    """Dequantized real weights; optional FP32 activations without NVFP4/BF16 rounding.

    Prepared alphas include inverse activation multipliers. In the unquantized
    path multiply activations by gs1/gs2 to retain the same physical weight scales.
    """
    from .sm120_det_decode_vendor import ensure_prepared_kernel_order

    if not ensure_prepared_kernel_order(p, capturing=False):
        raise RuntimeError("FP32 ref requires normalized up/gate order")
    parts = torch.zeros((*ids.shape, x.shape[1]), device=x.device, dtype=torch.float32)
    for e in ids.unique().tolist():
        if e < 0:
            continue
        positions = (ids == e).nonzero()
        tokens, slots = positions[:, 0], positions[:, 1]
        gs1 = p.a1_gscale.flatten()[e if p.a1_gscale.numel() > 1 else 0]
        gs2 = p.a2_gscale.flatten()[e if p.a2_gscale.numel() > 1 else 0]
        a = x[tokens].float() * gs1 if unquantized else quant_dequant(x[tokens], gs1, torch)
        w1 = dequant_weight(p.w1_fp4[e], p.w1_blockscale[e], torch)
        fc1 = a @ w1.T * p.w1_alphas.flatten()[e]
        if not unquantized:
            fc1 = fc1.to(torch.bfloat16).float()
        up, gate = fc1.chunk(2, dim=-1)
        h = torch.nn.functional.silu(gate) * up
        h = h * gs2 if unquantized else quant_dequant(h.to(torch.bfloat16).float(), gs2, torch)
        w2 = dequant_weight(p.w2_fp4[e], p.w2_blockscale[e], torch)
        value = h @ w2.T * p.w2_alphas.flatten()[e]
        parts[tokens, slots] = value * weights[tokens, slots, None]
    result = torch.zeros_like(x, dtype=torch.float32)
    for slot in range(ids.shape[1]):
        result += parts[:, slot]
    return result


def metrics(ref, actual, torch):
    a, b = ref.float().flatten(), actual.float().flatten()
    d = (a - b).abs()
    return {
        "max_abs_diff": d.max().item(),
        "mean_abs_diff": d.mean().item(),
        "rel_l2": ((a - b).norm() / a.norm().clamp_min(1e-30)).item(),
        "cosine": torch.nn.functional.cosine_similarity(a[None], b[None], eps=1e-30).item(),
    }


def bf16_ulp_at_max(output, torch):
    magnitude = float(output.float().abs().max().item())
    if not math.isfinite(magnitude):
        return float("nan")
    # BF16 has 7 fraction bits; subnormal spacing is 2**-133.
    return max(2.0**-133, math.ldexp(1.0, math.frexp(magnitude)[1] - 8)) if magnitude else 2.0**-133


def hc_error_band(reference, candidate, output_ulp):
    """HC only: one output BF16 ULP for max error; other metrics stay at 1.10x."""
    if (
        not math.isfinite(output_ulp)
        or output_ulp < 0
        or not math.isfinite(candidate["max_abs_diff"])
    ):
        return False
    keys = ("max_abs_diff", "mean_abs_diff", "rel_l2", "cosine")
    if any(not math.isfinite(m[k]) for m in (reference, candidate) for k in keys):
        return False
    return (
        candidate["max_abs_diff"]
        <= max(reference["max_abs_diff"] * 1.10, reference["max_abs_diff"] + output_ulp)
        and all(candidate[k] <= reference[k] * 1.10 for k in ("mean_abs_diff", "rel_l2"))
        and max(0.0, 1 - candidate["cosine"]) <= max(max(0.0, 1 - reference["cosine"]) * 1.10, 1e-5)
    )


def reference_sane(error):
    return (
        all(math.isfinite(v) for v in error.values())
        and error["rel_l2"] < 2e-2
        and error["cosine"] > 0.999
    )


def moe_reference_sane(error):
    return (
        all(math.isfinite(v) for v in error.values())
        and error["rel_l2"] < 0.10
        and error["cosine"] > 0.995
    )


def moe_error_band(candidate_fp, reference_uq, candidate_uq):
    """Absolute quantization contract AND relative unquantized quality; no band_fp."""
    if not moe_reference_sane(candidate_fp):
        return False
    keys = ("max_abs_diff", "mean_abs_diff", "rel_l2", "cosine")
    if any(not math.isfinite(m[k]) for m in (reference_uq, candidate_uq) for k in keys):
        return False
    return (
        candidate_uq["rel_l2"] <= 1.05 * reference_uq["rel_l2"]
        and candidate_uq["mean_abs_diff"] <= 1.05 * reference_uq["mean_abs_diff"]
        and candidate_uq["max_abs_diff"] <= 1.25 * reference_uq["max_abs_diff"]
        and max(0.0, 1 - candidate_uq["cosine"])
        <= max(1.05 * max(0.0, 1 - reference_uq["cosine"]), 1e-6)
    )


def baseline_envelope(fn, fp, torch, *, unquantized=False):
    errors = [metrics(fp, fn().clone(), torch) for _ in range(5)]
    sane = (
        (lambda e: all(math.isfinite(v) for v in e.values())) if unquantized else moe_reference_sane
    )
    if not all(sane(e) for e in errors):
        raise RuntimeError("FP32 reference suspicious: baseline rel_l2/cosine absolute gate failed")
    return {k: (min if k == "cosine" else max)(e[k] for e in errors) for k in errors[0]}


def arm_admission(det, ext, hc, det_saved_us):
    det = det and det_saved_us >= 350
    arms = {
        "r8_base": True,
        "r8_det_b8": det,
        "r8_hc_only": hc,
        "r8_ext_hc": ext and hc,
        "r8_det_ext_hc": det and ext and hc,
    }
    return {arm: {"passed": passed} for arm, passed in arms.items()}, any(
        v for k, v in arms.items() if k != "r8_base"
    )


def bit_equal(a, b, torch):
    return bool(torch.equal(a.view(torch.int16), b.view(torch.int16)))


def graph_gate(
    fn, torch, fp_reference=None, baseline_error=None, *, uq_reference=None, baseline_uq_error=None
):
    eager = fn().clone()
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    g.replay()
    first = out.clone()
    g.replay()
    torch.cuda.synchronize()
    checks = {
        "eager_repeat": bit_equal(eager, fn(), torch),
        "graph_eager": bit_equal(eager, first, torch),
        "graph_repeat": bit_equal(first, out, torch),
    }
    if fp_reference is not None:
        checks["graph_band"] = (
            moe_error_band(
                metrics(fp_reference, first, torch),
                baseline_uq_error,
                metrics(uq_reference, first, torch),
            )
            if uq_reference is not None
            else error_band(baseline_error, metrics(fp_reference, first, torch))
        )
    return eager, checks


def timed(fn, torch, flush=None, repeats=10):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    samples = []
    for _ in range(repeats):
        if flush is not None:
            flush.zero_()
        a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        z.record()
        z.synchronize()
        samples.append(a.elapsed_time(z) * 1000)
    return {"p50_us": statistics.median(samples), "samples_us": samples}


def cold_sweep(runners, torch, flush, repeats=3):
    if len(runners) != LAYERS:
        raise ValueError("48 distinct real layers required")
    rows = []
    for iteration in range(repeats):
        # Sequential full-model sweep; never loop 120 times over one warm layer.
        for layer, fn in runners:
            rows.append(
                dict(iteration=iteration, layer=layer, **timed(fn, torch, flush, repeats=1))
            )
    full = timed(lambda: [fn() for _, fn in runners], torch, flush, repeats=repeats)
    return {
        "layers": LAYERS,
        "full_sweep": full,
        "flush_bytes": flush.numel() * flush.element_size(),
        "rows": rows,
        "total_48_layer_us": sum(r["p50_us"] for r in rows) / repeats,
    }


def hc_measure(owner, low, xn, torch, flush):
    from vllm.models.qwen4_exp.nvidia import hyperconnection as h

    from .round8_hc_upmix import hc_up_mix

    rows = []
    for m in (8, 24, 48, 64):
        if len(low) < m:
            raise RuntimeError(f"missing real HC rows M={m}")
        a, x = low[:m], xn[:m]
        old = lambda x=x, a=a: h.hc_gate_mix(x, owner.input_mix_weight_up(a), 4)
        new = lambda a=a, x=x: hc_up_mix(a, x, owner.input_mix_weight_up.weight)
        orig = old().clone()
        cand, gates = graph_gate(new, torch)
        fp = a.float() @ owner.input_mix_weight_up.weight.float().T
        fp = (fp.sigmoid() * x.float()).reshape(m, 4, 2560).sum(1) / 4
        if not reference_sane(metrics(fp, orig, torch)):
            raise RuntimeError("HC up FP32 reference suspicious")
        err = metrics(orig, cand, torch)
        ulp = (orig.view(torch.int16).int() - cand.view(torch.int16).int()).abs().max().item()
        rt, ct = timed(old, torch, flush), timed(new, torch, flush)
        rows.append(
            {
                "M": m,
                "original": rt,
                "candidate": ct,
                "error": err,
                "fp32_error": metrics(fp, cand, torch),
                "original_fp32_error": metrics(fp, orig, torch),
                "max_ulp": ulp,
                "bf16_ulp_at_max": bf16_ulp_at_max(orig, torch),
                "graph": gates,
                "saved_97_ms": 97 * (rt["p50_us"] - ct["p50_us"]) / 1000,
                "passed": reference_sane(metrics(fp, orig, torch))
                and hc_error_band(
                    metrics(fp, orig, torch), metrics(fp, cand, torch), bf16_ulp_at_max(orig, torch)
                )
                and all(gates.values()),
            }
        )
    # M80 explicitly stays stock; no register-budget extrapolation.
    return {
        "rows": rows,
        "max_rows": 64,
        "M80": "stock fallback",
        "passed": all(r["passed"] for r in rows),
    }


def down_fp32_reference(owner, x, torch):
    projection = x.float() @ owner.input_mix_weight_down_block_inject.weight.float().T
    low = projection[:, : owner.hc_lowrank] / owner.hc_count
    return (
        torch.nn.functional.silu(low),
        projection[:, owner.hc_lowrank : owner.hc_lowrank + owner.hc_count],
    )


def down_measure(owner, xn, torch, flush):
    import importlib

    from vllm.models.qwen4_exp.nvidia import hyperconnection as h

    from .round8_hc_upmix import patch_max_fused_m

    source = importlib.import_module("vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_down_silu")
    old_source, old_ref = source.MAX_FUSED_M, h.MAX_FUSED_M
    rows = []
    try:
        x = xn[:48]
        fp = down_fp32_reference(owner, x, torch)
        patch_max_fused_m(source, h, 48)
        ref = tuple(v.clone() for v in owner._down_and_inject(x))
        referr = [metrics(a, b, torch) for a, b in zip(fp, ref)]
        if not all(reference_sane(e) for e in referr):
            raise RuntimeError("HC down FP32 reference suspicious")
        rt = timed(lambda: owner._down_and_inject(x), torch, flush)
        for cap in (24, 32):
            patch_max_fused_m(source, h, cap)
            # Pack both outputs only for numerical/graph checks, never latency.
            fn = lambda: torch.cat(owner._down_and_inject(x), dim=-1)
            packed, gates = graph_gate(fn, torch)
            out = packed.split((owner.hc_lowrank, owner.hc_count), dim=-1)
            canderr = [metrics(a, b, torch) for a, b in zip(fp, out)]
            ct = timed(lambda: owner._down_and_inject(x), torch, flush)
            rows.append(
                {
                    "max_fused_m": cap,
                    "original": rt,
                    "candidate": ct,
                    "errors": [metrics(a, b, torch) for a, b in zip(ref, out)],
                    "original_fp32_error": referr,
                    "candidate_fp32_error": canderr,
                    "bf16_ulp_at_max": [bf16_ulp_at_max(v, torch) for v in ref],
                    "graph": gates,
                    "max_ulp": [
                        (a.view(torch.int16).int() - b.contiguous().view(torch.int16).int())
                        .abs()
                        .max()
                        .item()
                        for a, b in zip(ref, out)
                    ],
                    "passed": all(gates.values())
                    and all(
                        hc_error_band(a, b, bf16_ulp_at_max(v, torch))
                        for a, b, v in zip(referr, canderr, ref)
                    ),
                    "saved_96_ms": 96 * (rt["p50_us"] - ct["p50_us"]) / 1000,
                }
            )
    finally:
        source.MAX_FUSED_M, h.MAX_FUSED_M = old_source, old_ref
    return {"rows": rows, "passed": all(r["passed"] for r in rows)}


def boundary_gate(p, x, ids, w, torch, b):
    """Six R7A edge cases, recalibrated against the same FP32 reference."""
    import dataclasses

    from .bench_moe_r7a import make_runner

    rows = []
    for mode in (
        "single_expert",
        "clustered",
        "dispersed",
        "invalid_padding",
        "scales",
        "gate_up_order",
    ):
        ii, ww = ids.clone(), w.clone()
        pp = p
        if mode == "single_expert":
            ii.fill_(0)
        if mode == "clustered":
            ii.copy_(torch.arange(10, device=x.device, dtype=torch.int32).expand_as(ii))
        if mode == "dispersed":
            ii.copy_(torch.arange(80, device=x.device, dtype=torch.int32).view(8, 10))
        if mode == "invalid_padding":
            ii[-2:].fill_(-1)
            ww[-2:].zero_()
        if mode == "scales":
            pp = dataclasses.replace(
                p,
                w1_alphas=p.w1_alphas * 1.25,
                w2_alphas=p.w2_alphas * 0.75,
                a1_gscale=p.a1_gscale * 0.5,
                a2_gscale=p.a2_gscale * 2,
            )
        refp = pp
        gate_first = mode == "gate_up_order"
        if gate_first:
            from b12x.moe.fused_moe import _impl

            sf = p.w1_blockscale.clone()
            _impl._swap_w13_scale_halves_inplace(sf, rows=1280, cols_blocks=160)
            pp = dataclasses.replace(
                p, w1_fp4=torch.cat((p.w1_fp4[:, 640:], p.w1_fp4[:, :640]), dim=1), w1_blockscale=sf
            )
        fp = fp32_reference(refp, x, ii, ww, torch)
        uq = fp32_reference(refp, x, ii, ww, torch, unquantized=True)
        ref = make_runner(b, refp, x, ii, ww, "baseline", None)
        err = baseline_envelope(ref, fp, torch)
        err_uq = baseline_envelope(ref, uq, torch, unquantized=True)
        fn = make_runner(b, pp, x, ii, ww, "r7a_det_b8", None, gate_first=gate_first)
        out, gates = graph_gate(fn, torch, fp, err, uq_reference=uq, baseline_uq_error=err_uq)
        actual = metrics(fp, out, torch)
        rows.append(
            {
                "case": mode,
                "baseline_error": err,
                "candidate_error": actual,
                "baseline_uq_error": err_uq,
                "candidate_uq_error": metrics(uq, out, torch),
                "graph": gates,
                "passed": moe_error_band(actual, err_uq, metrics(uq, out, torch))
                and all(gates.values()),
            }
        )
    return {"rows": rows, "passed": all(r["passed"] for r in rows)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--draft", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wall-seconds", type=int, default=1800)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cert = args.out / "r8_certificate.json"
    cert.unlink(missing_ok=True)
    from importlib import metadata

    for name, version in VERSIONS.items():
        if metadata.version(name) != version:
            raise RuntimeError(f"wrong {name} version")
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["QWEN4EXP_R8_ARM"] = "r8_base"
    from vllm import LLM
    from vllm.model_executor.layers.fused_moe import b12x as b
    from vllm.models.qwen4_exp.nvidia import hyperconnection as h

    from .bench_moe_r7a import capture_real_layers, make_runner

    active_generation = [False]
    original_generate = LLM.generate

    def generate(self, *a, **kw):
        active_generation[0] = True
        try:
            return original_generate(self, *a, **kw)
        finally:
            active_generation[0] = False

    LLM.generate = generate
    real = {}
    original = h.GatedResidual._up_gate_mix

    def observe(self, low, xn):
        if (
            active_generation[0]
            and self.use_combine
            and len(xn) > 0
            and (not real or (real["owner"] is self and len(real["low"]) < 80))
        ):
            # Pair activations only from this module so its projection weights
            # remain valid for every sampled row, even across generation steps.
            remaining = 80 - len(real["low"]) if real else 80
            if real:
                real["low"] = torch.cat((real["low"], low[:remaining]), dim=0)
                real["xn"] = torch.cat((real["xn"], xn[:remaining]), dim=0)
            else:
                real.update(owner=self, low=low[:remaining].clone(), xn=xn[:remaining].clone())
        return original(self, low, xn)

    h.GatedResidual._up_gate_mix = observe
    llm = None
    start = time.monotonic()
    import signal

    def expired(signum, frame):
        raise TimeoutError("R8 pilot wall cap; no certificate issued")

    old_handler = signal.signal(signal.SIGALRM, expired)
    signal.alarm(args.wall_seconds)
    report = {
        "schema": 8,
        "reference": "fp32_dequant",
        "source_fingerprint": source_fingerprint(),
        "versions": VERSIONS,
        "cluster_override": os.environ.get("QWEN4EXP_R7_CLUSTERS"),
        "max_fused_m": int(os.environ.get("R8_HC_DOWN_MAX_FUSED_M", "24")),
        "rows": [],
    }
    try:
        llm, samples, steps = capture_real_layers(args.model, args.draft)
        # Keep the engine's sampled weight storage alive; capture has restored the
        # allocator limit so references can use the reserved calibration headroom.
        h.GatedResidual._up_gate_mix = original
        flush = torch.empty(FLUSH_BYTES, device="cuda", dtype=torch.uint8)
        for bucket in (8, 24):
            cases = [(k, v) for k, v in samples.items() if k[1] == bucket]
            if len(cases) != 48 or len({id(v[0]) for _, v in cases}) != 48:
                raise RuntimeError("missing 48 distinct real layers")
            runners = {
                label: []
                for label in (
                    ("baseline", "r7a_det_b8", "r7a_ext_route")
                    if bucket == 8
                    else ("baseline", "r7a_ext_route")
                )
            }
            for (layer, _), (prepared, x, ids, w, actual) in cases:
                if time.monotonic() - start > args.wall_seconds:
                    raise TimeoutError("R8 pilot wall cap")
                fp = fp32_reference(prepared, x, ids, w, torch)
                uq = fp32_reference(prepared, x, ids, w, torch, unquantized=True)
                ref = make_runner(b, prepared, x, ids, w, "baseline", None)
                referr = baseline_envelope(ref, fp, torch)
                referr_uq = baseline_envelope(ref, uq, torch, unquantized=True)
                for label, layer_runners in runners.items():
                    fn = make_runner(b, prepared, x, ids, w, label, None)
                    layer_runners.append((layer, fn))
                    cand, gates = graph_gate(
                        fn, torch, fp, referr, uq_reference=uq, baseline_uq_error=referr_uq
                    )
                    err = metrics(fp, cand, torch)
                    passed = (
                        moe_error_band(err, referr_uq, metrics(uq, cand, torch))
                        and gates["graph_band"]
                        and (all(gates.values()) if label == "r7a_det_b8" else True)
                    )
                    report["rows"].append(
                        {
                            "layer": layer,
                            "B": bucket,
                            "arm": label,
                            "baseline_error": referr,
                            "candidate_error": err,
                            "baseline_uq_error": referr_uq,
                            "candidate_uq_error": metrics(uq, cand, torch),
                            "graph": gates,
                            "passed": passed,
                            "actual_rows": actual,
                            "hot": timed(fn, torch),
                            "cold": timed(fn, torch, flush),
                        }
                    )
            report.setdefault("sweeps", {})[bucket] = {
                label: cold_sweep(fns, torch, flush) for label, fns in runners.items()
            }
            for label in runners:
                data = [r for r in report["rows"] if r["B"] == bucket and r["arm"] == label]
                print(
                    json.dumps(
                        {
                            "B": bucket,
                            "arm": label,
                            "hot_48_us": sum(r["hot"]["p50_us"] for r in data),
                            "cold_48_us": sum(r["cold"]["p50_us"] for r in data),
                            "flush_bytes": FLUSH_BYTES,
                        }
                    ),
                    flush=True,
                )
        p8, x8, ids8, w8, _ = next(v for k, v in samples.items() if k[1] == 8)
        report["boundary"] = boundary_gate(p8, x8, ids8, w8, torch, b)
        report["hc"] = hc_measure(**real, torch=torch, flush=flush)
        report["down"] = down_measure(real["owner"], real["xn"], torch, flush)

        def admitted(label):
            rows = [r for r in report["rows"] if r["arm"] == label]
            return len(rows) == (48 if label == "r7a_det_b8" else 96) and all(
                r["passed"] for r in rows
            )

        det, ext = (
            admitted("r7a_det_b8") and report["boundary"]["passed"],
            admitted("r7a_ext_route"),
        )
        hc = report["hc"]["passed"] and report["down"]["passed"]
        # R8A calibration: continuous cold sweep must save at least 350 us.
        det_saved_us = (
            report["sweeps"][8]["baseline"]["full_sweep"]["p50_us"]
            - report["sweeps"][8]["r7a_det_b8"]["full_sweep"]["p50_us"]
        )
        report["pilot_threshold"] = {
            "det_saved_us": det_saved_us,
            "det_flush_saved_us": report["sweeps"][8]["baseline"]["total_48_layer_us"]
            - report["sweeps"][8]["r7a_det_b8"]["total_48_layer_us"],
            "stop_below_us": 350,
            "advance_at_us": 350,
        }
        report["arms"], report["stage1_go"] = arm_admission(det, ext, hc, det_saved_us)
        print(
            json.dumps(
                {"pilot_threshold": report["pilot_threshold"], "stage1_go": report["stage1_go"]}
            )
        )
        cert.write_text(json.dumps(report, indent=2) + "\n")
        (args.out / "step_breakdown_r8.json").write_text(json.dumps(steps, indent=2))
        if not report["stage1_go"]:
            raise SystemExit("Stage 1 stop: no certified cold improvement")
    finally:
        LLM.generate = original_generate
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
        h.GatedResidual._up_gate_mix = original
        if llm is not None:
            llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
