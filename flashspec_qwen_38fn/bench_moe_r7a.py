import argparse

import json

import os

import statistics

from pathlib import Path

from .round7_moe import ARMS, selected_caps, route_summary, source_fingerprint, cluster_ladder

def make_runner(b, p, x, ids, weights, arm, activation, cluster=None, gate_first=False):
    import torch
    from .sm120_det_decode_vendor import (SM120DetMoEWorkspace,
        launch_sm120_det_nvfp4_moe_decode, prepared_arguments, load_sm120_det_moe_module, ensure_prepared_kernel_order)
    out = torch.empty_like(x)
    if arm in ('r7a_det_b8', 'r7a_combo') and len(x) <= 8:
        load_sm120_det_moe_module()
        if not gate_first and not ensure_prepared_kernel_order(p, capturing=False):
            raise RuntimeError('FC1 kernel order not ready before microbench')
        ws = SM120DetMoEWorkspace.allocate(hidden_size=2560, intermediate_size=640,
                                          top_k=10, device=x.device)
        return lambda: launch_sm120_det_nvfp4_moe_decode(x=x, topk_ids=ids,
            topk_w=weights, **prepared_arguments(p), hq=ws.hq, hsf=ws.hsf,
            part_out=ws.part_out, done=ws.done, out=out,
            gate_first=gate_first, input_scales_are_reciprocal=True)
    fused = b._require_b12x_fused_moe()
    caps = selected_caps(fused, dict(max_tokens=len(x), num_topk=10,
        device=x.device, weight_plan=p.plan, quant_mode='nvfp4',
        core_token_counts=(len(x),), route_num_experts=0, frozen=True), arm, cluster)
    plan = fused.plan(caps)
    scratch = torch.empty(b._b12x_scratch_nbytes(plan), device=x.device, dtype=torch.uint8)
    def run():
        b._run_b12x_moe_plan(plan=plan, scratch=scratch, hidden_states=x,
            prepared=p, topk_weights=weights, topk_ids=ids, output=out,
            unit_scale_contract=False)
        return out
    return run

def capture_real_layers(model, draft):
    """Observe real eager dispatch, retaining one input per layer and padded bucket.

    Invalid padding is explicit (id=-1, weight=0); no random replacement of
    real hidden states or route assignments. Reports actual vs padded rows.
    """
    import torch
    from vllm import LLM, SamplingParams
    from vllm.model_executor.layers.fused_moe import b12x as b
    from flashspec_qwen_38fn.prompts import get_prompts
    from .kernel_config import kernel_options
    from flashspec_qwen_38fn.moe_cost_curve import _locate_model_runner
    from .profile_step_breakdown import StepEvents
    samples, active = {}, [False]
    dispatch = {'prefill': True, 'expected_bucket': 8}
    original = b._run_b12x_moe_plan
    def observe(**kw):
        result = original(**kw)
        x, p = kw['hidden_states'], kw['prepared']
        if active[0] and not dispatch['prefill'] and not torch.cuda.is_current_stream_capturing():
            actual = len(x)
            bucket = next((n for n in (8,24,48,80) if actual <= n), None)
            key = (id(p), bucket)
            if bucket == dispatch['expected_bucket'] and (key not in samples or actual > samples[key][4]):
                xx = torch.zeros(bucket, 2560, device=x.device, dtype=x.dtype)
                ii = torch.full((bucket,10), -1, device=x.device, dtype=torch.int32)
                ww = torch.zeros(bucket,10, device=x.device, dtype=torch.float32)
                xx[:actual].copy_(x); ii[:actual].copy_(kw['topk_ids']); ww[:actual].copy_(kw['topk_weights'])
                samples[key] = (p, xx, ii, ww, actual)
        return result
    memory_fraction = torch.cuda.get_per_process_memory_fraction()
    b._run_b12x_moe_plan = observe
    llm = None
    step_rows = []
    try:
        # Eager dispatch capture requires AV off (vLLM V1 requires FULL CUDA graphs for AV).
        # With fixed DFlash2 K=7 (8 verify tokens/req), c=1/3/6/10 hit exact B=8/24/48/80 buckets.
        llm = LLM(model=model, dtype='bfloat16', kv_cache_dtype='fp8',
            gpu_memory_utilization=0.85,
            language_model_only=True, max_model_len=16384, max_num_seqs=24,
            max_num_batched_tokens=4096, enable_prefix_caching=False, enforce_eager=True,
            speculative_config=dict(method='dflash', model=draft, num_speculative_tokens=7,
                draft_sample_method='probabilistic', enable_adaptive_verification=False),
            **kernel_options('b12x_moe_uncomp'))
        runner = _locate_model_runner(llm)
        if runner is None:
            raise RuntimeError('in-process runner required')
        prepare = runner.prepare_inputs
        def prepare_inputs(*a, **kw):
            batch = prepare(*a, **kw)
            dispatch['prefill'] = bool(a[1].has_prefill)
            return batch
        runner.prepare_inputs = prepare_inputs
        events = StepEvents(torch)
        events.wrap(runner.model, 'forward', 'verify_target_ms')
        events.wrap(runner.speculator, 'propose', 'draft_ms')
        try:
            for c, expected_bucket in ((1, 8), (3, 24), (6, 48), (10, 80)):
                dispatch['expected_bucket'] = expected_bucket
                active[0] = True
                events.row = {}
                with events.measure('total_step_ms'):
                    llm.generate([p.prompt for p in get_prompts(c, split='dev')],
                        SamplingParams(temperature=0, max_tokens=32, min_tokens=32, ignore_eos=True))
                torch.cuda.synchronize()
                step_rows.append(dict(c=c, bucket=expected_bucket, **events.resolve(events.row)))
                events.row = None
                active[0] = False
        finally:
            events.close()
            runner.prepare_inputs = prepare
    finally:
        b._run_b12x_moe_plan = original
        # The engine's extensible KV cache lowers the PyTorch allocator limit.
        # FP32 references need the headroom reserved outside its calibration budget.
        torch.cuda.set_per_process_memory_fraction(memory_fraction)
    # Keep llm alive: prepared canonical weight storage must remain owned.
    return llm, samples, step_rows
