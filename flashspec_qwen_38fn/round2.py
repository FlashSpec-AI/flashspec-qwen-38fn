"""Opt-in Round 2 hooks for bf151b7eb. No vLLM import at module import time."""
from __future__ import annotations

import os
from dataclasses import replace
from functools import wraps


def enabled(name):
    return os.environ.get(name, '0') == '1'


def fast_component(name):
    return enabled('FLASHSPEC_QWEN4EXP_FAST_AV') and os.environ.get(
        'FLASHSPEC_QWEN4EXP_' + name, '1') == '1'


def tight_request_sizes(tokens, query_len, max_reqs):
    """Additional safe capacities; the original worst-case descriptor is retained."""
    lower = (tokens + query_len - 1) // query_len
    return [n for n in (1, 4, 8, 16) if lower <= n < min(tokens, max_reqs)]


def single_uniform_shape(num_reqs, num_tokens, query_len):
    # Equality is structural at capture and replay, independent of CPU estimates.
    # Multi-request varlen graphs MUST continue using the selector.
    return num_reqs == 1 and num_tokens == query_len and query_len > 0


def clear_skipped_confidences(av):
    """Drain outstanding writes once on c1 -> multi transition; forget stale priors."""
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    with gpu_sync_allowed():
        for event in av._copy_events:
            event.synchronize()
    # Publish the latest GPU scores once, rather than reading any old c1 CPU
    # buffer. New/reused slots were initialized by add_request on the GPU.
    with gpu_sync_allowed():
        current = av._confidence_probs.cpu().numpy()
    for slot, resets in zip(av._stale_confidences, av._pending_resets):
        slot.np[:] = current
        resets.clear()
    av._flashspec_skipped_confidences = False


def install_fast_av():
    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import AdaptiveVerificationManager as AV
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.utils.torch_utils import async_tensor_h2d
    import numpy as np

    if getattr(CudaGraphManager, '_flashspec_r2', False):
        return False
    init = CudaGraphManager._init_candidates

    @wraps(init)
    def init_candidates(self):
        init(self)
        if not fast_component('TIGHT_GRAPHS') or not self.varlen_decode or self.ubatch_runner is not None:
            return
        originals = list(self._capture_descs.get(CUDAGraphMode.FULL, []))
        templates = [d for d in originals if d.max_query_len == self.decode_query_len
                     and d.uniform_token_count is None]
        added = []
        for desc in templates:
            for n in tight_request_sizes(desc.num_tokens, self.decode_query_len, self.max_num_reqs):
                added.append(replace(desc, num_reqs=n))
        # K=4 needs exact 5/20/40/80-token shapes even when the native token
        # buckets round up. In particular n=1 must never pad its token dimension.
        for lora in self.lora_capture_cases:
            group = [d for d in templates if d.num_active_loras == lora]
            if not group:
                continue
            template = max(group, key=lambda d: d.num_tokens)
            for n in (1, 4, 8, 16):
                tokens = n * self.decode_query_len
                if n <= self.max_num_reqs and tokens <= template.num_tokens:
                    added.append(replace(template, num_tokens=tokens, num_reqs=n))
        added = list(dict.fromkeys(d for d in added if d not in originals))
        self._capture_descs.setdefault(CUDAGraphMode.FULL, []).extend(added)
        self._capture_descs[CUDAGraphMode.FULL].sort(key=lambda d: (d.num_tokens, d.num_reqs or 0), reverse=True)
        for d in added:
            for tokens in range(1, d.num_tokens + 1):
                candidates = self._candidates.setdefault((tokens, d.num_active_loras), [])
                candidates.append(d)
        for candidates in self._candidates.values():
            candidates.sort(key=lambda d: (
                0 if d.cg_mode == CUDAGraphMode.FULL else 1,
                d.num_tokens,
                d.num_reqs if d.num_reqs is not None else self.max_num_reqs + 1))

    from vllm.v1.worker.gpu import cudagraph_utils as cg
    compatible = cg._is_compatible

    @wraps(compatible)
    def is_compatible(desc, num_reqs, num_tokens, *args, **kwargs):
        if desc.num_reqs == 1 and desc.max_query_len is not None and desc.num_tokens != num_tokens:
            return False
        return compatible(desc, num_reqs, num_tokens, *args, **kwargs)

    cg._is_compatible = is_compatible
    CudaGraphManager._init_candidates = init_candidates
    reallocate = AV.reallocate_drafts
    prepare = GPUModelRunner.prepare_inputs

    @wraps(prepare)
    def prepare_inputs(runner, *args, **kwargs):
        av = runner.adaptive_verification
        if av is not None:
            # This alias was initialized by the runner and is rewritten every step
            # before reallocate_drafts. Never reuse a previous step's QSL.
            av._flashspec_runner_qsl = runner.input_buffers.query_start_loc
        return prepare(runner, *args, **kwargs)

    @wraps(reallocate)
    def reallocate_drafts(av, req_ids, idx_mapping):
        budget = av._batch_budget if fast_component('FULL_BUDGET') else None
        if budget is not None and getattr(av, '_flashspec_runner_qsl', None) is av.query_start_loc:
            drafts, non_drafts, admitted = budget
            if admitted == sum(drafts[r] for r in req_ids):
                # prepare_inputs already uploaded exact QSL. Only logits boundaries
                # remain; eliminate capacity H2D, both GPU scans and zero fills.
                cu = np.empty(len(req_ids) + 1, dtype=np.int32)
                cu[0] = 0
                np.cumsum([drafts[r] + av.num_bonus_tokens for r in req_ids], out=cu[1:])
                async_tensor_h2d(cu, out=av._cu_num_logits[:len(cu)])
                av._batch_budget = None
                return av._cu_num_logits[:len(cu)], av.query_start_loc, admitted, None
        return reallocate(av, req_ids, idx_mapping)

    GPUModelRunner.prepare_inputs = prepare_inputs
    AV.reallocate_drafts = reallocate_drafts
    CudaGraphManager._flashspec_r2 = True
    return True


def single_full_budget_guard(av, scheduled, drafts, cfg):
    """Same pure c1 full-K policy as Round 1; never read stale CPU scores."""
    if (cfg is None or not cfg.enable_c1_tile_guard or len(scheduled) != 1
            or av.num_bonus_tokens != 1):
        return False
    rid = next(iter(scheduled))
    count = len(drafts.get(rid, ()))
    if (count != av.num_speculative_steps or scheduled[rid] != count + 1
            or scheduled[rid] > cfg.c1_tile_max_tokens
            or count + 1 > av._max_total_logits):
        return False
    slot = av.req_states.req_id_to_index[rid]
    return av.req_states.num_computed_tokens_np[slot] + 1 >= av.req_states.prefill_len.np[slot]


def install_confidence_fast_path():
    """Install AFTER the D-Cut optimizer so its budget hook cannot overwrite this."""
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import AdaptiveVerificationManager as AV
    if getattr(AV, '_flashspec_r2_confidence', False):
        return False
    if enabled('FLASHSPEC_QWEN4EXP_ASYNC_CONF'):
        from .round3 import install_async_confidence
        return install_async_confidence()
    record, get = AV.record_confidences, AV.get_num_tokens

    @wraps(record)
    def record_confidences(av, confidence, batch):
        if batch.num_reqs == 1:
            av._confidence_probs[batch.idx_mapping] = confidence[:1]
            av._flashspec_skipped_confidences = True
            return
        return record(av, confidence, batch)

    @wraps(get)
    def get_num_tokens(av, scheduled, drafts):
        from flashspec_qwen_38fn.av_iter2_patch import _PATCH_STATE
        cfg = _PATCH_STATE.get('cfg')
        if single_full_budget_guard(av, scheduled, drafts, cfg):
            rid = next(iter(scheduled))
            count = len(drafts[rid])
            av._batch_budget = ({rid: count}, {rid: scheduled[rid] - count}, count)
            # Do not let a later multi-request wall-lambda update attribute the
            # whole c1 interval to the last multi-request step.
            av._flashspec_prev_step_ts = None
            av._flashspec_prev_step_info = None
            return scheduled[rid]
        if getattr(av, '_flashspec_skipped_confidences', False):
            clear_skipped_confidences(av)
        return get(av, scheduled, drafts)

    AV.record_confidences, AV.get_num_tokens = record_confidences, get_num_tokens
    AV._flashspec_r2_confidence = True
    return True


def install_ple_one_block():
    from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPLELayer
    cls = Qwen4ExpPLELayer
    if getattr(cls, '_flashspec_one_block', False):
        return False
    original = cls.get_kv_cache_config

    @wraps(original)
    def get_config(layer, cfg):
        config = original(layer, cfg)
        if not cfg.cache_config.enable_prefix_caching and cfg.num_speculative_tokens > 0:
            # Preserve MambaSpec.shapes: history + K rollback tokens live WITHIN
            # this state. Only the manager's unused additional blocks are removed.
            manager = config.manager_config
            config = replace(config, manager_config=replace(
                manager, params=replace(manager.params, num_speculative_blocks=0)))
        return config

    cls.get_kv_cache_config = get_config
    cls._flashspec_one_block = True
    return True


def install():
    result = {}
    if enabled('FLASHSPEC_QWEN4EXP_FAST_AV'):
        result['fast_av'] = install_fast_av()
    if enabled('FLASHSPEC_QWEN4EXP_PLE_1BLOCK'):
        result['ple_one_block'] = install_ple_one_block()
    if enabled('FLASHSPEC_DFLASH_FLASHINFER'):
        # SM120 supports only 16/32/64 kernel pages. No audited adapter preserving
        # the 1664-token aligned pool exists in this patch; never force selection.
        result['dflash_flashinfer_safe_skip'] = True
    return result
