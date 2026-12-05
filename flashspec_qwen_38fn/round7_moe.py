"""Round7A opt-in experts-only hooks for vLLM bf151b7eb / FlashInfer 0.7.4.

No GPU imports at module import. Plan metadata never formats GPU tensors.
Route copies are explicitly diagnostic, eager-only, outside timed serving.
"""
import dataclasses
import inspect
import json
import os
from functools import wraps
from pathlib import Path

# Fixed maximum B8 geometry; same-stream layers are serialized by CUDA.
# Keep owners alive for captured graphs, isolate every distinct device/stream.
_DET_WORKSPACES = {}


def det_workspace(stream, *, capturing, allocate):
    key = (stream.device.index, stream.cuda_stream)
    if key not in _DET_WORKSPACES and not capturing:
        _DET_WORKSPACES[key] = allocate(hidden_size=2560, intermediate_size=640,
            top_k=10, max_t=8, device=stream.device)
    return _DET_WORKSPACES.get(key)


ARMS = ('baseline', 'r7a_det_b8', 'r7a_med_m32', 'r7a_ext_route', 'r7a_combo')


def scalar(value):
    if value is None or type(value) in (str, int, float, bool):
        return value
    if isinstance(value, (tuple, list)):
        return [scalar(x) for x in value]
    if isinstance(value, dict):
        return {str(k): scalar(v) for k, v in value.items()}
    if dataclasses.is_dataclass(value):
        return {f.name: scalar(getattr(value, f.name)) for f in dataclasses.fields(value)}
    # Enum values are safe; never str/repr an unknown object or GPU tensor.
    from enum import Enum
    if isinstance(value, Enum):
        return scalar(value.value)
    return {'type': type(value).__name__}


def emit(event, **data):
    path = os.environ.get('QWEN4EXP_R7_PLAN_LOG')
    if path:
        with open(path.replace('{arm}', os.environ.get('QWEN4EXP_R7_ARM', 'baseline')).replace('{pid}', str(os.getpid())), 'a') as f:
            f.write(json.dumps(dict(event=event, pid=os.getpid(), arm=os.environ.get('QWEN4EXP_R7_ARM', 'baseline'), **scalar(data))) + '\n')


def det_eligible(*, tp, sm, dtype, out_dtype, quant_mode, compressed, E, H, I, k,
                 activation, contiguous, actual_dispatch_M, clamp=None,
                 apply_router_weight_on_input=False, ep=1):
    return (tp == ep == 1 and tuple(sm) == (12, 0) and
            dtype == out_dtype == 'bfloat16' and quant_mode == 'nvfp4' and
            not compressed and (E, H, I, k) == (512, 2560, 640, 10) and
            activation == 'silu' and contiguous and 1 <= actual_dispatch_M <= 8 and
            clamp is None and not apply_router_weight_on_input)


def config_changes(arm, tokens, topk, cluster=None):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm in ('r7a_ext_route', 'r7a_combo') and 0 < tokens <= 24 and tokens * topk <= 256:
        return dict(backend='dynamic', dynamic_tile_m=16, dynamic_route_mode='grouped',
                    route_planner='triton', max_active_clusters=cluster)
    if arm in ('r7a_med_m32', 'r7a_combo') and tokens in (24, 48, 80):
        return dict(backend='dynamic', dynamic_tile_m=32, dynamic_route_mode='grouped',
                    route_planner='internal', max_active_clusters=None)
    return {}


def query_for(caps):
    """Exact v0.7.4 _compat.Caps query, including host control snapshot."""
    from b12x.moe.fused_moe import _impl
    from b12x.moe.fused_moe._preparation import _codec_scalar, _control_snapshot
    from b12x.moe.fused_moe._tuning import MoeDecodeQuery
    w = caps.weight_plan
    limit, alpha, beta = _impl._normalize_swiglu_params(
        w.activation, caps.swiglu_limit, caps.swiglu_alpha, caps.swiglu_beta)
    return MoeDecodeQuery(
        quant_mode=_impl._normalize_quant_mode_for_source(caps.quant_mode, w.source_format),
        quant_modes=tuple(sorted(w.quant_modes)), source_format=w.source_format,
        activation=w.activation, io_dtype=w.io_dtype, num_experts=w.num_experts,
        hidden_size=w.hidden_size, intermediate_size=w.intermediate_size,
        top_k=caps.num_topk, num_tokens=caps.max_tokens,
        routed_rows=caps.max_tokens*caps.num_topk, route_num_experts=caps.route_num_experts,
        route_logits_dtype=None if caps.route_logits_dtype is None else
        str(caps.route_logits_dtype).removeprefix('torch.'),
        apply_router_weight_on_input=caps.apply_router_weight_on_input,
        collect_activation_amax=caps.collect_activation_amax,
        deterministic_output=caps.deterministic_output,
        swiglu_limit=_codec_scalar(limit), swiglu_alpha=_codec_scalar(alpha),
        swiglu_beta=_codec_scalar(beta), w13_layout=w.w13_layout,
        weight_layouts=tuple(sorted(x.value for x in w.weight_layouts)),
        w4a16_weight_layout=w.w4a16_weight_layout, w4a16_scale_format=w.w4a16_scale_format,
        w4a16_block_size_m=caps.w4a16_block_size_m, fast_math=caps.w4a16_fast_math,
        numerical_recipe=None, controls=_control_snapshot())


def selected_caps(fused, kwargs, arm=None, cluster=None):
    from b12x.preparation import detect_device
    from b12x.moe.fused_moe._tuning import validate_moe_decode_config
    caps = fused.Caps(**kwargs)
    if cluster is None and os.environ.get('QWEN4EXP_R7_CLUSTERS'):
        cluster = int(os.environ['QWEN4EXP_R7_CLUSTERS'])
    changes = config_changes(arm or os.environ.get('QWEN4EXP_R7_ARM', 'baseline'),
                             caps.max_tokens, caps.num_topk, cluster)
    if changes:
        config = dataclasses.replace(caps.decode_config, **changes)
        validate_moe_decode_config(query_for(caps), config, detect_device(caps.device).identity)
        caps = dataclasses.replace(caps, decode_config=config)
    return caps


def cluster_ladder(caps):
    """Only legal candidates; NVFP4 internal/grouped cluster tuning is rejected."""
    from b12x.preparation import detect_device
    from b12x.moe.fused_moe._tuning import validate_moe_decode_config
    device = detect_device(caps.device).identity
    result = []
    for n in (None, device.sm_count//2, device.sm_count):
        cfg = dataclasses.replace(caps.decode_config, max_active_clusters=n)
        try:
            validate_moe_decode_config(query_for(caps), cfg, device)
        except ValueError:
            continue
        result.append(cfg)
    return result


def route_summary(ids, E, actual_rows):
    rows = ids[:actual_rows]
    hist = [0]*E
    for row in rows:
        for expert in row:
            if 0 <= expert < E:
                hist[expert] += 1
    return dict(U=sum(n > 0 for n in hist), route_histogram=hist,
                actual_rows=actual_rows, padded_rows=len(ids),
                invalid_pairs=sum(not 0 <= x < E for row in rows for x in row))


def source_fingerprint():
    import hashlib
    root = Path(__file__).parent
    files = ('round7_moe.py', 'sm120_det_decode_vendor.py', 'bench_moe_r7a.py',
             'csrc/sm120_nvfp4_moe_decode_det.cu')
    return hashlib.sha256(b''.join((root / f).read_bytes() for f in files)).hexdigest()


def certified(arm):
    if arm == 'baseline':
        return True
    path = os.environ.get('QWEN4EXP_R7_CERTIFICATE')
    if not path:
        return False
    data = json.loads(Path(path).read_text())
    return (data.get('source_fingerprint') == source_fingerprint() and
            data.get('cluster_override') == os.environ.get('QWEN4EXP_R7_CLUSTERS') and
            data.get('schema') == 1) and data.get('arms', {}).get(arm, {}).get('passed') is True


def activation_status(root, tag, arm):
    records = []
    for path in Path(root).glob(f'plans_{tag}_*.jsonl'):
        records.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    records = [r for r in records if r.get('arm') == arm]
    det = any(r.get('event') == 'dispatch' and 1 <= r.get('tokens', 0) <= 8
              and all(r.get(k) is True for k in ('capture', 'eligible', 'workspace_ready',
                                                'order_ready', 'det_dispatched')) for r in records)
    plans = [r for r in records if r.get('event') == 'plan_miss']
    m32 = {r['key'][0] for r in plans if r.get('decode_config', {}).get('dynamic_tile_m') == 32}
    ext = any(0 < r['key'][0] <= 24 and
              r.get('decode_config', {}).get('route_planner') == 'triton' for r in plans)
    required_m32 = {48, 80} if arm == 'r7a_combo' else {24, 48, 80}
    checks = {}
    if arm in ('r7a_det_b8', 'r7a_combo'): checks['det_capture'] = det
    if arm in ('r7a_med_m32', 'r7a_combo'): checks['m32'] = required_m32 <= m32
    if arm in ('r7a_ext_route', 'r7a_combo'): checks['external_route'] = ext
    return dict(arm=arm, tag=tag, checks=checks, passed=bool(checks) and all(checks.values()))


def install():
    import torch
    from vllm.model_executor.layers.fused_moe import b12x as b
    cls = b.B12xExperts
    if getattr(cls._plan, '_r7a', False):
        return {}
    arm = os.environ.get('QWEN4EXP_R7_ARM', 'baseline')
    if arm not in ARMS or not certified(arm):
        raise RuntimeError(f'Round7A arm lacks strict numerical certificate: {arm}')

    @wraps(cls._plan)
    def plan(self, *, tokens, topk, activation, apply_router_weight_on_input=False):
        key = (max(int(tokens), 1), int(topk), activation, bool(apply_router_weight_on_input))
        if key in self._plans:
            return self._plans[key]
        if b._is_current_stream_capturing():
            raise RuntimeError('Round7A plan miss during capture')
        limit, alpha, beta = self._swiglu_params(activation)
        prepared = self._prepared()
        fused = b._require_b12x_fused_moe()
        caps = selected_caps(fused, dict(max_tokens=key[0], num_topk=key[1],
            device=prepared.w1_fp4.device, weight_plan=prepared.plan,
            core_token_counts=(key[0],), route_num_experts=0, quant_mode=self._quant_mode,
            apply_router_weight_on_input=key[3], swiglu_limit=limit,
            swiglu_alpha=alpha, swiglu_beta=beta, frozen=True))
        result = fused.plan(caps)
        self._plans[key] = result
        launch = getattr(result, 'launch_plan', result)
        emit('plan_miss', layer=id(self), key=(tokens, topk, activation, key[3]),
             decode_config=caps.decode_config.to_dict(),
             implementation=getattr(launch, 'implementation', None),
             execution=getattr(launch, 'execution', None), scratch_bytes=b._b12x_scratch_nbytes(result),
             environment={k:v for k,v in os.environ.items() if k.startswith('B12X_')})
        return result
    plan._r7a = True
    cls._plan = plan
    # Warmup regime discovery MUST use exactly the same Caps selector as _plan.
    def execution_plan(**kw):
        fused = b._require_b12x_fused_moe()
        prepared = kw.pop('prepared')
        tokens, topk = kw.pop('tokens'), kw.pop('topk')
        caps = selected_caps(fused, dict(max_tokens=max(tokens, 1), num_topk=topk,
            device=prepared.w1_fp4.device, weight_plan=prepared.plan, **kw))
        return fused.plan_execution(num_tokens=max(tokens, 1), num_topk=topk,
            device=prepared.w1_fp4.device, weight_plan=prepared.plan,
            decode_config=caps.decode_config, **kw)
    b._b12x_moe_execution_plan = execution_plan
    original_shapes, original_apply = cls.workspace_shapes, cls.apply
    signature = inspect.signature(original_apply)

    def workspace_shapes(self, *args, **kwargs):
        shapes = original_shapes(self, *args, **kwargs)
        # One maximum-sized workspace per stream, shared across serial layers.
        if arm in ('r7a_det_b8', 'r7a_combo'):
            from .sm120_det_decode_vendor import SM120DetMoEWorkspace, load_sm120_det_moe_module
            load_sm120_det_moe_module()
            det_workspace(torch.cuda.current_stream(), capturing=b._is_current_stream_capturing(),
                          allocate=SM120DetMoEWorkspace.allocate)
        return shapes

    @wraps(original_apply)
    def apply(self, *args, **kwargs):
        call = signature.bind(self, *args, **kwargs).arguments
        x, out = call['hidden_states'], call['output']
        p = self._prepared()
        ids, weights = call['topk_ids'], call['topk_weights']
        if os.environ.get('QWEN4EXP_R7_ROUTE_SAMPLE') == '1' and not b._is_current_stream_capturing():
            # Explicit offline diagnostic only. Never enabled in serving timer.
            emit('route', layer=id(self), **route_summary(ids.detach().cpu().tolist(),
                 int(p.num_experts), int(x.shape[0])))
        activation = b._b12x_activation_name(call['activation'])
        parallel = self.moe_config.moe_parallel_config
        eligible = det_eligible(tp=parallel.tp_size, ep=parallel.ep_size,
            sm=torch.cuda.get_device_capability(x.device), dtype=str(x.dtype).removeprefix('torch.'),
            out_dtype=str(out.dtype).removeprefix('torch.'), quant_mode=self._quant_mode,
            compressed=self._csf_scales, E=int(p.num_experts), H=int(p.hidden_size),
            I=int(p.intermediate_size), k=int(ids.shape[1]), activation=activation,
            contiguous=all(t.is_contiguous() for t in (x, out, ids, weights, p.w1_fp4,
                p.w1_blockscale, p.w1_alphas, p.a1_gscale, p.w2_fp4,
                p.w2_blockscale, p.w2_alphas, p.a2_gscale)),
            actual_dispatch_M=int(x.shape[0]), clamp=self._swiglu_params(call['activation'])[0],
            apply_router_weight_on_input=bool(call['apply_router_weight_on_input']))
        stream = torch.cuda.current_stream(x.device)
        capturing = b._is_current_stream_capturing()
        from .sm120_det_decode_vendor import (SM120DetMoEWorkspace,
            ensure_prepared_kernel_order, launch_sm120_det_nvfp4_moe_decode, prepared_arguments)
        det_arm = arm in ('r7a_det_b8', 'r7a_combo')
        ws = det_workspace(stream, capturing=capturing or not (det_arm and eligible),
                           allocate=SM120DetMoEWorkspace.allocate)
        order_ready = (ensure_prepared_kernel_order(p, capturing=capturing)
                       if det_arm and eligible and ws is not None else False)
        dispatch = (det_arm and eligible and ws is not None and order_ready and
                    call['expert_map'] is None and ids.dtype == torch.int32 and weights.dtype == torch.float32)
        # Eager warmup must not hide the subsequent capture dispatch receipt.
        dispatch_key = (int(x.shape[0]), stream.cuda_stream, capturing, dispatch)
        seen = self.__dict__.setdefault('_r7_dispatch_seen', set())
        if dispatch_key not in seen:
            seen.add(dispatch_key)
            emit('dispatch', layer=id(self), tokens=int(x.shape[0]), stream=stream.cuda_stream,
                 capture=capturing, eligible=eligible, workspace_ready=ws is not None,
                 order_ready=order_ready, det_dispatched=dispatch)
        if dispatch:
            launch_sm120_det_nvfp4_moe_decode(x=x, topk_ids=ids, topk_w=weights,
                **prepared_arguments(p), hq=ws.hq, hsf=ws.hsf, part_out=ws.part_out,
                done=ws.done, out=out, gate_first=False, input_scales_are_reciprocal=True)
            return
        return original_apply(self, *args, **kwargs)
    cls.workspace_shapes, cls.apply = workspace_shapes, apply
    return {'round7a': arm}
