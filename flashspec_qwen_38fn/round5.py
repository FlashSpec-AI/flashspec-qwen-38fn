"""Round 5 opt-in load/capture hooks for vLLM bf151b7eb; no CUDA at import."""
import gc
import logging
import os
from contextlib import contextmanager
from functools import wraps
from types import MappingProxyType

logger = logging.getLogger(__name__)
_CUDAGRAPH_PROGRAMS = []


def _log(msg, *args):
    logger.info(msg, *args)
    text = msg % args if args else msg
    print(f'[flashspec:round5 pid={os.getpid()}] {text}', flush=True)


def install_retention(gc_utils, model_runner, retain):
    original = gc_utils.freeze_gc_for_cudagraph_capture
    if getattr(original, '_flashspec_r5', False):
        model_runner.freeze_gc_for_cudagraph_capture = original
        return False

    @contextmanager
    @wraps(original)
    def capture(*args, **kwargs):
        with original(*args, **kwargs):
            retained = None
            try:
                with retain() as retained:
                    yield
            finally:
                if retained is not None:
                    _CUDAGRAPH_PROGRAMS.append(retained)
        owners = getattr(retained, 'owners', None)
        count = len(owners) if owners is not None else (len(retained) if hasattr(retained, '__len__') else -1)
        _log('Round5 retained_programs=%d', count)

    capture._flashspec_r5 = True
    gc_utils.freeze_gc_for_cudagraph_capture = capture
    model_runner.freeze_gc_for_cudagraph_capture = capture
    return True


def register_sm120(plans):
    if (12, 0) in plans:
        return False
    plans[(12, 0)] = MappingProxyType({
        shape: MappingProxyType({m: config for m, config in row.items() if m <= 16})
        for shape, row in plans[(12, 1)].items()
    })
    _log('Round5 installed SM120 BF16 skinny GEMM plans (M<=16)')
    return True


def body_mode():
    mode = os.environ.get('QWEN4EXP_DRAFT_BODY_QUANT', 'bf16')
    if mode not in ('bf16', 'fp8_noqkv', 'fp8_all'):
        raise ValueError(f'Invalid QWEN4EXP_DRAFT_BODY_QUANT: {mode}')
    return mode


def body_layers(draft, mode):
    if mode == 'bf16':
        return []
    if mode not in ('fp8_noqkv', 'fp8_all'):
        raise ValueError(mode)
    assert len(draft.model.layers) == 5, 'Round5 expects DFlash2 five-layer draft'
    result = []
    for block in draft.model.layers:
        result.extend([block.self_attn.o_proj, block.mlp.gate_up_proj, block.mlp.down_proj])
        if mode == 'fp8_all':
            result.append(block.self_attn.qkv_proj)
    return [*result, draft.model.fc]


def _snapshot(module):
    weight = module.weight
    return module, weight, getattr(module, 'quant_method', None), (None if weight.is_inference() else weight._version)


def _assert_unchanged(snapshot):
    module, weight, method, version = snapshot
    assert module.weight is weight and getattr(module, 'quant_method', None) is method
    assert (None if weight.is_inference() else weight._version) == version


def quantize_body(draft, target_head, mode, convert, memory, cleanup):
    """Dependency-injected orchestration; only selected existing layers mutate."""
    if mode == 'bf16':
        return draft
    protected = [_snapshot(target_head), _snapshot(draft.model.embed_tokens), _snapshot(draft.lm_head)]
    layers = body_layers(draft, mode)
    assert not any(layer is snap[0] for layer in layers for snap in protected)
    before = memory()
    for layer in layers:
        convert(layer)
    if mode == 'fp8_all':
        draft.model._build_fused_kv_buffers()
    cleanup()
    after = memory()
    for snapshot in protected:
        _assert_unchanged(snapshot)
    _log('Round5 draft_body=%s quantized_layers=%d allocated_before=%d allocated_after=%d '
         'reserved_before=%d reserved_after=%d freed_bytes=%d',
         mode, len(layers), before[0], after[0], before[1], after[1], before[0]-after[0])
    return draft


def convert_ptpc(layer):
    import torch
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.online.fp8 import (
        Fp8PtpcOnlineLinearMethod, init_fp8_linear_kernel,
        MarlinFP8ScaledMMLinearKernel, HummingFP8ScaledMMLinearKernel,
    )
    assert isinstance(layer, LinearBase) and type(layer.quant_method) is UnquantizedLinearMethod
    weight = layer.weight  # Never call create_weights: it registers meta tensors.
    assert weight.dtype == torch.bfloat16 and weight.is_cuda
    orig_dtype = weight.dtype
    orig_data_ptr = weight.data_ptr() if hasattr(weight, 'data_ptr') else None
    # Mirror metadata normally initialized by OnlineLinearBase.create_weights.
    # Keep fused output partitions; Row/Column/QKV forward implementations stay intact.
    layer.logical_widths = list(layer.output_partition_sizes)
    assert sum(layer.logical_widths) == weight.shape[0]
    layer.input_size_per_partition = weight.shape[1]
    layer.output_size_per_partition = weight.shape[0]
    layer.orig_dtype = weight.dtype
    layer.weight_block_size = None
    method = Fp8PtpcOnlineLinearMethod()
    method.fp8_linear = init_fp8_linear_kernel(
        activation_quant_key=method.activation_quant_key, weight_quant_key=method.weight_quant_key,
        weight_shape=weight.shape, input_dtype=method.input_dtype, out_dtype=method.out_dtype,
        module_name=type(method).__name__)
    if isinstance(method.fp8_linear, (MarlinFP8ScaledMMLinearKernel, HummingFP8ScaledMMLinearKernel)):
        raise ValueError('PTPC requires per-token activation quantization')
    layer._already_called_process_weights_after_loading = False
    layer.quant_method = method
    method.process_weights_after_loading(layer)
    # vLLM's replace_parameter keeps the Parameter wrapper when uses_meta_device=True
    # and rebinds .data to the new FP8 tensor (freeing the original BF16 storage).
    replaced = (
        (layer.weight is not weight)
        or (layer.weight.dtype != orig_dtype)
        or (orig_data_ptr is not None and layer.weight.data_ptr() != orig_data_ptr)
    )
    assert replaced and layer._already_called_process_weights_after_loading
    _log('Round5 PTPC layer=%s kernel=%s dtype=%s logical_outputs=%s',
         getattr(layer, 'prefix', type(layer).__name__), type(method.fp8_linear).__name__,
         layer.weight.dtype, layer.logical_widths)
    del weight


def install_body():
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator, utils
    original = speculator.load_dflash_model  # wraps Round4 private-head hook
    if getattr(original, '_flashspec_r5_body', False):
        return False

    @wraps(original)
    def load(target_model, vllm_config):
        import torch
        from vllm.config import set_current_vllm_config
        from vllm.model_executor.model_loader.utils import set_default_torch_dtype
        from vllm.v1.worker.gpu.spec_decode.eagle.utils import get_target_lm_head
        language = target_model.get_language_model() if hasattr(target_model, 'get_language_model') else target_model
        head = get_target_lm_head(target_model, language)
        draft = original(target_model, vllm_config)
        def cleanup():
            gc.collect()
            torch.cuda.empty_cache()
        with set_current_vllm_config(vllm_config), set_default_torch_dtype(torch.bfloat16):
            quantize_body(draft, head, body_mode(), convert_ptpc,
                          lambda: (torch.cuda.memory_allocated(head.weight.device),
                                   torch.cuda.memory_reserved(head.weight.device)), cleanup)
        assert get_target_lm_head(target_model, language) is head
        return draft
    load._flashspec_r5_body = True
    speculator.load_dflash_model = utils.load_dflash_model = load
    return True


def install():
    result = {}
    if os.environ.get('QWEN4EXP_B12X_RETAIN') == '1':
        from vllm.platforms import current_platform
        cap = current_platform.get_device_capability()
        if current_platform.is_cuda() and cap and cap[0] == 12:
            try:
                from b12x._lib.compile_plan import retain_compiled_programs
            except ImportError:
                logger.warning('Round5 retention unavailable: b12x retain_compiled_programs missing')
            else:
                from vllm.utils import gc_utils
                from vllm.v1.worker.gpu import model_runner
                result['retention'] = install_retention(gc_utils, model_runner, retain_compiled_programs)
    if os.environ.get('QWEN4EXP_SM120_SKINNY_GEMM') == '1':
        from vllm.models.qwen4_exp.nvidia.low_latency_gemm import QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY
        result['skinny'] = register_sm120(QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY)
    if body_mode() != 'bf16':
        result['draft_body'] = install_body()
    return result
