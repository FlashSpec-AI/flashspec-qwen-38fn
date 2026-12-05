"""Exercise the calibration engine without CUDA, including its allocator side effect."""
from contextlib import nullcontext
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest

from flashspec_qwen_38fn import bench_moe_r7a as capture
from flashspec_qwen_38fn import moe_cost_curve, profile_step_breakdown


@pytest.mark.parametrize('failure', [None, 'initialization', 'generation'])
@pytest.mark.parametrize('initial_fraction', [1.0, 0.95])
def test_calibration_reserves_reference_headroom_and_restores_allocator(monkeypatch, failure, initial_fraction):
    allocator = NS(fraction=initial_fraction)
    options, generated, owners = [], [], []
    cuda = NS(
        get_per_process_memory_fraction=lambda: allocator.fraction,
        set_per_process_memory_fraction=lambda fraction: setattr(allocator, 'fraction', fraction),
        synchronize=lambda: None,
    )
    torch = ModuleType('torch')
    torch.cuda = cuda
    monkeypatch.setitem(sys.modules, 'torch', torch)
    b12x = NS(_run_b12x_moe_plan=lambda **kw: None)
    original_dispatch = b12x._run_b12x_moe_plan
    for name in ['vllm', 'vllm.model_executor', 'vllm.model_executor.layers',
                 'vllm.model_executor.layers.fused_moe']:
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules['vllm.model_executor.layers.fused_moe'].b12x = b12x

    class LLM:
        def __init__(self, **kw):
            options.append(kw)
            allocator.fraction = 0.78  # Emulate the engine's KV-cache allocator cap.
            if failure == 'initialization':
                raise RuntimeError('initialization failed')
            owners.append(self)

        def generate(self, prompts, params):
            if failure == 'generation':
                raise RuntimeError('generation failed')
            generated.append(len(prompts))

    sys.modules['vllm'].LLM = LLM
    sys.modules['vllm'].SamplingParams = lambda **kw: kw
    runner = NS(prepare_inputs=lambda *a, **kw: None, model=NS(), speculator=NS())
    original_prepare = runner.prepare_inputs
    monkeypatch.setattr(moe_cost_curve, '_locate_model_runner', lambda llm: runner)

    class Events:
        def __init__(self, torch):
            pass

        def wrap(self, *args):
            pass

        def measure(self, *args):
            return nullcontext()

        def resolve(self, row):
            return {}

        def close(self):
            pass

    monkeypatch.setattr(profile_step_breakdown, 'StepEvents', Events)
    if failure:
        with pytest.raises(RuntimeError, match=failure + ' failed'):
            capture.capture_real_layers('public/target', 'public/draft')
    else:
        llm, samples, steps = capture.capture_real_layers('public/target', 'public/draft')
        assert llm is owners[0]  # Retain ownership of canonical sampled weight storage.
        assert generated == [1, 3, 6, 10]
        assert [row['bucket'] for row in steps] == [8, 24, 48, 80]
    config = options[0]
    assert config['gpu_memory_utilization'] == 0.85
    assert config['enforce_eager'] and not config['enable_prefix_caching']
    assert not config['speculative_config']['enable_adaptive_verification']
    assert config['speculative_config']['num_speculative_tokens'] == 7
    assert allocator.fraction == initial_fraction
    assert b12x._run_b12x_moe_plan is original_dispatch
    assert runner.prepare_inputs is original_prepare
