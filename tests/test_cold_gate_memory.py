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
    assert config['max_model_len'] == 2048
    assert config['gpu_memory_utilization'] == 0.85
    assert config['enforce_eager'] and not config['enable_prefix_caching']
    assert not config['speculative_config']['enable_adaptive_verification']
    assert config['speculative_config']['num_speculative_tokens'] == 7
    assert allocator.fraction == initial_fraction
    assert b12x._run_b12x_moe_plan is original_dispatch
    assert runner.prepare_inputs is original_prepare


def hc_observer(active, real):
    import ast
    import inspect
    from flashspec_qwen_38fn import bench_r8_cold
    tree = ast.parse(inspect.getsource(bench_r8_cold.main))
    observer = next(node for node in tree.body[0].body
                    if isinstance(node, ast.FunctionDef) and node.name == 'observe')
    namespace = dict(torch=NS(cat=lambda chunks, dim: Rows(
                         value for chunk in chunks for value in chunk.values)),
                     active_generation=active, real=real,
                     original=lambda owner, low, xn: (low, xn))
    exec(compile(ast.Module(body=[observer], type_ignores=[]), '<observer>', 'exec'), namespace)
    return namespace['observe']


class Rows:
    def __init__(self, values):
        self.values = list(values)

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return Rows(self.values[index])

    def clone(self):
        return Rows(self.values)


@pytest.mark.parametrize('count', [0, 8, 64, 80, 120])
@pytest.mark.parametrize('active,combine', [(True, True), (False, True), (True, False)])
def test_real_hc_observer_preserves_large_prefill_rows(count, active, combine):
    real = {}
    observe = hc_observer([active], real)
    owner = NS(use_combine=combine)
    low, xn = Rows(range(count)), Rows(range(1000, 1000 + count))
    assert observe(owner, low, xn) == (low, xn)
    if active and combine and count:
        assert real['owner'] is owner
        assert real['low'].values == low.values[:80]
        assert real['xn'].values == xn.values[:80]
        if count >= 64:
            assert len(real['low']) >= 64
    else:
        assert not real


def test_real_hc_observer_accumulates_small_steps_and_stops_at_capacity():
    real = {}
    observe = hc_observer([True], real)
    owner = NS(use_combine=True)
    offset = 0
    for count in [12, 16, 20, 24, 16]:
        low = Rows(range(offset, offset + count))
        xn = Rows(range(1000 + offset, 1000 + offset + count))
        assert observe(owner, low, xn) == (low, xn)
        offset += count
        assert len(real['low']) == min(offset, 80)
    assert real['low'].values == list(range(80))
    assert real['xn'].values == list(range(1000, 1080))
    for m in [8, 24, 48, 64]:
        assert len(real['low'][:m]) == len(real['xn'][:m]) == m
    saved = (real['low'], real['xn'])
    observe(owner, Rows(range(200)), Rows(range(200)))
    assert (real['low'], real['xn']) == saved


def test_real_hc_observer_never_mixes_module_weights():
    real = {}
    observe = hc_observer([True], real)
    owner, other = NS(use_combine=True), NS(use_combine=True)
    observe(owner, Rows(range(12)), Rows(range(12)))
    observe(other, Rows(range(100, 180)), Rows(range(100, 180)))
    assert real['owner'] is owner
    assert real['low'].values == list(range(12))
    observe(owner, Rows(range(12, 80)), Rows(range(12, 80)))
    assert real['low'].values == list(range(80))


def test_calibration_has_long_public_prefills_even_at_concurrency_one():
    from flashspec_qwen_38fn.prompts import get_prompts
    prompts = get_prompts(10)
    assert len(prompts) == 10
    assert all(len(p.prompt.split()) >= 100 for p in prompts[:2])
    assert prompts[0] == get_prompts(1)[0]
    assert 'Problem 16:' in prompts[0].prompt
