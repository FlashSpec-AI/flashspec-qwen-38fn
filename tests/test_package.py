import argparse
import ast
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from flashspec_qwen_38fn.cli import launch_plan, main, TARGET, DRAFT
from flashspec_qwen_38fn import round11_lazy_commit as lazy
from flashspec_qwen_38fn import round12_prefix_cache as prefix
from flashspec_qwen_38fn import round8_moe_ext as moe
from flashspec_qwen_38fn.bucket_fill import bucket_solver

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("profile", ["unified", "agent-prefix-cache"])
def test_cli_profiles(profile, capsys):
    main(["serve", "--profile", profile, "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    command, env = plan["command"], plan["environment"]
    spec = json.loads(command[command.index("--speculative-config") + 1])
    assert spec["model"] == DRAFT and TARGET in command
    assert spec["num_speculative_tokens"] == 7
    assert spec["draft_sample_method"] == "probabilistic"
    assert spec["enable_adaptive_verification"]
    assert env["VLLM_DISABLE_COMPILE_CACHE"] == "1"
    assert env["QWEN4EXP_R8_ARM"] == "r8_det_ext_hc"
    cached = profile == "agent-prefix-cache"
    assert spec["rejection_sample_method"] == ("standard" if cached else "block")
    assert env["R11_COMMIT_MODE"] == ("off" if cached else "lazy")
    assert env["R15_ENABLE_BUCKET"] == ("0" if cached else "1")
    assert ("--enable-prefix-caching" in command) == cached
    assert command[command.index("--max-num-seqs") + 1] == ("16" if cached else "64")


def test_overrides_and_environment_isolation(monkeypatch, capsys):
    before = dict(os.environ)
    main(["serve", "--target", "example/target", "--draft", "example/draft", "--host", "127.0.0.1", "--port", "9000", "--max-num-seqs", "8", "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert "example/target" in plan["command"] and "9000" in plan["command"]
    assert os.environ == before


@pytest.mark.parametrize("args", [["--max-num-seqs", "0"], ["--port", "65536"], ["--port", "-1"], ["--profile", "unknown"]])
def test_bad_options(args):
    with pytest.raises(SystemExit):
        main(["serve", *args, "--dry-run"])


def test_plain_python_never_activates_overlay():
    overlay = ROOT / "flashspec_qwen_38fn/overlay"
    env = dict(os.environ, PYTHONPATH=str(overlay), FLASHSPEC_ACTIVE="0")
    result = subprocess.run([sys.executable, "-c", "import sys; assert 'vllm' not in sys.modules; assert 'flashspec_qwen_38fn.runtime' not in sys.modules"], env=env, capture_output=True)
    assert result.returncode == 0, result.stderr


def test_overlay_fails_closed(tmp_path):
    package = tmp_path / "flashspec_qwen_38fn"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "runtime.py").write_text("def install(): raise RuntimeError('test failure')")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT / "flashspec_qwen_38fn/overlay"), str(tmp_path))), FLASHSPEC_ACTIVE="1")
    result = subprocess.run([sys.executable, "-c", "raise AssertionError('must not execute')"], cwd=tmp_path, env=env, capture_output=True)
    assert result.returncode != 0 and b"overlay installation failed" in result.stderr


@pytest.mark.parametrize("accepted", range(1, 9))
def test_lazy_commit_lifecycle(accepted):
    state = lazy.SlotOracle()
    expected = []
    for step in range(12):
        records = [(step, j) for j in range(8)]
        state.verify(records)
        state.accept(accepted)
        expected.extend(records[:accepted])
        if step % 3 == 0:
            state.boundary()
            assert state.base == expected and state.pending == 0
    state.flush()
    assert state.base == expected


@pytest.mark.parametrize("block", [848, 1616, 1856, 64])
@pytest.mark.parametrize("depth", range(13))
def test_prefix_ring_capacity(block, depth):
    capacity = prefix.qsa_ring_capacity(4, depth, block)
    assert capacity >= 4 + depth and block % capacity == 0 and capacity % 4 == 0


def test_prefix_rejects_invalid_capacity():
    with pytest.raises(ValueError):
        prefix.qsa_ring_capacity(4, 13, 16)


def test_bucket_fill_and_mixed_guard():
    cost = SimpleNamespace(pad_bucket=lambda actual: 8, cudagraph_limit=16, full_cg_limit=16,
                           verify_costs_range=lambda *args: [2.0])
    for mixed, score, expected in [(False, 0.1, 3), (True, 0.1, 1), (False, -0.1, 1), (False, float("nan"), 1)]:
        original = lambda **kw: (1, 8, 0.0, dict(is_mixed=mixed, step_ms_est=3.0, verify_ms_est=2.0))
        result = bucket_solver(original)(cost_model=cost, cfg=SimpleNamespace(enable_cg_bucket_fill=True),
            num_non_draft_tokens_total=1, max_draft_budget=3, scores=np.array([0.9, score, score]),
            num_sampling_requests=1, num_reqs=1)
        assert result[0] == expected


def test_fingerprints_and_receipts_fail_closed(tmp_path):
    assert len(moe.source_fingerprint()) == 64
    assert len(lazy.digest()) == 64
    from flashspec_qwen_38fn.round7_recoverssm import source_digest, require_receipt
    assert len(source_digest()) == 64
    bad = tmp_path / "bad.json"
    bad.write_text('{"passed": true, "digest": "wrong"}')
    with pytest.raises(RuntimeError):
        lazy.require_receipt(bad)
    with pytest.raises(RuntimeError):
        require_receipt(bad)


def test_local_import_closure():
    package = ROOT / "flashspec_qwen_38fn"
    for path in package.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.ImportFrom):
                continue
            module = node.module or ""
            if module.startswith("flashspec_qwen_38fn."):
                assert (ROOT / module.replace(".", "/")).with_suffix(".py").exists(), (path.name, module)
            if node.level:
                base = path.parent
                for _ in range(node.level - 1):
                    base = base.parent
                if module:
                    assert (base / module.replace(".", "/")).with_suffix(".py").exists(), (path.name, module)


def test_core_cpu_imports():
    for name in ["patch", "round2", "round3", "round4", "round5", "round7_moe", "round8_hc_upmix", "av_iter1_patch", "av_iter2_patch", "dcut_v4", "routed_profile", "moe_cost_curve", "bench_moe_r7a", "bench_r8_cold"]:
        importlib.import_module("flashspec_qwen_38fn." + name)


@pytest.mark.parametrize("profile", ["unified", "agent-prefix-cache"])
def test_serve_validates_then_executes_profile(monkeypatch, profile):
    from flashspec_qwen_38fn import validation
    import flashspec_qwen_38fn.cli as cli
    calls = []
    monkeypatch.setenv("R11_COMMIT_MODE", "lazy")
    monkeypatch.setenv("R15_ENABLE_BUCKET", "1")
    monkeypatch.setenv("VLLM_GPU_SYNC_CHECK", "error")

    def prepare(args, env):
        calls.append("prepare")
        assert args.profile == profile
        assert env["FLASHSPEC_PROFILE"] == profile

    def execute(executable, command, env):
        calls.append("exec")
        assert executable == sys.executable
        assert env["PATH"].split(os.pathsep)[0] == str(Path(sys.executable).parent)
        assert env["FLASHSPEC_PROFILE"] == profile
        assert "VLLM_GPU_SYNC_CHECK" not in env
        spec = json.loads(command[command.index("--speculative-config") + 1])
        if profile == "agent-prefix-cache":
            assert env["QWEN4EXP_R7B_RECOVERSSM"] == "0"
            assert env["R11_COMMIT_MODE"] == "off"
            assert env["R15_ENABLE_BUCKET"] == "0"
            assert env["R12_PREFIX_MODE"] == "plan_b"
            assert spec["rejection_sample_method"] == "standard"
        else:
            assert env["R11_COMMIT_MODE"] == "lazy"
            assert env["R15_ENABLE_BUCKET"] == "1"
            assert spec["rejection_sample_method"] == "block"

    monkeypatch.setattr(validation, "prepare", prepare)
    monkeypatch.setattr(cli.os, "execve", execute)
    main(["serve", "--profile", profile])
    assert calls == ["prepare", "exec"]


@pytest.mark.parametrize("profile", ["unified", "agent-prefix-cache"])
def test_profile_install_order(monkeypatch, profile):
    from types import ModuleType
    from flashspec_qwen_38fn import runtime
    calls = []
    hooks = {
        'patch': ['install_qwen4exp_dcut_patch'], 'round5': ['install'],
        'round2': ['install_confidence_fast_path'], 'round3': ['install_async_confidence'],
        'av_iter2_patch': ['install_iter2_patch'], 'round8_moe_ext': ['install'],
        'round8_hc_upmix': ['install'], 'round7_recoverssm': ['install'],
        'round11_lazy_commit': ['install'], 'bucket_fill': ['install'],
        'round12_prefix_cache': ['install'],
    }
    for name, functions in hooks.items():
        module = ModuleType('flashspec_qwen_38fn.' + name)
        for function in functions:
            def invoke(name=name):
                calls.append(name)
                return True
            setattr(module, function, invoke)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv('FLASHSPEC_PROFILE', profile)
    runtime.install()
    shared = ['patch', 'round5', 'av_iter2_patch', 'round2', 'round3',
              'round8_moe_ext', 'round8_hc_upmix']
    expected = (['round12_prefix_cache'] if profile == 'agent-prefix-cache' else
                ['round7_recoverssm', 'round11_lazy_commit', 'bucket_fill'])
    assert calls == shared + expected
