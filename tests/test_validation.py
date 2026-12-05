from importlib import metadata
from pathlib import Path
import os
import sys
from types import SimpleNamespace

import pytest

from flashspec_qwen_38fn import round7_recoverssm as recover
from flashspec_qwen_38fn import round8_moe_ext as moe
from flashspec_qwen_38fn import round11_lazy_commit as lazy
from flashspec_qwen_38fn import validation


@pytest.mark.parametrize('profile', ['unified', 'agent-prefix-cache'])
@pytest.mark.parametrize('missing_recover_receipt', [False, True])
def test_profile_gate_selection(monkeypatch, tmp_path, profile, missing_recover_receipt):
    checks, commands = [], []
    env = {
        'R7B_GATE_RECEIPT': str(tmp_path / 'r7.json'),
        'R11_GATE_RECEIPT': str(tmp_path / 'r11.json'),
        'FLASHSPEC_ACTIVE': '1',
    }
    args = SimpleNamespace(profile=profile, target='example/target', draft='example/draft')
    monkeypatch.setattr(metadata, 'version', lambda name: 'test-abi')

    def recover_receipt(path):
        checks.append('recover')
        if missing_recover_receipt:
            raise RuntimeError('No valid receipt')
        return dict(torch='test-abi', reference='test-abi')

    def lazy_receipt(path):
        checks.append('lazy')
        assert profile == 'unified', 'Prefix profile must not run the Lazy Commit gate'
        return dict(torch='test-abi', vllm='test-abi')

    def child(command, *, env, check):
        assert check
        assert env["PATH"].split(os.pathsep)[0] == str(Path(sys.executable).parent)
        assert env['FLASHSPEC_ACTIVE'] == '0'
        assert env['QWEN4EXP_R7B_RECOVERSSM'] == '0'
        assert env['R11_COMMIT_MODE'] == 'off'
        assert env['R15_ENABLE_BUCKET'] == '0'
        commands.append(command[2])

    monkeypatch.setattr(recover, 'require_receipt', recover_receipt)
    monkeypatch.setattr(lazy, 'require_receipt', lazy_receipt)
    monkeypatch.setattr(moe, 'certified', lambda arm: True)
    monkeypatch.setattr(validation.subprocess, 'run', child)
    validation.prepare(args, env)
    assert checks == (['recover', 'lazy'] if profile == 'unified' else ['recover'])
    expected = ['flashspec_qwen_38fn.preflight']
    if missing_recover_receipt:
        expected.append('flashspec_qwen_38fn.bench_recoverssm_r7b')
    assert commands == expected
