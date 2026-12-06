import json
import os

import pytest

from flashspec_qwen_38fn import round7_moe as backend
from flashspec_qwen_38fn import round8_moe_ext as moe


@pytest.fixture
def certificate(monkeypatch, tmp_path):
    data = dict(schema=8, reference='fp32_dequant', source_fingerprint='test-source',
                versions=moe.VERSIONS, cluster_override=None, max_fused_m=24, stage1_go=True,
                arms={'r8_det_ext_hc': {'passed': True}, 'r8_ext_hc': {'passed': True}})
    path = tmp_path / 'certificate.json'
    monkeypatch.setenv('QWEN4EXP_R8_CERTIFICATE', str(path))
    monkeypatch.setenv('QWEN4EXP_R8_ARM', 'r8_det_ext_hc')
    monkeypatch.setenv('QWEN4EXP_R7_ARM', '')
    monkeypatch.setenv('R8_HC_DOWN_MAX_FUSED_M', '24')
    monkeypatch.delenv('QWEN4EXP_R7_CLUSTERS', raising=False)
    monkeypatch.setattr(moe, 'source_fingerprint', lambda: 'test-source')

    def save():
        path.write_text(json.dumps(data))

    save()
    return data, save


@pytest.mark.parametrize('det,ext,expected,mapping', [
    (True, True, 'r8_det_ext_hc', 'r7a_combo'),
    (False, True, 'r8_ext_hc', 'r7a_ext_route'),
])
def test_install_uses_only_certified_variant(monkeypatch, capsys, certificate, det, ext, expected, mapping):
    data, save = certificate
    data['arms']['r8_det_ext_hc']['passed'] = det
    data['arms']['r8_ext_hc']['passed'] = ext
    save()
    # Register all backend mutations for restoration after this test.
    for name in ['certified', 'config_changes', 'emit']:
        monkeypatch.setattr(backend, name, getattr(backend, name))

    def install():
        assert backend.certified(mapping)
        return os.environ['QWEN4EXP_R7_ARM']

    monkeypatch.setattr(backend, 'install', install)
    assert moe.install() == mapping
    assert os.environ['QWEN4EXP_R8_ARM'] == expected  # HC reads this same selection.
    assert moe.certified(expected)
    warning = capsys.readouterr().err
    if det:
        assert warning == ''
    else:
        assert 'WARNING' in warning and 'r8_det_ext_hc -> r8_ext_hc' in warning
        assert 'deterministic kernel is disabled' in warning
        assert moe.config_changes(mapping, 8, 10)['route_planner'] == 'triton'


def test_two_failed_variants_block_startup(certificate):
    data, save = certificate
    for entry in data['arms'].values():
        entry['passed'] = False
    save()
    with pytest.raises(RuntimeError):
        moe.install()


@pytest.mark.parametrize('field,value', [
    ('stage1_go', False), ('source_fingerprint', 'stale'), ('versions', {}),
    ('schema', 7), ('reference', 'other'), ('cluster_override', 'wrong'), ('max_fused_m', 32),
])
def test_fallback_never_uses_invalid_certificate(certificate, field, value):
    data, save = certificate
    data['arms']['r8_det_ext_hc']['passed'] = False
    data[field] = value
    save()
    assert not moe.certified('r8_ext_hc')
    with pytest.raises(RuntimeError):
        moe.select_arm('r8_det_ext_hc')


@pytest.mark.parametrize('primary', [None, {}, {'passed': 0}])
def test_fallback_requires_explicit_failed_primary(certificate, primary):
    data, save = certificate
    data['arms']['r8_det_ext_hc'] = primary
    save()
    with pytest.raises(RuntimeError):
        moe.select_arm('r8_det_ext_hc')


def test_selection_reads_one_certificate_snapshot(monkeypatch, certificate):
    data, save = certificate
    data['arms']['r8_det_ext_hc']['passed'] = False
    save()
    read = moe._certificate
    calls = []

    def snapshot():
        calls.append(True)
        return read()

    monkeypatch.setattr(moe, '_certificate', snapshot)
    assert moe.select_arm('r8_det_ext_hc') == 'r8_ext_hc'
    assert len(calls) == 1
