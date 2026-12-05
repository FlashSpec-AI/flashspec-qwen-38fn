import ast
import inspect
import types
from types import SimpleNamespace as NS
import pytest
from flashspec_qwen_38fn import round12_prefix_cache as r


def test_ring_ast_adapter():
    def get(self, vllm_config):
        span = self.compress_ratio + vllm_config.num_speculative_tokens
        capacity = (span + 3) // 4 * 4
        assert self.cache_config.block_size % capacity == 0
        return capacity

    fn = r.compile_adapter(get, r.RingAdapter().visit, {"qsa_ring_capacity": r.qsa_ring_capacity})
    assert (
        fn(NS(compress_ratio=4, cache_config=NS(block_size=848)), NS(num_speculative_tokens=7))
        == 16
    )

def test_both_commits_precede_neutralization():
    counts = [8, 3]
    shared = [8, 3]
    seen = []

    class Metadata:
        def __init__(self, name):
            self.name = name

        def commit_recoverssm_state(self, actual):
            assert actual is counts and actual == [8, 3] and shared == [8, 3]
            seen.append(self.name)
            return self.name

    def neutralize(meta):
        seen.append("neutral " + meta)
        shared[:] = [1, 1]

    r.commit_then_neutralize([Metadata("GDN"), Metadata("PLE")], counts, neutralize)
    assert seen == ["GDN", "PLE", "neutral GDN", "neutral PLE"] and counts == [8, 3]

def test_vendored_ple_source_contract():
    tree = ast.parse(r.PLE_SOURCE)
    assert any(
        isinstance(n, ast.ClassDef) and n.name == "PleRecoverSSMMetadataBuilder" for n in tree.body
    )
    assert 'base["num_accepted_tokens"] = self._ones[:num_rows]' in r.PLE_SOURCE
    assert "num_computed_tokens=m.compute_num_computed_tokens() if align else None" in r.PLE_SOURCE
    assert "ALIGN_MODE=block_table is not None" in r.PLE_SOURCE
    assert "request_indices=req_idx" in r.PLE_SOURCE
    assert "recoverssm_context.commit(" in r.PLE_SOURCE

def test_ple_adapter_matches_pinned_r7b_kernel_abi():
    tree = ast.parse(r.ple_compatible_source())
    calls = {
        n.func.value.id: n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Subscript)
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id in ("prepare_commit_plan_kernel", "compact_conv_state_kernel")
    }
    assert len(calls["prepare_commit_plan_kernel"].args) == 20
    assert len(calls["compact_conv_state_kernel"].args) == 14
    for n in ast.walk(tree):
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "recoverssm_spec_rows"
        ):
            assert not n.keywords
