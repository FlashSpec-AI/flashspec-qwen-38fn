# SPDX-License-Identifier: Apache-2.0
"""Prefix-cache adapters for vLLM bf151b7eb; no GPU imports at import time.

PR71314 f845ab253d645ebef5c491e1f7e59037dc6d72e8;
PR54912 83eb5568c0d8048ac33ff97ace373fdcecaeac65;
PLE source: PR67590 ca0dfb72e158716c21ce2e99d81633d58ea34996.
Runtime adapters never edit the pinned vLLM checkout or the R7B module.
"""

import ast
import hashlib
import inspect
import json
import os
import sys
import tempfile
import textwrap
import types
from pathlib import Path

PLE_SOURCE = '# SPDX-License-Identifier: Apache-2.0\n# SPDX-FileCopyrightText: Copyright contributors to the vLLM project\n"""RecoverSSM protocol for the Qwen4Exp PLE short-conv layer.\n\nWhen the GDN layers run RecoverSSM, the runner resets the shared num_accepted_tokens to\n1 after each commit (align mode). The PLE dilated short conv keeps an extended window in\none state block and reads it at num_accepted - 1, so it must follow the same protocol:\nevery active decode row takes the spec path, the conv reads at offset 0, and after\nsampling the accepted window is compacted to the front (the shared RecoverSSM compaction\nkernel; in align mode it also writes the block-boundary window)."""\n\nfrom dataclasses import dataclass, field, fields\nfrom typing import Any\n\nimport torch\n\nfrom vllm.logger import init_logger\nfrom vllm.model_executor.layers.mamba.ops.recoverssm import (\n    compact_conv_state_kernel,\n    prepare_commit_plan_kernel,\n)\nfrom vllm.model_executor.layers.mamba.recoverssm_utils import (\n    recoverssm_ptr_table,\n    recoverssm_require,\n)\nfrom vllm.triton_utils import triton\nfrom vllm.v1.attention.backend import AttentionCGSupport\nfrom vllm.v1.attention.backends.recoverssm_metadata import (\n    RecoverSSMMetadata,\n    RecoverSSMPostprocessMetadata,\n    recoverssm_request_indices,\n    recoverssm_spec_rows,\n)\nfrom vllm.v1.attention.backends.short_conv_attn import (\n    PleShortConvAttentionBackend,\n    PleShortConvAttentionMetadata,\n    PleShortConvAttentionMetadataBuilder,\n)\nfrom vllm.v1.attention.backends.utils import NULL_BLOCK_ID\n\nlogger = init_logger(__name__)\n\n\ndef _require(cond: bool, msg: str) -> None:\n    recoverssm_require(cond, msg, "PLE RecoverSSM")\n\n\nclass _PleConvCommit:\n    def __init__(self, conv_states, spec_query_len: int, max_num_reqs: int):\n        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first\n\n        _require(len(conv_states) > 0, "PLE commit requires at least one layer")\n        if not is_conv_state_dim_first():\n            conv_states = [\n                s.transpose(-1, -2) for s in conv_states\n            ]  # -> [blocks, C, W]\n        self.conv_states = list(conv_states)\n        ref = self.conv_states[0]\n        _require(ref.ndim == 3, "PLE conv state must be [blocks, dim, window]")\n        dev = ref.device\n        for s in self.conv_states:\n            _require(\n                s.shape == ref.shape\n                and s.dtype == ref.dtype\n                and s.stride()[1:] == ref.stride()[1:]\n                and s.device == dev,\n                "PLE layers need matching conv states",\n            )\n        self.conv_dim, conv_len = ref.shape[1], ref.shape[2]\n        self.hist = conv_len - spec_query_len + 1\n        _require(self.hist > 0, "PLE conv state is shorter than its window")\n        self.spec_query_len = spec_query_len\n        t = lambda xs: torch.tensor(xs, dtype=torch.int64, device=dev)\n        self.base = recoverssm_ptr_table(self.conv_states, dev)\n        self.bstride = t([s.stride(0) for s in self.conv_states])\n        self.dstride = t([s.stride(1) for s in self.conv_states])\n        self.tstride = t([s.stride(2) for s in self.conv_states])\n        z = lambda: torch.empty(max_num_reqs, dtype=torch.int32, device=dev)\n        self.commit_lens, self.final_idx, self.bnd_idx, self.bnd_len = (\n            z(),\n            z(),\n            z(),\n            z(),\n        )\n\n    def commit(\n        self,\n        num_accepted_tokens,\n        state_indices,\n        query_start_loc,\n        request_indices=None,\n        block_table=None,\n        num_computed_tokens=None,\n        mamba_block_size=None,\n    ):\n        batch = state_indices.shape[0]\n        if batch == 0:\n            return\n        _require(state_indices.ndim == 1, "state indices must be one-dimensional")\n        _require(\n            batch <= self.commit_lens.shape[0],\n            "PLE commit batch exceeds its plan capacity",\n        )\n        _require(\n            query_start_loc.ndim == 1 and query_start_loc.shape[0] == batch + 1,\n            "PLE commit metadata is incompatible",\n        )\n        _require(\n            request_indices is None or request_indices.shape[0] >= batch,\n            "PLE request mapping is too short",\n        )\n        _require(\n            num_accepted_tokens.ndim == 1\n            and (request_indices is not None or num_accepted_tokens.shape[0] >= batch),\n            "PLE accepted-token counts are too short",\n        )\n        _align = (block_table, num_computed_tokens, mamba_block_size)\n        _require(\n            all(x is None for x in _align) or all(x is not None for x in _align),\n            "PLE align metadata is incomplete",\n        )\n        _require(\n            mamba_block_size is None or mamba_block_size >= self.spec_query_len,\n            "PLE align block size must cover one speculative window",\n        )\n        _require(\n            block_table is None or block_table.ndim == 2,\n            "PLE block table must be two-dimensional",\n        )\n        _dev = self.conv_states[0].device\n        _require(\n            all(\n                t_ is None or t_.device == _dev\n                for t_ in (\n                    num_accepted_tokens,\n                    state_indices,\n                    query_start_loc,\n                    request_indices,\n                    block_table,\n                    num_computed_tokens,\n                )\n            ),\n            "PLE commit inputs must be on the same device",\n        )\n        bt = (0, 0) if block_table is None else block_table.stride()\n        prepare_commit_plan_kernel[(batch,)](\n            num_accepted_tokens,\n            request_indices,\n            state_indices,\n            query_start_loc,\n            block_table,\n            num_computed_tokens,\n            self.commit_lens,\n            self.final_idx,\n            self.bnd_idx,\n            self.bnd_len,\n            NULL_BLOCK_ID,\n            mamba_block_size or 1,\n            block_table.shape[1] if block_table is not None else 1,\n            num_accepted_tokens.stride(0),\n            request_indices.stride(0) if request_indices is not None else 0,\n            state_indices.stride(0),\n            query_start_loc.stride(0),\n            bt[0],\n            bt[1],\n            0 if num_computed_tokens is None else num_computed_tokens.stride(0),\n            None,  # one KV cache group: no per-group tables\n            None,\n            0,\n            SPEC_QUERY_LEN=self.spec_query_len,\n            num_warps=1,\n        )\n        compact_conv_state_kernel[\n            (triton.cdiv(self.conv_dim, 256), batch, len(self.conv_states))\n        ](\n            self.conv_states[0],\n            self.base,\n            self.bstride,\n            self.dstride,\n            self.tstride,\n            state_indices,\n            self.commit_lens,\n            self.final_idx,\n            self.bnd_idx,\n            self.bnd_len,\n            NULL_BLOCK_ID,\n            self.conv_dim,\n            self.hist,\n            state_indices.stride(0),\n            None,  # one KV cache group: no per-group tables\n            None,\n            0,\n            BLOCK_D=256,\n            BLOCK_HISTORY=triton.next_power_of_2(self.hist),\n            ALIGN_MODE=block_table is not None,\n            num_warps=4,\n        )\n\n\n@dataclass\nclass PleRecoverSSMCommitMetadata:\n    state_indices: torch.Tensor  # [n]\n    query_start_loc: torch.Tensor  # [n + 1]\n    request_indices: torch.Tensor | None\n    block_table: torch.Tensor | None\n    num_computed_tokens: torch.Tensor | None\n    block_size: int | None\n\n\n@dataclass\nclass PleRecoverSSMMetadata(PleShortConvAttentionMetadata, RecoverSSMMetadata):\n    recoverssm_commit: PleRecoverSSMCommitMetadata | None = None\n    recoverssm_context: Any = field(default=None, repr=False, compare=False)\n\n    def commit_recoverssm_state(self, num_accepted_tokens):\n        c = self.recoverssm_commit\n        if c is None:\n            return None\n        n = self.num_spec_decodes\n        self.recoverssm_context.commit(\n            num_accepted_tokens,\n            c.state_indices[:n],\n            c.query_start_loc[: n + 1],\n            request_indices=c.request_indices,\n            block_table=c.block_table,\n            num_computed_tokens=c.num_computed_tokens,\n            mamba_block_size=c.block_size,\n        )\n        if c.block_table is None:\n            return None\n        assert c.block_size is not None and c.num_computed_tokens is not None\n        return RecoverSSMPostprocessMetadata(\n            num_spec_decodes=n,\n            request_indices=c.request_indices,\n            block_table=c.block_table,\n            num_computed_tokens=c.num_computed_tokens,\n            block_size=c.block_size,\n        )\n\n\nclass PleRecoverSSMMetadataBuilder(PleShortConvAttentionMetadataBuilder):\n    # Same as the GDN RecoverSSM builder: uniform spec-decode batches replay as FULL\n    # graphs on the base builder\'s staged, null-padded buffers; the commit runs after\n    # sampling, outside the graph.\n    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH\n\n    def __init__(self, kv_cache_spec, layer_names, vllm_config, device) -> None:\n        super().__init__(kv_cache_spec, layer_names, vllm_config, device)\n        self._ones = torch.ones(\n            vllm_config.scheduler_config.max_num_seqs, dtype=torch.int32, device=device\n        )\n        self._ctx: _PleConvCommit | None = None\n        self._logged = False\n        self._capturing = False\n\n    def _get_ctx(self):\n        if self._ctx is None:\n            fc = self.vllm_config.compilation_config.static_forward_context\n            convs = [fc[name].kv_cache[0] for name in self.layer_names]\n            ctx = _PleConvCommit(\n                convs, 1 + self.num_spec, self.vllm_config.scheduler_config.max_num_seqs\n            )\n            self._ctx = ctx\n            logger.info(\n                "PLE RecoverSSM commit context: %d layers, history %d",\n                len(convs),\n                ctx.hist,\n            )\n        return self._ctx\n\n    def build(\n        self,\n        common_prefix_len,\n        common_attn_metadata,\n        fast_build=False,\n        *,\n        num_accepted_tokens=None,\n        num_decode_draft_tokens_cpu=None,\n        **kwargs,\n    ):  # type: ignore[override]\n        m = common_attn_metadata\n        rows = None\n        if self.use_spec_decode and num_decode_draft_tokens_cpu is not None:\n            if self._capturing and m.is_prefilling is None:\n                # CUDA graph capture: dummy decode batches, every row a spec window.\n                m = m.replace(is_prefilling=torch.zeros(m.num_reqs, dtype=torch.bool))\n            if m.is_prefilling is None or m.is_prefilling.device.type != "cpu":\n                raise ValueError("PLE RecoverSSM needs the CPU is_prefilling mask")\n            # the same classification as the GDN builder, so both commits map the same\n            # requests\n            num_decode_draft_tokens_cpu, rows = recoverssm_spec_rows(\n                m.is_prefilling,\n                m.query_start_loc_cpu,\n                num_decode_draft_tokens_cpu,\n                m.num_reqs,\n                spec_query_len=1 + self.num_spec,\n            )\n        meta = super().build(\n            common_prefix_len,\n            m,\n            fast_build,\n            num_accepted_tokens=num_accepted_tokens,\n            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,\n            **kwargs,\n        )\n        if (\n            not isinstance(meta, PleShortConvAttentionMetadata)\n            or meta.num_spec_decodes == 0\n        ):\n            return meta\n        base = {f.name: getattr(meta, f.name) for f in fields(meta)}\n        n = meta.num_spec_decodes\n        # sized like the (possibly graph-padded) state indices\n        assert meta.spec_state_indices_tensor is not None\n        num_rows = meta.spec_state_indices_tensor.shape[0]\n        base["num_accepted_tokens"] = self._ones[:num_rows]\n        if rows is None:\n            raise ValueError("PLE RecoverSSM: spec rows without draft counts")\n        req_idx = recoverssm_request_indices(rows, n, m.query_start_loc.device)\n        align = self.vllm_config.cache_config.enable_prefix_caching\n        commit = PleRecoverSSMCommitMetadata(\n            state_indices=meta.spec_state_indices_tensor,\n            query_start_loc=meta.spec_query_start_loc,\n            request_indices=req_idx,\n            block_table=m.block_table_tensor if align else None,\n            num_computed_tokens=m.compute_num_computed_tokens() if align else None,\n            block_size=self.kv_cache_spec.block_size if align else None,\n        )\n        if not self._logged:\n            self._logged = True\n            logger.info("PLE RecoverSSM path taken: %d spec rows, align=%s", n, align)\n        return PleRecoverSSMMetadata(\n            **base, recoverssm_commit=commit, recoverssm_context=self._get_ctx()\n        )\n\n    def build_for_cudagraph_capture(self, common_attn_metadata):\n        self._capturing = True\n        try:\n            return super().build_for_cudagraph_capture(common_attn_metadata)\n        finally:\n            self._capturing = False\n\n\nclass PleRecoverSSMAttentionBackend(PleShortConvAttentionBackend):\n    @staticmethod\n    def get_name() -> str:\n        return "PLE_SHORT_CONV_RECOVERSSM"\n\n    @staticmethod\n    def get_builder_cls() -> type[PleRecoverSSMMetadataBuilder]:\n        return PleRecoverSSMMetadataBuilder\n'


def mode():
    value = os.environ.get("R12_PREFIX_MODE", "plan_a")
    if value not in ("plan_a", "plan_b"):
        raise ValueError("R12_PREFIX_MODE must be plan_a or plan_b")
    return value


def qsa_ring_capacity(compress_ratio, num_speculative_tokens, block_size):
    minimal = compress_ratio * (
        (compress_ratio + num_speculative_tokens + compress_ratio - 1) // compress_ratio
    )
    for capacity in range(minimal, min(block_size, 2 * minimal) + 1, compress_ratio):
        if block_size % capacity == 0:
            return capacity
    raise ValueError("QSA ring cannot widen within 2x; choose a compatible block size")


def cache_blocks_on_free(self, request):
    # PR71314, exact publication contract; aborted/uncomputed/in-flight rows excluded.
    from vllm.v1.request import RequestStatus

    if (
        not self.enable_caching
        or self.retention_interval is None
        or request.status
        not in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        )
    ):
        return
    if not getattr(self, "_r12_alignment_logged", False):
        print("Round12 alignment=" + str(self.cache_hit_alignment_tokens), flush=True)
        self._r12_alignment_logged = True
    rid = request.request_id
    blocks = self.req_to_blocks.get(rid, [])
    processed = min(
        request.num_computed_tokens - request.num_in_flight_tokens,
        self.num_cached_block.get(rid, 0) * self.block_size,
        len(blocks) * self.block_size,
    )
    boundary = processed // self.cache_hit_alignment_tokens * self.cache_hit_alignment_tokens
    if boundary <= request.num_prompt_tokens:
        return
    first = self.get_num_skipped_tokens(request.num_tokens) // self.block_size
    end = boundary // self.block_size
    mask = [not b.is_null and b.block_hash is None for b in blocks[first:end]]
    if any(mask):
        self.block_pool.cache_full_blocks(
            request, blocks, first, end, self.block_size, self.kv_cache_group_id, block_mask=mask
        )


def compile_adapter(original, transform, extra=None):
    source = textwrap.dedent(inspect.getsource(original))
    tree = transform(ast.parse(source))
    ast.fix_missing_locations(tree)
    namespace = dict(original.__globals__)
    if original.__closure__:
        for name, cell in zip(original.__code__.co_freevars, original.__closure__):
            namespace[name] = cell.cell_contents
    namespace.update(extra or {})
    exec(compile(tree, inspect.getsourcefile(original), "exec"), namespace)  # noqa: S102
    return namespace[original.__name__]


class RingAdapter(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        replacement = ast.parse(
            "capacity = qsa_ring_capacity(self.compress_ratio, vllm_config.num_speculative_tokens, self.cache_config.block_size)"
        ).body
        a = next(
            (
                i
                for i, n in enumerate(node.body)
                if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "span" for t in n.targets)
            ),
            None,
        )
        if a is not None:
            z = next(i for i in range(a, len(node.body)) if isinstance(node.body[i], ast.Assert))
            node.body[a : z + 1] = replacement
            return node
        c = next(
            i
            for i, n in enumerate(node.body)
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "capacity" for t in n.targets)
        )
        node.body[c : c + 1] = replacement
        return node


def commit_then_neutralize(step, num_sampled, neutralize):
    # All metadata consume the original batch-row counts before ANY shared reset.
    post = [metadata.commit_recoverssm_state(num_sampled) for metadata in step]
    for meta in post:
        if meta is not None:
            neutralize(meta)


class PleABIAdapter(ast.NodeTransformer):
    """PR67590 grouped-call API -> immutable R7B single-group kernels/helpers."""

    def visit_Call(self, node):
        self.generic_visit(node)
        if (
            isinstance(node.func, ast.Subscript)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in ("prepare_commit_plan_kernel", "compact_conv_state_kernel")
        ):
            tail = node.args[-3:]
            if not all(
                isinstance(x, ast.Constant) and x.value == value
                for x, value in zip(tail, (None, None, 0))
            ):
                raise RuntimeError("Unexpected PLE grouped kernel ABI")
            node.args = node.args[:-3]
        if isinstance(node.func, ast.Name) and node.func.id == "recoverssm_spec_rows":
            node.keywords = [k for k in node.keywords if k.arg != "spec_query_len"]
        return node


def ple_compatible_source():
    return ast.unparse(ast.fix_missing_locations(PleABIAdapter().visit(ast.parse(PLE_SOURCE))))


def load_ple_module():
    name = "vllm.v1.attention.backends.ple_recoverssm"
    if name in sys.modules:
        return sys.modules[name]
    cache = (
        Path(os.environ.get("R12_SOURCE_CACHE", tempfile.gettempdir()))
        / "flashspec-r12"
        / hashlib.sha256(PLE_SOURCE.encode()).hexdigest()[:16]
    )
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "ple_recoverssm.py"
    path.write_text(ple_compatible_source())
    module = types.ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = name.rpartition(".")[0]
    sys.modules[name] = module
    exec(compile(ple_compatible_source(), str(path), "exec"), module.__dict__)  # noqa: S102
    return module


def plan_b_install_source(source):
    """Adapt the pinned R7B initializer in memory, using resident allocations."""
    source = source.replace(
        "group.manager_cls.max_num_blocks_per_req(",
        "group.manager_cls.max_allocated_blocks_per_request(",
    ).replace("self.vllm_config, 1024)", "self.vllm_config)")
    return source.replace("if count != 1:", "if count != (3 if self.prefix_caching else 1):")


def install_plan_b():
    from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPLELayer as Ple
    from vllm.v1.worker.gpu.model_states import mamba_hybrid as mh
    from vllm.v1.worker.gpu.model_states import recoverssm as rs

    from . import round7_recoverssm as r7

    if getattr(mh.MambaHybridModelState, "_r12_b", False):
        return
    if getattr(mh.MambaHybridModelState.prepare_attn, "__module__", "") == r7.__name__:
        raise RuntimeError("Install R12 Plan B before the R7B serving hook")
    # Only copies of the immutable public adapter are changed, in this process.
    init, prepare, postprocess = (
        mh.MambaHybridModelState.__init__,
        mh.MambaHybridModelState.prepare_attn,
        mh.MambaHybridModelState.postprocess_state,
    )
    source = plan_b_install_source(inspect.getsource(r7.install))
    # Keep all TP/PP/dtype/K and ABI gates, remove only the obsolete prefix prohibition.
    validation = inspect.getsource(r7.validate_config).replace(
        "cfg.cache_config.enable_prefix_caching or cfg.cache_config.use_replayssm",
        "cfg.cache_config.use_replayssm",
    )
    ns = dict(r7.__dict__)
    ns["register_op"] = lambda: ns.__setitem__("_OP", r7.register_op()) or ns["_OP"]
    exec(compile(validation + "\n" + source, r7.__file__, "exec"), ns)  # noqa: S102
    os.environ["QWEN4EXP_R7B_RECOVERSSM"] = "1"
    ns["install"]()
    ple = load_ple_module()
    ple.PleRecoverSSMMetadataBuilder._cudagraph_support = (
        ple.PleShortConvAttentionMetadataBuilder._cudagraph_support
    )
    Ple.get_attn_backend = lambda self: ple.PleRecoverSSMAttentionBackend
    original_config = Ple.get_kv_cache_config
    Ple.get_kv_cache_config = lambda self, cfg: r7.single_checkpoint_config(
        original_config(self, cfg)
    )

    # Native state coordinator owns both metadata types and the align migration.
    def initialize(self, *a, **kw):
        init(self, *a, **kw)
        self.recoverssm = rs.RecoverSSMState()

    mh.MambaHybridModelState.__init__ = initialize
    # Restore native prepare/postprocess: remove R7B's manual pending commit path.
    mh.MambaHybridModelState.prepare_attn = prepare
    mh.MambaHybridModelState.postprocess_state = postprocess

    def commit_step(self, num_sampled, idx_mapping, *, state_indices, num_accepted_tokens):
        step = self._step
        self._step = None
        if step is None:
            return
        if isinstance(num_sampled, int):
            if any(getattr(m, "recoverssm_commit", None) is not None for m in step):
                raise RuntimeError("R12 spec commit needs per-request accepted counts")
            return

        def neutralize(meta):
            if state_indices is None:
                raise RuntimeError("prefix align state indices missing")
            rs._postprocess_recoverssm_align_kernel[(meta.num_spec_decodes,)](
                idx_mapping,
                num_sampled,
                meta.request_indices,
                meta.num_computed_tokens,
                state_indices,
                num_accepted_tokens,
                MAMBA_BLOCK_SIZE=meta.block_size,
                BLOCK_TABLE_WIDTH=meta.block_table.shape[1],
            )

        commit_then_neutralize(step, num_sampled, neutralize)

    rs.RecoverSSMState.commit_step = commit_step

    def prepare_attn(self, *a, **kw):
        capture = kw.get("for_capture", a[6] if len(a) > 6 else False)
        real = not capture and not getattr(self, "_r7b_dummy_depth", 0)
        if real and self.recoverssm._step:
            raise RuntimeError("R12 previous verify uncommitted")
        metadata = prepare(self, *a, **kw)
        if not real:
            self.recoverssm._step = None
        if real:
            batch = kw.get("input_batch", a[0] if a else None)
            dispatch = kw.get("cudagraph_mode", a[1] if len(a) > 1 else None)
            info = r7.runtime_batch_info(self, batch, dispatch)
            r7.require_runtime_full(info)
            print("Round12 batch=" + json.dumps(info), flush=True)
        return metadata

    mh.MambaHybridModelState.prepare_attn = prepare_attn
    get_ple_context = ple.PleRecoverSSMMetadataBuilder._get_ctx

    def ple_context(self):
        import torch

        if self._ctx is None and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("R12 PLE context must warm before capture")
        return get_ple_context(self)

    ple.PleRecoverSSMMetadataBuilder._get_ctx = ple_context
    remove = mh.MambaHybridModelState.remove_request

    def remove_request(self, *a, **kw):
        if self.recoverssm._step:
            raise RuntimeError("R12 slot release before accepted-state commit")
        return remove(self, *a, **kw)

    mh.MambaHybridModelState.remove_request = remove_request
    mh.MambaHybridModelState._r12_b = True


def install_plan_a_monitor(state_cls, runner_cls):
    from .round7_recoverssm import require_runtime_full, runtime_batch_info

    prepare = state_cls.prepare_attn

    def prepare_attn(self, *a, **kw):
        result = prepare(self, *a, **kw)
        capture = kw.get("for_capture", a[6] if len(a) > 6 else False)
        if (
            not capture
            and not getattr(self, "_r12_dummy", 0)
            and getattr(self, "_r12_graphs_ready", False)
        ):
            batch = kw.get("input_batch", a[0] if a else None)
            dispatch = kw.get("cudagraph_mode", a[1] if len(a) > 1 else None)
            info = runtime_batch_info(self, batch, dispatch)
            info["graphs_ready"] = True
            require_runtime_full(info)
            print("Round12 batch=" + json.dumps(info), flush=True)
        return result

    state_cls.prepare_attn = prepare_attn

    def monitor(original, capture):
        def call(self, *a, **kw):
            state = self.model_state
            depth = getattr(state, "_r12_dummy", 0)
            state._r12_dummy = depth + 1
            try:
                result = original(self, *a, **kw)
                if capture and not kw.get("profile_only", False):
                    state._r12_graphs_ready = True
                return result
            finally:
                state._r12_dummy = depth

        return call

    runner_cls._dummy_run = monitor(runner_cls._dummy_run, False)
    runner_cls.capture_model = monitor(runner_cls.capture_model, True)


def source_digest():
    from .round7_recoverssm import source_digest as r7_digest

    return hashlib.sha256(Path(__file__).read_bytes() + r7_digest().encode()).hexdigest()


def topology_status(config, context):
    from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager, MambaManager

    groups = []
    allocations = []
    rings = 0
    for group in config.kv_cache_groups:
        if issubclass(group.manager_cls, MambaManager):
            count = group.manager_cls.max_allocated_blocks_per_request(
                group.manager_config, group.block_size, group.dcp_sharded, context
            )
            groups.append(count)
            params = group.manager_config.params
            allocations.append(
                {
                    "blocks_per_request": count,
                    "num_speculative_blocks": params.num_speculative_blocks,
                    "num_prefill_checkpoint_blocks": params.num_prefill_checkpoint_blocks,
                }
            )
        elif issubclass(group.manager_cls, CircularBufferManager):
            rings += 1
    prefix = context.cache_config.enable_prefix_caching
    expected = (
        ([3] * 7 if mode() == "plan_b" else [10] * 7)
        if prefix
        else ([1] * 7 if mode() == "plan_b" else [1] + [8] * 6)
    )
    passed = sorted(groups) == expected and rings == 1
    return {
        "mode": mode(),
        "mamba_groups": groups,
        "mamba_allocations": allocations,
        "rings": rings,
        "blocks_per_request": sum(groups) + rings,
        "prefix_caching": prefix,
        "passed": passed,
    }


def install():
    import vllm

    if "bf151b7eb" not in vllm.__version__:
        raise RuntimeError("R12 requires pinned bf151b7eb")
    from vllm.models.qwen4_exp.common.qsa_indexer import QSARawKeyCache
    from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager

    if getattr(DFlashSlidingWindowManager, "_r12", False):
        if DFlashSlidingWindowManager._r12_mode != mode():
            raise RuntimeError("Restart the worker to switch R12 modes")
        return {}
    DFlashSlidingWindowManager.cache_blocks_on_free = cache_blocks_on_free
    QSARawKeyCache.get_kv_cache_config = compile_adapter(
        QSARawKeyCache.get_kv_cache_config,
        RingAdapter().visit,
        {"qsa_ring_capacity": qsa_ring_capacity},
    )
    if mode() == "plan_b":
        install_plan_b()
    else:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
        from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

        install_plan_a_monitor(MambaHybridModelState, GPUModelRunner)
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

    original = MambaHybridModelState.initialize_kv_cache

    def initialize_cache(self, config, tables):
        result = original(self, config, tables)
        if self.vllm_config.num_speculative_tokens == 0:
            return result
        report = topology_status(config, self.vllm_config)
        if not report["passed"]:
            raise RuntimeError("R12 capacity mismatch: " + json.dumps(report))
        print("Round12 topology=" + json.dumps(report), flush=True)
        return result

    MambaHybridModelState.initialize_kv_cache = initialize_cache
    DFlashSlidingWindowManager._r12_mode = mode()
    DFlashSlidingWindowManager._r12 = True
    return {"round12": mode(), "source_digest": source_digest()}
