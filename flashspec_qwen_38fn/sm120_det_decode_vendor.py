"""Deterministic, bandwidth-bound SM120 NVFP4 (W4A4) MoE decode kernel & JIT wrapper.

Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Eliminates bf16x2 global-atomic non-determinism and lifts the I <= 512 direct-micro
wall for decode-sized batches (T = 1..8) on SM120 (addresses #5561).

Properties:
- Zero routing / compaction pre-pass; exact cross-token expert deduplication.
- Zero floating-point/bf16 global atomics; deterministic k = 0..top_k-1 FP32 reduction.
- Zero per-call dynamic allocations; caller-owned workspace is CUDA-graph & multi-stream safe.
- Native zero-copy compatibility with FlashInfer b12x NVFP4 weights and 128x4 MMA scales.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

SM120_DET_DECODE_MAX_TOKENS = 8
SM120_DET_DECODE_MAX_TOPK = 16
SM120_DET_DECODE_HIDDEN_ALIGN = 128
SM120_DET_DECODE_INTERMEDIATE_ALIGN = 64
# SM120 opt-in shared memory limit is 101,376 B; reserve ~3 KB for static SMEM.
SM120_DET_DECODE_MAX_DYNAMIC_SMEM_BYTES = 96 * 1024
SM120_NVFP4_DIRECT_MICRO_MAX_PAIRS = 65
SM120_NVFP4_DIRECT_MICRO_MIN_PAIRS = 20

_MODULE_LOADED = False


def sm120_direct_micro_cutover_pairs(sm_count: int) -> int:
    """Scale the SM120 direct-micro routed-pair cutover with SM count.

    Preserves the 65-pair cutover on 188-SM RTX PRO 6000 while scaling down on
    smaller SM120 parts (e.g. 110-SM -> 44 pairs, 36-SM RTX 5060 Ti -> 20 pairs)
    so FC1 stays within one wave.
    """
    return max(
        SM120_NVFP4_DIRECT_MICRO_MIN_PAIRS,
        min(SM120_NVFP4_DIRECT_MICRO_MAX_PAIRS, (int(sm_count) * 65) // 160),
    )


def is_sm120_det_decode_supported(
    *,
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    activation: str = "silu",
    quant_mode: str = "nvfp4",
    state_E: Optional[int] = None,
    weight_E: Optional[int] = None,
    local_expert_offset: int = 0,
) -> bool:
    """Return whether a decode launch satisfies the SM120 deterministic kernel contract."""
    if quant_mode != "nvfp4" or activation != "silu":
        return False
    if state_E is not None and weight_E is not None and state_E != weight_E:
        return False
    if local_expert_offset != 0:
        return False
    if not (1 <= int(num_tokens) <= SM120_DET_DECODE_MAX_TOKENS):
        return False
    if not (1 <= int(top_k) <= SM120_DET_DECODE_MAX_TOPK):
        return False
    if hidden_size <= 0 or hidden_size % SM120_DET_DECODE_HIDDEN_ALIGN != 0:
        return False
    if (
        intermediate_size <= 0
        or intermediate_size % SM120_DET_DECODE_INTERMEDIATE_ALIGN != 0
    ):
        return False
    g1_smem = int(num_tokens) * ((hidden_size // 8) * 8 + (hidden_size // 16) * 4)
    g2_smem = int(num_tokens) * (
        (intermediate_size // 8) * 8 + (intermediate_size // 16) * 4
    )
    if (
        g1_smem > SM120_DET_DECODE_MAX_DYNAMIC_SMEM_BYTES
        or g2_smem > SM120_DET_DECODE_MAX_DYNAMIC_SMEM_BYTES
    ):
        return False
    return True


def _get_sm120_det_moe_cu_path() -> Path:
    """Locate ``csrc/sm120_nvfp4_moe_decode_det.cu`` in installed or dev trees."""
    return Path(__file__).resolve().parent / "csrc" / "sm120_nvfp4_moe_decode_det.cu"


def is_sm120_det_moe_module_loaded() -> bool:
    """Whether the JIT-compiled SM120 deterministic MoE module is already loaded."""
    return _MODULE_LOADED


@functools.cache
def gen_sm120_det_moe_module():
    """Create the FlashInfer TVM-FFI JitSpec for the SM120 deterministic MoE decode kernel."""
    from flashinfer.jit.core import gen_jit_spec, sm120a_nvcc_flags

    cu_path = _get_sm120_det_moe_cu_path()
    return gen_jit_spec(
        name="flashspec_r7a_det_" + __import__("hashlib").sha256(cu_path.read_bytes()).hexdigest()[:16],
        sources=[cu_path],
        extra_cuda_cflags=[
            *sm120a_nvcc_flags,
            "-O3",
            "--expt-relaxed-constexpr",
        ],
        use_fast_math=True,
    )


@functools.cache
def load_sm120_det_moe_module():
    """Build (if needed) and load the SM120 deterministic NVFP4 MoE decode TVM-FFI module."""
    global _MODULE_LOADED
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("det_decode must JIT before CUDA capture")
    module = gen_sm120_det_moe_module().build_and_load()
    _MODULE_LOADED = True
    return module


def det_decode_workspace_sizes(
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    max_t: int = SM120_DET_DECODE_MAX_TOKENS,
) -> tuple[int, int, int, int]:
    """Return element counts ``(hq_elems, hsf_elems, part_out_elems, done_elems)``."""
    if not (1 <= max_t <= SM120_DET_DECODE_MAX_TOKENS):
        raise ValueError(
            f"max_t must be in [1, {SM120_DET_DECODE_MAX_TOKENS}], got {max_t}"
        )
    if not (1 <= top_k <= SM120_DET_DECODE_MAX_TOPK):
        raise ValueError(
            f"top_k must be in [1, {SM120_DET_DECODE_MAX_TOPK}], got {top_k}"
        )
    if hidden_size <= 0 or hidden_size % SM120_DET_DECODE_HIDDEN_ALIGN != 0:
        raise ValueError(
            f"hidden_size must be a positive multiple of "
            f"{SM120_DET_DECODE_HIDDEN_ALIGN}, got {hidden_size}"
        )
    if (
        intermediate_size <= 0
        or intermediate_size % SM120_DET_DECODE_INTERMEDIATE_ALIGN != 0
    ):
        raise ValueError(
            f"intermediate_size must be a positive multiple of "
            f"{SM120_DET_DECODE_INTERMEDIATE_ALIGN}, got {intermediate_size}"
        )
    max_slots = max_t * top_k
    ib = intermediate_size // 16
    hq_elems = max_slots * SM120_DET_DECODE_MAX_TOKENS * (intermediate_size // 8)
    hsf_elems = max_slots * SM120_DET_DECODE_MAX_TOKENS * ib
    part_out_elems = max_slots * SM120_DET_DECODE_MAX_TOKENS * hidden_size
    done_elems = hidden_size // 64
    return hq_elems, hsf_elems, part_out_elems, done_elems


@dataclass
class SM120DetMoEWorkspace:
    """Pre-allocated caller-owned workspace (CUDA-graph & multi-stream safe)."""

    hq: torch.Tensor
    hsf: torch.Tensor
    part_out: torch.Tensor
    done: torch.Tensor
    out: torch.Tensor
    max_t: int
    hidden_size: int
    intermediate_size: int
    top_k: int

    @classmethod
    def allocate(
        cls,
        *,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        max_t: int = SM120_DET_DECODE_MAX_TOKENS,
        device: torch.device | str = "cuda",
    ) -> "SM120DetMoEWorkspace":
        hq_elems, hsf_elems, part_out_elems, done_elems = det_decode_workspace_sizes(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
            max_t=max_t,
        )
        return cls(
            hq=torch.empty((hq_elems,), dtype=torch.int32, device=device),
            hsf=torch.empty((hsf_elems,), dtype=torch.float32, device=device),
            part_out=torch.empty((part_out_elems,), dtype=torch.float32, device=device),
            done=torch.zeros((done_elems,), dtype=torch.int32, device=device),
            out=torch.empty((max_t, hidden_size), dtype=torch.bfloat16, device=device),
            max_t=max_t,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
        )


def launch_sm120_det_nvfp4_moe_decode(
    *,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    g1_alpha: torch.Tensor,
    a1_gs: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    g2_alpha: torch.Tensor,
    a2_gs: torch.Tensor,
    hq: torch.Tensor,
    hsf: torch.Tensor,
    part_out: torch.Tensor,
    done: torch.Tensor,
    out: torch.Tensor,
    pdl: bool = True,
    g2_rows: int = 64,
    pipeline_w1: bool = True,
    gate_first: bool = False,
    input_scales_are_reciprocal: bool = False,
) -> torch.Tensor:
    """Launch the JIT-compiled SM120 deterministic NVFP4 MoE decode kernel."""
    module = load_sm120_det_moe_module()
    done.zero_()  # captured memset; also re-arms after invalid/padding routes
    module.sm120_det_nvfp4_moe_decode(
        x,
        topk_ids,
        topk_w,
        w13,
        w13_sf,
        g1_alpha,
        a1_gs,
        w2,
        w2_sf,
        g2_alpha,
        a2_gs,
        hq,
        hsf,
        part_out,
        done,
        out,
        bool(pdl),
        int(g2_rows),
        bool(pipeline_w1),
        bool(gate_first),
        bool(input_scales_are_reciprocal),
    )
    return out


class SM120DetNVFP4MoEDecoder:
    """Drop-in deterministic decode executor compatible with FlashInfer b12x tensors."""

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        max_t: int = SM120_DET_DECODE_MAX_TOKENS,
        g2_rows: int = 64,
        pipeline_w1: bool = True,
        pdl: bool = True,
        gate_first: bool = False,
        input_scales_are_reciprocal: bool = False,
        device: torch.device | str = "cuda",
    ):
        self.ws = SM120DetMoEWorkspace.allocate(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
            max_t=max_t,
            device=device,
        )
        self.g2_rows = g2_rows
        self.pipeline_w1 = pipeline_w1
        self.pdl = pdl
        self.gate_first = gate_first
        self.input_scales_are_reciprocal = input_scales_are_reciprocal

    def run(
        self,
        *,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_w: torch.Tensor,
        w13: torch.Tensor,
        w13_sf: torch.Tensor,
        g1_alpha: torch.Tensor,
        a1_gs: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        g2_alpha: torch.Tensor,
        a2_gs: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        T = x.shape[0]
        target_out = self.ws.out[:T] if out is None else out
        return launch_sm120_det_nvfp4_moe_decode(
            x=x,
            topk_ids=topk_ids,
            topk_w=topk_w,
            w13=w13,
            w13_sf=w13_sf,
            g1_alpha=g1_alpha,
            a1_gs=a1_gs,
            w2=w2,
            w2_sf=w2_sf,
            g2_alpha=g2_alpha,
            a2_gs=a2_gs,
            hq=self.ws.hq,
            hsf=self.ws.hsf,
            part_out=self.ws.part_out,
            done=self.ws.done,
            out=target_out,
            pdl=self.pdl,
            g2_rows=self.g2_rows,
            pipeline_w1=self.pipeline_w1,
            gate_first=self.gate_first,
            input_scales_are_reciprocal=self.input_scales_are_reciprocal,
        )


# Adaptation from FlashInfer #10112 d262f6164220 (Apache-2.0).
# Verified against v0.7.4 jit/core.py: gen_jit_spec, sm120a_nvcc_flags,
# use_fast_math and build_and_load already exist. TVM-FFI consumes torch
# tensors through DLPack and gets the live CUDA stream via c_env_api.
# csrc/tvm_ffi_utils.h + flashinfer/layout.cuh come from the installed 0.7.4
# package; this CUDA source does NOT require CUTLASS headers or 0.7.6 Python.
# Keep TVM-FFI rather than converting the ABI to pybind/torch Tensor.
# FLASHINFER_WORKSPACE_BASE must be set BEFORE importing flashinfer (shell
# runner sets it to persistent storage). Its .cache/flashinfer/<version>/<arch>
# contains the built .so. Source hash in module name prevents stale binaries.
# No claim of CUDA 13/580.82.07 compilation until Stage 0 runs on GPU.

def ensure_prepared_kernel_order(prepared, *, capturing, impl=None):
    """Host-only readiness check; normalization enqueues work only before capture.

    0.7.4 prepares w31 storage lazily: the plan's w13_layout remains w31 even
    after normalization. The pointer registry is the authoritative readiness bit.
    """
    if prepared.plan.w13_layout != 'w31':
        return True
    if impl is None:
        from b12x.moe.fused_moe import _impl as impl
    key = (prepared.w1_fp4.data_ptr(), prepared.w1_blockscale.data_ptr())
    if key in impl._W13_NORMALIZED_STORAGES:
        return True
    if capturing:
        return False
    impl._ensure_w13_kernel_order_inplace(prepared.w1_fp4, prepared.w1_blockscale,
        n=int(prepared.intermediate_size), k=int(prepared.hidden_size), quant_mode='nvfp4')
    return key in impl._W13_NORMALIZED_STORAGES


def prepared_arguments(prepared):
    """Borrow planes after ensure_prepared_kernel_order; gs are reciprocal."""
    return dict(w13=prepared.w1_fp4, w13_sf=prepared.w1_blockscale,
                g1_alpha=prepared.w1_alphas, a1_gs=prepared.a1_gscale,
                w2=prepared.w2_fp4, w2_sf=prepared.w2_blockscale,
                g2_alpha=prepared.w2_alphas, a2_gs=prepared.a2_gscale)


def main():
    import argparse
    import importlib.metadata as metadata
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile", action="store_true", required=True)
    parser.parse_args()
    for name, version in (("torch", "2.14.0+cu130"),
                          ("flashinfer-python", "0.7.4"),
                          ("nvidia-cutlass-dsl", "4.8.0")):
        if metadata.version(name) != version:
            raise RuntimeError(f"{name}: expected {version}")
    assert torch.cuda.get_device_capability() == (12, 0)
    load_sm120_det_moe_module()
    print("Round7A TVM-FFI JIT loaded; numerical admission remains closed")


if __name__ == "__main__":
    main()
