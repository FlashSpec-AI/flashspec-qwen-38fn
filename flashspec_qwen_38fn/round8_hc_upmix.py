# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Round 8 HC: PR #66865 at 6bfbbf410554, world=1 only.

CuTe DSL + inline PTX, NOT Triton. The only numerical change to up_mix is
round_bf16 before sigmoid. No all-gather/cluster/DSMEM/symmetric memory.
Static API audit: PyPI 4.8.0 libs-core supplies cute.runtime.make_fake_stream
(compatibility re-export), cute.math.exp/rcp, SmemAllocator.allocate_array,
Pointer.toint, min_blocks_per_mp and griddepcontrol. libs-base supplies MLIR
llvm.inline_asm/AsmDialect and ir. CUDA bindings provide CUstream.
The cu13 backend is a separate nvidia-cutlass-dsl[cu13] dependency: the plain
metapackage defaults to cu12. Stage 0 checks the cu13 backend and compiles.
Torch 2.14.0+cu130/G4 runtime compilation remains UNTESTED in this 0-CU phase.
M>64 keeps the fixed vLLM path. Source modules are never edited.
"""

import importlib
import importlib.util
import os
from functools import cache

GPU_DSL_AVAILABLE = importlib.util.find_spec("cutlass") is not None
if GPU_DSL_AVAILABLE:
    import cuda.bindings.driver as cuda
    import cutlass
    import torch
    from cutlass import cute
    from cutlass.cute.runtime import make_fake_stream

    # SPDX-License-Identifier: Apache-2.0
    # SPDX-FileCopyrightText: Copyright contributors to the vLLM project
    """Inline PTX used by the hyper-connection read kernels.

    Memory accesses whose position matters are side-effecting assembly, so the
    compiler keeps them where the kernel issues them: weight loads before the
    grid-dependency wait (they stream while the previous kernel runs), activation
    loads after it (an earlier kernel of the graph wrote them), shared-memory
    accesses between the barriers that order them.

    Addresses are plain integers: 64-bit global addresses, 32-bit shared-memory
    addresses. Registers holding BF16 data are 32-bit words of two values (the
    lower half is the lower address).
    """

    from cutlass import Float32, Int32, Int64, Uint32
    from cutlass._mlir import ir
    from cutlass._mlir.dialects import llvm
    from cutlass._mlir.extras import types as T
    from cutlass.cutlass_dsl import dsl_user_op

    Words4 = tuple[Uint32, Uint32, Uint32, Uint32]
    Floats4 = tuple[Float32, Float32, Float32, Float32]

    def _asm(
        result: ir.Type | None,
        operands: list[ir.Value],
        text: str,
        constraints: str,
        *,
        side_effects: bool,
        loc: ir.Location | None,
        ip: ir.InsertionPoint | None,
    ) -> ir.Value:
        """One PTX inline assembly operation."""
        return llvm.inline_asm(
            result,
            operands,
            text,
            constraints,
            has_side_effects=side_effects,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def _words(struct: ir.Value, loc, ip) -> Words4:
        """The four 32-bit members of an inline-assembly result struct."""
        return tuple(  # type: ignore[return-value]
            Uint32(llvm.extractvalue(T.i32(), struct, [index], loc=loc, ip=ip))
            for index in range(4)
        )

    @dsl_user_op
    def evict_first_policy(*, loc=None, ip=None) -> Int64:
        """An L2 cache policy under which the lines a load fills are evicted first
        (for weights read once per forward)."""
        return Int64(
            _asm(
                T.i64(),
                [],
                "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;",
                "=l",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def load_weight_x4(address: Int64, policy: Int64, *, loc=None, ip=None) -> Words4:
        """16 bytes of an immutable weight: non-coherent, without L1 allocation,
        with the L2 `policy`. Issued where it is written, so a weight load placed
        before the grid-dependency wait overlaps the previous kernel."""
        loaded = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [
                Int64(address).ir_value(loc=loc, ip=ip),
                Int64(policy).ir_value(loc=loc, ip=ip),
            ],
            "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], $5;",
            "=r,=r,=r,=r,l,l",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
        return _words(loaded, loc, ip)

    @dsl_user_op
    def load_x4(address: Int64, *, loc=None, ip=None) -> Words4:
        """16 bytes an earlier kernel wrote (a coherent load, kept after the
        grid-dependency wait)."""
        loaded = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int64(address).ir_value(loc=loc, ip=ip)],
            "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
        return _words(loaded, loc, ip)

    @dsl_user_op
    def load_bf16(address: Int64, *, loc=None, ip=None) -> Float32:
        """One BF16 value an earlier kernel wrote, widened to FP32."""
        return Float32(
            _asm(
                T.f32(),
                [Int64(address).ir_value(loc=loc, ip=ip)],
                "{\n\t.reg .b32 w;\n\tld.global.u16 w, [$1];\n\t"
                "shl.b32 w, w, 16;\n\tmov.b32 $0, w;\n\t}",
                "=f,l",
                side_effects=True,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def store_bf16(address: Int64, value: Float32, *, loc=None, ip=None) -> None:
        """Store `value` rounded to nearest BF16."""
        _asm(
            None,
            [
                Int64(address).ir_value(loc=loc, ip=ip),
                Float32(value).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tst.global.b16 [$0], h;\n\t}",
            "l,f",
            side_effects=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def mma_bf16_16816(
        acc: Floats4, a: Words4, b: tuple[Uint32, Uint32], *, loc=None, ip=None
    ) -> Floats4:
        """`acc + A B` by one `mma.sync.aligned.m16n8k16` (BF16 inputs, FP32
        accumulator) in the standard fragment layouts."""
        result = _asm(
            llvm.StructType.get_literal([T.f32()] * 4),
            [Float32(v).ir_value(loc=loc, ip=ip) for v in acc]
            + [Uint32(v).ir_value(loc=loc, ip=ip) for v in a]
            + [Uint32(v).ir_value(loc=loc, ip=ip) for v in b],
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{$0, $1, $2, $3}, {$8, $9, $10, $11}, {$12, $13}, {$4, $5, $6, $7};",
            "=f,=f,=f,=f,f,f,f,f,r,r,r,r,r,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
        return tuple(  # type: ignore[return-value]
            Float32(llvm.extractvalue(T.f32(), result, [index], loc=loc, ip=ip))
            for index in range(4)
        )

    def mma_chunk(acc: Floats4, lo: Words4, hi: Words4, x: Words4) -> Floats4:
        """Accumulate one 32-wide k chunk of a 16 x 8 tile with two m16n8k16 MMAs.

        Lane `(g, t) = (lane / 4, lane % 4)` holds, as four 32-bit words, the
        eight consecutive BF16 values at `k = 8 t .. 8 t + 7` of the chunk: of
        A rows `g` (`lo`) and `g + 8` (`hi`) and of B column `g` (`x`).
        Words 0-1 feed the first MMA and words 2-3 the second. A and B undergo the
        same permutation of k, so every dot product is unchanged, and each operand
        comes from one contiguous 16-byte load.
        """
        acc = mma_bf16_16816(acc, (lo[0], hi[0], lo[1], hi[1]), (x[0], x[1]))
        return mma_bf16_16816(acc, (lo[2], hi[2], lo[3], hi[3]), (x[2], x[3]))

    @dsl_user_op
    def store_shared_f32x4(address: Int32, values: Floats4, *, loc=None, ip=None) -> None:
        """Store four FP32 values at a 16-byte aligned shared-memory address."""
        _asm(
            None,
            [Int32(address).ir_value(loc=loc, ip=ip)]
            + [Float32(v).ir_value(loc=loc, ip=ip) for v in values],
            "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
            "r,f,f,f,f",
            side_effects=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def store_shared_f32(address: Int32, value: Float32, *, loc=None, ip=None) -> None:
        """Store one FP32 value in this CTA's shared memory."""
        _asm(
            None,
            [
                Int32(address).ir_value(loc=loc, ip=ip),
                Float32(value).ir_value(loc=loc, ip=ip),
            ],
            "st.shared.f32 [$0], $1;",
            "r,f",
            side_effects=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def load_shared_f32(address: Int32, *, loc=None, ip=None) -> Float32:
        """One FP32 value from this CTA's shared memory."""
        return Float32(
            _asm(
                T.f32(),
                [Int32(address).ir_value(loc=loc, ip=ip)],
                "ld.shared.f32 $0, [$1];",
                "=f,r",
                side_effects=True,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def load_shared_x4(address: Int32, *, loc=None, ip=None) -> Words4:
        """16 bytes from a 16-byte aligned shared-memory address."""
        loaded = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int32(address).ir_value(loc=loc, ip=ip)],
            "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,r",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
        return _words(loaded, loc, ip)

    @dsl_user_op
    def copy_async_16(shared: Int32, address: Int64, *, loc=None, ip=None) -> None:
        """Copy 16 bytes from global to shared memory through L2 (`cp.async.cg`,
        coherent: the source may come from an earlier kernel)."""
        _asm(
            None,
            [
                Int32(shared).ir_value(loc=loc, ip=ip),
                Int64(address).ir_value(loc=loc, ip=ip),
            ],
            "cp.async.cg.shared.global [$0], [$1], 16;",
            "r,l",
            side_effects=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def copy_async_wait_all(*, loc=None, ip=None) -> None:
        """Wait for this thread's outstanding `cp.async` copies."""
        _asm(None, [], "cp.async.wait_all;", "", side_effects=True, loc=loc, ip=ip)

    def round_bf16(x: Float32) -> Float32:
        return x.to(cutlass.BFloat16).to(Float32)

    HIDDEN = 2560
    STREAMS = 4
    WIDTH = STREAMS * HIDDEN
    LOW_RANK = 320
    MAX_ROWS = 64
    COLUMNS = 16
    THREADS = 32 * STREAMS
    CHUNKS = LOW_RANK // 32
    GROUP_ROWS = 8
    MAX_GROUPS_PER_CTA = 4
    LOW_ROW_BYTES = (LOW_RANK + 32) * 2
    GATHER_MAX_ROWS = MAX_ROWS
    GENERATIONS = 2
    GENERATION_WORD = 0
    ARRIVALS_WORD = 1
    STALL_TIMEOUT_S = 30.0

    def _sigmoid(x: Float32) -> Float32:
        """`1 / (1 + exp(-x))`."""
        return cute.math.rcp(1.0 + cute.math.exp(-x), approx=True)

    def groups_per_cta(rows: int) -> int:
        """Eight-row groups per CTA for `rows` token rows: one CTA per column
        block for one group, else two CTAs, with at most four groups each."""
        groups = (rows + GROUP_ROWS - 1) // GROUP_ROWS
        return min(MAX_GROUPS_PER_CTA, (groups + 1) // 2)

    class HcUpMix:
        """Up projection, gate and stream mean for one group count per CTA.

        Args:
            per: Eight-row token groups per CTA (1 to 4).
            world: Ranks of the all-gather of the output (1: none; module
                docstring, All-gather).
            rank: This rank (`world > 1`).
            capacity: Rows of a rank in a mailbox generation (`world > 1`).
            stall_ns: Nanoseconds a thread polls before it reports a stall and
                traps (`world > 1`).

        """

        def __init__(
            self, per: int, world: int = 1, rank: int = 0, capacity: int = 0, stall_ns: int = 0
        ) -> None:
            assert 1 <= per <= MAX_GROUPS_PER_CTA
            assert world == 1
            self.per = per
            self.world = world
            self.rank = rank
            self.capacity = capacity
            self.stall_ns = stall_ns
            self.rows = GROUP_ROWS * per
            self.shared_bytes = max(self.rows * LOW_ROW_BYTES, STREAMS * self.rows * COLUMNS * 4)

        @cute.jit
        def __call__(
            self,
            low: Int64,
            low_stride: Int32,
            xn: Int64,
            up: Int64,
            out: Int64,
            mailbox: Int64,
            peers: Int64,
            state: Int64,
            stall: Int64,
            rows: Int32,
            ctas_y: Int32,
            stream: cuda.CUstream,
        ):
            """Launch on `stream`: `low [rows, low_stride]`, `xn [rows,
            10240]`, `up [10240, 320]`, `out [rows, 2560]` BF16 addresses
            (`world > 1`: `out [world * rows, 2560]`, and the rank's mailbox,
            the device array of every rank's mailbox address, the protocol words
            and the host-memory stall word)."""
            self.kernel(low, low_stride, xn, up, out, mailbox, peers, state, stall, rows).launch(
                grid=(HIDDEN // COLUMNS, ctas_y, 1),
                block=(THREADS, 1, 1),
                stream=stream,
                use_pdl=True,
                min_blocks_per_mp=4,
            )

        @cute.kernel
        def kernel(
            self,
            low: Int64,
            low_stride: Int32,
            xn: Int64,
            up: Int64,
            out: Int64,
            mailbox: Int64,
            peers: Int64,
            state: Int64,
            stall: Int64,
            rows: Int32,
        ):
            """One CTA: 16 hidden columns of all four streams, for `per` groups
            (`world > 1`: then the all-gather of those outputs)."""
            per = self.per
            staged = self.rows
            tid, _, _ = cute.arch.thread_idx()
            block, part, _ = cute.arch.block_idx()
            warp = cute.arch.make_warp_uniform(tid // 32)
            lane = tid % 32
            g = lane // 4
            t = lane % 4
            c0 = block * COLUMNS
            policy = evict_first_policy()
            address_lo = up + Int64((warp * HIDDEN + c0 + g) * LOW_RANK + 8 * t) * 2
            address_hi = address_lo + 8 * LOW_RANK * 2
            lo = []
            hi = []
            for j in cutlass.range_constexpr(CHUNKS):
                lo.append(load_weight_x4(address_lo + j * 64, policy))
                hi.append(load_weight_x4(address_hi + j * 64, policy))
            allocator = cutlass.utils.SmemAllocator()
            shared = allocator.allocate_array(
                cutlass.Uint8, self.shared_bytes, byte_alignment=16
            ).toint()
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()
            base = staged * part
            pieces = staged * (LOW_RANK // 8)
            for step in cutlass.range_constexpr((pieces + THREADS - 1) // THREADS):
                i = step * THREADS + tid
                if (i < pieces) & (base + i // (LOW_RANK // 8) < rows):
                    local = i // (LOW_RANK // 8)
                    k8 = i % (LOW_RANK // 8)
                    token = cute.min(base + local, rows - 1)
                    copy_async_16(
                        shared + local * LOW_ROW_BYTES + k8 * 16,
                        low + Int64(token * low_stride + 8 * k8) * 2,
                    )
            scales = []
            for f in cutlass.range_constexpr(per):
                for i in cutlass.range_constexpr(4):
                    token = cute.min(base + GROUP_ROWS * f + 2 * t + (i & 1), rows - 1)
                    column = warp * HIDDEN + c0 + g + 8 * (i >> 1)
                    scales.append(load_bf16(xn + Int64(token * WIDTH + column) * 2))
            copy_async_wait_all()
            cute.arch.sync_threads()
            accs = []
            for _f in cutlass.range_constexpr(per):
                accs.append((Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)))
            for j in cutlass.range_constexpr(CHUNKS):
                for f in cutlass.range_constexpr(per):
                    operand = load_shared_x4(
                        shared + (GROUP_ROWS * f + g) * LOW_ROW_BYTES + j * 64 + t * 16
                    )
                    accs[f] = mma_chunk(accs[f], lo[j], hi[j], operand)
            cute.arch.sync_threads()
            for f in cutlass.range_constexpr(per):
                for i in cutlass.range_constexpr(4):
                    local = GROUP_ROWS * f + 2 * t + (i & 1)
                    column = g + 8 * (i >> 1)
                    store_shared_f32(
                        shared + ((warp * staged + local) * COLUMNS + column) * 4,
                        _sigmoid(round_bf16(accs[f][i])) * scales[4 * f + i],
                    )
            cute.arch.sync_threads()
            outputs = staged * COLUMNS
            stream_bytes = outputs * 4
            for step in cutlass.range_constexpr((outputs + THREADS - 1) // THREADS):
                i = step * THREADS + tid
                if i < outputs:
                    row = base + i // COLUMNS
                    if row < rows:
                        element = shared + i * 4
                        total = load_shared_f32(element)
                        for s in cutlass.range_constexpr(1, STREAMS):
                            total = total + load_shared_f32(element + s * stream_bytes)
                        store_bf16(
                            out + Int64(row * HIDDEN + c0 + i % COLUMNS) * 2,
                            total * (1.0 / STREAMS),
                        )

    @cache
    def _compiled(
        device_index: int,
        per: int,
        world: int = 1,
        rank: int = 0,
        capacity: int = 0,
        stall_ns: int = 0,
    ):
        """`HcUpMix` compiled for a device and a group count per CTA (and,
        for `world > 1`, the all-gather of a rank)."""
        with torch.accelerator.device_index(device_index):
            return cute.compile(
                HcUpMix(per, world, rank, capacity, stall_ns),
                Int64(0),
                Int32(8),
                *(Int64(0),) * 7,
                Int32(1),
                Int32(1),
                make_fake_stream(),
            )

    def _check_operands(low: torch.Tensor, xn: torch.Tensor, up: torch.Tensor) -> None:
        """The operand checks of `hc_up_mix`."""
        rows = low.shape[0]
        assert low.dtype == xn.dtype == up.dtype == torch.bfloat16
        assert low.shape[1] == LOW_RANK and low.stride(1) == 1
        assert low.stride(0) % 8 == 0 and low.data_ptr() % 16 == 0
        assert xn.shape == (rows, WIDTH) and xn.is_contiguous()
        assert up.shape == (WIDTH, LOW_RANK) and up.is_contiguous()

    def hc_up_mix(low: torch.Tensor, xn: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        """`mean_s(sigmoid(low @ up_s.T) * xn_s)` over the four streams, with
        the gate rounded to BF16 before sigmoid, for 1-64 rows.

        Args:
            low: Low-rank activations, BF16 `[rows, 320]` with unit column stride
                and a row stride that is a multiple of 8 (a column view of the down
                projection's output is accepted).
            xn: Normalized streams, contiguous BF16 `[rows, 10240]`.
            up: Up-projection weight, contiguous BF16 `[10240, 320]`.

        Returns:
            The block input, BF16 `[rows, 2560]`.

        """
        rows = low.shape[0]
        assert 1 <= rows <= MAX_ROWS, f"hc_up_mix serves 1-{MAX_ROWS} rows, got {rows}"
        _check_operands(low, xn, up)
        out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=low.device)
        per = groups_per_cta(rows)
        groups = (rows + GROUP_ROWS - 1) // GROUP_ROWS
        _compiled(low.device.index, per)(
            Int64(low.data_ptr()),
            Int32(low.stride(0)),
            Int64(xn.data_ptr()),
            Int64(up.data_ptr()),
            Int64(out.data_ptr()),
            *(Int64(0),) * 4,
            Int32(rows),
            Int32((groups + per - 1) // per),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )
        return out


def patch_max_fused_m(source, reference, value):
    if value not in (24, 32, 48):
        raise ValueError("R8_HC_DOWN_MAX_FUSED_M must be 24, 32 or 48")
    source.MAX_FUSED_M = reference.MAX_FUSED_M = value
    return value


def eligible(owner, low, xn, weight, torch, replicated):
    return (
        type(owner.input_mix_weight_up) is replicated
        and getattr(owner.config, "batch_invariant", False) is not True
        and owner.hc_count == 4
        and owner.hidden_size == 2560
        and 1 <= xn.shape[0] <= 64
        and low.shape == (xn.shape[0], 320)
        and xn.shape[1:] == (10240,)
        and weight.shape == (10240, 320)
        and low.dtype == xn.dtype == weight.dtype == torch.bfloat16
        and low.device == xn.device == weight.device
        and low.is_cuda
        and torch.cuda.get_device_capability(low.device) == (12, 0)
        and low.stride(1) == 1
        and low.stride(0) % 8 == 0
        and low.data_ptr() % 16 == 0
        and xn.is_contiguous()
        and weight.is_contiguous()
    )


def install():
    from .round8_moe_ext import certified, emit

    arm = os.environ.get("QWEN4EXP_R8_ARM", "r8_base")
    if arm not in ("r8_hc_only", "r8_det_ext_hc", "r8_ext_hc"):
        return {}
    if not certified(arm):
        raise RuntimeError("R8 HC lacks FP32-ref certificate")
    if not GPU_DSL_AVAILABLE:
        raise RuntimeError("R8 HC requires nvidia-cutlass-dsl==4.8.0")
    import torch
    from vllm import envs
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.models.qwen4_exp.nvidia import hyperconnection as h

    source = importlib.import_module("vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_down_silu")
    value = patch_max_fused_m(source, h, int(os.environ.get("R8_HC_DOWN_MAX_FUSED_M", "24")))
    cls = h.GatedResidual
    if getattr(cls._up_gate_mix, "_r8", False):
        return {}
    original, down = cls._up_gate_mix, cls._down_and_inject

    def up(self, lowrank, xn):
        ok = not envs.VLLM_BATCH_INVARIANT and eligible(
            self, lowrank, xn, self.input_mix_weight_up.weight, torch, ReplicatedLinear
        )
        key = (xn.shape[0], torch.cuda.is_current_stream_capturing(), ok)
        seen = self.__dict__.setdefault("_r8_hc_seen", set())
        if key not in seen:
            seen.add(key)
            emit(
                "hc_up",
                tokens=xn.shape[0],
                capture=key[1],
                activated=ok,
                fallback_reason=None if ok else "shape/dtype/device/LoRA/batch-invariant",
            )
        return (
            hc_up_mix(lowrank, xn, self.input_mix_weight_up.weight)
            if ok
            else original(self, lowrank, xn)
        )

    active_down = []
    original_fused = h.hc_down_silu

    def fused_audit(*args, **kwargs):
        if active_down:
            active_down[-1][0] = "hc_down_silu"
        return original_fused(*args, **kwargs)

    def down_audit(self, xn):
        execution = ["linear_fallback"]
        active_down.append(execution)
        try:
            result = down(self, xn)
        finally:
            active_down.pop()
        if xn.shape[0] == 48:
            key = (48, torch.cuda.is_current_stream_capturing(), execution[0])
            seen = self.__dict__.setdefault("_r8_down_seen", set())
            if key not in seen:
                seen.add(key)
                emit(
                    "hc_down",
                    tokens=48,
                    capture=key[1],
                    max_fused_m=h.MAX_FUSED_M,
                    execution=execution[0],
                    activated=self.use_combine and execution[0] == "linear_fallback",
                )
        return result

    h.hc_down_silu = fused_audit

    up._r8 = True
    cls._up_gate_mix, cls._down_and_inject = up, down_audit
    emit("hc_install", max_fused_m=value, patch_points=[source.__name__, h.__name__])
    return {"round8_hc": value}
