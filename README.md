# FlashSpec · Qwen3.8-Flash-Next

Standalone speculative decoding overlays for one **RTX PRO 6000 Blackwell 96 GB (SM120)**.
Code: Apache-2.0. Model downloads remain subject to their publishers' licenses.

## Two commands after cloning

```bash
./scripts/setup_g4.sh
./scripts/serve.sh unified
```

For the first 96 GB weight download, export `HF_TOKEN` with your Hugging Face token to reduce
the risk of HF Xet CDN HTTP 429 rate limits on shared public-cloud IPs.

Requires Linux x86_64, Python 3.12, CUDA toolkit **13.0** (`nvcc`), a compatible NVIDIA driver,
[uv](https://docs.astral.sh/uv/), sufficient host RAM for model loading and CUDA extension compilation, and at least 120 GB free disk.
The reference driver was 580.82.07. Setup creates or reuses `.venv`; it installs PyTorch
**2.14.0+cu130**, vLLM **bf151b7eb1403d3671200e0cd19ad9821fe4320f**,
FlashInfer **0.7.4**, and CUTLASS DSL **4.8.0**. The pinned wheel is Linux x86_64 only.
Downloads and initial kernel compilation can take substantial time. First serve runs the
bundled GPU numerical gates and caches source-bound receipts locally; a failed gate stops startup.
This is separate from the reported end-to-end distribution tests.

Public weights are fetched at runtime by Hugging Face:

- [nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local)
- [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2)

No weights or benchmark datasets are bundled. `pip install -e .` installs the package independently;
GPU dependencies are installed by setup. No installed Python files are modified.
The launcher injects `overlay/sitecustomize.py` into the server child's `PYTHONPATH` only.

## Profiles and API

`unified` selects the throughput stack: causal confidence-based adaptive verification,
FP8 draft body/head, deterministic decode MoE, external routing and fused residual-stream
mixing kernels for SM120, FP32 GDN state recovery, lazy GDN state commit,
capacity-aware verification bucket filling and probabilistic block verification. Defaults: 64 sequences,
16,384 context tokens, 4,096 batched tokens, FULL CUDA graphs, FP8 KV, prefix caching disabled.

`agent-prefix-cache` selects the independently GPU-tested **prefix-aware GDN state recovery**
stack for multi-turn Agent and Coding workloads. It combines deterministic decode MoE,
external routing and fused residual-stream mixing kernels for SM120 with the native state
commit path and standard probabilistic verification. Lazy GDN state commit and verification
bucket filling are disabled.
Defaults: 16 sequences, 262,144 context tokens, 4,096 batched tokens, FULL CUDA graphs,
FP8 KV, prefix caching enabled, retention interval 0, and Qwen tool/reasoning parsers.

These are two independent measured profiles. Use `unified` for the unified throughput stack;
use `agent-prefix-cache` to reuse multi-turn conversation prefixes:

```bash
./scripts/serve.sh agent-prefix-cache
```

```bash
.venv/bin/flashspec-qwen-38fn serve --profile unified --port 8000 --host 0.0.0.0 --dry-run
.venv/bin/flashspec-qwen-38fn bench --base-url http://127.0.0.1:8000 --concurrency 1 --duration 30
./scripts/smoke_test.sh unified
```

Override public model IDs or local model paths with `--target` and `--draft`;
change capacity with `--max-num-seqs`. The OpenAI endpoint is `/v1/chat/completions` and
served model ID is `qwen38-flash-next-fp4`. The default listener exposes the API on all interfaces.
The small SSE probe measures server-reported completion tokens and drains outstanding requests;
it is a synthetic health/speed check, not the research throughput workload.

## Reference results

![FlashSpec Qwen3.8-Flash-Next Throughput & Pareto](assets/throughput_comparison.png)

[Vector SVG](assets/throughput_comparison.svg)

Reference results for the `unified` throughput profile, measured on the hardware/runtime above with
**T=1.0, top_p=0.95, top_k=20**, FP32 GDN, **N=128** target-distribution checks
at token positions 0, 1 and 7, zero AOT cache loads and zero preemptions:

| Concurrent requests | Output tokens/s |
| --- | ---: |
| 1 | 226.03 (+3.6%) |
| 4 | 583.28 |
| 8 | 840.85 |
| 16 | 1,280.59 |
| 32 | 1,873.24 |
| 64 | 2,701.38 (+7.5%) |

Percentage gains compare with the same-host deterministic decode MoE, external-route and
fused residual-stream mixing baseline, with lazy GDN state commit, verification bucket filling
and block verification disabled. The measurement protocol uses one back-to-back window per
configuration, without an ABBA confidence claim. Distribution checks
support target-distribution preservation under the tested conditions, not bitwise output equality.

The independently measured prefix-aware GDN state recovery workload for `agent-prefix-cache`
reported **3.65× TTFT speedup** and
**1.89× Agent end-to-end speedup** against prefix caching disabled. These ratios do not
measure adding prefix caching to the unified throughput profile. Raw benchmark artifacts are not included in this release;
the reference figures have not been independently re-audited during packaging. The chart shows
reference-stack measurements rather than a completed end-to-end benchmark of this standalone
package. Throughput depends on workload and context.

## Architecture and validation

On a G4 RTX PRO 6000 Blackwell, `setup_g4.sh`, the FP32 GDN state-recovery and lazy-state-commit
numerical gates, and a complete cold calibration run have passed without OOM. The cold run also
passed the boundary cases, HC coverage through 64 real activation rows, and residual down-mixing
checks. Diverse public natural calibration text and the same-certificate external-route plus HC
fallback are now implemented. A final short end-to-end GPU revalidation of these latest changes
is still pending; this package is not yet fully end-to-end validated.

`flashspec_qwen_38fn/` owns every Python overlay, GPU gate and CUDA source it needs.
`runtime.py` applies patches in order; `validation.py` issues local numerical receipts;
`csrc/` contains the SM120 kernels. The capacity-aware adaptive verification bucket solver
fills unused capacity within already selected FULL CUDA graph buckets.
The bundled cold-gate prompts are original public synthetic text covering English explanations,
Python, and basic mathematics, including long prefills. They are not the reference workload.

If the deterministic decode MoE variant fails certification, startup can use the external-route
plus fused residual-stream kernels only when that variant explicitly passed in the same valid,
source-bound certificate. A warning identifies this fallback; its performance may differ from the
full-profile reference results. Invalid certificates and failed required numerical gates stop startup.

```bash
pip install -e '.[dev]'
pytest -q
ruff check .
for script in scripts/*.sh; do bash -n "$script"; done
flashspec-qwen-38fn serve --profile unified --dry-run
flashspec-qwen-38fn serve --profile agent-prefix-cache --dry-run
# On the supported GPU, test either profile end to end:
./scripts/smoke_test.sh unified
./scripts/smoke_test.sh agent-prefix-cache
```

Set `KEEP_SMOKE_LOGS=1` when running a smoke test to retain its temporary log directory;
the script prints the server log path on exit, including when the test fails.

The automated release scan rejects private markers, external research-package imports,
credentials and weight artifacts. CPU tests do not establish GPU numerical equivalence.

Thanks to Qwen, NVIDIA, Inco AI, the vLLM, FlashInfer, PyTorch and CUTLASS contributors.
Embedded upstream adapters retain their Apache-2.0 notices.

## 中文快速上手

准备单卡 SM120、CUDA 13.0 和 uv，clone 后执行上面的两条命令。
首次启动会下载公开权重、编译内核并运行数值门禁；失败会停止，不会跳过验证。
`--dry-run` 只打印配置，不访问 GPU。G4 真机已通过环境安装、GDN 状态恢复与延迟提交门禁，
完整冷校准运行无 OOM，含 64 行真实 HC 激活覆盖。公开自然校准集与同证书认证回退已实现，
最新版本仍待最后一次短时端到端真机复验。
`unified` 是融合 MoE、GDN 状态延迟提交与验证桶填充的吞吐栈；
`agent-prefix-cache` 是独立实测的前缀感知 GDN 状态恢复与多轮前缀缓存栈，
关闭 GDN 状态延迟提交与验证桶填充，两套指标分别列出。
