# FlashSpec · Qwen3.8-Flash-Next

Single-GPU speculative decoding for **Qwen3.8-Flash-Next** (NVFP4 target + FP8 DFlash2 draft + lossless FP32 GDN) on one **RTX PRO 6000 Blackwell (96 GB / SM120)**. All SM120 CUDA kernels and serving optimizations ship as non-invasive runtime overlays injected only into the launched server process — installed vLLM files are never modified.

![FlashSpec Qwen3.8-Flash-Next Throughput & Pareto](assets/throughput_comparison.png)

| Profile / Concurrency | vLLM AR | vLLM DFlash2 | **FlashSpec (Ours)** | Speedup |
|---|---:|---:|---:|---:|
| `unified` · `c=1` | 106 tok/s | 193 tok/s | **226 tok/s** (`3.95 ms` TPOT) | **2.13×** vs AR / **1.17×** vs DFlash2 |
| `unified` · `c=16` | 708 tok/s | 883 tok/s | **1,281 tok/s** (`11.88 ms` TPOT) | **1.81×** vs AR / **1.45×** vs DFlash2 |
| `unified` · `c=32` | 1,008 tok/s | 889 tok/s | **1,873 tok/s** (`17.04 ms` TPOT) | **1.86×** vs AR / **2.11×** vs DFlash2 |
| `unified` · `c=64` | 1,345 tok/s | 890 tok/s | **2,701 tok/s** (`21.50 ms` TPOT) | **2.01×** vs AR / **3.04×** vs DFlash2 |
| `agent-prefix-cache` (multi-turn) | Prefix cache off | — | Prefix-aware GDN recovery | **3.65× TTFT** / **1.89× E2E** |

Same-protocol `bench-v2 dev` (1024 max tokens, `T=1.0, top_p=0.95, top_k=20`, FP32 GDN, `N=128` target-distribution checks, 0 AOT) against stock **vLLM (`bf151b7e`)**: stock vLLM DFlash2 saturates at `c≥16` due to KV/memory queueing (Fixed DFlash2 `731 tok/s`, Stock AV `890 tok/s` at `c=64`), whereas FlashSpec reaches **2,701 tok/s** at `c=64` with 0 preemptions (**2.01×** vs vLLM AR, **3.04×** vs vLLM DFlash2); `agent-prefix-cache` is measured independently on multi-turn agent workloads. Environment setup, FP32 GDN numerical gates, and full cold calibration passed on G4 without OOM; the latest public calibration and same-certificate fallback updates await one short end-to-end GPU revalidation.

## Quickstart

**Requirements:** Linux x86_64, RTX PRO 6000 Blackwell 96 GB (SM120), CUDA 13.0 toolkit (`nvcc`), Python 3.12, [uv](https://docs.astral.sh/uv/), and ≥120 GB free disk. Export `HF_TOKEN` before the first 96 GB weight download to avoid Hugging Face CDN rate limits.

```bash
./scripts/setup_g4.sh
./scripts/serve.sh unified
```

Public weights fetched automatically at runtime:

- **NVFP4 target:** [nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local)
- **FP8 DFlash2 draft:** [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2)

Switch to multi-turn prefix caching or run the built-in smoke check (API model `qwen38-flash-next-fp4` on `:8000`):

```bash
./scripts/serve.sh agent-prefix-cache
./scripts/smoke_test.sh unified
./scripts/smoke_test.sh agent-prefix-cache
.venv/bin/flashspec-qwen-38fn serve --profile unified --dry-run
```

For the full optimization story and RSI methodology, see our upcoming blog post.

Apache-2.0. Thanks to Qwen, NVIDIA, Inco AI, [vLLM](https://github.com/vllm-project/vllm), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), PyTorch, and CUTLASS.
