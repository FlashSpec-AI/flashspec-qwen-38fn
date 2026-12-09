# FlashSpec · Qwen3.8-Flash-Next

[![Website](https://img.shields.io/badge/Website-flashspec.de-2B4ACB?style=flat-square)](https://flashspec.de)
[![Model](https://img.shields.io/badge/Model-Qwen3.8--Flash--Next-334155?style=flat-square)](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local)
[![GPU](https://img.shields.io/badge/GPU-RTX%20PRO%206000%20%28SM120%29-334155?style=flat-square)](#benchmarks)
[![License](https://img.shields.io/badge/License-Apache--2.0-334155?style=flat-square)](LICENSE)

Single-GPU speculative decoding for **Qwen3.8-Flash-Next** (NVFP4 target, FP8 DFlash2 draft, lossless FP32 GDN state) on one RTX PRO 6000 Blackwell (96 GB). It reaches 226 tok/s for one user and 2,701 tok/s at 64 users, 2.13× and 2.01× stock vLLM autoregressive decoding. All SM120 kernels ship as runtime overlays loaded only into the launched server; installed vLLM files are never modified.

**[flashspec.de](https://flashspec.de)** · [FlashSpec AI on GitHub](https://github.com/FlashSpec-AI) · Sister project: [flashspec-qwen4](https://github.com/FlashSpec-AI/flashspec-qwen4)

![FlashSpec Qwen3.8-Flash-Next Throughput & Pareto](assets/throughput_comparison.png)

## Benchmarks

Output throughput of the default `unified` profile against stock vLLM (`bf151b7e`) on the same machine.

| Concurrency | vLLM AR (tok/s) | vLLM DFlash2 (tok/s) | **FlashSpec (tok/s)** | TPOT (ms) | vs vLLM AR | vs vLLM DFlash2 |
|---:|---:|---:|---:|---:|---:|---:|
| `c=1` | 106 | 193 | **226** | 3.95 | **2.13×** | **1.17×** |
| `c=16` | 708 | 883 | **1,281** | 11.88 | **1.81×** | **1.45×** |
| `c=32` | 1,008 | 889 | **1,873** | 17.04 | **1.86×** | **2.11×** |
| `c=64` | 1,345 | 890 | **2,701** | 21.50 | **2.01×** | **3.03×** |

`bench-v2 dev`, 1,024 output tokens, `T=1.0`, `top_p=0.95`, `top_k=20`, FP32 GDN state, `N=128` target-distribution checks. Stock vLLM DFlash2 stops scaling at `c≥16` because its KV cache fills up and requests queue. For multi-turn agent workloads, the `agent-prefix-cache` profile cuts time to first token by **3.65×** and end-to-end latency by **1.89×** against the same workload with prefix caching disabled.

## Quickstart

Linux x86-64, RTX PRO 6000 Blackwell 96 GB (SM120), CUDA 13.0 toolkit (`nvcc`), Python 3.12, [uv](https://docs.astral.sh/uv/) and at least 120 GB of free disk. Export `HF_TOKEN` before the first 96 GB weight download to avoid Hugging Face rate limits.

```bash
./scripts/setup_g4.sh
./scripts/serve.sh unified
```

Pick the profile that matches your workload:

| Workload | Command |
|---|---|
| Throughput, 1–64 users (default) | `./scripts/serve.sh unified` |
| Multi-turn agents with shared prefixes | `./scripts/serve.sh agent-prefix-cache` |

The server exposes an OpenAI-compatible API on port `8000` with model name `qwen38-flash-next-fp4`. `./scripts/smoke_test.sh unified` (or `agent-prefix-cache`) starts a server and runs an end-to-end check; print the launch plan without starting anything with `.venv/bin/flashspec-qwen-38fn serve --profile unified --dry-run`.

Public weights download automatically:

- **NVFP4 target:** [nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local)
- **FP8 DFlash2 draft:** [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2)

## Sister Project

[FlashSpec-AI/flashspec-qwen4](https://github.com/FlashSpec-AI/flashspec-qwen4): speculative decoding for the unmodified official Qwen4-35B-A3B-FP8 checkpoint on the same RTX PRO 6000 Blackwell, from 369 tok/s for one user to 12,896 tok/s for 256 users.

## Acknowledgments

Thanks to Qwen, NVIDIA, Inco AI, [vLLM](https://github.com/vllm-project/vllm), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), PyTorch and [CUTLASS](https://github.com/NVIDIA/cutlass).

## License

Apache-2.0 ([LICENSE](LICENSE)); upstream dependencies and models keep their own licenses. Contact: [contact@flashspec.de](mailto:contact@flashspec.de).
