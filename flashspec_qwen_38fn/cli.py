"""Dependency-light command assembly and subprocess-scoped activation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

TARGET = "nvidia/Qwen3.8-Flash-Next-FP4-Local"
DRAFT = "incoai/Qwen3.8-Flash-Next-DFlash2"


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def launch_plan(args):
    prefix = args.profile == "agent-prefix-cache"
    cache = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "flashspec-38fn"
    env = {
        "FLASHSPEC_ACTIVE": "1", "FLASHSPEC_PROFILE": args.profile,
        "FLASHSPEC_QWEN4EXP_DCUT": "1", "FLASHSPEC_AV_ALGO": "dcut_v4",
        "FLASHSPEC_QWEN4EXP_FAST_AV": "1", "FLASHSPEC_QWEN4EXP_PLE_1BLOCK": "1",
        "FLASHSPEC_QWEN4EXP_ASYNC_CONF": "1", "FLASHSPEC_DFLASH_FLASHINFER": "0",
        "FLASHSPEC_AV_SINGLE_FAST_PATH": "0", "FLASHSPEC_ROUTED_FULL_WIDTHS": "1",
        "QWEN4EXP_R4_PROFILE_FIX": "1", "QWEN4EXP_ROUTE_WARMUP": "3",
        "QWEN4EXP_ROUTE_DESC_WITHIN_C": "1", "QWEN4EXP_B12X_RETAIN": "1",
        "QWEN4EXP_DRAFT_BODY_QUANT": "fp8_all", "QWEN4EXP_DRAFT_LM_HEAD_QUANT": "fp8",
        "QWEN4EXP_DRAFT_FUSED_FP8_KV": "0", "QWEN4EXP_SM120_SKINNY_GEMM": "0",
        "QWEN4EXP_R8_ARM": "r8_det_ext_hc", "R8_HC_DOWN_MAX_FUSED_M": "24",
        "QWEN4EXP_R7B_RECOVERSSM": "1", "R7B_TELEMETRY": "1",
        "R11_COMMIT_MODE": "off" if prefix else "lazy",
        "R15_ENABLE_BUCKET": "0" if prefix else "1", "R12_PREFIX_MODE": "plan_b",
        "VLLM_DISABLE_COMPILE_CACHE": "1", "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "VLLM_GDN_DECODE_KERNEL": "cuda",
        "R7B_GATE_RECEIPT": str(cache / "r7.json"),
        "R11_GATE_RECEIPT": str(cache / "r11.json"),
        "QWEN4EXP_R8_CERTIFICATE": str(cache / "r8_certificate.json"),
    }
    package = Path(__file__).resolve().parent
    env["PYTHONPATH"] = os.pathsep.join((str(package / "overlay"), str(package.parent)))
    spec = dict(method="dflash", model=args.draft, num_speculative_tokens=7,
                draft_sample_method="probabilistic", rejection_sample_method="standard" if prefix else "block",
                enable_adaptive_verification=True)
    cmd = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", args.target,
           "--served-model-name", "qwen38-flash-next-fp4", "--host", args.host,
           "--port", str(args.port), "--dtype", "bfloat16", "--kv-cache-dtype", "fp8",
           "--language-model-only", "--max-model-len", "262144" if prefix else "16384",
           "--max-num-seqs", str(args.max_num_seqs or (16 if prefix else 64)),
           "--max-num-batched-tokens", "4096", "--moe-backend", "b12x",
           "--kernel-config", json.dumps({"b12x_moe_uncompressed_scales": True}),
           "--compilation-config", json.dumps({"cudagraph_mode": "FULL"}),
           "--enable-prefix-caching" if prefix else "--no-enable-prefix-caching",
           "--reasoning-parser", "qwen3", "--speculative-config", json.dumps(spec)]
    if prefix:
        cmd += ["--prefix-cache-retention-interval", "0", "--enable-prompt-tokens-details",
                "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder"]
    return cmd, env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("--profile", choices=("unified", "agent-prefix-cache"), default="unified")
    serve.add_argument("--port", type=positive, default=8000)
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--target", default=TARGET)
    serve.add_argument("--draft", default=DRAFT)
    serve.add_argument("--max-num-seqs", type=positive)
    serve.add_argument("--dry-run", action="store_true")
    bench = sub.add_parser("bench")
    bench.add_argument("--base-url", default="http://127.0.0.1:8000")
    bench.add_argument("--concurrency", type=positive, default=1)
    bench.add_argument("--duration", type=positive, default=30)
    args = parser.parse_args(argv)
    if args.command == "bench":
        from .benchmark import run
        print(json.dumps(run(args.base_url, args.concurrency, args.duration), indent=2))
        return
    if args.port > 65535:
        parser.error("port must be <= 65535")
    cmd, overrides = launch_plan(args)
    if args.dry_run:
        print(json.dumps({"command": cmd, "environment": overrides}, indent=2))
        return
    if args.profile == "agent-prefix-cache":
        parser.error("R20 + R12 composition is not validated; this profile is reserved pending review")
    from .validation import prepare
    prepare(args, overrides)
    # Do not inherit unrelated overlay activation or diagnostics.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("FLASHSPEC_", "QWEN4EXP_", "R7B_", "R8_", "R11_", "R12_", "R15_"))}
    env.pop("VLLM_GPU_SYNC_CHECK", None)
    env.update(overrides)
    os.execve(sys.executable, cmd, env)


if __name__ == "__main__":
    main()
