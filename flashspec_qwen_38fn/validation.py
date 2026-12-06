"""Generate source-bound numerical receipts on the user's GPU, never fabricate them."""
import os
from pathlib import Path
import subprocess
import sys


def prepare(args, env):
    from . import round7_recoverssm as r7, round11_lazy_commit as r11
    from .round8_moe_ext import select_arm
    child = os.environ.copy()
    child.update(env)
    child["PATH"] = str(Path(sys.executable).parent) + os.pathsep + child.get("PATH", os.defpath)
    child["FLASHSPEC_ACTIVE"] = "0"
    child["QWEN4EXP_R7B_RECOVERSSM"] = "0"
    child["R11_COMMIT_MODE"] = "off"
    child["R15_ENABLE_BUCKET"] = "0"
    root = Path(env["R7B_GATE_RECEIPT"]).parent
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "flashspec_qwen_38fn.preflight"], env=child, check=True)
    for module, key, flag, check in (
        ("bench_recoverssm_r7b", "R7B_GATE_RECEIPT", "--receipt", r7.require_receipt),
        ("bench_r11_lazy_commit", "R11_GATE_RECEIPT", "--out", r11.require_receipt),
    ):
        if args.profile == "agent-prefix-cache" and key == "R11_GATE_RECEIPT":
            continue
        try:
            receipt = check(env[key])
            from importlib.metadata import version
            if receipt.get("torch") != version("torch") or receipt.get("reference", receipt.get("vllm")) != version("vllm"):
                raise RuntimeError("Receipt runtime ABI differs")
        except (OSError, ValueError, RuntimeError, KeyError):
            subprocess.run([sys.executable, "-m", "flashspec_qwen_38fn." + module, flag, env[key]], env=child, check=True)
    def selected_arm():
        old = os.environ.copy()
        try:
            os.environ.update(env)
            return select_arm(env.get("QWEN4EXP_R8_ARM", "r8_det_ext_hc"))
        finally:
            os.environ.clear()
            os.environ.update(old)

    try:
        selected = selected_arm()
    except RuntimeError:
        selected = None
    if selected is None:
        # Gather fresh real-model evidence; a failed gate always aborts startup.
        child["FLASHSPEC_ACTIVE"] = "0"
        subprocess.run([sys.executable, "-m", "flashspec_qwen_38fn.cold_gate",
                        "--model", args.target, "--draft", args.draft, "--out", str(root)], env=child, check=True)
        selected = selected_arm()
    env["QWEN4EXP_R8_ARM"] = selected
