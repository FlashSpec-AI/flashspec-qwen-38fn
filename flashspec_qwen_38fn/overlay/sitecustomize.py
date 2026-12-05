"""Loaded only by the launcher child via PYTHONPATH; workers inherit activation."""
import os

if os.environ.get("FLASHSPEC_ACTIVE") == "1":
    try:
        from flashspec_qwen_38fn.runtime import install
        install()
    except BaseException as exc:
        raise SystemExit("FlashSpec overlay installation failed") from exc
