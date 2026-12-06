"""R8 composition of immutable R7A hooks, with FP32-ref admission.

B<=8 det, B=16..24 external Triton route. No tile_m=32 branch.
Certificates bind every implementation source plus exact runtime dependency versions.
"""

import hashlib
import json
import math
import os
import sys
from pathlib import Path

ARMS = ("r8_base", "r8_det_b8", "r8_hc_only", "r8_det_ext_hc", "r8_ext_hc")
VERSIONS = {"torch": "2.14.0+cu130", "flashinfer-python": "0.7.4", "nvidia-cutlass-dsl": "4.8.0"}


def route(tokens, *, det=True, ext=True):
    if det and 1 <= tokens <= 8:
        return "det_decode"
    if ext and (16 <= tokens <= 24 if det else 1 <= tokens <= 24):
        return "r7a_ext_route"
    return "b12x"


def config_changes(arm, tokens, topk, cluster=None):
    if cluster not in (None, 188):
        raise ValueError("R8 clusters must be 188 or None")
    if (
        route(
            tokens,
            det=arm in ("r7a_combo", "r7a_det_b8"),
            ext=arm in ("r7a_combo", "r7a_ext_route"),
        )
        == "r7a_ext_route"
        and tokens * topk <= 256
    ):
        return {
            "backend": "dynamic",
            "dynamic_tile_m": 16,
            "dynamic_route_mode": "grouped",
            "route_planner": "triton",
            "max_active_clusters": cluster,
        }
    return {}


def source_fingerprint():
    from .round7_moe import source_fingerprint as r7_fingerprint

    root = Path(__file__).parent
    files = ("round8_moe_ext.py", "round8_hc_upmix.py", "bench_r8_cold.py", "prompts.py")
    return hashlib.sha256(
        r7_fingerprint().encode() + b"".join((root / f).read_bytes() for f in files)
    ).hexdigest()


def error_band(reference, candidate, *, margin=1.10):
    """10% measured baseline error allowance, tiny FP32 floor, all metrics required."""
    keys = ("max_abs_diff", "mean_abs_diff", "rel_l2", "cosine")
    if any(not math.isfinite(m[k]) for m in (reference, candidate) for k in keys):
        return False
    return (
        all(candidate[k] <= reference[k] * margin + 1e-7 for k in keys[:3])
        and 1 - candidate["cosine"] <= (1 - reference["cosine"]) * margin + 1e-7
    )


def _certified(arm, data):
    try:
        return (
            arm in ARMS
            and data["stage1_go"] is True
            and data["schema"] == 8
            and data["reference"] == "fp32_dequant"
            and data["source_fingerprint"] == source_fingerprint()
            and data["versions"] == VERSIONS
            and data["cluster_override"] == os.environ.get("QWEN4EXP_R7_CLUSTERS")
            and data["max_fused_m"] == int(os.environ.get("R8_HC_DOWN_MAX_FUSED_M", "24"))
            and data["arms"][arm]["passed"] is True
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _certificate():
    try:
        return json.loads(Path(os.environ["QWEN4EXP_R8_CERTIFICATE"]).read_text())
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def certified(arm):
    return arm == "r8_base" or _certified(arm, _certificate())


def select_arm(requested):
    """Use only an explicitly passed variant from the same valid certificate."""
    if requested == "r8_base":
        return requested
    data = _certificate()
    if _certified(requested, data):
        return requested
    if (
        requested == "r8_det_ext_hc"
        and _certified("r8_ext_hc", data)
        and isinstance(data["arms"].get(requested), dict)
        and data["arms"][requested].get("passed") is False
    ):
        print(
            "WARNING: FlashSpec certified fallback r8_det_ext_hc -> r8_ext_hc: "
            "deterministic decode MoE was not certified; using certified external-route + HC. "
            "The B<=8 deterministic kernel is disabled; performance may differ.",
            file=sys.stderr, flush=True,
        )
        return "r8_ext_hc"
    raise RuntimeError(f"R8 missing FP32-ref certificate: {requested}")


def emit(event, **data):
    from .round7_moe import scalar

    path = os.environ.get("QWEN4EXP_R8_PLAN_LOG")
    arm = os.environ.get("QWEN4EXP_R8_ARM", "r8_base")
    if path:
        with open(path.replace("{arm}", arm).replace("{pid}", str(os.getpid())), "a") as f:
            f.write(json.dumps(dict(event=event, arm=arm, pid=os.getpid(), **scalar(data))) + "\n")


def activation_status(root, tag, arm):
    records = [
        json.loads(line)
        for p in Path(root).glob(f"plans_{tag}_*.jsonl")
        for line in p.read_text().splitlines()
        if line.strip()
    ]
    records = [r for r in records if r.get("arm") == arm]
    checks = {}
    if arm in ("r8_det_b8", "r8_det_ext_hc"):
        rows = [
            r
            for r in records
            if r.get("event") == "dispatch" and r.get("capture") and 1 <= r.get("tokens", 0) <= 8
        ]
        checks["det_capture"] = bool(rows) and all(r.get("det_dispatched") is True for r in rows)
    if arm in ("r8_det_ext_hc", "r8_ext_hc"):
        plans = [
            r
            for r in records
            if r.get("event") == "plan_miss"
            and (16 if arm == "r8_det_ext_hc" else 1) <= r["key"][0] <= 24
        ]
        checks["ext_route"] = bool(plans) and all(
            r["decode_config"].get("route_planner") == "triton"
            and r["decode_config"].get("dynamic_tile_m") == 16
            for r in plans
        )
    if arm in ("r8_hc_only", "r8_det_ext_hc", "r8_ext_hc"):
        up = [
            r
            for r in records
            if r.get("event") == "hc_up" and r.get("capture") and 1 <= r.get("tokens", 0) <= 64
        ]
        checks["hc_up"] = bool(up) and all(r.get("activated") is True for r in up)
        checks["hc_down"] = any(
            r.get("event") == "hc_down"
            and r.get("capture")
            and r.get("activated")
            and r.get("max_fused_m") in (24, 32)
            and r.get("execution") == "linear_fallback"
            for r in records
        )
    return {
        "arm": arm,
        "checks": checks,
        "passed": all(checks.values()) and (bool(checks) or arm == "r8_base"),
    }


def install():
    from . import round7_moe as r7

    arm = select_arm(os.environ.get("QWEN4EXP_R8_ARM", "r8_base"))
    os.environ["QWEN4EXP_R8_ARM"] = arm
    mapping = {
        "r8_base": "baseline",
        "r8_hc_only": "baseline",
        "r8_ext_hc": "r7a_ext_route",
        "r8_det_b8": "r7a_det_b8",
        "r8_det_ext_hc": "r7a_combo",
    }
    os.environ["QWEN4EXP_R7_ARM"] = mapping[arm]
    # Reuse immutable install, workspace, readiness and graph dispatch code.
    r7.certified = lambda ignored: certified(arm)
    r7.config_changes = config_changes
    r7.emit = emit
    result = r7.install()
    emit(
        "moe_install",
        det=arm in ("r8_det_b8", "r8_det_ext_hc"),
        ext=arm in ("r8_det_ext_hc", "r8_ext_hc"),
    )
    return result


R8_PRIORITY = ("r8_det_ext_hc", "r8_ext_hc", "r8_hc_only", "r8_det_b8")
MATRIX_TAGS = ("r8_base", "r8_lowmid", "r7b_only", "r8_full_stack")


def matrix_config(tag, lowmid):
    if tag not in MATRIX_TAGS or lowmid not in R8_PRIORITY:
        raise ValueError("unknown R8 matrix arm")
    recover = int(tag in ("r7b_only", "r8_full_stack"))
    return {
        "QWEN4EXP_R8_ARM": lowmid if tag in ("r8_lowmid", "r8_full_stack") else "r8_base",
        "FLASHSPEC_R8_ENABLE_R7B": str(recover),
        "QWEN4EXP_R7B_RECOVERSSM": str(recover),
        "FLASHSPEC_ROUTED_FULL_WIDTHS": str(recover),
        "R7B_TELEMETRY": str(recover),
    }


def r7b_runtime_status(text):
    """Same topology/FULL checks as immutable run_round7b_g4.sh."""
    import re

    topology = [json.loads(s) for s in re.findall(r"Round7B topology=(\{.*\})", text)]
    batches = [json.loads(s) for s in re.findall(r"Round7B batch=(\{.*\})", text)]
    decode = [
        r
        for r in batches
        if r["graphs_ready"]
        and not r["has_prefill"]
        and 0 < r["actual_B"] <= r["max_capture_tokens"]
    ]
    checks = {
        "topology": bool(topology)
        and all(
            r["gdn_blocks_per_request"] == 6
            and len(r["groups"]) == 6
            and all(g["blocks_per_request"] == 1 for g in r["groups"])
            and r["ple_groups"]
            and all(g["blocks_per_request"] == 1 for g in r["ple_groups"])
            for r in topology
        ),
        "full_decode": bool(decode)
        and all(r["graph_mode"].split(".")[-1] == "FULL" for r in decode),
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "topology": topology,
        "decode_batches": len(decode),
    }


def validate_r7b_receipt(path):
    """Reuse immutable source/pass gate, then enforce serving's exact ABI gate."""
    import torch
    import vllm

    from .round7_recoverssm import require_receipt

    receipt = require_receipt(path)
    if receipt.get("torch") != torch.__version__ or receipt.get("reference") != vllm.__version__:
        raise RuntimeError("Round7B gate ABI differs from serving ABI")
    return receipt
