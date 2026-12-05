"""Ordered installation matching the adopted serving stack."""
import os


def install():
    from .patch import install_qwen4exp_dcut_patch
    from .round5 import install as body
    from .round2 import install_confidence_fast_path
    from .round3 import install_async_confidence
    from .av_iter2_patch import install_iter2_patch
    from .round8_moe_ext import install as moe
    from .round8_hc_upmix import install as hc
    install_qwen4exp_dcut_patch()
    body()
    if not install_iter2_patch():
        raise RuntimeError("Adaptive verification installation failed")
    install_confidence_fast_path()
    install_async_confidence()
    moe()
    hc()
    if os.environ["FLASHSPEC_PROFILE"] == "agent-prefix-cache":
        from .round12_prefix_cache import install as prefix
        prefix()
    else:
        from .round7_recoverssm import install as recover
        from .round11_lazy_commit import install as lazy
        from .bucket_fill import install as bucket
        recover()
        lazy()
        bucket()
