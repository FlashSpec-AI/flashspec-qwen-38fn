"""Fail early on a mismatched runtime."""
from importlib.metadata import version
import subprocess


def main():
    import torch
    import vllm
    from .round8_moe_ext import VERSIONS
    assert torch.cuda.is_available(), "CUDA GPU required"
    assert torch.cuda.device_count() == 1, "Expose one SM120 GPU with CUDA_VISIBLE_DEVICES"
    assert torch.cuda.get_device_capability() == (12, 0), "SM120 required"
    assert torch.cuda.get_device_properties(0).total_memory >= 90 * 1024**3, "96 GB GPU required"
    assert torch.version.cuda == "13.0", "CUDA 13.0 required"
    assert "bf151b7eb" in vllm.__version__, "Pinned vLLM required"
    for package, expected in VERSIONS.items():
        assert version(package) == expected, f"Unexpected {package} version"
    assert version("nvidia-cutlass-dsl-libs-cu13") == "4.8.0"
    assert "release 13.0" in subprocess.check_output(["nvcc", "--version"], text=True)
    print("SM120 runtime prerequisites passed")


if __name__ == "__main__":
    main()
