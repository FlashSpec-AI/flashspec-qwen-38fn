"""Base hooks for gathering real public-model calibration activations."""
from .patch import install_qwen4exp_dcut_patch
from .round5 import install
install_qwen4exp_dcut_patch()
install()
from .bench_r8_cold import main
main()
