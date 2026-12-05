#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || { echo "Linux x86_64 required" >&2; exit 1; }
command -v nvidia-smi >/dev/null
command -v nvcc >/dev/null
nvcc --version | grep -q 'release 13.0' || { echo "CUDA toolkit 13.0 required" >&2; exit 1; }
nvidia-smi --query-gpu=compute_cap,memory.total --format=csv,noheader | python3 -c '
import sys
rows = sys.stdin.read().strip().splitlines()
assert len(rows) == 1, "Expose one GPU"
cc, memory = rows[0].split(",")
assert cc.strip() == "12.0" and int(memory.strip().split()[0]) >= 90000, "96 GB SM120 required"
'
command -v uv >/dev/null || { echo 'Install uv: https://docs.astral.sh/uv/getting-started/installation/' >&2; exit 1; }
VENV="$ROOT/.venv"
if [ ! -x "$VENV/bin/python" ]; then uv venv --python 3.12 "$VENV"; fi
uv pip install --python "$VENV/bin/python" -e "$ROOT"
if ! "$VENV/bin/python" -m flashspec_qwen_38fn.preflight 2>/dev/null; then
  uv pip install --python "$VENV/bin/python" 'torch==2.14.0+cu130' --index-url https://download.pytorch.org/whl/cu130
  uv pip install --python "$VENV/bin/python" 'https://wheels.vllm.ai/bf151b7eb1403d3671200e0cd19ad9821fe4320f/vllm-0.34.0rc1.dev1110%2Bgbf151b7eb-cp38-abi3-manylinux_2_28_x86_64.whl'
  uv pip install --python "$VENV/bin/python" 'flashinfer-python==0.7.4' 'nvidia-cutlass-dsl[cu13]==4.8.0' ninja setuptools
fi
uv pip install --python "$VENV/bin/python" -e "$ROOT"
"$VENV/bin/python" -m flashspec_qwen_38fn.preflight
printf 'Setup complete. Start with ./scripts/serve.sh unified\n'
