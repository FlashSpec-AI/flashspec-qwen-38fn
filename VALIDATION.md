# Packaging checks · 2026-12-05

- Python 3.12 editable installation in a fresh temporary environment: passed.
- `pytest -q`: 84 passed, including privacy/credential/artifact scans, local import closure,
  both dry-run configurations, inactive/failing startup hooks, checkpoint lifecycle,
  prefix adapter ABI, bucket-fill guards, SSE usage accounting and truncated-stream rejection.
- `ruff check .`: passed (fatal syntax/undefined-name correctness rules in pyproject).
- `bash -n` for every script: passed.
- `flashspec-qwen-38fn serve --profile unified --dry-run`: passed.
- `flashspec-qwen-38fn serve --profile agent-prefix-cache --dry-run`: passed.
- Wheel build and clean wheel installation outside the checkout: passed.
- Wheel-installed source fingerprints, all three CUDA assets and overlay asset: present.
- Reference source trees: no changed/deleted existing file hashes; Git status identical to baseline.
- GPU runtime, Linux dependency installation and actual HTTP serving: not executed (zero GPU use).
- Actual prefix-profile launch: deliberately refused pending the decision in HANDOFF.md.

These checks establish package independence and CPU behavior. They do not certify this port
as GPU-tested or ready for an external release with two runnable profiles.
