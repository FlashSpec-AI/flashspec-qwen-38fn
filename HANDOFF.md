# Maintainer handoff

CPU packaging validation only; no GPU runtime was provisioned or used.

## Open compatibility decision

The requested R20 + R12 composition is not established by the adopted implementations.
`round11_lazy_commit.py:install()` replaces the RecoverSSM commit dispatcher and
requires one checkpoint block per request/group in its `add_request()` wrapper.
`round12_prefix_cache.py:install_plan_b()` restores the native prepare/postprocess path;
its prefix-enabled topology expects three blocks per Mamba group (22 total blocks/request).
Installing these hooks successively does not establish a working composition.

The current CLI fails closed for actual `agent-prefix-cache` startup; dry-run exposes
the independently measured R12 + R8 parameters, without Lazy Commit or Bucket-Fill.
Choose one of the following before release:

1. Approve an independent R12 + R8 profile and enable it, retaining clear separate-result labels.
2. Implement and GPU-validate a new combined state lifecycle. This is additional research,
   beyond moving the measured stack into a standalone package.

Do not publish the package as two runnable profiles while this decision is unresolved.

## Evidence boundaries

The README labels supplied performance figures and states that raw artifacts were not
bundled or independently re-audited. The CPU unit tests, release scan, package build and
both dry-runs establish packaging behavior only. A G4 maintainer must still run setup,
serve, the local GPU numerical gates and smoke test before claiming this port works on GPU.
The new synthetic calibration prompts do not reproduce the reference workload.

The cold gate and receipt validators remain source-bound; no receipts are supplied or fabricated.
The pinned wheel and its dependency resolution have not been installed on Linux during this task.
A cross-family review of these source files and the release claims is still required by the owner
before external release. No remote Git operation is part of this delivery.
