# Engineering instructions

The user requires incremental Conventional Commits on a development branch,
documentation, and permanent preservation of existing/generated kernels.

* Add a new source, exported symbol, explicit enum ID and unique registry name
  for every new algorithm or performance variant. Never replace or repoint an
  existing kernel to make room for a contribution. Keep manual overrides.
* `kernels/catalog.json` protects published identities and kernel source hashes.
  Run `python3 tools/check_kernels.py` before committing. For an additive kernel,
  test it, then run `--extend`. Optimization experiments do not justify changing
  a protected implementation. A correctness repair needs a regression test and
  a focused commit; record its reason using `--extend
  --accept-correctness-fixes 'reason and regression test'`.
* Keep old numeric IDs, public struct layouts and old API functions stable.
  Prefer additive API functions. Document ownership, precision and workspace.
* Run relevant scalar tests for every change; run cross-RVV/QEMU tests for vector
  changes. QEMU validates function, never native performance. Use sanitizers for
  allocation/indexing changes and preserve raw benchmark evidence for claims.
* Default scalar behavior remains a reproducible baseline. AUTO is explicit and
  explainable. Do not change heuristics based on unmeasured assumptions.
* Use GPL-3.0-only SPDX headers on new code. Do not copy incompatible kernels.
* Do not push, rewrite history or publish without explicit user authorization.

See `CONTRIBUTING.md`, `docs/kernel_extension_policy.md`, `docs/building.md` and
`bench/PERFORMANCE.md` for the implementation and validation workflows.
