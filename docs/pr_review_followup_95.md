# PR review follow-up

The current PR #93 is open as a draft at `157eba557589ace39b72b17850704b206b998e70`.
Its 68 commit authors and committers identify the repository owner's account.
The published tree is identical to the previously reviewed implementation tree.
All ten reported native/RVV CI checks completed successfully. Native X60
measurements remain pending. No review comment or approval was posted on another
contributor's PR during this follow-up.

The previous [28-PR inventory](pr_review_2026-12-30.md) remains applicable to the
captured source heads. One additional contributor PR is now open:

## PR #95 — vector allocation failures

[PR #95](https://github.com/merledu/rv-sparse/pull/95), reviewed at
`2354e0a8289ff434930ae15c4ab1f3a443b452bf`, changes five files: the vector helper,
its header, the Matrix Market formatter, the Makefile and a new fault-injection
test. This is a static review; no execution of third-party tests was performed
for this follow-up. No Actions run was returned for that head at review time.

The temporary realloc pointer preserves the old buffer on failure. Returning
status from insertion lets the formatter stop and release partial allocations.
Null-safe destruction and the capacity/byte-overflow guards are useful changes.
The tests cover allocation/growth failure, data preservation and retry for both
integer and float vectors.

Recommendation: candidate for integration after the following checks:

* Our CMake build discovers every top-level C test, but the PR supplies linker
  wrapping flags only in Make. Port the wrap flags/feature guard to CMake;
  otherwise `test_vec` references unresolved `__real_malloc`/`__real_realloc`.
  Use the existing Linux-only allocation-test pattern and provide a defined
  skip on unsupported linkers/platforms.
* Integrate the formatter cleanup changes with #49/#87/#47, which modify the
  same parser. Keep failure paths returning an entirely empty result and test
  failures during row pointers, column indices and values separately.
* Update callers and function-pointer declarations for the insertion return
  type. Retain tests proving the size and prior data survive failed growth.
* Keep #92's output-ownership issue and #55's interior-row-pointer bounds issue
  unresolved until their focused regressions and API decisions are complete.

No kernel source or registry identity is changed by #95. The prior recommendation
to make #70/#43 additive experiments still applies. These are integration
recommendations, not GitHub approvals or authorization to merge.
