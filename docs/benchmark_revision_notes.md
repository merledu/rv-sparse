# Benchmark additions for locality experiments

The existing seven workload generators and their signatures remain unchanged.
Two explicit cases extend the harness without replacing earlier evidence:

* `wide`: M=256, K=512, N=262144, 32 A entries/row and 64 B entries/row.
  Deterministic random canonical rows generate 524288 intermediate products.
  One scalar dense scratch array occupies 1 MiB, while each output row has at
  most 2048 entries. This probes wide accumulation without massive allocations.
* `overlap`: the same dimensions and product count, but every B row shares the
  same compact 64-column support `4093+j`, crossing the 4096-column boundary.
  Each output row has 64 structural entries and
  contributions from 32 different A entries. It separates heavy accumulation
  reuse from the much larger column dimension. It is synthetic, not a claim
  about real graph distributions or observed performance.

Both retain fixed-seed FP32 values, including stored zeros, exact input
signatures and normal reference validation. `window` and `window-rvv` are new
explicit algorithm names; the default algorithm list remains unchanged.

## Thread observations

CSV `threads` remains the requested count for backward compatibility.
`planned_threads` is the descriptor's planned team and `actual_threads_last`
is the actual team used by the last timed compute in that sample. These are
queried outside timing. Numeric/values batches do not add a statistics query or
extra clock reads to each hot iteration; their `actual_threads_min/max` fields
are blank because only the final operation was observed.

End-to-end batches query every freshly computed timed descriptor after the
compute timestamp and before untimed validation/release. Their actual minimum
and maximum cover the complete batch, not the unrelated reusable warmup plan.
The original library executes serially and records one for every observed team.
Requested-count ratios must not be presented as verified actual-team scaling
without inspecting these observations. Per-call numeric team changes remain
unobserved; launch counters or separate instrumentation are required for that.

## Output occupancy and partition memory

The additive `occupancy` case leaves the prior nine generators/signatures intact.
M=256, K=512, N=262144, eight entries per A row and 64 per B row give exactly
131072 products. The first 32 A rows reference eight disjoint B supports;
the other 224 reference eight identical supports. Output has 30720 structural
entries: 512 in each first row and 64 in every other row. Product work is equal,
so work-based partitioning does not confound scratch growth with a heavy row.
Seeded values still include stored zeros and receive ordinary reference checks.

Hash capacities now follow each partition's largest row. At four workers the
same selected hash kernel needs 11264 bytes rather than 32768; at eight it
needs 15360 rather than 65536. Global SPA still needs N floats per active
partition. The platform runner exposes workspace bytes and serial-relative
growth in scaling summaries. Full profiles include this case; quick mode also
executes it as a functional workflow check. No AUTO thresholds change.

## Checkout provenance

Metadata retains ordinary `git_status` and adds a clearly separate
`git_status_line_endings_normalized`. The latter queries Git with process-local
`core.autocrlf=true` and `core.filemode=false`, addressing Windows CRLF files
inspected through WSL. The command and effective ordinary Git settings are
recorded. No global/local configuration is changed, source edits remain dirty,
and an ordinary dirty report is never overwritten with the normalized view.
Leading porcelain-status spaces are retained so index/worktree state is not
silently altered. Old result directories and metadata remain intact.
