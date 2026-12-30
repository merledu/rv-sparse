# RVV kernel experiments

The original indexed m2, contiguous m4 and adaptive m2/m4 implementations
remain available under IDs 1, 2 and 3. New VLA hybrids have separate IDs 4–6
and separate symbols for LMUL 1, 2 and 4. None is enabled as DEFAULT.

## VLA hybrid dataflow

Each Gustavson contribution scales a sorted B row by one A value. Rows shorter
than `RVSP_VLA_MIN` (default 8) use scalar updates. For longer rows, distinct
sorted columns with `last - first == length - 1` prove a fully contiguous run.
This O(1) classification replaces a scan for this common block/band case.
Contiguous updates use unit-stride vle32/vse32 and vfmacc.vf. Other rows use
index loads, unsigned byte offsets, vluxei32 and vsuxei32. If an offset can
exceed UINT32_MAX, unsigned widening and ei64 preserve address correctness.

Strip mining advances by returned VL, independent of VLEN. Each variant keeps
SEW=32 and one LMUL on ordinary ei32/unit-stride spans. The uncommon widened
path adds e64 shifts and corresponding vtype changes. ei64 indices have twice the data LMUL
(EMUL=2/4/8); the m4 variant therefore uses more registers. There are no masked
lane conflicts because analysis enforces unique columns in each B row. FMA
rounding can differ from an unfused scalar build; validation uses tolerances.

Work is O(number of intermediate products + output nnz); workspace is a dense
O(B.cols) accumulator. FP32 on RV64GCV is supported. Fully fragmented rows still
pay indexed memory latency; mixed partial runs are left to the original
adaptive kernel. Thresholds and LMUL are experiments, not universal optima.

## Validation and assembly

Every variant participates in the hand-computed and randomized dense-reference
suite when the host exposes vector state. Cross compilation must show vle32,
vfmacc.vf, indexed loads/stores and the expected e32,m1/m2/m4 configurations.
Count dynamic vsetvl operations on native hardware before claiming overhead
reduction: a smaller static instruction count alone does not prove speedup.

The original ei32 indexed/adaptive algorithms are rejected for B.cols > 2^30
through the descriptor, because their 32-bit byte offsets cannot address that
range. Their raw internal entry points retain the documented index precondition.
Use VLA variants or a sparse scalar accumulator for those dimensions.

Native RVV performance and energy measurements remain pending. QEMU is for
functional validation across VLENs, never a performance substitute.

On the development host, Zig 0.17.1's bundled Clang cross-compiled the original
indexed kernel and all three VLA variants for `riscv64-linux-musl` with
`-mcpu=baseline_rv64+v -O3`. Inspected assembly contains the expected e32 LMUL,
vle32, vfmacc, vluxei32/vsuxei32 and vluxei64/vsuxei64. The widened path does
introduce extra vsetvli instructions, as expected; no speedup is claimed.

References: [RVV V 1.0](https://docs.riscv.org/reference/isa/v20260120/unpriv/v-st-ext.html),
[intrinsics](https://github.com/riscv-non-isa/riscv-rvv-intrinsic-doc/tree/v1.0.x).
