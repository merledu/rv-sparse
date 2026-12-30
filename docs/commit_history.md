# Development commit history

Branch: `feat/extensible-sparse-backend`. Starting revision: `60177a5`.
All entries are local Conventional Commits; none has been pushed or merged into
main. Each subject summarizes the corresponding coherent change. The
[engineering report](engineering_report.md) groups the resulting capabilities
and links to validation, raw performance evidence and remaining work.

This checkpoint lists **67 commits**, through `c967106f937497a942dbb21064b2816c18272b34`.
The final commit that records this history is identified in the delivery
message; a file cannot include its own commit hash before that commit exists.

| # | Commit | Change |
| --- | --- | --- |
| 1 | `53f707be56152dcaf7c54745c33823fe7e0229f3` | docs(engineering): record audit and additive kernel policy |
| 2 | `9f848cb9702b7bddb464f909c03d88f2ff92251e` | fix(core): validate CSR boundaries and support empty FP32 products |
| 3 | `deaf58bcbe7becd304aa6942f36108945fb2dac7` | feat(dispatch): add immutable kernel registry and runtime RVV checks |
| 4 | `3acf10cb18783dd2e32d4cf96baf40c4e2e06ec0` | build: add CMake validation and isolate vector ISA objects |
| 5 | `4b5282bbe4117388e0444912f6cc790068e2ade3` | feat(rvv): add VLA hybrid LMUL variants with safe wide offsets |
| 6 | `7941f68bd195580f00ed1916baf38029ca19b5d1` | feat(spgemm): add bounded hash accumulation and sparse symbolic union |
| 7 | `c77ffb6d063b57901048b450a50eb293d708f3e2` | feat(spgemm): add deterministic low-memory heap merge kernel |
| 8 | `2da1740137241771d70cdebb4d19d3e6b39a80b6` | perf(spgemm): cache symbolic columns and shrink numeric SPA scratch |
| 9 | `3aac4f5bb7f5da2b9b07e0910530be8486ed13cb` | feat(workspace): add bounded and size-checked SpGEMM execution |
| 10 | `bee1ba6a59b363127d8f4247cc5a51454486dcdb` | feat(dispatch): add explainable AUTO selection and structural work model |
| 11 | `3e86841873f97074a4fa2b222cc765607d820c8d` | feat(formats): add canonical COO import CSC conversion and transpose |
| 12 | `35d9f28fe844ed2ce0976c3769fb4cf88908ccd8` | feat(formats): add rectangular BSR with exact structural round trips |
| 13 | `4899189f306767aa89fb8d78fdaeb8e2bb41beba` | feat(formats): add SELL-C-sigma and reusable ELL storage |
| 14 | `01fea946789105cc068982b8b1591e346e2c7adb` | feat(precision): add reusable FP64 hash plans and typed dispatch |
| 15 | `314223558ec507b40d28a4a31aec9f93d7d6605e` | fix(int8): widen scalar accumulation and reject out-of-range outputs |
| 16 | `abfcd810e56c3f9fd6a7806fbb7c89d01f99737d` | feat(spgemm): add row-wise heap and hash accumulator selection |
| 17 | `ab1db4297f1f82c88409e17deb2f934600dda62b` | feat(parallel): partition SpGEMM by work with private OpenMP scratch |
| 18 | `1384ac717f1830391b7b07126446f74f0ceae2dc` | feat(ops): add format-aware SpMV and tiled FP32 FP64 SpMM |
| 19 | `c9c955c0cbba3c58b2186a356b2bdc1798da68d2` | feat(rvv): add VLA SpMV and register-tiled FP32 FP64 SpMM |
| 20 | `c48ddd311551f14a6b75510843c31c49b12d37a9` | feat(bench): add reproducible phase-aware benchmark and confidence intervals |
| 21 | `aa26deb8adddfaa61be63d82a32028e81c895126` | feat(tuning): add bounded LMUL algorithm and thread search profiles |
| 22 | `80cba9fe38150f0314e5075ba03ac085fb501ad5` | fix(formats): check block extent products before allocation |
| 23 | `2ac15b345d1fdbced62f61c94b307b08bf859b32` | test(memory): inject allocation failures and validate cleanup with sanitizers |
| 24 | `32c2fef648a5e34ba23eb414aa891d2e2616b57f` | refactor(dispatch): require per-kernel workspace contracts for sparse executors |
| 25 | `d8046f58e3b328a0fbcc5e7cf568da1bd7e78335` | test(kernels): enforce append-only identities and protect kernel sources |
| 26 | `8920202accf83a47d8d9c226cc0e4e031ba82e73` | fix(rvv): honor thread vector policy with older headers and denied queries |
| 27 | `2fc92cfbc8bc7aabc086f3b14438bb2d0fb2acaa` | perf(spgemm): bypass dense workspace for structurally empty products |
| 28 | `cffdda55232332ce3706e9a1801346fff74f3387` | feat(spgemm): add bound output execution without repeated index copies |
| 29 | `1acca5c24327bee8365ad5ad33059a4f3b6eebe5` | ci: validate sanitizers OpenMP cross-VLEN and no-vector fallback |
| 30 | `93b7e0e28bc91a1a7175771a6ed4377f6ff6555b` | fix(bench): reduce synthetic index correlation and verify input signatures |
| 31 | `92c46b10b37c3b9cdb1e369b22172339edcaab4f` | feat(spgemm): add separate mixed hash kernel for structured index collisions |
| 32 | `7d06c484fe33572abc9189c0f2c1eee8119717f5` | fix(portability): terminate historical C sources for strict C11 builds |
| 33 | `836413f934647655674718a3f234502d15160677` | build(clang): retain legacy policy helpers in strict warning builds |
| 34 | `62f497c6efbf79714105a261a76a34c67303f7a6` | fix(memory): bound array allocations by maximum C object size |
| 35 | `503f37abccf811aff67c97343522b7ecc35ebba2` | feat(bench): measure format conversion payload and amortization costs |
| 36 | `4d7c2dece92482013d98f00ebf40cd9d20ac3d45` | fix(dispatch): reject RVV requests backed only by legacy scalar fallbacks |
| 37 | `b446af3f0ff3eee8d38c6841aa43dd4cf298e90c` | test(numerics): validate dynamic range cancellation and error bounds |
| 38 | `c3641a310749a7f216cd6265b8b4d89bf101d7b8` | test(memory): cover symbolic growth reverse conversions and legacy cleanup |
| 39 | `feded85eb068b4242e60334f00ec2fb0d291be80` | docs(api): document version 0.2 contracts reuse workflows and research roadmap |
| 40 | `51683b100ce818bf97e3c172061d700aee45aa85` | fix(memory): bound output allocations and legacy vector byte offsets |
| 41 | `42e04170932f9157dcea90acf9061ee828f4988b` | fix(spmv): handle empty block and SELL operands without vector access |
| 42 | `581938082e03597540edeffd18bd8f09c7cd38ab` | ci(quality): analyze core paths and cross-test both RVV compilers |
| 43 | `6af73cea371d0eb5432cb1cf621e4e5fd7233951` | docs(review): prepare native RVV validation and maintainer handoff |
| 44 | `9c0eaaacc4720abb3a237012480dc14665352f9e` | perf(report): retain revision comparisons scaling and format cost evidence |
| 45 | `11353e829b7812d38d70690eed7e66437a0d7af7` | docs(engineering): consolidate delivered kernels validation and measured limits |
| 46 | `3b10a4d7609fd21e5bc6c7d40cc4a11066fcf96d` | docs(validation): normalize captured Windows log whitespace |
| 47 | `e7614acc5f5a2753d774926c8ca03c0f278d37d4` | docs(history): record incremental engineering commits and review checkpoint |
| 48 | `eb7ea1312040b96400af55bf400c99180e9bf94f` | feat(spgemm): add bounded cursor-window scalar and RVV accumulators |
| 49 | `258cf6738b78cd54ef07cd6f3436b308dafc57f4` | feat(bench): record actual teams and extend locality workloads |
| 50 | `e5d9bd8f6ff43f19cb4df29ffea24ef6045e6c42` | feat(rvv): add isolated inline-asm window accumulation experiment |
| 51 | `186444aa798069c28dc4cc7a71d17fdde04b36ae` | feat(spmm): add protected paired-row RVV executor and native benchmark |
| 52 | `a7c0bb6f3f10a3ac2f5ed92586780e95806d5eae` | docs(research): record locality asm validation and reproducible hypotheses |
| 53 | `52e18e052c3d1f54f8dc9a0e7425fa6345392067` | perf(report): retain window tradeoffs and generated RVV assembly evidence |
| 54 | `5182d32038a7873f47f9d257173e2dc6b6847f99` | feat(spgemm): add exact-workspace compact-span and heap variant |
| 55 | `41be130feaf5a81881bc40d23a7bd14f1b245a08` | fix(bench): preserve exported source revision and optional metadata failures |
| 56 | `b5b681682065ffd8d2c4e88110f53f76cda410de` | feat(platform): capture bounded read-only machine and source inventory |
| 57 | `284f464485301bcc858beb5b42190d3e4e2ef7a2` | feat(platform): add native X60 profiles and benchmark evidence bundles |
| 58 | `07628c898fac7011941e3116a3685c22435c0fcc` | docs(platform): record X60 handoff validation and complete local history |
| 59 | `5bb9f91ecb0b94f10ed2501e17718bcf02a895d9` | fix(platform): canonicalize source fingerprint ordering across hosts |
| 60 | `15d7a562aa7699e2a35d5c561a2b692034007c09` | docs(platform): finalize portable source handoff and validation history |
| 61 | `f38b6ed7d69b6702511f8d377e1d3c562fa3abaf` | perf(core): size reusable SpGEMM scratch per row partition |
| 62 | `14ac8f61fd17903825433382db28843da41d3934` | feat(bench): expose occupancy-dependent workspace scaling |
| 63 | `1e947df1b0f8ee607adee8cb19467c193f440ed1` | feat(platform): verify evidence bundles without extraction |
| 64 | `e747ba028c2214e8e1d6dc52fccaa8e6ad981125` | fix(platform): verify archives and exercise constrained partition scratch |
| 65 | `769d55ebc0a95a678787e7edc6142a7b1a7a1753` | docs(validation): retain partition memory evidence and refresh X60 handoff |
| 66 | `fc9310624306c5f61a1052aba46276e24b0f2eb4` | fix(ci): retain raw CSV checksums without whitespace failures |
| 67 | `c967106f937497a942dbb21064b2816c18272b34` | docs(platform): prepare operator workflow for native X60 validation |

To obtain every commit including the final history-recording commit:

```sh
git log --reverse --format='%H %s' 60177a5..HEAD
```

Recommended integration: publish the development branch when authorized, open
a draft PR, collect native platform results, obtain review/approval and merge
with a merge commit to preserve the individual history. See the
[review and platform handoff](native_rvv_validation.md).
