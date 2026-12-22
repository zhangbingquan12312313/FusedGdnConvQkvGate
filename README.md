# FusedGdnConvQkvGate

[![Ascend C](https://img.shields.io/badge/Ascend-C-0a7cff)](https://www.hiascend.com/developers)
[![CANN](https://img.shields.io/badge/CANN-9.2.2-blue)](https://www.hiascend.com/software/cann)
[![Hardware](https://img.shields.io/badge/Ascend%20Atlas%20800T-A3-2ea043)](https://www.hiascend.com/hardware/ascend)
[![Upstream PR](https://img.shields.io/badge/PR-xLLM--AI%2Fxllm--ops%20%23167-8250df)](https://github.com/xLLM-AI/xllm-ops/pull/167)

A single Ascend C ACLNN operator that fuses the **Gated DeltaNet (GDN) linear-attention front-end** —
causal depthwise convolution, SiLU, Q/K/V column split, in-place convolution-cache update, and
per-head gate/beta computation — into one kernel launch on **Ascend Atlas 800T A3 (Ascend910_93)**.

The operator is developed for [xLLM-AI/xllm-ops](https://github.com/xLLM-AI/xllm-ops) and submitted
upstream as **[PR #167](https://github.com/xLLM-AI/xllm-ops/pull/167)** (open). Full self-test
package (66 cases, archived inputs/goldens via Git LFS, profiler traces, acceptance reports) lives in
the [GitCode repository](https://gitcode.com/2301_79717163/FusedGdnConvQkvGate).

---

## Project origin and authorship

This repository is my solution to the community operator-development task
**"FusedGdnConvQkvGate operator development"**, published on Huawei's HiAscend task center as an
xLLM community task (December 2026). The task asks for a single fused operator covering the Gated
DeltaNet linear-attention front-end on **Ascend Atlas 800T A3**, developed with Ascend C / ACLNN
and the xllm-ops engineering conventions.

**Provided with the task (reference assets, kept unmodified):**

- the operator specification: input/output tensors, attributes, dtype combinations, numerical
  semantics and the input contract for in-place cache slots;
- the case definitions `case.json` / `case_list.json` / `op.json`;
- the input generator `generate_data.py` and the CPU reference `golden.py`;
- the 66 accuracy cases and 16 performance cases, plus the baseline timing table in the task
  specification (§3.3).

These reference files are included under `xllm_ops/fused_gdn_conv_qkv_gate/tests/` so the
generate → verify → profile flow is reproducible from this repository alone.

**Implemented in this repository (my own work):**

- the complete xllm-ops operator project: OpDef, InferShape/InferDataType, tiling and UB planning,
  and the Ascend C kernel (`op_host/`, `op_kernel/`);
- the ACLNN test runner and tooling (`tests/gdn_runner.cpp`, `gdn_op.py`, `run_all.py`,
  `run_one.py`, `check_case.py`, `extra_tests.py`, `perf_bench.py`, `example/example_call.py`);
- the design document, accuracy / performance / memory verification, performance tuning and the
  acceptance reports.

**Submission and status:**

- Upstream merge request: **[xLLM-AI/xllm-ops PR #167](https://github.com/xLLM-AI/xllm-ops/pull/167)**
  (open; 23 files, all under `xllm_ops/fused_gdn_conv_qkv_gate/`).
- Full self-test package and acceptance artifacts (66-case inputs/goldens via Git LFS, profiler
  traces, `task_submission/` reports):
  [GitCode repository](https://gitcode.com/2301_79717163/FusedGdnConvQkvGate).
- Scope note: all results here were measured on a single Ascend Atlas 800T A3 card with CANN 9.2.2.
  `vllm-ascend` was not deployed in the test environment, so speedups use the task-spec baseline
  values (§3.3) and this calibration caveat is stated in the reports. The upstream PR is open and
  has not been merged yet.

---

## Background

Gated DeltaNet is a linear-attention architecture used in modern long-context LLM inference. Before
its recurrent attention kernel runs, each batch of packed tokens has to pass through a small
chain of memory-bound operations:

1. a causal depthwise 1-D convolution (`kernel_size` taps, fixed per channel) over the packed
   QKV projection, with a rolling history kept in a cache tensor;
2. `SiLU` activation;
3. a column split into Q, K and V projections;
4. cache write-back of the newest `kernel_size - 1` rows for every sequence;
5. optional gate and decay computation from `a`, `b`, `a_log`, `dt_bias`:
   `g = -exp(a_log) * softplus(a + dt_bias)` and `beta = sigmoid(b)`.

Implemented as separate frameworks ops, this chain launches many small kernels per decode step,
re-reads the same `[T, C]` projection buffer from HBM multiple times, and adds cache-copy traffic.
Decode and MTP (multi-token prediction) batches are the worst affected because latency is dominated
by launch overhead and memory traffic rather than arithmetic.

`FusedGdnConvQkvGate` replaces the whole chain with **one ACLNN / Ascend C kernel** that:

- reads `qkv` once and writes the final outputs directly;
- updates `conv_cache` **in place** (output tensor aliases the input storage);
- requires **zero workspace** (`GetWorkspaceSize = 0`) and no extra HBM intermediates;
- adapts its core count and tiling between low-latency decode/MTP and high-throughput prefill.

---

## What the operator computes

### Interface

**Inputs (11)**

| # | Name | Shape | dtype | Meaning |
|---:|---|---|---|---|
| 0 | `qkv` | `[T, C]` | BF16 / FP16 / FP32 | packed QKV projection; `C = 2*key_dim + value_dim` |
| 1 | `conv_weight` | `[K, C]` | same as `qkv` | depthwise causal conv weights, `K = kernel_size` (1..8) |
| 2 | `conv_cache` | `[S, H, W]` | same as `qkv` | rolling convolution cache; in-place alias of `conv_cache_out` |
| 3 | `cu_seqlens` | `[N+1]` | INT32 | prefix sums of sequence lengths |
| 4 | `conv_read_indices` | `[N]` | INT32 | cache slot read per sequence (`-1` = no read) |
| 5 | `conv_write_indices` | `[N]` | INT32 | cache slot written per sequence (`-1` = no write) |
| 6 | `initial_state` | `[N]` | BOOL | whether a sequence uses its cached prefix |
| 7 | `a` | `[T, HV]` | same as `qkv` | gate pre-activation input |
| 8 | `b` | `[T, HV]` | same as `qkv` | beta logit |
| 9 | `a_log` | `[HV]` | FP32 | log decay factor per value head |
| 10 | `dt_bias` | `[HV]` | FP32 | gate bias per value head |

**Outputs (6)**

| # | Name | Shape | dtype | Meaning |
|---:|---|---|---|---|
| 0 | `q_out` | `[T, key_dim]` | same as `qkv` | convolved Q |
| 1 | `k_out` | `[T, key_dim]` | same as `qkv` | convolved K |
| 2 | `v_out` | `[T, value_dim]` | same as `qkv` | convolved V |
| 3 | `g_out` | `[T, HV]` | same as `qkv` | `-exp(a_log) * softplus(a + dt_bias)` |
| 4 | `beta_out` | `[T, HV]` | same as `qkv` | `sigmoid(b)` |
| 5 | `conv_cache_out` | `[S, H, W]` | same as `qkv` | updated cache (same storage as `conv_cache`) |

**Attributes (4)**

| Name | Type | Default | Meaning |
|---|---|---|---|
| `key_dim` | int | required | Q/K projection width |
| `value_dim` | int | required | V projection width; `C = 2*key_dim + value_dim` |
| `compute_gate` | bool | `true` | skip gate outputs when `false` |
| `cache_col_offset` | int | `0` | column offset of the convolution window inside the cache |

ACLNN entry points are `aclnnFusedGdnConvQkvGateGetWorkspaceSize` and
`aclnnFusedGdnConvQkvGate` (generated from the OpDef with the standard xllm-ops build).
All tensors are ND, `AutoContiguous`; `conv_cache` and `conv_cache_out` share one address.
In constraining the shapes: `H >= K - 1`, `W >= cache_col_offset + C`.

### Semantics

For each sequence `s` with token range `[s0, s1)`, `L = s1 - s0`, `hist = K - 1`,
`off = cache_col_offset`:

1. **Prefix load.** `prefix[r, c] = conv_cache[read_idx[s], r, off + c]` for `r < hist` when
   `initial_state[s]` is true and `read_idx[s] >= 0`; otherwise the prefix is zero.
2. **Window.** `full = [prefix; qkv[s0:s1]]` (length `L + hist`), or just `qkv[s0:s1]` when `hist == 0`.
3. **Causal depthwise convolution.** For every token `t` and channel `c`:
   `acc[t, c] = sum_{k=0..K-1} full[t + k, c] * conv_weight[k, c]` in FP32.
4. **Activation and split.**
   `conv_out = acc * sigmoid(acc)` (SiLU, FP32), then split columns into
   `q_out = conv_out[:, 0:key_dim]`, `k_out = conv_out[:, key_dim:2*key_dim]`,
   `v_out = conv_out[:, 2*key_dim:C]`, rounded to the `qkv` dtype.
5. **In-place cache update.** If `write_idx[s] >= 0`:
   - `conv_cache[write_idx[s], 0:hist, off:off+C] = full[L:L+hist]` (the last `hist` rows),
   - rows `[hist, H)` of that slot are zeroed.
   A slot is only touched within `[off, off+C)` columns; other slots, rows and columns are left
   bit-identical.
6. **Gate path** (`compute_gate == true`):
   `x = fp32(a) + dt_bias`, `g_out = -exp(a_log) * softplus(x)`,
   `beta_out = sigmoid(fp32(b))`, both rounded to the `qkv` dtype.
7. **Empty inputs.** `T == 0` or `N == 0` returns safely without touching outputs.

### Input contract for in-place slots

Because the cache is updated in place, the caller guarantees that valid write slots within a batch
are pairwise distinct and do not overlap another sequence's read slot; only the same sequence may
have `read_idx == write_idx`. The kernel processes sequences in order, reads the prefix before
writing back, and stages the last `hist` rows in UB for multi-tile sequences so that a same-sequence
`read == write` shift never overwrites live history.

---

## Kernel design

### Dataflow

```text
                        +---------------------------------------------------------------+
 qkv [T, C] ----------> |  causal depthwise conv (K taps, FP32 accumulation)            |
 conv_weight [K, C] --> |  + SiLU                                                       |
 conv_cache [S, H, W] ->|  + split columns into Q / K / V                               |
 cu_seqlens [N+1] ----> |  + in-place cache update: read prefix -> write last hist rows |
 read/write indices --->|  + optional gate: g = -exp(a_log) * softplus(a + dt_bias)     |
 a, b [T, HV] --------> |                    beta = sigmoid(b)                           |
 a_log, dt_bias [HV] -> +---------------------------------------------------------------+
                          |              |              |              |            |
                       q_out          k_out          v_out      g_out / beta_out  conv_cache_out
```

### Multi-core partitioning (no cross-core reduction)

The convolution for one channel depends only on that channel, so **columns are partitioned across
AIV cores** instead of rows/tokens. Each core owns a contiguous, 32-byte aligned column window
(BF16/FP16: 16 elements, FP32: 8 elements per block) for all rows it processes. There is no
inter-core synchronization and no reduction:

- **Core count adapts to workload.** For small token counts (`T <= 64`, decode and MTP) `blockDim`
  is capped at `min(aivCoreNum, 16)`: the measured fixed launch cost of 48 cores is about 9.7 us
  versus about 4.0 us for 16 cores, and small batches cannot amortize 48 cores anyway. For larger
  `T` (prefill and variable-length batches) all available AIV cores are used (48 on Atlas 800T A3).
- **Stripe width is capped at 256 columns** so that a per-core weight/activation stripe always fits
  the UB budget even for very wide shapes (for example `conv_dim = 8192`); the tiling stage also
  rejects configurations where even a single token tile would not fit in UB instead of overflowing.
- **64-column vector chunks.** Within a core, vector math runs on 64-column chunks; each stripe
  covers one or more chunks. `conv_weight` is loaded into UB once and reused across tokens with
  repeat-stride row batching (`Mul` / `MulAddDst` with `src1RepStride = 0`).

### Token tiling and pipelining

- Sequences are processed one at a time in prefix order. Each sequence is split into token tiles
  whose height is chosen from a UB budget that keeps usage under 192 KB per core.
- A tile moves `TT + hist` rows of `qkv` GM -> UB once, casts to FP32, applies the `K`-tap
  convolution, SiLU, output cast and store.
- **Single-tile decode path.** When `L + hist` fits in one tile, the whole sequence stays in UB:
  one GM read, one write, and cache rows are written directly from the same UB rows — no extra GM
  reload and no UB staging copy. Output columns are written straight to `q_out` / `k_out` / `v_out`
  slices according to the Q/K/V boundaries.
- **Multi-tile prefill path.** Tiles are double-buffered at the event level (`MTE2` / `V` / `MTE3`)
  for overlap; before writing the cache for a multi-tile sequence, the last `hist` source rows are
  copied into a dedicated UB staging buffer so that in-place `read == write` shifting is safe.
- Only the cache columns owned by each core's stripe are written, so cores never race on the same
  cache element.

### Gate path

- Gate work is partitioned by token; each core handles its `[t0, t1)` rows for all `HV` heads.
- Head vectors are padded to `HG = align_up(HV, 16)` rows, and `dt_bias` / `-exp(a_log)` are tiled
  into UB with vector `Adds` instructions rather than scalar UB loops.
- `softplus(x) = max(x, 0) + log1p(exp(-|x|))`, with a compensated `log1p`:
  `log1p(u) = ln(1 + u) + r / (1 + u)`, where `r = u - (fl(1 + u) - 1)` — this preserves accuracy
  on the negative tail (for example `a = -20`, `dt_bias = 0`, `a_log = 20` gives `g_out ≈ -1` in
  BF16/FP16/FP32 instead of collapsing to zero).
- `beta_out` uses a `Div`-based sigmoid for FP32 accuracy before the final cast.

### Numerics

- All arithmetic (convolution accumulation, SiLU, gate, beta) is done in FP32; inputs are cast up on
  load and outputs are rounded with `CAST_RINT` for BF16/FP16.
- `conv_cache_out` is moved and zero-filled in its native dtype without arithmetic, so it is
  bit-exact against the reference for BF16/FP16/FP32.
- FP16 and FP32 follow the same template path with their natural vector widths (16 / 8 elements per
  32-byte block). `a_log` and `dt_bias` are always FP32; indices INT32; `initial_state` BOOL.

### Memory footprint

- `GetWorkspaceSize` returns **0 bytes**; there is no workspace tensor and no HBM intermediate the
  size of `qkv` or the cache.
- The only transient storage is AIV UB (<= 192 KB per core): loaded stripes, FP32 accumulators,
  gate buffers, and a small staging area for the cache rows of multi-tile sequences.

---

## Verification

Environment: Ascend Atlas 800T A3 (`Ascend910_9382`, CANN 9.2.2, PyTorch 2.10.0,
torch_npu 2.10.0, Python 3.12.16). Performance was measured on a single exclusive card
(`ASCEND_RT_VISIBLE_DEVICES=0`).

### Accuracy — 66/66 cases pass

- 66 task cases: 16 fixed cases + 38 random cases + 12 dtype/attribute combinations, covering
  BF16 / FP16 / FP32, `kernel_size` 1..8, cache offsets and strides, variable-length batches,
  MTP widths, `compute_gate=false`, negative slots and empty inputs.
- Every output is compared against the CPU **float64** reference (`golden.py:calc_reference_float64`)
  using the per-output thresholds from the task specification; `conv_cache_out` is compared on all
  elements, with BF16 required to be bit-exact.
- Extra unit tests (all pass): `compute_gate=false`, empty inputs (`T=0`, `N=0`), and sentinel
  protection (unwritten slots, out-of-window columns and extra rows must be bit-unchanged).

### Performance — 16/16 cases pass

Method: `torch_npu.profiler` (Text export), device-task `Duration` from `kernel_details.csv`,
20 warm-up iterations and 100 measured iterations per case, after the operator was profiled on the
final reviewed code. Baseline values are the task-spec §3.3 Atlas 800T A3 baseline for the
`vllm-ascend` standard front-end path; `vllm-ascend` was not deployed in the measurement
environment, so task-spec baseline numbers are used and this is declared in the reports.

**By tier**

| Tier | Cases | Per-case minimum | Average speedup | Required |
|---|---:|---:|---:|---|
| Core / latency (Decode, MTP) | 6 | 23.70x | **34.20x** | min >= 18.0x, avg >= 22.0x |
| High-throughput (Prefill, varlen, wide, offset, FP16) | 10 | 5.40x | **10.68x** | min >= 4.0x, avg >= 6.5x |

**Per case** (avg kernel time in microseconds; speedup vs baseline)

| Case | Shape highlights | Avg kernel time (us) | Speedup |
|---|---|---:|---:|
| `dec_b1_d4096` | decode, batch 1, C=4096 | 5.64 | 46.21x |
| `dec_b4_d4096` | decode, batch 4 | 7.63 | 40.09x |
| `dec_b8_d4096` | decode, batch 8 | 10.99 | 32.44x |
| `dec_b16_d4096` | decode, batch 16 | 16.82 | 26.13x |
| `mtp_b4_w4_d4096` | MTP width 4, batch 4 | 9.45 | 36.64x |
| `mtp_b16_w4_d4096` | MTP width 4, batch 16 | 20.33 | 23.70x |
| `prefill_b1_t256` | prefill, 256 tokens | 32.62 | 11.59x |
| `prefill_b1_t1024` | prefill, 1024 tokens | 61.30 | 7.45x |
| `prefill_b1_t1024_cont` | prefill, contiguous layout | 61.86 | 7.40x |
| `prefill_b1_t2048` | prefill, 2048 tokens | 100.19 | 6.19x |
| `prefill_b1_t4096` | prefill, 4096 tokens | 178.89 | 5.40x |
| `varlen_b4_mixed` | 4 variable-length sequences | 80.71 | 16.50x |
| `varlen_b8_t2048` | 8 variable-length sequences | 101.34 | 25.63x |
| `tp1_d8192_t1024` | single-card full width, conv_dim=8192 | 74.28 | 10.06x |
| `stride_offset_t1024` | non-zero cache stride / column offset | 61.76 | 7.81x |
| `fp16_b1_t1024` | FP16 prefill | 52.40 | 8.73x |

### Memory — pass

- `GetWorkspaceSize` = 0 bytes.
- No HBM intermediate buffers; kernel uses only AIV UB (<= 192 KB per core).
- Measured input/output byte accounting and code audit are recorded in the acceptance memory report.

---

## Repository layout

```text
.
├── README.md                              # this file
└── xllm_ops/
    └── fused_gdn_conv_qkv_gate/
        ├── CMakeLists.txt                 # delegates to op_host / op_kernel
        ├── op_host/
        │   ├── CMakeLists.txt             # op registration, ACLNN codegen, compiler flags
        │   ├── fused_gdn_conv_qkv_gate_def.cpp        # OpDef: 11 in / 6 out / 4 attrs, dtype combos
        │   ├── fused_gdn_conv_qkv_gate_infershape.cpp # InferShape / InferDataType
        │   ├── fused_gdn_conv_qkv_gate_tiling.h       # TilingData struct
        │   └── fused_gdn_conv_qkv_gate_tiling.cpp     # validation, core/column split, UB planning
        ├── op_kernel/
        │   ├── fused_gdn_conv_qkv_gate.cpp            # Ascend C kernel (templated on dtype)
        │   └── fused_gdn_conv_qkv_gate_tiling_data.h  # kernel-side TilingData layout
        ├── docs/design.md                 # full design doc (semantics, interface, tiling, safety)
        ├── tests/                         # ACLNN runner, accuracy/perf/memory test scripts, cases
        ├── example/example_call.py        # minimal Python ctypes call example
        └── README.md                      # operator build / install / test commands
```

The operator directory mirrors the layout expected by the upstream `xllm-ops` repository and can be
dropped into `xllm_ops/` directly, which is what [PR #167](https://github.com/xLLM-AI/xllm-ops/pull/167)
does (23 files, all under `xllm_ops/fused_gdn_conv_qkv_gate/`).

---

## Build and run

### Build the operator inside xllm-ops

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

cd <xllm-ops-checkout>
bash build.sh -n fused_gdn_conv_qkv_gate -c ascend910_93 \
    --build-dir=<build_dir> --no-build-transformer --no-build-flash
```

The build installs the custom vendor package under
`$ASCEND_HOME_PATH/opp/vendors/custom_xllm_math/` and writes `opp/vendors/config.ini`.

Incremental rebuild: if `op_kernel/*.cpp` changes while reusing a build directory, delete
`<build_dir>/binary/ascend910_93/gen/*.done` and
`<build_dir>/binary/ascend910_93/bin/fused_gdn_conv_qkv_gate/*.o` to force kernel recompilation.

### Compile the standalone ACLNN test runner

```bash
cd xllm_ops/fused_gdn_conv_qkv_gate
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH=$ASCEND_HOME_PATH/opp/vendors/custom_xllm_math/op_api/lib:$LD_LIBRARY_PATH
export ASCEND_RT_VISIBLE_DEVICES=0

g++ -std=c++17 -O2 tests/gdn_runner.cpp \
    -I$ASCEND_HOME_PATH/include \
    -I$ASCEND_HOME_PATH/opp/vendors/custom_xllm_math/op_api/include \
    -I$ASCEND_HOME_PATH/opp/vendors/custom_xllm_math/op_api/include/aclnnop \
    -L$ASCEND_HOME_PATH/aarch64-linux/lib64 \
    -L$ASCEND_HOME_PATH/opp/vendors/custom_xllm_math/op_api/lib \
    -lascendcl -lacl_op_compiler -lnnopbase -lcust_opapi -o tests/gdn_runner
```

### Accuracy and extra tests

```bash
# Generate 66 cases (inputs + manifest) into tests/generated_data/v1
python tests/generate_data.py --suite all

# Run all 66 accuracy cases against golden.py (float64 reference)
python tests/run_all.py --all --manifest tests/generated_data/v1/manifest.json

# Extra unit tests: compute_gate=false, empty inputs, sentinel protection
python tests/extra_tests.py
```

`run_one.py` writes a descriptor for `gdn_runner`, executes the operator through ACLNN, and
`check_case.py` validates all outputs with the per-output thresholds (including the full
`conv_cache_out`). The 66 input bins and 396 golden bins (~485 MB combined) are archived with Git
LFS in the [GitCode repository](https://gitcode.com/2301_79717163/FusedGdnConvQkvGate) under
`tests/inputs/` and `tests/golden/`, so they can also be fetched directly instead of regenerating.

### Performance and memory

```bash
python tests/perf_bench.py --all-perf --warmup 20 --iters 100 \
    --prof-root profiler_final --out perf_final.json
```

`perf_bench.py` runs the Python ctypes wrapper under `torch_npu.profiler`, exports the profiler
text output, and averages device-task duration over 100 measured kernel launches after 20 warm-up
launches. Memory (`GetWorkspaceSize`) is queried through the same binding.

---

## Links

- Upstream PR: https://github.com/xLLM-AI/xllm-ops/pull/167
- Full self-test package, LFS inputs/goldens, profiler traces and acceptance reports:
  https://gitcode.com/2301_79717163/FusedGdnConvQkvGate
- Operator README: [xllm_ops/fused_gdn_conv_qkv_gate/README.md](xllm_ops/fused_gdn_conv_qkv_gate/README.md)
- Design document: [xllm_ops/fused_gdn_conv_qkv_gate/docs/design.md](xllm_ops/fused_gdn_conv_qkv_gate/docs/design.md)
