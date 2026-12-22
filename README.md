# FusedGdnConvQkvGate

A single Ascend C ACLNN operator that fuses the **Gated DeltaNet (GDN) linear-attention front-end** —
causal depthwise convolution + SiLU + Q/K/V split + in-place cache update + gate/beta computation —
into one kernel on **Ascend Atlas 800T A3 (Ascend910_93)**.

> Upstream contribution: [xLLM-AI/xllm-ops PR #167](https://github.com/xLLM-AI/xllm-ops/pull/167)
> (open). Full self-test package with archived inputs/goldens (Git LFS) and acceptance reports:
> [GitCode repository](https://gitcode.com/2301_79717163/FusedGdnConvQkvGate).

## Why this operator

In Gated DeltaNet (GDN) inference, every token sequence goes through a chain of small memory-bound
ops before attention: a causal depthwise 1-D conv over the packed QKV projection, SiLU, a column split
into Q/K/V, a rolling convolution-state cache update, and per-head gate/beta computation from
`a`, `b`, `a_log`, `dt_bias`. Executed separately, these ops launch many kernels, re-read `qkv` from
HBM several times, and expose cache copy overhead — especially painful for low-latency decode/MTP.

`FusedGdnConvQkvGate` computes all of it in **one kernel launch**, reading `qkv` once and writing the
final outputs directly, with **zero workspace** and no extra HBM intermediates.

## Highlights

- **One kernel, 6 outputs**: `q_out`, `k_out`, `v_out`, `g_out`, `beta_out`, and in-place
  `conv_cache_out` (aliases `conv_cache`).
- **Column-parallel convolution, zero cross-core reduction**: the convolution is independent per
  channel, so columns are split across AIV cores in 32-byte aligned blocks.
- **Latency/throughput adaptive tiling**: small-token cases (`T <= 64`, decode/MTP) launch at most
  16 cores to cut core-start overhead; prefill/varlen cases use all 48 AIV cores with token tiling.
- **UB-only, zero workspace**: `GetWorkspaceSize = 0`; all intermediate data stays in AIV UB
  (<= 192 KB per core). Weights are loaded once per stripe and reused in FP32.
- **In-place cache update safety**: prefix rows are read before write-back; multi-tile sequences
  stage the last `hist` rows in UB before writing so `read == write` never clobbers a live prefix.
  Only the target slot / column window / row window is touched.
- **Numerically careful gate path**: `softplus` uses the stable
  `max(x, 0) + log1p(exp(-x))` form with a compensated `log1p` for the negative tail, so
  `g_out = -exp(a_log) * softplus(a + dt_bias)` stays accurate in BF16/FP16/FP32.
- **dtype coverage**: BF16 / FP16 / FP32 (all six outputs follow `qkv` dtype; `conv_cache_out` is
  bit-exact because it is moved, not recomputed).

## How it works

```text
                  +--------------------------------------------------------------+
 qkv [T, C] --->  |  per-sequence causal depthwise conv (K taps, FP32 accum)     |
 conv_weight[K,C] |  + SiLU  --> split into Q / K / V (key_dim, key_dim, value_dim)|
 conv_cache[S,H,W]|  + in-place cache update (read prefix -> write last hist rows)|
 cu_seqlens[N+1]  |  + optional gate: g = -exp(a_log) * softplus(a + dt_bias)     |
 a, b [T, HV] --> |                    beta = sigmoid(b)                          |
 a_log, dt_bias   +--------------------------------------------------------------+
                    |             |             |             |             |
                 q_out         k_out         v_out         g_out / beta_out   conv_cache_out
```

**Tiling.** Convolution channels are partitioned across `blockDim` AIV cores with 32-byte aligned
column blocks and no inter-core synchronization; each core handles the same column window for all
rows of a sequence. Token work for the gate path is partitioned by token, vectorized over padded
head groups (`align_up(HV, 16)`). Token tiles are sized from a UB budget so that every tile fits
192 KB; tiling rejects configurations where even one token cannot fit.

**Memory traffic.** Each stripe of `qkv` is moved GM -> UB once per token tile; conv weights stay
resident in UB across the sequence loop; outputs are written straight from UB to GM. For single-tile
decode sequences, the cache rows are written from the same UB tile used for the convolution — no
second GM read.

More details, including the full input contract, ACLNN interface, tiling fields and numerical
semantics, are in [docs/design.md](xllm_ops/fused_gdn_conv_qkv_gate/docs/design.md).

## Results

Environment: Ascend Atlas 800T A3 (Ascend910_9382), CANN 9.2.2, PyTorch 2.10.0, torch_npu 2.10.0,
Python 3.12, single card exclusive (`ASCEND_RT_VISIBLE_DEVICES=0`).

### Accuracy — 66/66 pass

All taskbook cases (16 fixed + 38 random + 12 dtype/attribute combinations) pass against the
`golden.py` float64 reference under the taskbook thresholds; BF16 `conv_cache_out` matches
bit-exactly. Extra tests all pass: `compute_gate=false`, empty inputs (`T=0` / `N=0`), and sentinel
protection (unwritten slots, out-of-window columns and extra rows are bit-unchanged).

### Performance — 16/16 pass

Measured with `torch_npu.profiler` (Text export, `kernel_details.csv` device task `Duration`),
20 warm-up + 100 measured iterations. Speedup is against the taskbook Atlas 800T A3 baseline
(`vllm-ascend` standard front-end path); `vllm-ascend` was not deployed in the measurement
environment, so taskbook §3.3 baseline values are used and this is declared in the test reports.

| Case | Avg kernel time (us) | Speedup | Tier |
|---|---:|---:|---|
| `dec_b1_d4096` | 5.64 | 46.21x | core |
| `dec_b4_d4096` | 7.63 | 40.09x | core |
| `dec_b8_d4096` | 10.99 | 32.44x | core |
| `dec_b16_d4096` | 16.82 | 26.13x | core |
| `mtp_b4_w4_d4096` | 9.45 | 36.64x | core |
| `mtp_b16_w4_d4096` | 20.33 | 23.70x | core |
| `prefill_b1_t256` | 32.62 | 11.59x | high-throughput |
| `prefill_b1_t1024` | 61.30 | 7.45x | high-throughput |
| `prefill_b1_t1024_cont` | 61.86 | 7.40x | high-throughput |
| `prefill_b1_t2048` | 100.19 | 6.19x | high-throughput |
| `prefill_b1_t4096` | 178.89 | 5.40x | high-throughput |
| `varlen_b4_mixed` | 80.71 | 16.50x | high-throughput |
| `varlen_b8_t2048` | 101.34 | 25.63x | high-throughput |
| `tp1_d8192_t1024` | 74.28 | 10.06x | high-throughput |
| `stride_offset_t1024` | 61.76 | 7.81x | high-throughput |
| `fp16_b1_t1024` | 52.40 | 8.73x | high-throughput |

| Tier | Per-case minimum | Average | Required |
|---|---:|---:|---|
| Core / latency (Decode, MTP) | 23.70x | **34.20x** | min >= 18.0x, avg >= 22.0x |
| High-throughput (Prefill, varlen, wide, offset, FP16) | 5.40x | **10.68x** | min >= 4.0x, avg >= 6.5x |

### Memory

`GetWorkspaceSize` returns 0 bytes; there are no intermediate HBM buffers. The kernel only uses
AIV UB (<= 192 KB per core).

## Repository layout

```text
xllm_ops/fused_gdn_conv_qkv_gate/
├── op_host/                    # OpDef, InferShape, tiling (validation + UB planning)
├── op_kernel/                  # Ascend C kernel (conv + gate + cache write-back)
├── docs/design.md              # Semantics, interface, tiling, in-place safety, validation
├── tests/                      # ACLNN runner, accuracy/perf/memory scripts, case definitions
├── example/example_call.py     # Minimal ctypes call example
├── README.md                   # Build / install / test commands for the operator
├── CMakeLists.txt
```

The directory mirrors the layout of the upstream `xllm-ops` repository so it can be dropped into
`xllm_ops/` directly.

## Build & verify

Inside a CANN 9.2.2 environment with an xllm-ops checkout:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# Build and install the custom operator package into $ASCEND_HOME_PATH/opp/vendors/custom_xllm_math
bash build.sh -n fused_gdn_conv_qkv_gate -c ascend910_93 \
    --build-dir=<build_dir> --no-build-transformer --no-build-flash

cd xllm_ops/fused_gdn_conv_qkv_gate
export LD_LIBRARY_PATH=$ASCEND_HOME_PATH/opp/vendors/custom_xllm_math/op_api/lib:$LD_LIBRARY_PATH
export ASCEND_RT_VISIBLE_DEVICES=0

# Compile the standalone ACLNN test runner
g++ -std=c++17 -O2 tests/gdn_runner.cpp \
    -I$ASCEND_HOME_PATH/include \
    -I$ASCEND_HOME_PATH/opp/vendors/custom_xllm_math/op_api/include \
    -I$ASCEND_HOME_PATH/opp/vendors/custom_xllm_math/op_api/include/aclnnop \
    -L$ASCEND_HOME_PATH/aarch64-linux/lib64 \
    -L$ASCEND_HOME_PATH/opp/vendors/custom_xllm_math/op_api/lib \
    -lascendcl -lacl_op_compiler -lnnopbase -lcust_opapi -o tests/gdn_runner

# Generate 66 cases and run accuracy + extra tests
python tests/generate_data.py --suite all
python tests/run_all.py --all --manifest tests/generated_data/v1/manifest.json
python tests/extra_tests.py

# Performance profiling
python tests/perf_bench.py --cases dec_b1_d4096 --warmup 20 --iters 100
```

The 66-case input/golden binaries (about 485 MB) are archived with Git LFS in the
[GitCode repository](https://gitcode.com/2301_79717163/FusedGdnConvQkvGate) under `tests/inputs/`
and `tests/golden/`; they can also be regenerated locally with `tests/generate_data.py --suite all`.

## Links

- Upstream PR: https://github.com/xLLM-AI/xllm-ops/pull/167
- Full self-test package and reports: https://gitcode.com/2301_79717163/FusedGdnConvQkvGate
  - `tests/readme.md`, `tests/facts.json`, `task_submission/` (accuracy/perf/memory reports)
- Design document: [xllm_ops/fused_gdn_conv_qkv_gate/docs/design.md](xllm_ops/fused_gdn_conv_qkv_gate/docs/design.md)
- Operator README: [xllm_ops/fused_gdn_conv_qkv_gate/README.md](xllm_ops/fused_gdn_conv_qkv_gate/README.md)
