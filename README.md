# NInfer Volta (sm_70): Qwen4-35B-A3B BF16 engram build

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
![Target: Tesla V100 32GB (sm_70)](https://img.shields.io/badge/target-Tesla%20V100%2032GB%20%28sm_70%29-4b6cb7)

Native C++/CUDA LLM inference for **NVIDIA Tesla V100 32 GB (`sm_70`)**, forked from upstream [NInfer](https://github.com/Neroued/ninfer) through [drcain1/ninfer-volta](https://github.com/drcain1/ninfer-volta).

The `volta-bf16` branch is the production deployment build: **Qwen4-35B-A3B** with the lossless **BF16 engram (PLE) table served from SSD**, 600K context, 4 lanes, DFlash2 `K=7`, served over an OpenAI-compatible HTTP endpoint.

## Table of contents

- [Fork overview](#fork-overview)
- [Supported models and deployments](#supported-models-and-deployments)
- [Get weights](#get-weights)
- [Deployment configuration](#deployment-configuration)
- [Build](#build)
- [Run](#run)
- [Measured performance](#measured-performance)
  - [Benchmarks (2026-12-17 evening, tier-1 build)](#benchmarks-2026-12-17-evening-tier-1-build)
  - [Real-world live workload (dashboard snapshot)](#real-world-live-workload-dashboard-snapshot)
- [Evaluation](#evaluation)
- [2026-12-17 optimization shift](#2026-12-17-optimization-shift)
- [Profiling notes](#profiling-notes)
- [Rejected candidates](#rejected-candidates)
- [Caveats](#caveats)
- [Inherited foundation](#inherited-foundation)
- [Documentation](#documentation)
- [Credits and license](#credits-and-license)

## Fork overview

| | |
| --- | --- |
| Upstream | [Neroued/ninfer](https://github.com/Neroued/ninfer) |
| Volta port | [drcain1/ninfer-volta](https://github.com/drcain1/ninfer-volta), branch `volta`; merged here through `b5b28e71` (Astra 6.3 kernels, tag `v100-qwen4-20261213`) at merge commit `bd1b20ee` |
| This branch | `volta-bf16`: the `pr-1` line (external BF16 engram rows on the host) + the `b5b28e71` merge + `7e2f3de5` (serve the BF16 PLE table from disk) + the 2026-12-17 optimization stack (`47c2da38`, `50f66d8e`, `0908382e`, `7ab37ddb`, `cabfdac4`, `b15ff079`) + six tier-1 upstream cherry-picks (`b9697594`, `7323b016`, `30737942`, `bbb8faa3`, `b9f8ba73`, `8cb2770b`) |

`origin/volta` has moved past the merge point (Tier B prefill, RHT+INT4 KV cache, GDN recurrence work; tip `9ef68b87`). Six tier-1 correctness/robustness fixes from it are cherry-picked into `volta-bf16` (see the [2026-12-17 optimization shift](#2026-12-17-optimization-shift)); the rest of the post-`b5b28e71` work is not merged.

## Supported models and deployments

This branch deploys one model on one Tesla V100 32 GB: **Qwen4-35B-A3B** with the BF16 engram, 600K context, 4 lanes, DFlash2 `K=7` (the [deployment configuration](#deployment-configuration) below). The same Volta-ported engine also runs the other single-card models: Qwen3.5/3.8 27B (GDN + NVFP4) at 232K context and Inkling-2-Mini (looped MoE + vision + DSpark `K=7`) at 320K (see [Inherited foundation](#inherited-foundation)). Committed config examples live in [examples/configs/](examples/configs/).

## Get weights

Both files below are Apache-2.0 and live on Hugging Face. Downloads go through the [Hugging Face CLI](https://huggingface.co/docs/huggingface-cli/index) (`pip install huggingface_hub[cli]`, then `hf download`).

### Main model (NVFP4, DFlash2 drafter included)

| | |
| --- | --- |
| Repo | [neroued/Qwen4-35B-A3B-NInfer](https://huggingface.co/neroued/Qwen4-35B-A3B-NInfer) |
| File | [`qwen4_35b_a3b.ninfer`](https://huggingface.co/neroued/Qwen4-35B-A3B-NInfer/blob/main/qwen4_35b_a3b.ninfer) (34,205,684,228 bytes; NVFP4 experts/dense, DFlash2 drafter included) |

```bash
hf download neroued/Qwen4-35B-A3B-NInfer qwen4_35b_a3b.ninfer
```

Provenance: neroued's offline NVFP4 conversion of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) with the DFlash2 drafter from `RadixArk/Qwen4-35B-A3B-Dflash2`. This is **not** the NVIDIA `nvidia/Qwen4-35B-A3B-NVFP4` repo.

### BF16 engram (PLE) table

| | |
| --- | --- |
| Repo | [WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all) |
| File | [`Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer`](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all/blob/main/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer) (40,960,921,600 bytes) |

```bash
hf download WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer
```

The repo was renamed from `WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3` to `...-NInfer-all`; the old URL redirects to the same repo. The repo also carries IQ4_NL and Q8_0 table variants.

Wiring it up in the config: the standalone BF16 table plugs in with `ngram_table = <path>` and `ple_placement = "disk"` (or `"host"`). Omitting `ngram_table` falls back to the NF4 table embedded in the main model file.

### Related repos

- Base model for attribution: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)
- Comparison project: [ddominet/volta-revival-35B](https://github.com/ddominet/volta-revival-35B) (Apache-2.0); see the [volta-revival-35B comparison](#volta-revival-35b-comparison)

## Deployment configuration

**Qwen4-35B-A3B** (40 layers, 256 routed NVFP4 experts top-8 + FP8 shared expert, 10 QSA 1M-context sparse-GQA layers, 30 GDN linear-attention layers, `hc::mix` Hyper-Connections, vision encoder, 5-layer SWA DFlash2 `K=7` drafter) served from `qwen4-v100-bf16.toml`:

| Setting | Value |
| --- | --- |
| Model | `<MODEL_DIR>/qwen4_35b_a3b.ninfer` (upstream v3 artifact, no repacking) |
| PLE table | `<MODEL_DIR>/engram/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer` (40.96 GB lossless BF16 n-gram table; `ple_placement = "disk"`, io_uring direct reads off the model SSD) |
| Context | `max_context = 600000`, `context_capacity = "auto"` |
| Lanes | `max_concurrency = 4` |
| KV / state | `kv_dtype = "fp8"`, `linear_state_dtype = "fp32"` |
| Prefill | `prefill_chunk = 4096` |
| Speculative | DFlash2 adaptive, `draft_tokens = 7`, `proposal_head = "full"`, no `lookup_ngram` |
| Host context cache | `host_capacity = "32GiB"` pinned |
| Vision | on, `memory_budget = "1GiB"` |
| Server | `<HOST>:<PORT>`, `max_tokens = 32768` |

Boot: startup calibration varies with page-cache state (15 s budget; the tier-1 build reached `engine ready` in 11.7 s warm, 26 calibration anchors; cold boots with a full engram read run up to ~4.5 min). The serve log appends across restarts; health is `GET /health` on the serving port. There is no supervisor: if the engine dies, nothing restarts it.

## Build

Pinned toolchain (verified against the deployment build's `CMakeCache.txt`):

- **nvcc**: `$CUDA_HOME/bin/nvcc` (CUDA 12.8.93; CUDA 13 drops `sm_70`)
- **host compiler**: `g++-14` (14.3.0)
- **target**: `NINFER_TARGET=v100`, `Release`

```bash
cd ninfer-volta-bf16
cmake --preset v100-release \
  -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc \
  -DCMAKE_CXX_COMPILER=g++-14 \
  -DNINFER_ENABLE_DISTRIBUTED=OFF
ninja -C build/v100-release -j1
```

Use `-j1` (or very low parallelism): the SM70 CUDA template units are heavy and `libninfer_ops.so` lands at ~2.4 GB; the fork's own CI serializes large SM70 attention objects and adds swap for the same reason.

**Build layout, learned on 2026-12-17**: the QSA/attention/ops kernels live in `build/v100-release/lib/libninfer_ops.so` (relinked independently of the apps), while the engine/serve code is inside `apps/ninfer-serve` itself. An ops-only change relinks the `.so` and the next engine restart picks it up; the app binary's mtime does not move. Check `libninfer_ops.so`'s mtime, not the app's, when verifying what is deployed.

System requirements: unlimited `memlock` (a PAM limits file such as `/etc/security/limits.d/90-ninfer-memlock.conf` for login and `sudo` sessions; the boot-time launcher raises it), `io_uring` enabled (`kernel.io_uring_disabled=0`), `libcurl`, `liburing`, `hwloc`, `libjpeg`, FFmpeg.

## Run

On the deployment host a launcher script wraps the manual run: it stops any running stack, drains the GPU under 2 GiB (it fails rather than launching onto a full card), sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`, appends to the serve log, checks for early death at 15 s, and polls `/health` for up to 6 min.

Hand-run:

```bash
cd ninfer-volta-bf16
ulimit -l unlimited
CUDA_DEVICE_ORDER=PCI_BUS_ID ./build/v100-release/apps/ninfer-serve --config qwen4-v100-bf16.toml
```

The config file is the deployment TOML described above. A committed V100 example is [examples/configs/v100-qwen4-35b-a3b.toml](examples/configs/v100-qwen4-35b-a3b.toml); this deployment raises `max_context` to 600000, pins a 32 GiB `host_capacity`, and adds `ngram_table` with `ple_placement = "disk"` for the BF16 engram.

The log is append-only across restarts; slice it by `wc -l` before a launch.

`CUDA_DEVICE_ORDER=PCI_BUS_ID` matters on any multi-GPU host: without it CUDA may sort a non-Volta card ahead of the V100, device 0 lands on the wrong card, the planner falls back to HostExperts, and the engine dies ~600 ms in with `routed_swiglu CPU: unsupported profile`. Hand-run CLI tools from the build tree need the same variable.

## Measured performance

### Benchmarks (2026-12-17 evening, tier-1 build)

Single Tesla V100 PCIe 32 GB, memory clock 1053 MHz (over the stock 877.5 MHz), production config above, greedy. Decode rows measured 20:01–20:06 EST on the tier-1 build (engine restarted 19:57); cold prefill probe re-run in the same suite.

| Benchmark | Result | Notes |
| --- | --- | --- |
| Cold prefill probe | **4,805.3 tok/s** | 15,662-token digest prompt, 0% cache, 3.278 s; +0.6% over the pre-tier-1 4,775.2 |
| 4-lane digest decode | **777.2 tok/s** aggregate | batch 4.00, step 36.4 ms, draft acceptance 87.0%; +6.6% over the 729.0 baseline; ~2.6–2.9× the original live C=4 baseline band (272–304 tok/s) |
| 4-lane prose decode | **334.0 / 321.8 / 324.8 / 312.2 tok/s** per lane | step 23.3–25.1 ms, acceptance 32.3–34.3%; window average +1.4%, flat vs baseline; ~1.1–1.25× the original live baseline band |
| 4×30K cached decode | **682.6 tok/s** per-lane aggregate | 167.7 / 164.4 / 171.2 / 179.3 tok/s per lane; +12.7% over the 605.6 baseline. Methodology caveat: the run lasted 3.2 s, shorter than the 5 s window grid, so window aggregates are not comparable; the per-lane sum is the comparable number |
| 4×30K cold prefill | **4.09–4.92k tok/s** window aggregate | per-request 3.40–3.99k tok/s, TTFT 24.9–27.6 s |
| Live batch-2 prose round | **17.1 → 16.1 ms** | ~5.7% per round, GDN fold A/B on the live server (overnight) |

The cold prefill probe progressed through the day: **4,458.7 tok/s** (overnight baseline, 04:55) → **4,475.6 tok/s** (MoE role-split + PLE read-ahead, `0908382e`) → **4,669.8 tok/s** (QSA fallback capacity + prefetch pipeline, `7ab37ddb`/`cabfdac4`) → **4,775.2 tok/s** (HC prefill v2, `b15ff079`) → **4,805.3 tok/s** (tier-1 cherry-picks, `8cb2770b`). The ~7k tok/s cold prefill target is not reached yet.

### Real-world live workload (dashboard snapshot)

Live serving telemetry from the dashboard, a session of 152 finished requests with a max of 4 concurrent lanes, captured 2026-12-17 22:44 on the dashboard clock. This is real traffic, complementary to the synthetic benchmark tables above.

| Metric | Result | Notes |
| --- | --- | --- |
| Prefill rate | **1,568.6 tok/s** last | median 1,582.5 (22:23:41), best **4,491.1** (22:04:29) |
| Single-stream decode | **125.0 tok/s** last | mean 159.1 (22:13:43), best **327.4** (22:23:13) |
| Parallel decode | **257.6 tok/s** last | mean 236.7, best 320.8; lanes now 0, max lanes this run 4 |
| DFlash2 acceptance | **43.3%** | draft acceptance across the session |
| Host context cache | **38.3%** | share of cached context reused |
| Finished requests | **152** | session snapshot |

For RTX 5090 serving numbers on the same model artifact, see [docs/performance/qwen4-35b-a3b.md](docs/performance/qwen4-35b-a3b.md); that is different hardware and a different engine revision, not comparable to the V100 tables above.

## Evaluation

- **Artifact identity and accuracy**: [model-cards/Qwen4-35B-A3B-NInfer/README.md](model-cards/Qwen4-35B-A3B-NInfer/README.md) carries the artifact manifest, SHA256SUMS and EvalScope accuracy runs (`evaluation.json` in the same directory).
- **Op-level correctness**: FP64-reference op suites green across the port (counts in [Inherited foundation](#inherited-foundation)); the post-cherry-pick regression suite found no regressions ([2026-12-17 optimization shift](#2026-12-17-optimization-shift)).
- **Offline perplexity**: [docs/perplexity.md](docs/perplexity.md) (`ninfer-perplexity`, fixed corpus or custom text).
- **Open item**: the QSA decode union output differs by 1–2 bf16 ulp (selection ids/counts exact); the offline PPL spot check is pending, deferred while the live engine stays up (see [Caveats](#caveats)).

## 2026-12-17 optimization shift

Eleven patches in six commits, plus six tier-1 upstream cherry-picks, all committed to `volta-bf16` and deployed: the live engine runs the tier-1 build, restarted 19:57.

### `47c2da38`: overnight batch (GDN fold, QSA decode union, SWA split, calibration, KV bounds)

**1. GDN input-projection batch fold + pair-fold** (`src/ops/linear_attention/gated_delta_net/input_conv/v100/qpn_conv_control.cu`)

Folds batch rows into the token dimension so the FP8 weight codeset is read once per tile. Gate: `Tokens * BatchRows <= 8` uses the full fold; batch=4 tokens 3–4 use the pair-fold (2 batch rows per CTA, `grid.y=2`); tokens 5–8 stay on the legacy kernel. `NINFER_GDN_FOLD=0` reverts to legacy, `NINFER_GDN_FOLD=pair` selects the pair arm for A/B.

- Bit-exact against legacy (18/18 plus pair checks). Fold kernels REG 62–90, STACK 0, LOCAL 0; pair fold<4,2> REG 87; 5 CTA/SM occupancy preserved.
- Update t=1 b=4: 130 → 47 µs (**2.6×**). Record t=2 b=4: 127–133 → 48 µs (**2.6–2.7×**). Record t=4 b=2: 81–82 → 47 µs (**1.7×**). Record t=4 b=4: 130 → 74.75 µs (**1.74×**). Record t=3 b=4: 127–131 → 87 µs (**1.47×**).
- Ungated fold at tokens=8 batch=4 was 10.7% slower than legacy (158.8 µs); the gate keeps legacy there (~138–143 µs).
- Live A/B, batch-2 prose: step 17.1 → 16.1 ms.

**2. SWA causal split (drafter)** (`src/ops/softmax_attention/sliding_window/plan.cpp`)

Split rule `batch == 1: tokens == 1 ? 64 : 32`. Flat 64 at tokens >= 4 regressed, so only the tokens==1 case uses 64.

- Bit-identical everywhere else; 9/9 V100-native oracle cases.
- tokens=1 batch=1: cold 32.77 → 27.12–27.63 µs (**+19–21%**), warm 26.62 → 23.55–23.60 µs (**+13%**).

**3. DFlash2 calibration budget + telemetry** (`src/models/common/speculative/calibration.h`, `src/runtime/engine/speculative_calibration.h`, `src/serve/metrics.cpp`, `src/serve/operational_log.cpp`)

- Calibration `budget_ms` 6500 → **15000**; first-anchor grace gate `kFirstAnchorGrace = 4.0` so a slow cold boot always lands anchors; WARN line when calibration ends with 0 anchors; `shared_pages` exported in `ninfer_ple_rows_total`.
- Fixes the silent zero-anchor boot failure seen on 3 of 17 boots (2026-12-10 17:53, 2026-12-13 21:54, 2026-12-14 22:06). The budget is global across the families sharing `CalibrationConstraints` (qwen4, qwen3_5, glm5next, inkling2).

**4. QSA decode BlockUnion** (`src/ops/softmax_attention/qsa/sparse_gqa/v100/plan.cpp`)

Routes realistic decode shapes onto the shared 8-query `BlockUnion` kernel. Gate: `union_decode = full_prefix && fp8 && tokens >= 4 && (tokens % 8 == 0 || (tokens < 8 && queries == tokens))`, with instance condition `if ((union_grid && !prefix) || union_decode)` so the gate is bucket-invariant for CUDA-graph capture.

- The first deploy failed at boot (`FATAL: context bucket changed the kernel slice length`: bucket K2 used Mma (2 kernel nodes) while K8..M1 used BlockUnion (5 nodes), and graph bucket capture requires equal node counts); the bucket-invariant gate resolved it.
- **32–69% faster** on realistic decode shapes: batch-4 shared 461.8 → 149.5 µs (67.6%), batch-2 shared 278.6 → 116.7 µs (58.1%), tokens 64 686.1 → 209.9 µs (69.4%). Estimated ~3.1 ms per round at batch 4.
- Selection ids/counts exact; output differs by 1–2 bf16 ulp (accumulation order). Do an offline PPL spot check at the next maintenance window.

**5. Context-KV materialize launch bounds** (`src/ops/kv_cache/context_materialize/volta.cuh`)

One line: `__launch_bounds__(128, (Tiles == 1 && UseGm) ? 8 : 4)` → `__launch_bounds__(128, 4)`.

- Bit-identical (0 differing bytes across widths 4/8/16/32 at batch 1). REG 64 → 101/105, STACK 0, SHARED 4096; 4 CTA/SM occupancy preserved.
- Columns 4: 169.0 → 142.3 µs (**15.8%**), columns 8: 171.0 → 143.4 µs (**16.2%**), columns 16 unchanged. ~26 µs per round.

### `50f66d8e`: QSA union prefill

**6. QSA union prefill: key/value prefetch, page-resolve pipelining, correctness barrier** (`src/ops/softmax_attention/qsa/sparse_gqa/v100/volta_hmma_q16.cu`)

- **7–8% faster** on union prefill shapes; lossless by construction, with a correctness barrier against the synchronous path.

### `0908382e`: MoE role-split prefill + PLE read-ahead

**7. MoE role-split `gate_up` prefill kernels** (`src/ops/moe/kernels/cuda/block_scaled/nvfp4/v100/h2048_i512_e256_k8.cu`)

- bn32: **+5.0–5.2%** at m=256/512; bn64: **+1.8%** at m=1024; neutral at m=2048. Bit-identical output.

**8. PLE disk read-ahead prefetch** (`src/models/qwen4/program/execution.cpp`, `src/models/qwen4/program/planning.cpp`)

Issues the next chunk window's PLE reads as optional reads drained behind current GPU work. Env knobs `NINFER_PLE_IO_DEPTH` and `NINFER_PLE_CACHE_MIB` (unset keeps the defaults: io_depth 128, cache 64 MiB).

- Numerically identical; cold prefill measured **4,475.6 tok/s** with both patches.

### `7ab37ddb`: QSA fallback capacity

**9. QSA fallback union cap2048** (`src/ops/softmax_attention/qsa/sparse_gqa/arguments.h`, `.../v100/volta_hmma_q16.cu`)

Eight top-512 selections union to more than 1280 four-token blocks once the visible history passes ~4K tokens, so prefill chunks 2+ fell off the shared union kernel onto the single-query fallback. V100-only union capacity 1280 → **2048** (`#if NINFER_TARGET_V100`; other targets keep 1280), and `classify_tiles_volta` grows its hash 2048 → **4096** slots to match.

- **+1.5–2% prefill.**

### `cabfdac4`: QSA fallback prefetch pipeline

**10. QSA fallback prefetch-pipelined kernel** (`.../v100/volta_hmma_q16.cu`)

`qsa_volta_hmma_fallback_pipe_kernel` ports the union kernel's wide-route pipeline onto the single-query fallback. The synchronous body resolved, loaded K, scored QK, loaded V, and accumulated PV per 64-token tile with four barriers and zero global-load latency overlap (2 CTAs/SM at 42,880 B SMEM, so only 4 warps/SM hid the gathers). The pipelined variant:

- Double-buffered tile resolution: tile t+1's ids → page-table gathers overlap tile t's QK and PV instead of stalling every thread at the tile head.
- Register prefetch of tile t+1's raw K/V FP8 bytes (and scale bytes), issued during tile t's PV, dequantized into SMEM at the top of t+1.
- 128 threads (4 warps): the load loops run 8 K chunks / 4 V row-pairs per thread instead of 16/8; storage grows to 43,392 B, still admitting 2 CTAs/SM (86,784 B of 96 KiB), lifting SMEM-bound occupancy from 4 to **8 warps/SM**.
- QK, softmax, PV, and the two-warp partial combine keep the synchronous body's exact arithmetic (same 32-keys-per-warp scoring, same online-softmax update order, same combine loop order): **bit-identical**. Only the movement of data moved earlier.
- **1.36–1.71× on fallback-dominated shapes**; the live cold prefill probe reached **4,669.8 tok/s** (18:53, 15,662-token digest prompt).

### `b15ff079`: HC prefill v2

**11. `hc::mix` prefill: kChunk 512 → 4096 and fused inject/reduce** (`src/ops/gated_residual/mix/fp8/v100/h2048.cu`)

The prefill-branch HC mix ran `kChunk = 512` with a separate inject pass. V2 raises the chunk to 4096 and folds the inject into `hc_down_reduce_v100_kernel`.

- **24–27% faster HC mix at the production prefill shape.**
- Bit-exact at 4096. One caveat: the 2645-token tail shows a 1 bf16 ulp accumulation-order difference.
- Cold prefill probe: **4,775.2 tok/s**.

### `b9697594`..`8cb2770b`: tier-1 upstream cherry-picks

Six correctness/robustness fixes cherry-picked from `origin/volta` (drcain1/ninfer-volta) on 2026-12-17 19:46, in order:

| Commit | Upstream | What it fixes |
| --- | --- | --- |
| `b9697594` | [`1c179a21`](https://github.com/drcain1/ninfer-volta/commit/1c179a21) | serve: preserve received tool member order, omit synthetic defaults |
| `7323b016` | [`9f7e60f0`](https://github.com/drcain1/ninfer-volta/commit/9f7e60f0) | grammar: bound whitespace runs in JSON output grammars |
| `30737942` | [`10fed7e8`](https://github.com/drcain1/ninfer-volta/commit/10fed7e8) | tools: decode bare null as JSON null for nullable string parameters |
| `bbb8faa3` | [`9ef68b87`](https://github.com/drcain1/ninfer-volta/commit/9ef68b87) | v100/speculative: allow decaying prefix inheritance for MTP depth recovery |
| `b9f8ba73` | [`37a539ac`](https://github.com/drcain1/ninfer-volta/commit/37a539ac) | qwen4: compute next-window PLE prefetch past pending checkpoints |
| `8cb2770b` | [`dc60e8e9`](https://github.com/drcain1/ninfer-volta/commit/dc60e8e9) | qwen4: model card manifest + hash for the 1207 MTP weights |

Post-cherry-pick regression suite (20:01–20:06, engine restarted 19:57 on the new build): cold prefill **4,805.3 tok/s** (+0.6%), 4-lane digest aggregate **777.2 tok/s** (+6.6%, acceptance 87.0% vs 80.7%), 4-lane prose +1.4% window average, 2-lane digest, verbatim, and code workloads flat, 4×30K cold and cached as in the performance table. Functional smoke checks passed: tool-call argument order and enums, bare-null nullable arguments, `json_object` and `json_schema` modes, DFlash2 acceptance across all workloads, PLE prefetch and checkpoint path (zero errors or warnings across ~4,200 log lines). No regressions found.

## Profiling notes

Everything in this section was measured 2026-12-17 afternoon.

### nsys vs nvprof

Nsight Systems 2026.1.3's CUPTI (13.3) segfaulted on the deployment host while GPU-tracing the engine (exit 139 inside `libcupti.so.13.3`, at both node and whole-graph granularity; the kernel log names it). CUDA 13 dropped `sm_70`, so the working tracer is `nvprof` from a CUDA 12.8 toolchain (`$CUDA_HOME`). Profiling artifacts are kept outside the repo tree.

### Cold prefill breakdown

31,317-token offset-100 probe, nvprof kernel trace: GPU busy **7.683 s of 7.936 s wall (96.8%)**. Shares of GPU busy: MoE experts **2.164 s (28.2%)**, dense GEMM **1.59 s (20.7%)**, QSA fallback **1.445 s (18.8%)**, HC **1.172 s (15.3%)**, GDN **0.571 s (7.4%)**. MoE is the biggest category; the **QSA fallback kernel is the single biggest kernel in the trace** and the biggest single bottleneck, which is what the cap2048 and prefetch-pipeline commits above target.

### volta-revival-35B comparison

[ddominet/volta-revival-35B](https://github.com/ddominet/volta-revival-35B) (Apache-2.0, created 2026-12-12) serves the same model on a single V100 32 GB and claims ~6.4–7.5k tok/s prefill (6,403–6,522 at 8K deployed, 7,220–7,540 best clean harness at 15.8K), 200+ tok/s single-stream decode, 524K context, MTP7 + n-gram copy drafting with batched multi-session verify. Its conditions match this deployment's closely (same card, memory OC 877 → 1053 MHz, ECC off). At ~15.6K the gap to this build was ~1.45–1.65× against the overnight numbers. Its stack: role-split expert HMMA kernels (Q6_K and NVFP4 variants), QSA wide 4-query cooperative attention, chunked GDN WMMA, INT8 g64 elastic KV pool, n-gram table RAM-resident with background row prefetch, `--mtp-rows-verify` multi-session batching. The applicability analysis ranked the portable candidates (expert role-split port, QSA SMEM-width slice, GDN pipeline, cold n-gram ramp) at an estimated +15–25% combined, i.e. ~5.1–5.6k tok/s, still short of their 6.4–7.5k; wide 16384 calls, elastic KV/lending, checkpoint gating, and routing fusion were skipped as not applicable or already neutral in our A/Bs. Per the deployment decision the BF16 engram stays lossless (no quantization) and disk-resident (no RAM residency), which rules out their n-gram RAM-residency item; the deployed read-ahead prefetch (item 8) covers the same ground as their background row prefetch.

## Rejected candidates

Everything below was measured and rejected; none of it is in the running build.

- **`speculative.lookup_ngram = 5` hybrid drafting**: digest 2-lane 208/165 vs 240/224 tok/s baseline; code 312/313 vs 367/360; c4 digest 600–612 vs 716; prose about the same; verbatim 390/392 vs 347/344 (+12%, the only win). Net negative on the tested digest, code, and prose mix; config restored, deployment runs without `lookup_ngram`. It may still be worth enabling for workloads dominated by verbatim JSON echo.
- **`prefill_chunk = 8192`**: cold probe 4453.7 vs 4456.2 tok/s baseline, neutral; restored 4096. `16384` was tested later in the day and also did not improve cold prefill.
- **`NINFER_PLE_IO_DEPTH = 512`**: tested; no cold-prefill improvement over the default 128.
- **hc::mix down `kBK` 128 → 256**: zero gain at 11 of 12 points, +4.7% regression on final-mix tokens 8 cold; the kernel is load-latency bound, not barrier bound.
- **MoE prefill epilogue fold** (`prepare_fp32_to_fp16` folded into the `gate_up` epilogue): correctness clean but neutral at best, 1–2% slower at bn64 m=1024. The deployed role-split kernel in `0908382e` is a different change.
- **QSA indexer decode on-chip partition scores** (Candidate B): exact selections but 90–709% slower.
- **Context-KV split-K 4 → 8**: `kSplitK` is an intra-CTA warp split (grid stays 320 CTAs); the naive split 8 dropped blocks 20–39 and corrected variants ran 7.3–109% slower. The launch-bounds fix in item 5 was the real win.
- **Ungated GDN fold at tokens=8 batch=4**: 10.7% slower than legacy; the gate keeps legacy there.
- **Flat 64 SWA splits at tokens >= 4**: regressed; only tokens==1 uses 64.

## Caveats

- **QSA decode union output differs by 1–2 bf16 ulp** from the previous Mma path (selection ids/counts exact). The PPL gate was deferred while the live engine stayed up; run an offline spot check at the next maintenance window.
- **HC prefill v2 is bit-exact at 4096 except the 2645-token tail**, which differs by 1 bf16 ulp (accumulation order).
- **Cold prefill target ~7k tok/s not reached** (4,805.3 as of 2026-12-17 evening). The MoE prefill epilogue fold, larger `prefill_chunk` (8192, 16384), and a deeper `NINFER_PLE_IO_DEPTH` (512) all gave no gain.
- Qualified on **Tesla V100 PCIe 32 GB** only; V100 16 GB and other Volta GPUs are out of scope. Multi-GPU / expert-parallel MoE is out of scope.
- **No supervisor**: a dead engine stays dead; `/health` and `/metrics` (Prometheus text) are the whole surface.

## Inherited foundation

The BF16 branch stands on the drcain1/ninfer-volta port through `b5b28e71` (Astra 6.3 kernels, tag `v100-qwen4-20261213`). Condensed from the fork's earlier README; the full tables survive in git history at `7e2f3de5:README.md`.

- **Native `sm_70` `HMMA.884` kernels everywhere**: upstream targets Blackwell/Hopper and drops `sm_70`; the port implements native Volta tensor-core kernels and runtime scheduling without hardware FP4/FP8/BF16 tensor cores or TMA. Every active decode/prefill kernel is audited with `cuobjdump` for `STACK:0 LOCAL:0`.
- **Qwen4-35B-A3B port**: QSA `sparse_gqa` HMMA.884 + `BlockUnion` cut 8K prefill QSA **17.5×** (3,525 → 201 ms) and decode QSA ~**2.8×** (149 → 43 µs/call); non-persistent 8-CTA/SM NVFP4 MoE cut cold `complete ind M=8` **-11.7%** and Qwen4 DFlash2 decode **-0.28 ms/round**; fused GDN `input_proj + conv1d/SiLU/split + control` at **42.6 µs/call**; fused `hc::mix` FP8 (2-kernel SIMT for `m <= 2`, 3-kernel HMMA pipeline for `3 <= m <= 16`); native FP8 proposal head **12.1×** (6.85 ms → 567 µs/call); HMMA.884 drafter SWA ~**10×** (16.1 µs short-context, 25.3 µs full 2K window); load-time `VoltaQpn` FP8/Q8/Q4 prepacking, zero artifact repacking.
- **Astra 6.3 lossless kernels + async GDN fold (`b5b28e71`)**: bijective SMEM bank-conflict swizzles, `tok_max` tracking (-105 µs/rnd), exact `__byte_perm` Q8 unpack (-31 µs/rnd), 3-chain PLE conv (-55.4%), and the Qwen4 async GDN fold on a side stream: clean DFlash2 `K=7` **15.46–15.56 → 14.99–15.15 ms/rnd** (+2.7–3.2%), identical-round **+3.18%**.
- **End-to-end Qwen4-35B-A3B** (1053 MHz, Host RAM PLE era): 8K prefill **976 → 4,310 tok/s (4.42× wall)**; DFlash2 `K=7` per-round **47.5 → 15.0–15.1 ms (~3.15×)**; ordinary `T=1` **74.5 → 119.4 tok/s (+60.3%)**; live `C=4` 227.0 tok/s wall.
- **Context-lookup n-gram drafting (`--lookup-ngram` / `--lookup-draft-tokens`)**: standalone mode **2.8–4.3×** on copy/edit/tool-echo workloads (up to ~497.7 tok/s, zero neural drafter VRAM); hybrid `--spec dflash2 --lookup-ngram 5` best on pure verbatim echo (491.8 tok/s). Not enabled in the current deployment (see [rejected candidates](#rejected-candidates)).
- **Other models on the unified binary**: Qwen3.5/3.8 27B (GDN + NVFP4) at 232K (`0 → 230K` prefill 11m42s → 6m52s, 1.71×; 104.8 tok/s decode at 1K; wikipedia PPL 5.8397), and Inkling-2-Mini (looped MoE + vision + DSpark `K=7`) at 320K.
- **Verification**: FP64-reference op suites green across the port (`ninfer_softmax_attention_test` 1,326/1,326, `ninfer_gated_delta_net_test` 400/400, QSA suites 417/417 + 103/103 + 988/988, `ninfer_qwen4_dflash2_real_test` all 4 modes, and the rest); GPT-6.3 Astra review `0 P0 / 0 P1` on the Qwen4 Volta kernels.

## Documentation

In-repo docs, linked relatively so they work on GitHub and in clones:

**This deployment**

- [docs/bf16-engram/README.md](docs/bf16-engram/README.md): the external BF16 engram on V100: separate-checkout build and serve instructions, with `bench.py` and `serve.sh` in the same directory.
- [model-cards/Qwen4-35B-A3B-NInfer/README.md](model-cards/Qwen4-35B-A3B-NInfer/README.md): artifact manifest, SHA256SUMS, and evaluation results for the main model file.
- [examples/configs/v100-qwen4-35b-a3b.toml](examples/configs/v100-qwen4-35b-a3b.toml): committed V100 config example.

**Engine, serving, and evaluation**

- [docs/README.md](docs/README.md): documentation index.
- [docs/startup-configuration.md](docs/startup-configuration.md): shared CLI/serve TOML schema, defaults, overrides, resource controls.
- [docs/cli.md](docs/cli.md): the `ninfer` CLI (one-shot requests, multimodal input, streaming).
- [docs/serving.md](docs/serving.md): OpenAI- and Anthropic-compatible HTTP serving.
- [docs/perplexity.md](docs/perplexity.md): offline perplexity evaluation (`ninfer-perplexity`).
- [docs/performance.md](docs/performance.md): performance index; [Qwen4-35B-A3B on RTX 5090](docs/performance/qwen4-35b-a3b.md); [measurement methodology](docs/performance/methodology.md).
- [dashboard/README.md](dashboard/README.md): the monitoring dashboard.

**Internals** (under `docs/maintainer/`)

- [engine-architecture.md](docs/maintainer/engine-architecture.md), [build-system.md](docs/maintainer/build-system.md), [weights-and-loading.md](docs/maintainer/weights-and-loading.md), [speculative-decoding.md](docs/maintainer/speculative-decoding.md), [expert-weight-cache.md](docs/maintainer/expert-weight-cache.md), [context-management.md](docs/maintainer/context-management.md), [observability.md](docs/maintainer/observability.md), [op-development.md](docs/maintainer/op-development.md).

Also: [CONTRIBUTING.md](CONTRIBUTING.md) and [third_party/volta/NOTICE](third_party/volta/NOTICE).

## Credits and license

Built on [Neroued/NInfer](https://github.com/Neroued/ninfer), with Volta porting work building on [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100), [liujun-7788/ninfer-v3-v100](https://github.com/liujun-7788/ninfer-v3-v100), `ninfer-v100-fast`, and Infernix. Design ideas ported from [ddominet/volta-revival-35B](https://github.com/ddominet/volta-revival-35B) (Apache-2.0): the QSA union prefill data-movement/prefetch approach, the MoE role-split `gate_up` prefill kernel design (ported in `src/ops/moe/kernels/cuda/block_scaled/nvfp4/v100/h2048_i512_e256_k8.cu`), and the PLE read-ahead/prefetch idea. Exact provenance and retained third-party notices are in [third_party/volta/NOTICE](third_party/volta/NOTICE).

Licensed under [Apache 2.0](LICENSE).