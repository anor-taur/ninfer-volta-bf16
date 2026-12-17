#include "ops/linear_attention/gated_delta_net/input_conv/v100/qpn_conv_control.h"

#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/linear/kernels/volta/prepared_qpn.cuh"
#include "ops/linear_attention/gated_delta_net/input_conv/kernels/output.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ninfer::ops::detail::gdn_v100 {
namespace {

constexpr int kInputRows     = 2048;
constexpr int kValueRows     = 4096;
constexpr int kChannels      = 8192;
constexpr int kProjectedRows = 12288;
constexpr int kHeads         = 32;
constexpr int kFp8Blocks     = kProjectedRows / 32; // 384
constexpr int kWarps         = 4;                   // 128 threads/CTA -> 5 CTAs/SM
constexpr int kCtrlBlocks    = (2 * kHeads) / kWarps; // 16 -> 384 + 16 = 400 = 80 * 5 CTAs

struct ControlOperands {
    const __nv_bfloat16* a_weights;
    const __nv_bfloat16* b_weights;
    const float* a_log;
    const float* dt_bias;
    float* g;
    float* beta;
};

// Per-batch-row fallback: one grid.y slice per batch row. Retained for batch sizes
// outside the folded set {1, 2, 4} and for NINFER_GDN_FOLD=0 A/B runs.
template <int Tokens, class Publish>
__global__ __launch_bounds__(kWarps * 32, 5) void volta_gdn_qpn_conv_control_kernel(
    VoltaPackedFp8 p, ControlOperands ctrl, GdnConvEpilogue<Publish> conv, __nv_bfloat16* z_base) {
    static_assert(Tokens >= 1 && Tokens <= 8);
    constexpr int kThreads = kWarps * 32;
    const int tid          = int(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int batch_row    = int(blockIdx.y);
    const auto* x          = p.x + std::int64_t(batch_row) * Tokens * kInputRows;

    // Extra tail-wave CTAs compute the 64 BF16 GDN control rows concurrently with the FP8
    // input projection, keeping the 384 FP8 CTAs at zero extra register overhead.
    if (int(blockIdx.x) >= kFp8Blocks) {
        const int ctrl_row = (int(blockIdx.x) - kFp8Blocks) * kWarps + warp;
        if (ctrl_row >= 2 * kHeads) return;
        const bool is_b  = ctrl_row >= kHeads;
        const int head   = is_b ? (ctrl_row - kHeads) : ctrl_row;
        const auto* wrow = (is_b ? ctrl.b_weights : ctrl.a_weights) + std::int64_t(head) * kInputRows;

        float acc[Tokens]{};
        for (int vec = lane; vec < kInputRows / 8; vec += 32) {
            const uint4 wv     = __ldcs(reinterpret_cast<const uint4*>(wrow + vec * 8));
            const float2 wf[4] = {
                common::bf16x2_bits_to_float2(wv.x), common::bf16x2_bits_to_float2(wv.y),
                common::bf16x2_bits_to_float2(wv.z), common::bf16x2_bits_to_float2(wv.w)};
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const uint4 xv =
                    __ldg(reinterpret_cast<const uint4*>(x + std::int64_t(t) * kInputRows + vec * 8));
                const float2 xf[4] = {
                    common::bf16x2_bits_to_float2(xv.x), common::bf16x2_bits_to_float2(xv.y),
                    common::bf16x2_bits_to_float2(xv.z), common::bf16x2_bits_to_float2(xv.w)};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[t] = fmaf(wf[j].x, xf[j].x, acc[t]);
                    acc[t] = fmaf(wf[j].y, xf[j].y, acc[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float sum = common::warp_reduce_sum(acc[t]);
            if (lane == 0) {
                const std::int64_t out_idx =
                    (std::int64_t(batch_row) * Tokens + t) * kHeads + head;
                if (is_b)
                    ctrl.beta[out_idx] = common::sigmoid(sum);
                else
                    ctrl.g[out_idx] =
                        -expf(ctrl.a_log[head]) * common::softplus(sum + ctrl.dt_bias[head]);
            }
        }
        return;
    }

    __shared__ float partial[kWarps][8 * 32];
    __shared__ unsigned s_max[kWarps][8];
    __shared__ std::uint8_t s_tok_fb[8];

    const int qp = (lane >> 2) & 3;
    const int r  = (lane & 3) + ((lane & 16) ? 4 : 0);

    bool thread_fb = false;
    {
        const int weight_row = int(blockIdx.x) * 32 + qp * 8 + r;
        float c[8]{};
        unsigned tok_max = 0u;

        constexpr int kChunks        = kInputRows / 16; // 128
        constexpr int kChunksPerWarp = kChunks / kWarps; // 16
        const int begin              = warp * kChunksPerWarp;
        const int end                = begin + kChunksPerWarp;
        const std::int64_t tile_base = volta_qpn_tile_base(weight_row, kInputRows);

        constexpr int kBatch = 4;
        const auto* cp =
            reinterpret_cast<const uint4*>(p.codes) + tile_base + std::int64_t(begin) * 32;
        for (int cb = begin; cb < end; cb += kBatch) {
            uint4 cw[kBatch];
#pragma unroll
            for (int u = 0; u < kBatch; ++u) cw[u] = __ldcs(cp + u * 32);
#pragma unroll
            for (int u = 0; u < kBatch; ++u) {
                half2 b[8];
                volta_decode_packed_group<VoltaPackedFp8>(cw[u], 0u, b);
                const auto* bv = reinterpret_cast<const unsigned*>(b);
                uint4 raw[2]{};
                if (r < Tokens) {
                    const auto* source = x + std::int64_t(r) * kInputRows + (cb + u) * 16;
                    raw[0]             = volta_bf16_u4_to_fp16_u4_track(
                        __ldg(reinterpret_cast<const uint4*>(source)), tok_max);
                    raw[1] = volta_bf16_u4_to_fp16_u4_track(
                        __ldg(reinterpret_cast<const uint4*>(source + 8)), tok_max);
                }
                const auto* av = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
                for (int j = 0; j < 8; j += 2) volta_qpn_mma(c, av[j], av[j + 1], bv[j], bv[j + 1]);
            }
            cp += kBatch * 32;
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            partial[warp][token * 32 + qp * 8 + col] = c[i];
        }
        if (qp == 0) s_max[warp][r] = tok_max;
        __syncthreads();

        if (tid < Tokens) {
            unsigned mx = 0u;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) mx = max(mx, s_max[w][tid]);
            const bool fb = (mx >= 0x4700u) || (mx != 0u && mx < 0x3d80u);
            s_tok_fb[tid] = fb ? 1u : 0u;
            if (fb) thread_fb = true;
        }
        for (int e = tid; e < Tokens * 32; e += kThreads) {
            float value = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) value += partial[w][e];
            const int row = int(blockIdx.x) * 32 + (e & 31);
            partial[0][e] = value * 256.0f * volta_weight_factor(p, row);
        }
    }

    const bool any_fb = __syncthreads_or(thread_fb) != 0;
    if (__builtin_expect(any_fb, false)) {
        for (int e = warp; e < Tokens * 32; e += kWarps) {
            if (!s_tok_fb[e >> 5]) continue;
            const int row  = int(blockIdx.x) * 32 + (e & 31);
            const auto* xt = x + std::int64_t(e >> 5) * kInputRows;
            float value    = 0.0f;
            for (int k = lane; k < kInputRows; k += 32)
                value = fmaf(__bfloat162float(xt[k]), volta_weight(p, row, k), value);
            value = common::warp_reduce_sum(value) * volta_weight_factor(p, row);
            if (lane == 0) partial[0][e] = value;
        }
        __syncthreads();
    }

    if (tid < 32) {
        const int row = int(blockIdx.x) * 32 + tid;
        float vals[Tokens];
#pragma unroll
        for (int t = 0; t < Tokens; ++t) vals[t] = partial[0][t * 32 + tid];
        if (row < kChannels) {
            conv.batch_row = batch_row;
            conv.store<Tokens>(row, vals);
        } else {
            const int z_row = row - kChannels;
            auto* z_dst     = z_base + std::int64_t(batch_row) * Tokens * kValueRows + z_row;
#pragma unroll
            for (int t = 0; t < Tokens; ++t)
                z_dst[std::int64_t(t) * kValueRows] = __float2bfloat16_rn(vals[t]);
        }
    }
}

// Batch-folded variant: batch rows are folded into the GEMM token dimension so every
// decoded weight fragment is reused across all Tokens * BatchRows columns of one CTA.
// Accumulators grow from c[8] to c[kTiles][8]; the per-element accumulation order is
// unchanged, so outputs are bit-identical to the per-batch-row kernel. The control
// tail folds the same way, loading each BF16 control weight row once per k-vector
// across all batch rows. Grid is (kFp8Blocks + kCtrlBlocks, grid_y); grid_y slices
// the batch rows so each CTA folds at most BatchRows of them (grid_y = 1: one CTA
// group covers all rows).
template <int Tokens, int BatchRows, class Publish>
__global__ __launch_bounds__(kWarps * 32, 5) void volta_gdn_qpn_conv_control_fold_kernel(
    VoltaPackedFp8 p, ControlOperands ctrl, GdnConvEpilogue<Publish> conv, __nv_bfloat16* z_base) {
    static_assert(Tokens >= 1 && Tokens <= 8);
    static_assert(BatchRows >= 1 && BatchRows <= 4);
    constexpr int kThreads     = kWarps * 32;
    constexpr int kTokensTotal = Tokens * BatchRows;
    constexpr int kTiles       = (kTokensTotal + 7) / 8;
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    // Combined token ct = batch_row * Tokens + t; x rows are contiguous in ct.
    // blockIdx.y selects a slice of BatchRows batch rows (pair-fold: grid.y > 1);
    // with grid.y == 1 the slice offset is zero and the path is unchanged.
    const int y_first_batch = int(blockIdx.y) * BatchRows;
    const auto* x           = p.x + std::int64_t(y_first_batch) * Tokens * kInputRows;

    if (int(blockIdx.x) >= kFp8Blocks) {
        const int ctrl_row = (int(blockIdx.x) - kFp8Blocks) * kWarps + warp;
        if (ctrl_row >= 2 * kHeads) return;
        const bool is_b  = ctrl_row >= kHeads;
        const int head   = is_b ? (ctrl_row - kHeads) : ctrl_row;
        const auto* wrow = (is_b ? ctrl.b_weights : ctrl.a_weights) + std::int64_t(head) * kInputRows;

        float acc[kTokensTotal]{};
        for (int vec = lane; vec < kInputRows / 8; vec += 32) {
            const uint4 wv     = __ldcs(reinterpret_cast<const uint4*>(wrow + vec * 8));
            const float2 wf[4] = {
                common::bf16x2_bits_to_float2(wv.x), common::bf16x2_bits_to_float2(wv.y),
                common::bf16x2_bits_to_float2(wv.z), common::bf16x2_bits_to_float2(wv.w)};
#pragma unroll
            for (int ct = 0; ct < kTokensTotal; ++ct) {
                const uint4 xv =
                    __ldg(reinterpret_cast<const uint4*>(x + std::int64_t(ct) * kInputRows + vec * 8));
                const float2 xf[4] = {
                    common::bf16x2_bits_to_float2(xv.x), common::bf16x2_bits_to_float2(xv.y),
                    common::bf16x2_bits_to_float2(xv.z), common::bf16x2_bits_to_float2(xv.w)};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[ct] = fmaf(wf[j].x, xf[j].x, acc[ct]);
                    acc[ct] = fmaf(wf[j].y, xf[j].y, acc[ct]);
                }
            }
        }
#pragma unroll
        for (int ct = 0; ct < kTokensTotal; ++ct) {
            const float sum = common::warp_reduce_sum(acc[ct]);
            if (lane == 0) {
                const std::int64_t out_idx =
                    (std::int64_t(blockIdx.y) * kTokensTotal + ct) * kHeads + head;
                if (is_b)
                    ctrl.beta[out_idx] = common::sigmoid(sum);
                else
                    ctrl.g[out_idx] =
                        -expf(ctrl.a_log[head]) * common::softplus(sum + ctrl.dt_bias[head]);
            }
        }
        return;
    }

    __shared__ float partial[kWarps][kTiles * 8 * 32];
    __shared__ unsigned s_max[kWarps][kTiles * 8];
    __shared__ std::uint8_t s_tok_fb[kTokensTotal];

    const int qp = (lane >> 2) & 3;
    const int r  = (lane & 3) + ((lane & 16) ? 4 : 0);

    bool thread_fb = false;
    {
        const int weight_row = int(blockIdx.x) * 32 + qp * 8 + r;
        float c[kTiles][8]{};
        unsigned tok_max[kTiles]{};

        constexpr int kChunks        = kInputRows / 16; // 128
        constexpr int kChunksPerWarp = kChunks / kWarps;
        const int begin              = warp * kChunksPerWarp;
        const int end                = begin + kChunksPerWarp;
        const std::int64_t tile_base = volta_qpn_tile_base(weight_row, kInputRows);

        constexpr int kBatch = 4;
        const auto* cp =
            reinterpret_cast<const uint4*>(p.codes) + tile_base + std::int64_t(begin) * 32;
        for (int cb = begin; cb < end; cb += kBatch) {
            uint4 cw[kBatch];
#pragma unroll
            for (int u = 0; u < kBatch; ++u) cw[u] = __ldcs(cp + u * 32);
#pragma unroll
            for (int u = 0; u < kBatch; ++u) {
                half2 b[8];
                volta_decode_packed_group<VoltaPackedFp8>(cw[u], 0u, b);
                const auto* bv = reinterpret_cast<const unsigned*>(b);
#pragma unroll
                for (int tile = 0; tile < kTiles; ++tile) {
                    uint4 raw[2]{};
                    const int ct = tile * 8 + r;
                    if (ct < kTokensTotal) {
                        const auto* source = x + std::int64_t(ct) * kInputRows + (cb + u) * 16;
                        raw[0]             = volta_bf16_u4_to_fp16_u4_track(
                            __ldg(reinterpret_cast<const uint4*>(source)), tok_max[tile]);
                        raw[1] = volta_bf16_u4_to_fp16_u4_track(
                            __ldg(reinterpret_cast<const uint4*>(source + 8)), tok_max[tile]);
                    }
                    const auto* av = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
                    for (int j = 0; j < 8; j += 2)
                        volta_qpn_mma(c[tile], av[j], av[j + 1], bv[j], bv[j + 1]);
                }
            }
            cp += kBatch * 32;
        }

#pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int col   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                const int ct    = tile * 8 + token;
                partial[warp][ct * 32 + qp * 8 + col] = c[tile][i];
            }
            if (qp == 0) s_max[warp][tile * 8 + r] = tok_max[tile];
        }
        __syncthreads();

        if (tid < kTokensTotal) {
            unsigned mx = 0u;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) mx = max(mx, s_max[w][tid]);
            const bool fb = (mx >= 0x4700u) || (mx != 0u && mx < 0x3d80u);
            s_tok_fb[tid] = fb ? 1u : 0u;
            if (fb) thread_fb = true;
        }
        for (int e = tid; e < kTokensTotal * 32; e += kThreads) {
            float value = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) value += partial[w][e];
            const int row = int(blockIdx.x) * 32 + (e & 31);
            partial[0][e] = value * 256.0f * volta_weight_factor(p, row);
        }
    }

    const bool any_fb = __syncthreads_or(thread_fb) != 0;
    if (__builtin_expect(any_fb, false)) {
        for (int e = warp; e < kTokensTotal * 32; e += kWarps) {
            if (!s_tok_fb[e >> 5]) continue;
            const int row  = int(blockIdx.x) * 32 + (e & 31);
            const auto* xt = x + std::int64_t(e >> 5) * kInputRows;
            float value    = 0.0f;
            for (int k = lane; k < kInputRows; k += 32)
                value = fmaf(__bfloat162float(xt[k]), volta_weight(p, row, k), value);
            value = common::warp_reduce_sum(value) * volta_weight_factor(p, row);
            if (lane == 0) partial[0][e] = value;
        }
        __syncthreads();
    }

    if (tid < 32) {
        const int row = int(blockIdx.x) * 32 + tid;
#pragma unroll
        for (int batch_row = 0; batch_row < BatchRows; ++batch_row) {
            float vals[Tokens];
#pragma unroll
            for (int t = 0; t < Tokens; ++t)
                vals[t] = partial[0][(batch_row * Tokens + t) * 32 + tid];
            if (row < kChannels) {
                conv.batch_row = y_first_batch + batch_row;
                conv.store<Tokens>(row, vals);
            } else {
                const int z_row = row - kChannels;
                auto* z_dst =
                    z_base + std::int64_t(y_first_batch + batch_row) * Tokens * kValueRows + z_row;
#pragma unroll
                for (int t = 0; t < Tokens; ++t)
                    z_dst[std::int64_t(t) * kValueRows] = __float2bfloat16_rn(vals[t]);
            }
        }
    }
}

template <int Tokens, int BatchRows, class Publish>
void launch_folded(VoltaPackedFp8 p, const ControlOperands& ctrl, GdnConvEpilogue<Publish> conv,
                   __nv_bfloat16* z, cudaStream_t stream, unsigned grid_y = 1) {
    const dim3 grid(kFp8Blocks + kCtrlBlocks, grid_y);
    volta_gdn_qpn_conv_control_fold_kernel<Tokens, BatchRows, Publish>
        <<<grid, kWarps * 32, 0, stream>>>(p, ctrl, conv, z);
    CUDA_CHECK(cudaGetLastError());
}

template <int Tokens, class Publish>
void launch_typed(const Tensor& x, const Weight& input_weight, const Tensor& conv_weight,
                  ConstStateFieldView source, const Tensor& valid, GdnConvOutputs out,
                  const ControlOperands& ctrl, Publish publish, int batch_rows,
                  cudaStream_t stream) {
    VoltaPackedFp8 p{fp8_a16_operands(x.view({kInputRows, Tokens * batch_rows}), input_weight)};
    auto conv_out = make_gdn_conv_output<GdnConvGeometry<kValueRows>, Tokens>(
        conv_weight, source, valid, out.query, out.key, out.value, out.z, publish);
    // Kill switch for A/B without a rebuild: NINFER_GDN_FOLD=0 forces the per-batch-row
    // kernel for every batch size; NINFER_GDN_FOLD=pair forces the 2-batch-row fold
    // (experimental A/B arm). The default gate folds when Tokens * BatchRows <= 8 (one
    // 8-token tile), plus pair folds (2 batch rows per CTA) for batch=4 tokens=3/4:
    // measured on V100, the fold wins for bandwidth-bound small-token shapes
    // (tokens=1 batch4: 123-130 -> 46-47 us), the pair fold wins at tokens=4 batch=4
    // (130-132 -> 74.8-75.8 us), and tokens>=5 batch=4 stays on the per-batch-row
    // kernel (kTiles=2 pair measured neutral-to-worse there: 139.3-140.3 vs 138.2-139.3;
    // ungated kTiles=4 full fold was 158.8 vs 143.4 in its session).
    const char* fold_env = std::getenv("NINFER_GDN_FOLD");
    const bool fold      = fold_env == nullptr || std::strcmp(fold_env, "0") != 0;
    const bool pair      = fold && fold_env != nullptr && std::strcmp(fold_env, "pair") == 0;
    if (pair) {
        // Experimental pair-fold: fold 2 batch rows per CTA (grid.y = batch_rows / 2),
        // keeping kTiles <= 2 so the fat-CTA inner loop stays register-clean.
        switch (batch_rows) {
        case 4:
            if constexpr (Tokens * 2 <= 16) {
                launch_folded<Tokens, 2>(p, ctrl, conv_out.conv, conv_out.z, stream, 2);
                return;
            }
            break;
        case 2:
            if constexpr (Tokens * 2 <= 16) {
                launch_folded<Tokens, 2>(p, ctrl, conv_out.conv, conv_out.z, stream, 1);
                return;
            }
            break;
        default:
            break;
        }
    }
    if (fold) {
        switch (batch_rows) {
        case 1:
            launch_folded<Tokens, 1>(p, ctrl, conv_out.conv, conv_out.z, stream);
            return;
        case 2:
            if constexpr (Tokens * 2 <= 8) {
                launch_folded<Tokens, 2>(p, ctrl, conv_out.conv, conv_out.z, stream);
                return;
            }
            break;
        case 4:
            if constexpr (Tokens * 4 <= 8) {
                launch_folded<Tokens, 4>(p, ctrl, conv_out.conv, conv_out.z, stream);
                return;
            } else if constexpr (Tokens * 2 <= 8) {
                // Pair fold for tokens=3/4 batch=4: two batch rows per CTA (grid.y=2),
                // one full 8-token tile per CTA. Measured on V100 (interleaved A/B):
                // tokens=4 batch=4 legacy 130-132 us -> pair 74.8-75.8 us (1.73x);
                // the legacy per-batch-row kernel pads its 8-token tile with zeros at
                // tokens=4 and pays full MMA cost for them, the pair fold does not.
                launch_folded<Tokens, 2>(p, ctrl, conv_out.conv, conv_out.z, stream, 2);
                return;
            }
            break;
        default:
            break;
        }
    }
    const dim3 grid(kFp8Blocks + kCtrlBlocks, static_cast<unsigned>(batch_rows));
    volta_gdn_qpn_conv_control_kernel<Tokens, Publish>
        <<<grid, kWarps * 32, 0, stream>>>(p, ctrl, conv_out.conv, conv_out.z);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_qpn_conv_control(const Tensor& x, const Weight& input_weight, const Tensor& conv,
                             ConstStateFieldView source, GdnConvDestination destination,
                             const Tensor& valid, GdnConvOutputs out,
                             const gdn_control::Weights& control_weights, GdnConvControl control,
                             gdn_input::Batch batch, cudaStream_t stream) {
    const auto* a_w = static_cast<const __nv_bfloat16*>(control_weights.first->qdata);
    const auto* b_w = control_weights.second
                          ? static_cast<const __nv_bfloat16*>(control_weights.second->qdata)
                          : (a_w + std::int64_t(kHeads) * kInputRows);
    const ControlOperands ctrl{a_w,
                               b_w,
                               static_cast<const float*>(control.a_log.data),
                               static_cast<const float*>(control.dt_bias.data),
                               static_cast<float*>(control.out.g.data),
                               static_cast<float*>(control.out.beta.data)};

    if (auto* state = std::get_if<StateFieldView>(&destination)) {
        const gdn_input::HistoryDestination dst{
            state->records.storage.data,
            static_cast<const std::int64_t*>(state->records.byte_offsets.data), nullptr,
            state->field.tensor.region.offset, 0};
        launch_typed<1>(x, input_weight, conv, source, valid, out, ctrl,
                        make_snapshot_history_publish(dst, kChannels), batch.rows, stream);
        return;
    }

    const RecordColumnPublish publish{
        static_cast<__nv_bfloat16*>(std::get<Tensor>(destination).data), kChannels, batch.tokens};
    const auto dispatch = [&]<int T>() {
        launch_typed<T>(x, input_weight, conv, source, valid, out, ctrl, publish, batch.rows,
                        stream);
    };
    switch (batch.tokens) {
    case 2:
        return dispatch.template operator()<2>();
    case 3:
        return dispatch.template operator()<3>();
    case 4:
        return dispatch.template operator()<4>();
    case 5:
        return dispatch.template operator()<5>();
    case 6:
        return dispatch.template operator()<6>();
    case 7:
        return dispatch.template operator()<7>();
    case 8:
        return dispatch.template operator()<8>();
    default:
        throw std::logic_error("volta_gdn_qpn_conv_control: unsupported token count");
    }
}

} // namespace ninfer::ops::detail::gdn_v100
