#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/common/host/launch.h"
#include "ops/softmax_attention/qsa/sparse_gqa/compact.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/merge.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/v100/plan.h"

#include <cuda_fp16.h>

namespace ninfer::ops::detail::qsa {
namespace {

constexpr auto kFp8Storage = KvCacheStorage::Fp8E4m3fnGroup128Ue8m0;
using GeometryQ16          = HeadGeometry<16, 2>;
using UnionTile            = SparseGqaUnionTile;

template <bool Vector>
__device__ __forceinline__ uint4 load_u16_bytes(const std::uint8_t* ptr) {
    if constexpr (Vector) {
        return __ldg(reinterpret_cast<const uint4*>(ptr));
    } else {
        unsigned w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = unsigned(ptr[4 * i + 0]) | (unsigned(ptr[4 * i + 1]) << 8) |
                   (unsigned(ptr[4 * i + 2]) << 16) | (unsigned(ptr[4 * i + 3]) << 24);
        }
        return make_uint4(w[0], w[1], w[2], w[3]);
    }
}

// Branchless Volta FP8 E4M3 + UE8M0 -> 16 FP16 values.
// Placing sign at bit 15 and [e:4][m:3] at bits [13:7] yields exact FP16 value (x * 2^-8) for
// EVERY finite E4M3 code (normal, subnormal, and zero). For normal KV scales in [105, 134],
// a single power-of-two __hmul2 by 2^(scale - 119) is bit-exact.
__device__ __forceinline__ void volta_fp8_dequant_16(uint4 raw, std::uint8_t scale, uint4& lo,
                                                     uint4& hi) {
    const unsigned ws[4]{raw.x, raw.y, raw.z, raw.w};
    unsigned h[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned b01 = __byte_perm(ws[i], 0u, 0x4140);
        const unsigned b23 = __byte_perm(ws[i], 0u, 0x4342);
        h[2 * i + 0]       = ((b01 & 0x00800080u) << 8) | ((b01 & 0x007f007fu) << 7);
        h[2 * i + 1]       = ((b23 & 0x00800080u) << 8) | ((b23 & 0x007f007fu) << 7);
    }
    if (scale >= 105 && scale <= 134) {
        const __half s   = __ushort_as_half(static_cast<unsigned short>((int(scale) - 104) << 10));
        const __half2 s2 = __halves2half2(s, s);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&h[i]), s2);
            h[i]            = *reinterpret_cast<const unsigned*>(&v);
        }
    } else {
        const __half s256 = __ushort_as_half(0x5c00u);
        const __half2 m0  = __halves2half2(s256, s256);
        const int primary = min(142, max(113, int(scale)));
        const __half f1   = __ushort_as_half(static_cast<unsigned short>((primary - 112) << 10));
        const __half2 m1  = __halves2half2(f1, f1);
        const bool extra  = int(scale) != primary;
        const int res     = min(15, max(-24, int(scale) - primary));
        const __half f2   = __float2half_rn(__uint_as_float(unsigned(res + 127) << 23));
        const __half2 m2  = __halves2half2(f2, f2);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&h[i]), m0);
            v         = __hmul2(v, m1);
            if (extra) v = __hmul2(v, m2);
            h[i] = *reinterpret_cast<const unsigned*>(&v);
        }
    }
    lo = make_uint4(h[0], h[1], h[2], h[3]);
    hi = make_uint4(h[4], h[5], h[6], h[7]);
}

template <int N, int Warps, bool Vector, bool Ragged, class Present>
__device__ __forceinline__ void load_k_fp8_direct(
    const SparseGqaKernelArguments<GeometryQ16, Ragged>& a, const std::int64_t* addr_k,
    const std::int64_t* addr_ks, std::uint16_t* k_smem, int start, int end, Present present) {
    for (int idx = threadIdx.x; idx < N * 16; idx += Warps * 32) {
        const int row = idx >> 4;
        const int d   = (idx & 15) * 16;
        auto* dst0    = k_smem + row * 256 + common::swizzle_xor_64(row, d);
        auto* dst1    = k_smem + row * 256 + common::swizzle_xor_64(row, d + 8);
        if (start + row < end && present(row)) {
            const int blk      = row >> 2;
            const int off      = row & 3;
            const auto* src    = a.key.data + addr_k[blk] + off * a.key.row + d;
            const auto scale   = a.key_scale.data[addr_ks[blk] + off * a.key_scale.row + (d >> 7)];
            const uint4 raw    = load_u16_bytes<Vector>(src);
            uint4 lo, hi;
            volta_fp8_dequant_16(raw, scale, lo, hi);
            common::store_vec(dst0, lo);
            common::store_vec(dst1, hi);
        } else {
            common::store_vec(dst0, make_uint4(0u, 0u, 0u, 0u));
            common::store_vec(dst1, make_uint4(0u, 0u, 0u, 0u));
        }
    }
}

template <int N, int Warps, bool Vector, bool Ragged, class Present>
__device__ __forceinline__ void load_vt_fp8_direct(
    const SparseGqaKernelArguments<GeometryQ16, Ragged>& a, const std::int64_t* addr_v,
    const std::int64_t* addr_vs, std::uint16_t* vt_smem, int start, int end, Present present) {
    constexpr int VTStride  = N + 8;
    constexpr int ChunkMask = (N / 8) - 1;
    for (int idx = threadIdx.x; idx < (N / 2) * 16; idx += Warps * 32) {
        const int r_pair = idx >> 4;
        const int row0   = r_pair * 2;
        const int row1   = row0 + 1;
        const int d      = (idx & 15) * 16;
        const int blk    = row0 >> 2;
        const int off0   = row0 & 3;
        const int off1   = row1 & 3;
        const int sg     = d >> 7;
        uint4 lo0{}, hi0{}, lo1{}, hi1{};
        if (start + row0 < end && present(row0)) {
            const auto* src0 = a.value.data + addr_v[blk] + off0 * a.value.row + d;
            const auto s0    = a.value_scale.data[addr_vs[blk] + off0 * a.value_scale.row + sg];
            volta_fp8_dequant_16(load_u16_bytes<Vector>(src0), s0, lo0, hi0);
        }
        if (start + row1 < end && present(row1)) {
            const auto* src1 = a.value.data + addr_v[blk] + off1 * a.value.row + d;
            const auto s1    = a.value_scale.data[addr_vs[blk] + off1 * a.value_scale.row + sg];
            volta_fp8_dequant_16(load_u16_bytes<Vector>(src1), s1, lo1, hi1);
        }
        const int pk = (((row0 >> 3) ^ ((d >> 4) & ChunkMask)) << 3) | (row0 & 7);
        const unsigned w0[8]{lo0.x, lo0.y, lo0.z, lo0.w, hi0.x, hi0.y, hi0.z, hi0.w};
        const unsigned w1[8]{lo1.x, lo1.y, lo1.z, lo1.w, hi1.x, hi1.y, hi1.z, hi1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned p0 = __byte_perm(w0[j], w1[j], 0x5410);
            const unsigned p1 = __byte_perm(w0[j], w1[j], 0x7632);
            *reinterpret_cast<unsigned*>(&vt_smem[(d + 2 * j + 0) * VTStride + pk]) = p0;
            *reinterpret_cast<unsigned*>(&vt_smem[(d + 2 * j + 1) * VTStride + pk]) = p1;
        }
    }
}

template <bool Ragged>
__device__ __forceinline__ void store_hmma_direct(
    const SparseGqaKernelArguments<GeometryQ16, Ragged>& a, std::int64_t q, int first_head,
    const float (&acc)[8][8], const float (&inv)[2], int m0, int m1, int qp, int lane) {
    const int h0 = first_head + m0;
    const int h1 = first_head + m1;
    const int c0 = qp * 8 + (lane & 2);
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        const int d0 = dt * 32 + c0;
        const int d4 = d0 + 4;
        sparse_gqa_store(a, q, h0, d0, acc[dt][0] * inv[0], acc[dt][1] * inv[0]);
        sparse_gqa_store(a, q, h0, d4, acc[dt][4] * inv[0], acc[dt][5] * inv[0]);
        sparse_gqa_store(a, q, h1, d0, acc[dt][2] * inv[1], acc[dt][3] * inv[1]);
        sparse_gqa_store(a, q, h1, d4, acc[dt][6] * inv[1], acc[dt][7] * inv[1]);
    }
}

template <bool Ragged>
__device__ __forceinline__ void store_hmma_partial(
    const SparseGqaKernelArguments<GeometryQ16, Ragged>& a, std::int64_t q, int split,
    int first_head, const float (&acc)[8][8], const float (&maximum)[2], const float (&sum)[2],
    int m0, int m1, int qp, int lane) {
    const auto r0 = a.partial_row(q, split, first_head + m0);
    const auto r1 = a.partial_row(q, split, first_head + m1);
    const int c0  = qp * 8 + (lane & 2);
    if (qp == 0 && (lane & 2) == 0) {
        a.maximum[r0] = maximum[0];
        a.sum[r0]     = sum[0];
        a.maximum[r1] = maximum[1];
        a.sum[r1]     = sum[1];
    }
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        const int d0 = dt * 32 + c0;
        const int d4 = d0 + 4;
        common::store_vec(a.numerator + r0 * 256 + d0, make_float2(acc[dt][0], acc[dt][1]));
        common::store_vec(a.numerator + r0 * 256 + d4, make_float2(acc[dt][4], acc[dt][5]));
        common::store_vec(a.numerator + r1 * 256 + d0, make_float2(acc[dt][2], acc[dt][3]));
        common::store_vec(a.numerator + r1 * 256 + d4, make_float2(acc[dt][6], acc[dt][7]));
    }
}

template <int N, int Warps, int MaxQueries, int MaxNK>
struct VoltaGqaStorage {
    static constexpr int VTStride = N + 8;
    alignas(16) std::uint16_t q[MaxQueries * 8 * 256];
    union {
        alignas(16) std::uint16_t k[N * 256];
        alignas(16) std::uint16_t vt[256 * VTStride];
        alignas(16) float partial[(N == 64 ? 2 : 1) * 8 * 256];
    };
    alignas(16) half p[Warps][8][MaxNK + 8];
    std::int64_t addr_k[N / 4];
    std::int64_t addr_v[N / 4];
    std::int64_t addr_ks[N / 4];
    std::int64_t addr_vs[N / 4];
    float stat_max[2 * 8];
    float stat_sum[2 * 8];
};

template <int N, int Warps, bool Vector, bool Prefix, int MaxQueries, int MaxNK, bool Ragged>
__device__ __forceinline__ void sparse_gqa_volta_hmma_body(
    const SparseGqaKernelArguments<GeometryQ16, Ragged>& a,
    VoltaGqaStorage<N, Warps, MaxQueries, MaxNK>& s, std::int64_t first, int head, int split,
    int packed = Prefix ? Warps : 1) {
    constexpr int Queries     = Prefix ? Warps : 1;
    constexpr int ActiveWarps = Prefix ? Warps : (N / 32);
    constexpr int NK          = Prefix ? N : 32;
    constexpr int KeyTiles32  = NK / 32;
    constexpr int VTStride    = N + 8;
    constexpr int ChunkMask   = (N / 8) - 1;
    static_assert(N == 32 || N == 64);
    static_assert(ActiveWarps <= Warps);

    const int lane       = threadIdx.x & 31;
    const int warp       = threadIdx.x >> 5;
    const int qp         = (lane >> 2) & 3;
    const int r          = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int m0         = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int m1         = m0 | 2;
    const auto total     = std::int64_t(a.tokens) * a.batch;
    const auto last      = a.packet_end(first, packed);
    const auto q         = first + (Prefix ? warp : 0);
    const int first_head = head * 8;
    const bool live      = q < last;

    auto work = a.work(first);
    if constexpr (Prefix) {
        const int end =
            last > first ? (Ragged ? a.work(last - 1).size : a.positions[last - 1] + 1) : 0;
        const int tiles = (end + N - 1) / N;
        work            = {end / 4, end / 4, end, tiles, min(a.splits, tiles)};
    }
    const bool direct =
        !a.numerator || (!Prefix && a.direct_single && work.size && work.splits == 1);
    if constexpr (!Prefix)
        if (direct && split) return;
    if (!work.size) {
        if (!a.numerator) {
            for (int i = threadIdx.x; i < packed * 8 * 128; i += Warps * 32) {
                const auto dstq = first + i / (8 * 128);
                if (dstq < total) {
                    *reinterpret_cast<unsigned*>(
                        a.out + (dstq * a.query_heads + first_head + (i / 128) % 8) * 256 +
                        (i % 128) * 2) = 0;
                }
            }
        }
        return;
    }
    if (split >= work.splits) return;

    const int start      = split * work.tiles / work.splits * N;
    const int end        = min(work.size, (split + 1) * work.tiles / work.splits * N);
    const int position   = Prefix ? (live ? a.positions[q] : -1) : end - 1;
    const auto address_q = Prefix ? last - 1 : first;

    sparse_gqa_prepare_query<kFp8Storage, Warps, Queries, 8, 8>(a, first, last, head, s.q);

    constexpr float scale = common::kLog2E / 16;
    float acc[8][8]{};
    OnlineSoftmaxRow state[2];

    const int q_row  = (Prefix ? warp : 0) * 8 + r;
    const int k_base = Prefix ? 0 : warp * 32;
    const auto always_present = [](int) { return true; };

    for (int k0 = start; k0 < end; k0 += N) {
        if (threadIdx.x < N / 4 && k0 + 4 * int(threadIdx.x) < end) {
            const int i       = threadIdx.x;
            const int ordinal = k0 / 4 + i;
            const int id      = ordinal == work.count        ? work.complete
                                : work.count == work.complete ? ordinal
                                                              : a.ids[address_q * 512 + ordinal];
            const auto page =
                a.tables[std::int64_t(a.table_row(address_q)) * a.table_stride + id / 16];
            const int row = (id % 16) * 4;
            s.addr_k[i]   = page + row * a.key.row + head * a.key.head;
            s.addr_v[i]   = page + row * a.value.row + head * a.value.head;
            s.addr_ks[i]  = page + row * a.key_scale.row + head * a.key_scale.head;
            s.addr_vs[i]  = page + row * a.value_scale.row + head * a.value_scale.head;
        }
        sparse_gqa_sync<Warps>();

        load_k_fp8_direct<N, Warps, Vector>(a, s.addr_k, s.addr_ks, s.k, k0, end, always_present);
        sparse_gqa_sync<Warps>();

        float alpha[2]{1.0f, 1.0f};
        if (warp < ActiveWarps) {
            float score[KeyTiles32][8]{};
            for (int d = 0; d < 256; d += 8) {
                const uint4 qv = *reinterpret_cast<const uint4*>(
                    s.q + q_row * 256 + common::swizzle_xor_64(q_row, d));
#pragma unroll
                for (int kt = 0; kt < KeyTiles32; ++kt) {
                    const int kr   = k_base + kt * 32 + qp * 8 + r;
                    const uint4 kv = *reinterpret_cast<const uint4*>(
                        s.k + kr * 256 + common::swizzle_xor_64(kr, d));
                    volta_qpn_mma(score[kt], qv.x, qv.y, kv.x, kv.y);
                    volta_qpn_mma(score[kt], qv.z, qv.w, kv.z, kv.w);
                }
            }

            float maximum[2]{-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
            for (int kt = 0; kt < KeyTiles32; ++kt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int local_k = kt * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
                    if (k0 + k_base + local_k > position) score[kt][i] = -CUDART_INF_F;
                    const int hi = (i >> 1) & 1;
                    maximum[hi]  = fmaxf(maximum[hi], score[kt][i]);
                }
            }
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                maximum[hi] = fmaxf(maximum[hi], __shfl_xor_sync(0xffffffffu, maximum[hi], 2));
                maximum[hi] = fmaxf(maximum[hi], __shfl_xor_sync(0xffffffffu, maximum[hi], 4));
                maximum[hi] = fmaxf(maximum[hi], __shfl_xor_sync(0xffffffffu, maximum[hi], 8));
            }
            alpha[0] = state[0].update(maximum[0], scale);
            alpha[1] = state[1].update(maximum[1], scale);

            float tile_sum[2]{};
#pragma unroll
            for (int kt = 0; kt < KeyTiles32; ++kt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int hi      = (i >> 1) & 1;
                    const int local_k = kt * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
                    const float p     = state[hi].probability(score[kt][i], scale);
                    tile_sum[hi] += p;
                    s.p[warp][hi ? m1 : m0][local_k] = __float2half_rn(p);
                }
            }
            state[0].accumulate(alpha[0], tile_sum[0]);
            state[1].accumulate(alpha[1], tile_sum[1]);
        }
        sparse_gqa_sync<Warps>();

        load_vt_fp8_direct<N, Warps, Vector>(a, s.addr_v, s.addr_vs, s.vt, k0, end, always_present);
        sparse_gqa_sync<Warps>();

        if (warp < ActiveWarps) {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[dt][i] *= alpha[(i >> 1) & 1];
            }
            for (int k8 = 0; k8 < NK; k8 += 8) {
                const uint4 pv    = *reinterpret_cast<const uint4*>(&s.p[warp][r][k8]);
                const int k_chunk = (k_base + k8) >> 3;
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    const int col_d = dt * 32 + qp * 8 + r;
                    const int pk    = ((k_chunk ^ ((col_d >> 4) & ChunkMask)) << 3);
                    const uint4 vv  = *reinterpret_cast<const uint4*>(&s.vt[col_d * VTStride + pk]);
                    volta_qpn_mma(acc[dt], pv.x, pv.y, vv.x, vv.y);
                    volta_qpn_mma(acc[dt], pv.z, pv.w, vv.z, vv.w);
                }
            }
        }
    }

    float maximum[2]{state[0].maximum * scale, state[1].maximum * scale};
    float sum[2]{state[0].sum, state[1].sum};
    if (warp < ActiveWarps) {
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            sum[hi] += __shfl_xor_sync(0xffffffffu, sum[hi], 2);
            sum[hi] += __shfl_xor_sync(0xffffffffu, sum[hi], 4);
            sum[hi] += __shfl_xor_sync(0xffffffffu, sum[hi], 8);
        }
    }

    if constexpr (!Prefix && ActiveWarps > 1) {
        sparse_gqa_sync<Warps>();
        if (warp < ActiveWarps) {
            if (qp == 0 && (lane & 2) == 0) {
                s.stat_max[warp * 8 + m0] = maximum[0];
                s.stat_max[warp * 8 + m1] = maximum[1];
                s.stat_sum[warp * 8 + m0] = sum[0];
                s.stat_sum[warp * 8 + m1] = sum[1];
            }
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int h = (i & 2) ? m1 : m0;
                    const int d = dt * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
                    s.partial[(warp * 8 + h) * 256 + d] = acc[dt][i];
                }
            }
        }
        sparse_gqa_sync<Warps>();
        if (warp != 0 || q >= total || q >= first + packed) return;
        for (int h = 0; h < 8; ++h) {
            float m_comb = -CUDART_INF_F;
#pragma unroll
            for (int w = 0; w < ActiveWarps; ++w) m_comb = fmaxf(m_comb, s.stat_max[w * 8 + h]);
            float weights[ActiveWarps];
            float s_comb = 0.0f;
#pragma unroll
            for (int w = 0; w < ActiveWarps; ++w) {
                weights[w] = softmax_log2_state_weight(s.stat_max[w * 8 + h], s.stat_sum[w * 8 + h],
                                                       m_comb);
                s_comb += weights[w] * s.stat_sum[w * 8 + h];
            }
            float vals[8]{};
#pragma unroll
            for (int w = 0; w < ActiveWarps; ++w) {
                const float4 lo = common::load_vec<float4>(s.partial + (w * 8 + h) * 256 + lane * 8);
                const float4 hi =
                    common::load_vec<float4>(s.partial + (w * 8 + h) * 256 + lane * 8 + 4);
                vals[0] += weights[w] * lo.x;
                vals[1] += weights[w] * lo.y;
                vals[2] += weights[w] * lo.z;
                vals[3] += weights[w] * lo.w;
                vals[4] += weights[w] * hi.x;
                vals[5] += weights[w] * hi.y;
                vals[6] += weights[w] * hi.z;
                vals[7] += weights[w] * hi.w;
            }
            if (direct) {
                if (live) {
                    const float inv = __frcp_rn(s_comb);
#pragma unroll
                    for (int j = 0; j < 8; ++j) vals[j] *= inv;
                    sparse_gqa_store_vector(a, q, first_head + h, vals);
                } else {
                    common::store_vec(a.out + (q * a.query_heads + first_head + h) * 256 + lane * 8,
                                      make_uint4(0u, 0u, 0u, 0u));
                }
            } else {
                const auto row = a.partial_row(q, split, first_head + h);
                common::store_vec(a.numerator + row * 256 + lane * 8,
                                  make_float4(vals[0], vals[1], vals[2], vals[3]));
                common::store_vec(a.numerator + row * 256 + lane * 8 + 4,
                                  make_float4(vals[4], vals[5], vals[6], vals[7]));
                if (lane == 0) {
                    a.maximum[row] = m_comb;
                    a.sum[row]     = s_comb;
                }
            }
        }
        return;
    }

    if (warp >= ActiveWarps || q >= total || q >= first + packed) return;
    if (direct) {
        if (live) {
            const float inv[2]{__frcp_rn(sum[0]), __frcp_rn(sum[1])};
            store_hmma_direct(a, q, first_head, acc, inv, m0, m1, qp, lane);
        } else {
            for (int i = lane; i < 8 * 128; i += 32) {
                *reinterpret_cast<unsigned*>(a.out + (q * a.query_heads + first_head + i / 128) * 256 +
                                             (i % 128) * 2) = 0;
            }
        }
        return;
    }
    store_hmma_partial(a, q, split, first_head, acc, maximum, sum, m0, m1, qp, lane);
}

template <int N, int Warps, bool Vector, bool Prefix, bool Ragged>
__launch_bounds__(Warps * 32, 1) __global__ void sparse_gqa_volta_hmma_kernel(
    const __grid_constant__ SparseGqaKernelArguments<GeometryQ16, Ragged> a, int slab_queries) {
    constexpr int MaxQueries = Prefix ? Warps : 1;
    constexpr int MaxNK      = Prefix ? N : 32;
    extern __shared__ __align__(16) unsigned char smem[];
    auto& s = *reinterpret_cast<VoltaGqaStorage<N, Warps, MaxQueries, MaxNK>*>(smem);
    const auto group =
        std::int64_t(a.group_query(Prefix ? blockIdx.x : sparse_gqa_group_block(a, blockIdx.x)));
    constexpr int Queries = Prefix ? Warps : 1;
    auto first            = a.begin + group * (Prefix ? Queries : 1);
    int packed            = Prefix ? Queries : 1;
    if constexpr (Prefix) {
        const int leading = (slab_queries - 1) % Queries + 1;
        first             = a.begin + (group ? leading + (group - 1) * Queries : 0);
        if (!group) packed = leading;
    }
    const int head = a.group_head(Prefix ? blockIdx.x : sparse_gqa_group_block(a, blockIdx.x));
    if constexpr (Prefix) {
        if (sparse_gqa_all_selected<Queries>(a, first, packed)) {
            sparse_gqa_volta_hmma_body<N, Warps, Vector, true>(a, s, first, head, blockIdx.y,
                                                               packed);
        } else {
            const auto total = std::int64_t(a.tokens) * a.batch;
            for (int i = 0; i < packed && first + i < total; ++i) {
                sparse_gqa_volta_hmma_body<N, Warps, Vector, false>(a, s, first + i, head,
                                                                    blockIdx.y);
                sparse_gqa_sync<Warps>();
            }
        }
    } else {
        sparse_gqa_volta_hmma_body<N, Warps, Vector, false>(
            a, s, first, head, sparse_gqa_split(a, blockIdx.x, blockIdx.y));
    }
}

// ---------- Volta Native HMMA.884 BlockUnion (8 queries sharing KV loads & dequant) ----------

template <bool Ragged>
__global__ void classify_tiles_volta(
    const __grid_constant__ SparseGqaKernelArguments<GeometryQ16, Ragged> a, int queries,
    int limit) {
    const int tid = threadIdx.x, m = tid / 32, lane = tid % 32;
    const int offset = blockIdx.x * UnionTile::queries;
    const int n      = min(UnionTile::queries, queries - offset);
    const auto first = a.begin + offset;
    auto& tile       = a.union_tiles[blockIdx.x];
    if (!a.same_segment(first, first + n)) {
        if (!tid) tile.count = UnionTile::fallback;
        return;
    }
    const auto q        = first + m;
    const auto work     = m < n ? a.work(q) : SparseGqaWork{};
    const unsigned live = __syncthreads_or(work.size > 0);
    if (!live) {
        if (!tid) {
            tile.count = 0;
            tile.live  = 0;
        }
        return;
    }
    if (__syncthreads_and(work.count == work.complete && work.size <= 2048)) {
        if (!tid) tile.count = UnionTile::dense;
        return;
    }
#if NINFER_TARGET_V100
    // Union capacity above the classic 2048-slot hash range: grow the table and
    // the hash window together. Worst-case occupancy is capacity + one 32-lane
    // round (8 warps x 32 inserts = 256) before the overflow check fires, so
    // 4096 slots can never fill and the linear probe always terminates.
    constexpr int slots     = 4096;
    constexpr int slot_bits = 12;
#else
    constexpr int slots     = 2048;
    constexpr int slot_bits = 11;
#endif
    __shared__ int ids[slots], used, written;
    __shared__ unsigned masks[slots], active;
    for (int i = tid; i < slots; i += blockDim.x) {
        ids[i]   = -1;
        masks[i] = 0;
    }
    if (!tid) {
        used = written = 0;
        active         = 0;
    }
    __syncthreads();
    if (!lane && work.size) atomicOr(&active, 1u << m);
    const int tail = work.size % 4;
    for (int base = 0; base < 513; base += 32) {
        const int i = base + lane;
        if (i < work.count || (i == work.count && tail)) {
            const int id = i == work.count               ? work.complete
                           : work.count == work.complete ? i
                                                         : a.ids[q * 512 + i];
            const unsigned mask =
                (0x01010101u << m) & (i == work.count ? ~0u >> ((4 - tail) * 8) : ~0u);
            unsigned slot = (unsigned(id) * 2654435761u) >> (32 - slot_bits);
            for (;;) {
                const int prior = atomicCAS(&ids[slot], -1, id);
                if (prior == -1 || prior == id) {
                    if (prior == -1) atomicAdd(&used, 1);
                    atomicOr(&masks[slot], mask);
                    break;
                }
                slot = (slot + 1) % slots;
            }
        }
        __syncthreads();
        if (used > limit) {
            if (!tid) tile.count = UnionTile::fallback;
            return;
        }
        __syncthreads();
    }
    for (int i = tid; i < slots; i += blockDim.x) {
        const unsigned occupied = __ballot_sync(~0u, ids[i] >= 0);
        int base                = 0;
        if (!lane && occupied) base = atomicAdd(&written, __popc(occupied));
        base = __shfl_sync(~0u, base, 0);
        if (ids[i] >= 0)
            tile.blocks[base + __popc(occupied & ((1u << lane) - 1u))] = {ids[i], masks[i]};
    }
    if (!tid) {
        tile.count = used;
        tile.live  = active;
    }
}

struct VoltaUnionStorage {
    static constexpr int N        = 32;
    static constexpr int Warps    = 8;
    static constexpr int VTStride = N + 8;
    alignas(16) std::uint16_t q[Warps * 8 * 256];
    union {
        alignas(16) std::uint16_t k[N * 256];
        alignas(16) std::uint16_t vt[256 * VTStride];
    };
    alignas(16) half p[Warps][8][N + 8];
    // Double-buffered tile resolution, per the wide-attention prefetch route: the tile
    // in flight reads buffer t & 1 while the same tile's resolver fills the other one
    // for t + 1, so the union-block and page-table gathers of t + 1 overlap the QK and
    // PV of t instead of stalling every thread at the head of the tile.
    std::int64_t addr_k[2][N / 4];
    std::int64_t addr_v[2][N / 4];
    std::int64_t addr_ks[2][N / 4];
    std::int64_t addr_vs[2][N / 4];
    unsigned mask[2][N / 4];
};

// Raw FP8 bytes of one union tile held in registers between issue (a tile ahead, as
// the reference wide kernel prefetches keys) and dequant+store. K: two 16-byte chunks
// per thread; V: one chunk each of its two rows. The scale byte travels with its chunk.
struct VoltaUnionPrefetch {
    uint4 k[2];
    uint4 v[2];
    unsigned char scale[4];
};

template <bool Dense, bool Vector, bool Ragged>
__launch_bounds__(256, 1) __global__ void qsa_volta_hmma_union_kernel(
    const __grid_constant__ SparseGqaKernelArguments<GeometryQ16, Ragged> a, int queries) {
    constexpr int N        = VoltaUnionStorage::N;
    constexpr int Warps    = VoltaUnionStorage::Warps;
    constexpr int VTStride = VoltaUnionStorage::VTStride;
    constexpr int ChunkMask = (N / 8) - 1;
    extern __shared__ __align__(16) unsigned char smem[];
    auto& s = *reinterpret_cast<VoltaUnionStorage*>(smem);

    const int group = (queries + 7) / 8 - 1 - int(blockIdx.x);
    const int head  = int(blockIdx.z);
    const int count = a.union_tiles[group].count;
    if (Dense ? count != UnionTile::dense : count < 0) return;

    const int offset      = group * 8;
    const auto first      = a.begin + offset;
    const int packed      = min(8, queries - offset);
    const auto last       = a.packet_end(first, packed);
    const int lane        = threadIdx.x & 31;
    const int warp        = threadIdx.x >> 5;
    const int qp          = (lane >> 2) & 3;
    const int r           = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int m0          = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int m1          = m0 | 2;
    const auto q          = first + warp;
    const unsigned active = Dense ? ~0u : a.union_tiles[group].live;
    const bool live       = (q < last) && ((active >> warp) & 1u);
    const int position    = Dense && live ? a.positions[q] : -1;
    const int end         = Dense ? (last > first ? a.positions[last - 1] + 1 : 0) : count * 4;
    const int first_head  = head * 8;

    sparse_gqa_prepare_query<kFp8Storage, Warps, Warps, 8, 8>(a, first, last, head, s.q, active);

    constexpr float scale = common::kLog2E / 16;
    float acc[8][8]{};
    OnlineSoftmaxRow state[2];

    const int tiles = (end + N - 1) / N;
    const int low   = int(blockIdx.y) * tiles / a.splits * N;
    const int high  = min(end, (int(blockIdx.y) + 1) * tiles / a.splits * N);
    const int q_row = warp * 8 + r;

    // Wide-route tile pipeline (ported from the reference cooperative wide kernel's
    // prefetch-a-head route): the union-block and page-table gather for tile t + 1 is
    // issued at the head of tile t and consumed after its QK, the raw FP8 bytes of
    // tile t + 1 are loaded into registers during tile t's PV, and only one barrier
    // separates the K store from the QK. Every product, softmax step and stored bit
    // below is the previous kernel's; only the movement of data moved earlier.
    const int split_tiles = (high - low + N - 1) / N;
    const std::int64_t table_base = std::int64_t(a.table_row(first)) * a.table_stride;
    const int res_i       = threadIdx.x;
    const bool res_slot   = res_i < N / 4;
    uint2 blk_word        = make_uint2(0xffffffffu, 0u); // .x == -1: no block for this thread
    std::int64_t res_page = 0;
    std::int32_t res_id   = -1;
    unsigned res_mem      = 0;

    // Membership of one row of the tile resolved in buffer `buf`.
    const auto present_row = [&](int buf, int row) {
        return Dense || (((s.mask[buf][row >> 2] >> ((row & 3) * 8)) & 0xffu) != 0u);
    };

    // Resolver pipeline for the tile after next; threads 0..N/4-1 own one four-token
    // block each. load_blk fires the union-block word a whole tile before it is read,
    // issue_table reads it without a stall and fires the page-table load, and the
    // consume after the QK writes the addresses. In steady state neither global load
    // latency is exposed; the first tile still resolves synchronously.
    const auto load_blk = [&](int k0_blk) {
        if constexpr (!Dense) {
            if (res_slot) {
                if (k0_blk + 4 * res_i < end) {
                    const int ordinal = k0_blk / 4 + res_i;
                    blk_word =
                        *reinterpret_cast<const uint2*>(&a.union_tiles[group].blocks[ordinal]);
                } else {
                    blk_word = make_uint2(0xffffffffu, 0u);
                }
            }
        }
    };
    const auto issue_table = [&](int k0_tbl) {
        if (!res_slot) return;
        if constexpr (Dense) {
            if (k0_tbl + 4 * res_i < end) {
                res_id   = k0_tbl / 4 + res_i;
                res_page = a.tables[table_base + res_id / 16];
            } else {
                res_id = -1;
            }
        } else {
            const int id = static_cast<int>(blk_word.x);
            if (id >= 0) {
                res_id   = id;
                res_mem  = blk_word.y;
                res_page = a.tables[table_base + id / 16];
            } else {
                res_id = -1;
            }
        }
    };
    const auto resolve_consume = [&](int buf) {
        if (!res_slot) return;
        if (res_id >= 0) {
            const int row = (res_id % 16) * 4;
            s.addr_k[buf][res_i]  = res_page + row * a.key.row + head * a.key.head;
            s.addr_v[buf][res_i]  = res_page + row * a.value.row + head * a.value.head;
            s.addr_ks[buf][res_i] = res_page + row * a.key_scale.row + head * a.key_scale.head;
            s.addr_vs[buf][res_i] = res_page + row * a.value_scale.row + head * a.value_scale.head;
            if constexpr (!Dense) s.mask[buf][res_i] = res_mem;
        } else if constexpr (!Dense) {
            s.mask[buf][res_i] = 0u;
        }
    };

    // Issue tile k0_next's K and V FP8 bytes (and their scale bytes) into registers,
    // the same rows, chunks and validity the synchronous loaders checked.
    VoltaUnionPrefetch regs;
    const auto issue_kv = [&](int k0_next, int buf) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = threadIdx.x + it * (Warps * 32);
            const int row = idx >> 4;
            const int d   = (idx & 15) * 16;
            if (k0_next + row < end && present_row(buf, row)) {
                const int blk = row >> 2;
                const int off = row & 3;
                regs.k[it]    = load_u16_bytes<Vector>(
                    a.key.data + s.addr_k[buf][blk] + off * a.key.row + d);
                regs.scale[it] =
                    a.key_scale.data[s.addr_ks[buf][blk] + off * a.key_scale.row + (d >> 7)];
            }
        }
        const int idx  = threadIdx.x;
        const int row0 = (idx >> 4) * 2;
        const int row1 = row0 + 1;
        const int d    = (idx & 15) * 16;
        const int blk  = row0 >> 2;
        const int off0 = row0 & 3;
        const int off1 = row1 & 3;
        const int sg   = d >> 7;
        if (k0_next + row0 < end && present_row(buf, row0)) {
            regs.v[0] = load_u16_bytes<Vector>(
                a.value.data + s.addr_v[buf][blk] + off0 * a.value.row + d);
            regs.scale[2] =
                a.value_scale.data[s.addr_vs[buf][blk] + off0 * a.value_scale.row + sg];
        }
        if (k0_next + row1 < end && present_row(buf, row1)) {
            regs.v[1] = load_u16_bytes<Vector>(
                a.value.data + s.addr_v[buf][blk] + off1 * a.value.row + d);
            regs.scale[3] =
                a.value_scale.data[s.addr_vs[buf][blk] + off1 * a.value_scale.row + sg];
        }
    };

    // Dequantize and store the registers into the K tile: the synchronous loader's
    // body with the global load replaced by the prefetched bytes.
    const auto store_k = [&](int k0, int cur) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = threadIdx.x + it * (Warps * 32);
            const int row = idx >> 4;
            const int d   = (idx & 15) * 16;
            auto* dst0    = s.k + row * 256 + common::swizzle_xor_64(row, d);
            auto* dst1    = s.k + row * 256 + common::swizzle_xor_64(row, d + 8);
            if (k0 + row < end && present_row(cur, row)) {
                uint4 lo, hi;
                volta_fp8_dequant_16(regs.k[it], regs.scale[it], lo, hi);
                common::store_vec(dst0, lo);
                common::store_vec(dst1, hi);
            } else {
                common::store_vec(dst0, make_uint4(0u, 0u, 0u, 0u));
                common::store_vec(dst1, make_uint4(0u, 0u, 0u, 0u));
            }
        }
    };
    // The same for the transposed V tile.
    const auto store_v = [&](int k0, int cur) {
        const int idx  = threadIdx.x;
        const int row0 = (idx >> 4) * 2;
        const int row1 = row0 + 1;
        const int d    = (idx & 15) * 16;
        uint4 lo0{}, hi0{}, lo1{}, hi1{};
        if (k0 + row0 < end && present_row(cur, row0))
            volta_fp8_dequant_16(regs.v[0], regs.scale[2], lo0, hi0);
        if (k0 + row1 < end && present_row(cur, row1))
            volta_fp8_dequant_16(regs.v[1], regs.scale[3], lo1, hi1);
        const int pk = (((row0 >> 3) ^ ((d >> 4) & ChunkMask)) << 3) | (row0 & 7);
        const unsigned w0[8]{lo0.x, lo0.y, lo0.z, lo0.w, hi0.x, hi0.y, hi0.z, hi0.w};
        const unsigned w1[8]{lo1.x, lo1.y, lo1.z, lo1.w, hi1.x, hi1.y, hi1.z, hi1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned p0 = __byte_perm(w0[j], w1[j], 0x5410);
            const unsigned p1 = __byte_perm(w0[j], w1[j], 0x7632);
            *reinterpret_cast<unsigned*>(&s.vt[(d + 2 * j + 0) * VTStride + pk]) = p0;
            *reinterpret_cast<unsigned*>(&s.vt[(d + 2 * j + 1) * VTStride + pk]) = p1;
        }
    };

    // The first tile resolves synchronously (its chain has no earlier work to hide
    // behind), then its bytes go to registers so the loop body is uniform.
    if (split_tiles > 0) {
        load_blk(low);
        issue_table(low);
        resolve_consume(0);
        __syncthreads();
        issue_kv(low, 0);
        if (split_tiles > 1) load_blk(low + N);
    }

    for (int t = 0; t < split_tiles; ++t) {
        const int k0  = low + t * N;
        const int cur = t & 1;
        const int nxt = cur ^ 1;
        store_k(k0, cur);
        if (t + 1 < split_tiles) issue_table(k0 + N);
        __syncthreads();

        float score[8]{};
        for (int d = 0; d < 256; d += 8) {
            const uint4 qv = *reinterpret_cast<const uint4*>(
                s.q + q_row * 256 + common::swizzle_xor_64(q_row, d));
            const int kr   = qp * 8 + r;
            const uint4 kv = *reinterpret_cast<const uint4*>(
                s.k + kr * 256 + common::swizzle_xor_64(kr, d));
            volta_qpn_mma(score, qv.x, qv.y, kv.x, kv.y);
            volta_qpn_mma(score, qv.z, qv.w, kv.z, kv.w);
        }
        if (t + 1 < split_tiles) resolve_consume(nxt);

        float maximum[2]{-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int local_k = qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
            if constexpr (Dense) {
                if (k0 + local_k > position) score[i] = -CUDART_INF_F;
            } else {
                if (k0 + local_k >= end ||
                    !(s.mask[cur][local_k >> 2] & (1u << (8 * (local_k & 3) + warp))))
                    score[i] = -CUDART_INF_F;
            }
            const int hi = (i >> 1) & 1;
            maximum[hi]  = fmaxf(maximum[hi], score[i]);
        }
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            maximum[hi] = fmaxf(maximum[hi], __shfl_xor_sync(0xffffffffu, maximum[hi], 2));
            maximum[hi] = fmaxf(maximum[hi], __shfl_xor_sync(0xffffffffu, maximum[hi], 4));
            maximum[hi] = fmaxf(maximum[hi], __shfl_xor_sync(0xffffffffu, maximum[hi], 8));
        }
        const float alpha[2]{state[0].update(maximum[0], scale),
                             state[1].update(maximum[1], scale)};

        float tile_sum[2]{};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int hi      = (i >> 1) & 1;
            const int local_k = qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
            const float p     = state[hi].probability(score[i], scale);
            tile_sum[hi] += p;
            s.p[warp][hi ? m1 : m0][local_k] = __float2half_rn(p);
        }
        state[0].accumulate(alpha[0], tile_sum[0]);
        state[1].accumulate(alpha[1], tile_sum[1]);
        __syncthreads();

        store_v(k0, cur);
        __syncthreads();

        if (t + 1 < split_tiles) {
            issue_kv(k0 + N, nxt);
            if (t + 2 < split_tiles) load_blk(k0 + 2 * N);
        }

#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[dt][i] *= alpha[(i >> 1) & 1];
        }
        for (int k8 = 0; k8 < N; k8 += 8) {
            const uint4 pv    = *reinterpret_cast<const uint4*>(&s.p[warp][r][k8]);
            const int k_chunk = k8 >> 3;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int col_d = dt * 32 + qp * 8 + r;
                const int pk    = ((k_chunk ^ ((col_d >> 4) & ChunkMask)) << 3);
                const uint4 vv  = *reinterpret_cast<const uint4*>(&s.vt[col_d * VTStride + pk]);
                volta_qpn_mma(acc[dt], pv.x, pv.y, vv.x, vv.y);
                volta_qpn_mma(acc[dt], pv.z, pv.w, vv.z, vv.w);
            }
        }
        // The K and V tiles share one shared-memory union, and the next tile's K store
        // lands at the head of the following iteration with no barrier of its own; this
        // one separates the previous PV's reads of the V tile from that store, exactly
        // as the synchronous kernel's first barrier did.
        __syncthreads();
    }

    float maximum[2]{state[0].maximum * scale, state[1].maximum * scale};
    float sum[2]{state[0].sum, state[1].sum};
#pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
        sum[hi] += __shfl_xor_sync(0xffffffffu, sum[hi], 2);
        sum[hi] += __shfl_xor_sync(0xffffffffu, sum[hi], 4);
        sum[hi] += __shfl_xor_sync(0xffffffffu, sum[hi], 8);
    }

    if (a.numerator) {
        if (!live) return;
        store_hmma_partial(a, q, int(blockIdx.y), first_head, acc, maximum, sum, m0, m1, qp, lane);
        return;
    }
    if (warp >= packed) return;
    if (!live) {
        for (int i = lane; i < 8 * 128; i += 32) {
            *reinterpret_cast<unsigned*>(a.out + (q * a.query_heads + first_head + i / 128) * 256 +
                                         (i % 128) * 2) = 0;
        }
        return;
    }
    const float inv[2]{__frcp_rn(sum[0]), __frcp_rn(sum[1])};
    store_hmma_direct(a, q, first_head, acc, inv, m0, m1, qp, lane);
}

// ---------- Volta Native HMMA.884 Fallback, prefetch-pipelined ----------
//
// The synchronous fallback body (sparse_gqa_volta_hmma_body<N=64, Warps=2>)
// resolves, loads K, scores QK, loads V, and accumulates PV per 64-token tile
// with four barriers and zero overlap of global-load latency: 2 CTAs/SM at
// 42,880 B of shared memory, so only 4 warps/SM hide the gathers. This
// variant ports the union kernel's wide-route pipeline (qsa_volta_hmma_union_kernel
// above) onto the single-query fallback:
//   - double-buffered tile resolution, so tile t+1's ids -> page-table gathers
//     overlap tile t's QK and PV instead of stalling every thread at the tile
//     head (the ids load fires a whole tile ahead, the table load one tile);
//   - register prefetch of tile t+1's raw K/V FP8 bytes (and scale bytes),
//     issued during tile t's PV and dequantized into shared memory at the top
//     of t+1, so the K and V load latency hides behind the previous tile's
//     MMA work;
//   - 128 threads (4 warps) so the load loops run 8 K chunks / 4 V row-pairs
//     per thread instead of 16 / 8, doubling per-CTA load parallelism; the
//     storage grows to 43,392 B, which still admits 2 CTAs/SM (86,784 B of
//     96 KiB), lifting the SMEM-bound occupancy from 4 to 8 warps/SM.
// QK, softmax, PV, and the two-warp partial combine keep the synchronous
// body's exact arithmetic: each of the two active warps still scores its own
// 32 keys, the online-softmax update order per tile is unchanged, and the
// combine loop order is unchanged, so the output is bit-identical. Every
// product, softmax step and stored bit below is the synchronous kernel's;
// only the movement of data moved earlier.

struct VoltaFallbackPipeStorage {
    static constexpr int N           = 64;
    static constexpr int Warps       = 4;       // CTA width: load loops + barriers
    static constexpr int ActiveWarps = 2;       // QK/PV width: arithmetic unchanged
    static constexpr int VTStride    = N + 8;
    alignas(16) std::uint16_t q[8 * 256];
    union {
        alignas(16) std::uint16_t k[N * 256];
        alignas(16) std::uint16_t vt[256 * VTStride];
        alignas(16) float partial[2 * 8 * 256];
    };
    alignas(16) half p[ActiveWarps][8][32 + 8];
    // Double-buffered tile resolution, per the union kernel's resolver route.
    std::int64_t addr_k[2][N / 4];
    std::int64_t addr_v[2][N / 4];
    std::int64_t addr_ks[2][N / 4];
    std::int64_t addr_vs[2][N / 4];
    float stat_max[2 * 8];
    float stat_sum[2 * 8];
};

// Raw FP8 bytes of one fallback tile held in registers between issue (a tile
// ahead) and dequant+store. K: eight 16-byte chunks per thread (1024 chunks /
// 128 threads); V: four row-pairs x two chunks (512 row-pair chunks / 128
// threads). The scale byte travels with its chunk.
struct VoltaFallbackPipePrefetch {
    uint4 k[8];
    uint4 v[8]; // [2 * it + row] for it < 4
    unsigned char scale[16]; // K: [it]; V: [8 + 2 * it + row]
};

template <bool Vector, bool Ragged>
__launch_bounds__(128, 2) __global__ void qsa_volta_hmma_fallback_pipe_kernel(
    const __grid_constant__ SparseGqaKernelArguments<GeometryQ16, Ragged> a) {
    constexpr int N           = VoltaFallbackPipeStorage::N;
    constexpr int Warps       = VoltaFallbackPipeStorage::Warps;
    constexpr int ActiveWarps = VoltaFallbackPipeStorage::ActiveWarps;
    constexpr int VTStride    = VoltaFallbackPipeStorage::VTStride;
    constexpr int ChunkMask   = (N / 8) - 1;
    const int q_local = a.group_query(blockIdx.x);
    if (a.union_tiles[q_local / UnionTile::queries].count != UnionTile::fallback) return;
    extern __shared__ __align__(16) unsigned char smem[];
    auto& s = *reinterpret_cast<VoltaFallbackPipeStorage*>(smem);

    const auto first     = a.begin + q_local;
    const int  head       = a.group_head(blockIdx.x);
    const int split      = int(blockIdx.y);
    const int lane       = threadIdx.x & 31;
    const int warp       = threadIdx.x >> 5;
    const int qp         = (lane >> 2) & 3;
    const int r          = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int m0         = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int m1         = m0 | 2;
    const auto total     = std::int64_t(a.tokens) * a.batch;
    const auto last      = a.packet_end(first, 1);
    const int first_head = head * 8;
    const bool live      = first < last;

    auto work = a.work(first);
    const bool direct =
        !a.numerator || (a.direct_single && work.size && work.splits == 1);
    if (direct && split) return;
    if (!work.size) {
        if (!a.numerator) {
            for (int i = threadIdx.x; i < 8 * 128; i += Warps * 32) {
                const auto dstq = first + i / (8 * 128);
                if (dstq < total) {
                    *reinterpret_cast<unsigned*>(
                        a.out + (dstq * a.query_heads + first_head + (i / 128) % 8) * 256 +
                        (i % 128) * 2) = 0;
                }
            }
        }
        return;
    }
    if (split >= work.splits) return;

    const int start    = split * work.tiles / work.splits * N;
    const int end      = min(work.size, (split + 1) * work.tiles / work.splits * N);
    const int position = end - 1;

    sparse_gqa_prepare_query<kFp8Storage, Warps, 1, 8, 8>(a, first, last, head, s.q);

    constexpr float scale = common::kLog2E / 16;
    float acc[8][8]{};
    OnlineSoftmaxRow state[2];

    const int q_row  = r;
    const int k_base = warp * 32;

    // Pipeline plumbing, per the union kernel's wide route. The resolver owns
    // one four-token block per thread (16 blocks per tile); load_blk fires the
    // selection-ids load a whole tile before it is read, issue_table reads it
    // without a stall and fires the page-table load, and resolve_consume after
    // the QK writes the addresses. In steady state neither global-load latency
    // is exposed; the first tile still resolves synchronously.
    const int split_tiles = (end - start + N - 1) / N;
    const std::int64_t table_base = std::int64_t(a.table_row(first)) * a.table_stride;
    const int res_i      = threadIdx.x;
    const bool res_slot  = res_i < N / 4;
    int          blk_word = -1; // this thread's block id (-1: none)
    std::int64_t res_page = 0;
    std::int32_t res_id   = -1;

    // The synchronous resolver's id mapping for one block of this query's own
    // selection (no membership mask: the fallback consumes the query's blocks).
    const auto load_blk = [&](int k0_blk) {
        if (res_slot) {
            if (k0_blk + 4 * res_i < end) {
                const int ordinal = k0_blk / 4 + res_i;
                blk_word = ordinal == work.count         ? work.complete
                           : work.count == work.complete ? ordinal
                                                         : a.ids[first * 512 + ordinal];
            } else {
                blk_word = -1;
            }
        }
    };
    const auto issue_table = [&](int k0_tbl) {
        if (!res_slot) return;
        const int id = blk_word;
        if (id >= 0) {
            res_id   = id;
            res_page = a.tables[table_base + id / 16];
        } else {
            res_id = -1;
        }
    };
    const auto resolve_consume = [&](int buf) {
        if (!res_slot) return;
        if (res_id >= 0) {
            const int row = (res_id % 16) * 4;
            s.addr_k[buf][res_i]  = res_page + row * a.key.row + head * a.key.head;
            s.addr_v[buf][res_i]  = res_page + row * a.value.row + head * a.value.head;
            s.addr_ks[buf][res_i] = res_page + row * a.key_scale.row + head * a.key_scale.head;
            s.addr_vs[buf][res_i] = res_page + row * a.value_scale.row + head * a.value_scale.head;
        }
        // res_id < 0: the block lies entirely past end; the load loops zero
        // those rows on their k0 + row < end guard, so stale addresses are
        // never read (the synchronous resolver left them untouched as well).
    };

    // Issue tile k0_next's K and V FP8 bytes (and their scale bytes) into
    // registers, the same rows, chunks and validity the synchronous loaders
    // checked (always-present: only the end guard applies).
    VoltaFallbackPipePrefetch regs;
    const auto issue_kv = [&](int k0_next, int buf) {
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = threadIdx.x + it * (Warps * 32);
            const int row = idx >> 4;
            const int d   = (idx & 15) * 16;
            if (k0_next + row < end) {
                const int blk = row >> 2;
                const int off = row & 3;
                regs.k[it] = load_u16_bytes<Vector>(
                    a.key.data + s.addr_k[buf][blk] + off * a.key.row + d);
                regs.scale[it] =
                    a.key_scale.data[s.addr_ks[buf][blk] + off * a.key_scale.row + (d >> 7)];
            }
        }
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx  = threadIdx.x + it * (Warps * 32);
            const int row0 = (idx >> 4) * 2;
            const int row1 = row0 + 1;
            const int d    = (idx & 15) * 16;
            const int blk  = row0 >> 2;
            const int off0 = row0 & 3;
            const int off1 = row1 & 3;
            const int sg   = d >> 7;
            if (k0_next + row0 < end) {
                regs.v[2 * it] = load_u16_bytes<Vector>(
                    a.value.data + s.addr_v[buf][blk] + off0 * a.value.row + d);
                regs.scale[8 + 2 * it] =
                    a.value_scale.data[s.addr_vs[buf][blk] + off0 * a.value_scale.row + sg];
            }
            if (k0_next + row1 < end) {
                regs.v[2 * it + 1] = load_u16_bytes<Vector>(
                    a.value.data + s.addr_v[buf][blk] + off1 * a.value.row + d);
                regs.scale[8 + 2 * it + 1] =
                    a.value_scale.data[s.addr_vs[buf][blk] + off1 * a.value_scale.row + sg];
            }
        }
    };

    // Dequantize and store the registers into the K tile: the synchronous
    // loader's body with the global load replaced by the prefetched bytes.
    const auto store_k = [&](int k0) {
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = threadIdx.x + it * (Warps * 32);
            const int row = idx >> 4;
            const int d   = (idx & 15) * 16;
            auto* dst0    = s.k + row * 256 + common::swizzle_xor_64(row, d);
            auto* dst1    = s.k + row * 256 + common::swizzle_xor_64(row, d + 8);
            if (k0 + row < end) {
                uint4 lo, hi;
                volta_fp8_dequant_16(regs.k[it], regs.scale[it], lo, hi);
                common::store_vec(dst0, lo);
                common::store_vec(dst1, hi);
            } else {
                common::store_vec(dst0, make_uint4(0u, 0u, 0u, 0u));
                common::store_vec(dst1, make_uint4(0u, 0u, 0u, 0u));
            }
        }
    };

    // The same for the transposed V tile.
    const auto store_v = [&](int k0) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx  = threadIdx.x + it * (Warps * 32);
            const int row0 = (idx >> 4) * 2;
            const int row1 = row0 + 1;
            const int d    = (idx & 15) * 16;
            uint4 lo0{}, hi0{}, lo1{}, hi1{};
            if (k0 + row0 < end)
                volta_fp8_dequant_16(regs.v[2 * it], regs.scale[8 + 2 * it], lo0, hi0);
            if (k0 + row1 < end)
                volta_fp8_dequant_16(regs.v[2 * it + 1], regs.scale[8 + 2 * it + 1], lo1, hi1);
            const int pk = (((row0 >> 3) ^ ((d >> 4) & ChunkMask)) << 3) | (row0 & 7);
            const unsigned w0[8]{lo0.x, lo0.y, lo0.z, lo0.w, hi0.x, hi0.y, hi0.z, hi0.w};
            const unsigned w1[8]{lo1.x, lo1.y, lo1.z, lo1.w, hi1.x, hi1.y, hi1.z, hi1.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned p0 = __byte_perm(w0[j], w1[j], 0x5410);
                const unsigned p1 = __byte_perm(w0[j], w1[j], 0x7632);
                *reinterpret_cast<unsigned*>(&s.vt[(d + 2 * j + 0) * VTStride + pk]) = p0;
                *reinterpret_cast<unsigned*>(&s.vt[(d + 2 * j + 1) * VTStride + pk]) = p1;
            }
        }
    };

    // The first tile resolves synchronously (its chain has no earlier work to
    // hide behind), then its bytes go to registers so the loop body is uniform.
    if (split_tiles > 0) {
        load_blk(start);
        issue_table(start);
        resolve_consume(0);
        __syncthreads();
        issue_kv(start, 0);
        if (split_tiles > 1) load_blk(start + N);
    }

    for (int t = 0; t < split_tiles; ++t) {
        const int k0  = start + t * N;
        const int nxt = (t + 1) & 1;
        store_k(k0);
        if (t + 1 < split_tiles) issue_table(k0 + N);
        __syncthreads();

        float alpha[2]{1.0f, 1.0f};
        if (warp < ActiveWarps) {
            float score[8]{};
            for (int d = 0; d < 256; d += 8) {
                const uint4 qv = *reinterpret_cast<const uint4*>(
                    s.q + q_row * 256 + common::swizzle_xor_64(q_row, d));
                const int kr   = k_base + qp * 8 + r;
                const uint4 kv = *reinterpret_cast<const uint4*>(
                    s.k + kr * 256 + common::swizzle_xor_64(kr, d));
                volta_qpn_mma(score, qv.x, qv.y, kv.x, kv.y);
                volta_qpn_mma(score, qv.z, qv.w, kv.z, kv.w);
            }
            if (t + 1 < split_tiles) resolve_consume(nxt);

            float maximum[2]{-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int local_k = qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
                if (k0 + k_base + local_k > position) score[i] = -CUDART_INF_F;
                const int hi = (i >> 1) & 1;
                maximum[hi]  = fmaxf(maximum[hi], score[i]);
            }
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                maximum[hi] = fmaxf(maximum[hi], __shfl_xor_sync(0xffffffffu, maximum[hi], 2));
                maximum[hi] = fmaxf(maximum[hi], __shfl_xor_sync(0xffffffffu, maximum[hi], 4));
                maximum[hi] = fmaxf(maximum[hi], __shfl_xor_sync(0xffffffffu, maximum[hi], 8));
            }
            alpha[0] = state[0].update(maximum[0], scale);
            alpha[1] = state[1].update(maximum[1], scale);

            float tile_sum[2]{};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int hi      = (i >> 1) & 1;
                const int local_k = qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
                const float p     = state[hi].probability(score[i], scale);
                tile_sum[hi] += p;
                s.p[warp][hi ? m1 : m0][local_k] = __float2half_rn(p);
            }
            state[0].accumulate(alpha[0], tile_sum[0]);
            state[1].accumulate(alpha[1], tile_sum[1]);
        }
        __syncthreads();

        store_v(k0);
        __syncthreads();

        if (t + 1 < split_tiles) {
            issue_kv(k0 + N, nxt);
            if (t + 2 < split_tiles) load_blk(k0 + 2 * N);
        }

        if (warp < ActiveWarps) {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[dt][i] *= alpha[(i >> 1) & 1];
            }
            for (int k8 = 0; k8 < 32; k8 += 8) {
                const uint4 pv    = *reinterpret_cast<const uint4*>(&s.p[warp][r][k8]);
                const int k_chunk = (k_base + k8) >> 3;
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    const int col_d = dt * 32 + qp * 8 + r;
                    const int pk    = ((k_chunk ^ ((col_d >> 4) & ChunkMask)) << 3);
                    const uint4 vv  = *reinterpret_cast<const uint4*>(&s.vt[col_d * VTStride + pk]);
                    volta_qpn_mma(acc[dt], pv.x, pv.y, vv.x, vv.y);
                    volta_qpn_mma(acc[dt], pv.z, pv.w, vv.z, vv.w);
                }
            }
        }
        // The K and V tiles share one shared-memory union, and the next tile's
        // K store lands at the head of the following iteration with no barrier
        // of its own; this one separates the previous PV's reads of the V tile
        // from that store, exactly as the synchronous kernel's first barrier did.
        __syncthreads();
    }

    float maximum[2]{state[0].maximum * scale, state[1].maximum * scale};
    float sum[2]{state[0].sum, state[1].sum};
    if (warp < ActiveWarps) {
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            sum[hi] += __shfl_xor_sync(0xffffffffu, sum[hi], 2);
            sum[hi] += __shfl_xor_sync(0xffffffffu, sum[hi], 4);
            sum[hi] += __shfl_xor_sync(0xffffffffu, sum[hi], 8);
        }
    }

    // The synchronous body's ActiveWarps > 1 epilogue, verbatim: the two
    // active warps park their partials in the (now free) K/V union and warp 0
    // combines them with the same softmax-log2 weights in the same order.
    __syncthreads();
    if (warp < ActiveWarps) {
        if (qp == 0 && (lane & 2) == 0) {
            s.stat_max[warp * 8 + m0] = maximum[0];
            s.stat_max[warp * 8 + m1] = maximum[1];
            s.stat_sum[warp * 8 + m0] = sum[0];
            s.stat_sum[warp * 8 + m1] = sum[1];
        }
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = (i & 2) ? m1 : m0;
                const int d = dt * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
                s.partial[(warp * 8 + h) * 256 + d] = acc[dt][i];
            }
        }
    }
    __syncthreads();
    if (warp != 0 || first >= total) return; // packed == 1: q >= first + packed is never true
    for (int h = 0; h < 8; ++h) {
        float m_comb = -CUDART_INF_F;
#pragma unroll
        for (int w = 0; w < ActiveWarps; ++w) m_comb = fmaxf(m_comb, s.stat_max[w * 8 + h]);
        float weights[ActiveWarps];
        float s_comb = 0.0f;
#pragma unroll
        for (int w = 0; w < ActiveWarps; ++w) {
            weights[w] = softmax_log2_state_weight(s.stat_max[w * 8 + h], s.stat_sum[w * 8 + h],
                                                   m_comb);
            s_comb += weights[w] * s.stat_sum[w * 8 + h];
        }
        float vals[8]{};
#pragma unroll
        for (int w = 0; w < ActiveWarps; ++w) {
            const float4 lo = common::load_vec<float4>(s.partial + (w * 8 + h) * 256 + lane * 8);
            const float4 hi =
                common::load_vec<float4>(s.partial + (w * 8 + h) * 256 + lane * 8 + 4);
            vals[0] += weights[w] * lo.x;
            vals[1] += weights[w] * lo.y;
            vals[2] += weights[w] * lo.z;
            vals[3] += weights[w] * lo.w;
            vals[4] += weights[w] * hi.x;
            vals[5] += weights[w] * hi.y;
            vals[6] += weights[w] * hi.z;
            vals[7] += weights[w] * hi.w;
        }
        if (direct) {
            if (live) {
                const float inv = __frcp_rn(s_comb);
#pragma unroll
                for (int j = 0; j < 8; ++j) vals[j] *= inv;
                sparse_gqa_store_vector(a, first, first_head + h, vals);
            } else {
                common::store_vec(a.out + (first * a.query_heads + first_head + h) * 256 + lane * 8,
                                  make_uint4(0u, 0u, 0u, 0u));
            }
        } else {
            const auto row = a.partial_row(first, split, first_head + h);
            common::store_vec(a.numerator + row * 256 + lane * 8,
                              make_float4(vals[0], vals[1], vals[2], vals[3]));
            common::store_vec(a.numerator + row * 256 + lane * 8 + 4,
                              make_float4(vals[4], vals[5], vals[6], vals[7]));
            if (lane == 0) {
                a.maximum[row] = m_comb;
                a.sum[row]     = s_comb;
            }
        }
    }
}

template <bool Vector, bool Ragged>
void launch_block_union_volta(SparseGqaKernelArguments<GeometryQ16, Ragged> a, int queries,
                              cudaStream_t stream) {
    const int groups = (queries + 7) / 8;
    classify_tiles_volta<Ragged><<<groups, 256, 0, stream>>>(a, queries, UnionTile::capacity);
    const auto submit_union = [&]<bool Dense>() {
        constexpr auto kernel = qsa_volta_hmma_union_kernel<Dense, Vector, Ragged>;
        constexpr int bytes   = int(sizeof(VoltaUnionStorage));
        const int shared      = common::prepare_shared<bytes, kernel, true>();
        kernel<<<dim3(groups, a.splits, 2), 256, shared, stream>>>(a, queries);
    };
    submit_union.template operator()<true>();
    submit_union.template operator()<false>();
    {
        constexpr auto kernel = qsa_volta_hmma_fallback_pipe_kernel<Vector, Ragged>;
        constexpr int bytes   = int(sizeof(VoltaFallbackPipeStorage));
        const int shared      = common::prepare_shared<bytes, kernel, true>();
        kernel<<<dim3(queries * 2, a.splits), VoltaFallbackPipeStorage::Warps * 32, shared,
                 stream>>>(a);
    }
    if (a.numerator)
        sparse_gqa_merge_warp_kernel<kFp8Storage, 4, false, true>
            <<<queries * 4, 128, 0, stream>>>(a);
}

template <bool Ragged>
void launch_merge_fp8_q16(SparseGqaKernelArguments<GeometryQ16, Ragged> a, SparseGqaMerge merge,
                          int queries, cudaStream_t stream) {
    switch (merge) {
    case SparseGqaMerge::None:
    case SparseGqaMerge::DimensionPdl:
        return;
    case SparseGqaMerge::Empty:
        sparse_gqa_merge_kernel<kFp8Storage><<<1, 1, 0, stream>>>(a);
        return;
    case SparseGqaMerge::Block:
        sparse_gqa_merge_kernel<kFp8Storage><<<queries * a.query_heads, 128, 0, stream>>>(a);
        return;
    case SparseGqaMerge::Warp4:
        if (queries <= 8) {
            sparse_gqa_merge_warp_kernel<kFp8Storage, 1>
                <<<queries * a.query_heads, 32, 0, stream>>>(a);
        } else if (queries <= 16) {
            sparse_gqa_merge_warp_kernel<kFp8Storage, 2>
                <<<queries * ((a.query_heads + 1) / 2), 64, 0, stream>>>(a);
        } else {
            sparse_gqa_merge_warp_kernel<kFp8Storage, 4>
                <<<queries * ((a.query_heads + 3) / 4), 128, 0, stream>>>(a);
        }
        return;
    case SparseGqaMerge::Warp8:
        sparse_gqa_merge_warp_kernel<kFp8Storage, 8>
            <<<queries * ((a.query_heads + 7) / 8), 256, 0, stream>>>(a);
        return;
    }
}

template <int N, int Warps, bool Vector, bool Prefix, bool Ragged>
void submit_hmma(SparseGqaKernelArguments<GeometryQ16, Ragged> a, int queries,
                 cudaStream_t stream) {
    constexpr int MaxQueries = Prefix ? Warps : 1;
    constexpr int MaxNK      = Prefix ? N : 32;
    constexpr auto kernel    = sparse_gqa_volta_hmma_kernel<N, Warps, Vector, Prefix, Ragged>;
    constexpr int bytes      = int(sizeof(VoltaGqaStorage<N, Warps, MaxQueries, MaxNK>));
    const int shared         = common::prepare_shared<bytes, kernel, true>();
    const int groups         = Prefix ? (queries + Warps - 1) / Warps : queries;
    dim3 grid;
    if constexpr (Ragged && !Prefix) {
        grid = a.adjacent_splits ? dim3(groups * a.kv_heads * a.splits)
                                 : dim3(groups * a.kv_heads, a.splits);
    } else {
        grid = dim3(groups * a.kv_heads, a.splits);
    }
    kernel<<<grid, Warps * 32, shared, stream>>>(a, queries);
}

template <class Arguments>
bool try_launch_impl(Arguments arguments, KvCacheStorage storage, HeadCounts heads,
                     ContextBucket bucket, SparseGqaPlan plan, int queries, bool vector_cache,
                     CudaExecutionView execution) {
    if (storage != kFp8Storage || heads != HeadCounts{16, 2} || plan.key_rows < 32) return false;
    constexpr bool Ragged = std::is_same_v<Arguments, RaggedSparseGqaArguments>;
    const auto launch_plan =
        select_sparse_gqa_launch(storage, heads, bucket, plan,
                                 {arguments.tokens, Ragged ? 1 : arguments.batch, queries,
                                  execution.multiprocessor_count(), vector_cache, Ragged});
    SparseGqaKernelArguments<GeometryQ16, Ragged> a{arguments};
    a.splits = launch_plan.splits;
    if constexpr (Ragged) a.adjacent_splits = launch_plan.adjacent_splits;

    const auto dispatch_vec = [&]<bool Vec>() {
        if (launch_plan.kernel == SparseGqaKernel::BlockUnion) {
            launch_block_union_volta<Vec>(a, queries, execution.stream());
        } else if (plan.instance == SparseGqaInstance::FullPrefix) {
            if (plan.key_rows == 32)
                submit_hmma<32, 2, Vec, true>(a, queries, execution.stream());
            else
                submit_hmma<64, 4, Vec, true>(a, queries, execution.stream());
        } else if (plan.key_rows == 32) {
            submit_hmma<32, 1, Vec, false>(a, queries, execution.stream());
        } else {
            submit_hmma<64, 2, Vec, false>(a, queries, execution.stream());
        }
    };
    if (launch_plan.vector_cache)
        dispatch_vec.template operator()<true>();
    else
        dispatch_vec.template operator()<false>();
    launch_merge_fp8_q16(a, launch_plan.merge, queries, execution.stream());
    return true;
}

} // namespace

bool try_launch_sparse_gqa_volta_hmma(SparseGqaArguments a, KvCacheStorage storage,
                                      HeadCounts heads, ContextBucket bucket, SparseGqaPlan plan,
                                      int queries, bool vector_cache,
                                      CudaExecutionView execution) {
    return try_launch_impl(a, storage, heads, bucket, plan, queries, vector_cache, execution);
}

bool try_launch_sparse_gqa_volta_hmma(RaggedSparseGqaArguments a, KvCacheStorage storage,
                                      HeadCounts heads, ContextBucket bucket, SparseGqaPlan plan,
                                      int queries, bool vector_cache,
                                      CudaExecutionView execution) {
    return try_launch_impl(a, storage, heads, bucket, plan, queries, vector_cache, execution);
}

} // namespace ninfer::ops::detail::qsa
