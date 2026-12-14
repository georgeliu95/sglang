#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <dlpack/dlpack.h>

#include <cstdint>
#include <type_traits>

namespace sglang {
namespace qknorm_rope_sage_pack {

constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kRopeDim = 96;
constexpr uint32_t kRowLanes = 16;
constexpr uint32_t kElems = kHeadDim / kRowLanes;          // 8 bf16 per lane
constexpr uint32_t kRotaryLanes = kRopeDim / kElems;       // 12
constexpr uint32_t kHalfRotaryLanes = kRotaryLanes / 2;    // 6
constexpr int64_t kCosSinStrideBytes = kRopeDim * sizeof(bf16_t);
constexpr uint32_t kQGroup = 32;
constexpr uint32_t kKGroup = 64;
constexpr uint32_t kChunkTokens = 256;
constexpr float kVScaleMax = 2.25f;

using PackedBF16 = packed_t<bf16_t>;
using StorageBF16 = device::AlignedVector<PackedBF16, kElems / 2>;

SGL_DEVICE uint32_t packed_bf16_bits(PackedBF16 v) {
  return reinterpret_cast<const uint32_t&>(v);
}

SGL_DEVICE PackedBF16 packed_bf16_from_bits(uint32_t bits) {
  return reinterpret_cast<const PackedBF16&>(bits);
}

SGL_DEVICE PackedBF16 bf16x2_mul_rn(PackedBF16 a, PackedBF16 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1030 || __CUDA_ARCH__ >= 1200)
  uint32_t out;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(packed_bf16_bits(a)), "r"(packed_bf16_bits(b)));
  return packed_bf16_from_bits(out);
#else
  PackedBF16 out;
  auto& dst = device::unpack(out);
  const auto& lhs = device::unpack(a);
  const auto& rhs = device::unpack(b);
  dst[0] = __hmul_rn(lhs[0], rhs[0]);
  dst[1] = __hmul_rn(lhs[1], rhs[1]);
  return out;
#endif
}

SGL_DEVICE PackedBF16 bf16x2_add_rn(PackedBF16 a, PackedBF16 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1030 || __CUDA_ARCH__ >= 1200)
  uint32_t out;
  asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(packed_bf16_bits(a)), "r"(packed_bf16_bits(b)));
  return packed_bf16_from_bits(out);
#else
  PackedBF16 out;
  auto& dst = device::unpack(out);
  const auto& lhs = device::unpack(a);
  const auto& rhs = device::unpack(b);
  dst[0] = __hadd_rn(lhs[0], rhs[0]);
  dst[1] = __hadd_rn(lhs[1], rhs[1]);
  return out;
#endif
}

SGL_DEVICE PackedBF16 bf16x2_sub_rn(PackedBF16 a, PackedBF16 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1030 || __CUDA_ARCH__ >= 1200)
  uint32_t out;
  asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(packed_bf16_bits(a)), "r"(packed_bf16_bits(b)));
  return packed_bf16_from_bits(out);
#else
  PackedBF16 out;
  auto& dst = device::unpack(out);
  const auto& lhs = device::unpack(a);
  const auto& rhs = device::unpack(b);
  dst[0] = __hsub_rn(lhs[0], rhs[0]);
  dst[1] = __hsub_rn(lhs[1], rhs[1]);
  return out;
#endif
}

SGL_DEVICE int8_t float_to_int8_rn(float x) {
  uint32_t dst;
  asm volatile("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(dst) : "f"(x));
  return reinterpret_cast<const int8_t&>(dst);
}

SGL_DEVICE void floatx4_to_e4m3x4(uint32_t* dest, const float* s0, const float* s1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t lo;
  uint16_t hi;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(s0[0]), "f"(s0[1]));
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(s1[0]), "f"(s1[1]));
  dest[0] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#else
  __trap();
#endif
}

SGL_DEVICE float warp_reduce_max(float val) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, mask));
  }
  return val;
}

template <uint32_t kThreads>
SGL_DEVICE float block_reduce_max(float val) {
  constexpr uint32_t kWarps = kThreads / 32;
  __shared__ float shared[kWarps];
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t wid = threadIdx.x >> 5;
  val = warp_reduce_max(val);
  if (lane == 0) {
    shared[wid] = val;
  }
  __syncthreads();
  if (wid == 0) {
    float v = (lane < kWarps) ? shared[lane] : -1e20f;
    v = warp_reduce_max(v);
    if (lane == 0) {
      shared[0] = v;
    }
  }
  __syncthreads();
  return shared[0];
}

// Bit-exact match to fused_qknorm_rope_half_warp (head_dim=128, rope_dim=96,
// NeoX, BF16, half-width BF16 cos/sin cache, round_norm_before_rope=true).
// Must be called warp-uniformly so all 32 lanes participate in shuffles.
SGL_DEVICE void qknorm_rope_row_bf16(
    StorageBF16& vec,
    const StorageBF16& weight_vec,
    const void* cos_sin_cache_ptr,
    int64_t pos,
    float eps,
    uint32_t row_lane,
    uint32_t partner_lane,
    uint32_t cache_base) {
  using namespace device;

  float part[2] = {0.0f, 0.0f};
#pragma unroll
  for (uint32_t j = 0; j < kElems / 2; ++j) {
    const auto x = cast<fp32x2_t>(vec[j]);
    part[j / 2] += x.x * x.x;
    part[j / 2] += x.y * x.y;
  }
#pragma unroll
  for (uint32_t mask = kRowLanes / 2; mask >= 1; mask >>= 1) {
    part[0] += __shfl_xor_sync(0xffffffffu, part[0], mask);
    part[1] += __shfl_xor_sync(0xffffffffu, part[1], mask);
  }
  const float norm_factor = math::rsqrt((part[0] + part[1]) / static_cast<float>(kHeadDim) + eps);

#pragma unroll
  for (uint32_t j = 0; j < kElems / 2; ++j) {
    const auto x = cast<fp32x2_t>(vec[j]);
    const auto w = cast<fp32x2_t>(weight_vec[j]);
    vec[j] = cast<PackedBF16, fp32x2_t>({x.x * norm_factor * w.x, x.y * norm_factor * w.y});
  }

  StorageBF16 partner_vec;
#pragma unroll
  for (uint32_t j = 0; j < kElems / 2; ++j) {
    uint32_t bits = packed_bf16_bits(vec[j]);
    bits = __shfl_sync(0xffffffffu, bits, partner_lane);
    partner_vec[j] = packed_bf16_from_bits(bits);
  }

  if (row_lane < kRotaryLanes) {
    const auto* cos_ptr =
        static_cast<const bf16_t*>(pointer::offset(cos_sin_cache_ptr, pos * kCosSinStrideBytes));
    const auto* sin_ptr = cos_ptr + (kRopeDim / 2);
    const auto cos_vec = load_as<StorageBF16>(cos_ptr + cache_base, 0);
    const auto sin_vec = load_as<StorageBF16>(sin_ptr + cache_base, 0);
#pragma unroll
    for (uint32_t j = 0; j < kElems / 2; ++j) {
      const PackedBF16 lhs = bf16x2_mul_rn(vec[j], cos_vec[j]);
      const PackedBF16 rhs = bf16x2_mul_rn(partner_vec[j], sin_vec[j]);
      vec[j] = (row_lane < kHalfRotaryLanes) ? bf16x2_sub_rn(lhs, rhs) : bf16x2_add_rn(lhs, rhs);
    }
  }
}

SGL_DEVICE StorageBF16 zero_storage_bf16() {
  StorageBF16 z;
#pragma unroll
  for (uint32_t j = 0; j < kElems / 2; ++j) {
    z[j] = packed_bf16_from_bits(0u);
  }
  return z;
}

SGL_DEVICE void quant_bf16_storage_and_store_int8(
    const StorageBF16& vec,
    float inv_scale,
    uint8_t* dst) {
  using namespace device;
  alignas(8) char4 q[2];
#pragma unroll
  for (uint32_t j = 0; j < 2; ++j) {
    const auto a = cast<fp32x2_t>(vec[2 * j]);
    const auto b = cast<fp32x2_t>(vec[2 * j + 1]);
    q[j] = make_char4(
        float_to_int8_rn(a.x * inv_scale),
        float_to_int8_rn(a.y * inv_scale),
        float_to_int8_rn(b.x * inv_scale),
        float_to_int8_rn(b.y * inv_scale));
  }
  *reinterpret_cast<float2*>(dst) = *reinterpret_cast<const float2*>(&q[0]);
}

// ============================================================================
// Kernel 1A: K-Norm + RoPE (in-place) + k_sum & v_amax chunk partials + tail zero
// ============================================================================

struct KVStatsChunkParams {
  void* __restrict__ k_ptr;
  void* __restrict__ v_ptr;
  const void* __restrict__ k_weight_ptr;
  const void* __restrict__ cos_sin_cache_ptr;
  const void* __restrict__ positions;
  float* __restrict__ k_partial;
  float* __restrict__ v_partial;
  int64_t k_stride_t_bytes;
  int64_t k_stride_h_bytes;
  int64_t v_stride_t_bytes;
  int64_t v_stride_h_bytes;
  uint32_t shard;
  uint32_t local_used;
  uint32_t num_heads;
  uint32_t num_chunks;
  float eps;
};

template <typename IdType, bool kUsePDL>
__global__ void k_norm_rope_sum_v_amax_chunk_kernel(
    const KVStatsChunkParams __grid_constant__ p) {
  using namespace device;
  constexpr uint32_t kHalfWarps = 16;  // 256 threads = 16 half-warps
  const uint32_t chunk_id = blockIdx.x;
  const uint32_t head_id = blockIdx.y;
  const uint32_t hw = threadIdx.x >> 4;
  const uint32_t row_lane = threadIdx.x & 15u;
  const uint32_t row_base = (threadIdx.x & 31u) - row_lane;
  const uint32_t partner_lane =
      row_base + (row_lane < kHalfRotaryLanes ? row_lane + kHalfRotaryLanes
                  : row_lane < kRotaryLanes   ? row_lane - kHalfRotaryLanes
                                              : row_lane);
  const uint32_t cache_base = (row_lane % kHalfRotaryLanes) * kElems;
  const uint32_t chunk_begin = chunk_id * kChunkTokens;

  PDLWaitPrimary<kUsePDL>();

  const auto k_weight_vec = load_as<StorageBF16>(p.k_weight_ptr, row_lane);
  const auto zvec = zero_storage_bf16();
  const uint32_t token_lane = threadIdx.x >> 7;  // 0 = even tokens, 1 = odd tokens
  const uint32_t d_col = threadIdx.x & 127u;
  const uint32_t d_base = row_lane * kElems;
  float lane_ksum = 0.0f;
  float v_amax[kElems];
#pragma unroll
  for (uint32_t e = 0; e < kElems; ++e) {
    v_amax[e] = 0.0f;
  }

  // 4 KiB BF16 staging replays KSumVAmaxPartialKernel's exact 2-lane even/odd FP32 sum order.
  __shared__ alignas(16) union {
    bf16_t k_bf16[kHalfWarps][kHeadDim];
    float f32[kHalfWarps][kHeadDim];
  } smem;

  const auto* pos_arr = static_cast<const IdType*>(p.positions);
  const uint32_t chunk_end = min(chunk_begin + kChunkTokens, p.shard);
  const uint32_t iters = div_ceil(chunk_end - chunk_begin, kHalfWarps);
  for (uint32_t it = 0; it < iters; ++it) {
    const uint32_t iter_base = chunk_begin + it * kHalfWarps;
    const uint32_t t = iter_base + hw;
    const bool in_shard = t < p.shard;
    const bool live = t < p.local_used;

    void* k_row = in_shard ? pointer::offset(p.k_ptr, t * p.k_stride_t_bytes, head_id * p.k_stride_h_bytes) : nullptr;
    void* v_row = in_shard ? pointer::offset(p.v_ptr, t * p.v_stride_t_bytes, head_id * p.v_stride_h_bytes) : nullptr;

    StorageBF16 kvec = live ? load_as<StorageBF16>(k_row, row_lane) : zvec;
    const int64_t pos = live ? static_cast<int64_t>(pos_arr[t]) : 0;

    qknorm_rope_row_bf16(
        kvec, k_weight_vec, p.cos_sin_cache_ptr, pos, p.eps, row_lane, partner_lane, cache_base);

    if (live) {
      store_as<StorageBF16>(k_row, kvec, row_lane);
      store_as<StorageBF16>(&smem.k_bf16[hw][0], kvec, row_lane);
      const StorageBF16 vvec = load_as<StorageBF16>(v_row, row_lane);
#pragma unroll
      for (uint32_t j = 0; j < kElems / 2; ++j) {
        const auto vf = cast<fp32x2_t>(vvec[j]);
        v_amax[2 * j] = fmaxf(v_amax[2 * j], fabsf(vf.x));
        v_amax[2 * j + 1] = fmaxf(v_amax[2 * j + 1], fabsf(vf.y));
      }
    } else {
      store_as<StorageBF16>(&smem.k_bf16[hw][0], zvec, row_lane);
      if (in_shard) {
        store_as<StorageBF16>(k_row, zvec, row_lane);
        store_as<StorageBF16>(v_row, zvec, row_lane);
      }
    }
    __syncthreads();
    const uint32_t valid_w = min(kHalfWarps, chunk_end - iter_base);
    for (uint32_t w = token_lane; w < valid_w; w += 2) {
      lane_ksum += __bfloat162float(smem.k_bf16[w][d_col]);
    }
    __syncthreads();
  }

  const uint64_t partial_base =
      (static_cast<uint64_t>(head_id) * p.num_chunks + chunk_id) * kHeadDim;
  smem.f32[token_lane][d_col] = lane_ksum;
  __syncthreads();
  if (token_lane == 0) {
    p.k_partial[partial_base + d_col] = smem.f32[0][d_col] + smem.f32[1][d_col];
  }
  __syncthreads();

#pragma unroll
  for (uint32_t e = 0; e < kElems; ++e) {
    smem.f32[hw][d_base + e] = v_amax[e];
  }
  __syncthreads();
  if (threadIdx.x < kHeadDim) {
    const uint32_t d = threadIdx.x;
    float m = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kHalfWarps; ++w) {
      m = fmaxf(m, smem.f32[w][d]);
    }
    p.v_partial[partial_base + d] = m;
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// Kernel 1B: Combine k_partial/v_partial + K boundary minmax -> flat send_stats
// ============================================================================

struct KVCombineBoundaryParams {
  const float* __restrict__ k_partial;
  const float* __restrict__ v_partial;
  const void* __restrict__ k_ptr;
  float* __restrict__ send_stats;
  int64_t k_stride_t_bytes;
  int64_t k_stride_h_bytes;
  uint32_t num_heads;
  uint32_t num_chunks;
  uint32_t global_offset;
  uint32_t shard;
  uint32_t used;
};

template <bool kUsePDL>
__global__ void kv_combine_and_boundary_kernel(const KVCombineBoundaryParams __grid_constant__ p) {
  using namespace device;
  const uint32_t h = blockIdx.x;
  const uint32_t d = threadIdx.x;  // 0..127

  PDLWaitPrimary<kUsePDL>();

  const uint64_t pbase = static_cast<uint64_t>(h) * p.num_chunks;
  float ks = 0.0f;
  float vm = 0.0f;
  for (uint32_t c = 0; c < p.num_chunks; ++c) {
    ks += p.k_partial[(pbase + c) * kHeadDim + d];
    vm = fmaxf(vm, p.v_partial[(pbase + c) * kHeadDim + d]);
  }
  const uint64_t stat_numel = static_cast<uint64_t>(p.num_heads) * kHeadDim;
  p.send_stats[h * kHeadDim + d] = ks;
  p.send_stats[stat_numel + h * kHeadDim + d] = vm;

  const uint32_t k_first = p.global_offset / kKGroup;
  const uint32_t k_last = (p.global_offset + p.shard - 1u) / kKGroup;
  const uint32_t groups[2] = {k_first, k_last};
  const uint32_t live_end = min(p.global_offset + p.shard, p.used);
  const uint64_t k_minmax_off = 2 * stat_numel + 2 * static_cast<uint64_t>(p.num_heads);
  const float pos_inf = __int_as_float(0x7f800000);

  for (uint32_t b = 0; b < 2; ++b) {
    const uint32_t g = groups[b];
    const uint32_t lo = max(g * kKGroup, p.global_offset);
    const uint32_t hi = min((g + 1u) * kKGroup, live_end);
    float mn = pos_inf;
    float mx = -pos_inf;
    if (hi > lo) {
      const uint32_t t0 = lo - p.global_offset;
      const uint32_t t1 = hi - p.global_offset;
      for (uint32_t t = t0; t < t1; ++t) {
        const auto* ptr = static_cast<const bf16_t*>(
            pointer::offset(p.k_ptr, t * p.k_stride_t_bytes, h * p.k_stride_h_bytes));
        const float val = __bfloat162float(ptr[d]);
        mn = fminf(mn, val);
        mx = fmaxf(mx, val);
      }
    }
    const uint64_t dst = k_minmax_off + ((static_cast<uint64_t>(h) * 2 + b) * 2) * kHeadDim + d;
    p.send_stats[dst] = mn;
    p.send_stats[dst + kHeadDim] = mx;
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// Kernel 1C (kBoundary=true) & Kernel 2 (kBoundary=false):
// Q-Norm + RoPE + group amax + direct INT8 pack into send_band[band]
// ============================================================================

struct QNormRopePackParams {
  void* __restrict__ q_ptr;
  const void* __restrict__ q_weight_ptr;
  const void* __restrict__ cos_sin_cache_ptr;
  const void* __restrict__ positions;
  const int64_t* __restrict__ send_band_ptrs;
  float* __restrict__ send_stats;
  int64_t q_stride_t_bytes;
  int64_t q_stride_h_bytes;
  uint64_t chunk_bytes;
  uint64_t q_scale_offset;
  uint32_t shard;
  uint32_t local_used;
  uint32_t global_offset;
  uint32_t num_heads;
  uint32_t local_heads;
  uint32_t q_first;
  uint32_t q_touched;
  float eps;
};

template <typename IdType, bool kBoundary, bool kUsePDL>
__global__ void q_norm_rope_pack_kernel(const QNormRopePackParams __grid_constant__ p) {
  using namespace device;
  constexpr uint32_t kThreads = kQGroup * kRowLanes;  // 512
  const uint32_t slot = kBoundary ? ((blockIdx.x == 0) ? 0u : (p.q_touched - 1u)) : (blockIdx.x + 1u);
  const uint32_t head_id = blockIdx.y;
  const uint32_t token_in_group = threadIdx.x >> 4;
  const uint32_t row_lane = threadIdx.x & 15u;
  const uint32_t row_base = (threadIdx.x & 31u) - row_lane;
  const uint32_t partner_lane =
      row_base + (row_lane < kHalfRotaryLanes ? row_lane + kHalfRotaryLanes
                  : row_lane < kRotaryLanes   ? row_lane - kHalfRotaryLanes
                                              : row_lane);
  const uint32_t cache_base = (row_lane % kHalfRotaryLanes) * kElems;

  const uint32_t group_id = p.q_first + slot;
  const uint32_t global_token = group_id * kQGroup + token_in_group;
  const bool valid = global_token >= p.global_offset && global_token < p.global_offset + p.shard;
  const uint32_t local_token = valid ? (global_token - p.global_offset) : 0u;
  const bool live = valid && local_token < p.local_used;

  PDLWaitPrimary<kUsePDL>();

  const auto q_weight_vec = load_as<StorageBF16>(p.q_weight_ptr, row_lane);
  const auto zvec = zero_storage_bf16();
  void* q_row = valid ? pointer::offset(p.q_ptr, local_token * p.q_stride_t_bytes, head_id * p.q_stride_h_bytes) : nullptr;
  StorageBF16 qvec = live ? load_as<StorageBF16>(q_row, row_lane) : zvec;
  const auto* pos_arr = static_cast<const IdType*>(p.positions);
  const int64_t pos = live ? static_cast<int64_t>(pos_arr[local_token]) : 0;

  qknorm_rope_row_bf16(
      qvec, q_weight_vec, p.cos_sin_cache_ptr, pos, p.eps, row_lane, partner_lane, cache_base);
  if (!live) {
    qvec = zvec;
  }

  float amax = 1e-7f;
  if (valid) {
#pragma unroll
    for (uint32_t j = 0; j < kElems / 2; ++j) {
      const auto f = cast<fp32x2_t>(qvec[j]);
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  const float block_amax = block_reduce_max<kThreads>(amax);

  const bool crosses = kBoundary && ((group_id * kQGroup < p.global_offset) ||
                                     ((group_id + 1u) * kQGroup > p.global_offset + p.shard));

  if constexpr (kBoundary) {
    if (threadIdx.x == 0) {
      const uint64_t q_desc_off = 2 * static_cast<uint64_t>(p.num_heads) * kHeadDim;
      p.send_stats[q_desc_off + head_id * 2 + blockIdx.x] = block_amax;
      if (p.q_touched == 1u) {
        p.send_stats[q_desc_off + head_id * 2 + 1] = block_amax;
      }
    }
  }

  if (crosses) {
    if (valid) {
      store_as<StorageBF16>(q_row, qvec, row_lane);
    }
  } else {
    const uint32_t band = head_id % p.local_heads;
    const uint32_t dest = head_id / p.local_heads;
    auto* out = reinterpret_cast<uint8_t*>(p.send_band_ptrs[band]) +
                static_cast<uint64_t>(dest) * p.chunk_bytes;
    if (threadIdx.x == 0) {
      reinterpret_cast<float*>(out + p.q_scale_offset)[slot] = __fdividef(block_amax, 127.0f);
    }
    if (valid) {
      const float inv = __fdividef(127.0f, block_amax);
      quant_bf16_storage_and_store_int8(
          qvec, inv, out + static_cast<uint64_t>(local_token) * kHeadDim + row_lane * kElems);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// Kernel 3A: Finalize global stats from gathered [world, per_rank]
// ============================================================================

struct FinalizeStatsParams {
  const float* __restrict__ gathered;
  bf16_t* __restrict__ k_mean_global;
  float* __restrict__ v_scale_global;
  float* __restrict__ q_boundary_final;
  float* __restrict__ k_boundary_final;
  uint32_t world;
  uint32_t rank;
  uint32_t shard;
  uint32_t used;
  uint32_t num_heads;
  uint32_t per_rank;
};

template <bool kUsePDL>
__global__ void finalize_sage_stats_kernel(const FinalizeStatsParams __grid_constant__ p) {
  using namespace device;
  const uint32_t h = blockIdx.x;
  const uint32_t d = threadIdx.x;  // 0..127
  const uint64_t stat_numel = static_cast<uint64_t>(p.num_heads) * kHeadDim;
  const uint64_t q_desc_off = 2 * stat_numel;
  const uint64_t k_minmax_off = q_desc_off + 2 * static_cast<uint64_t>(p.num_heads);

  PDLWaitPrimary<kUsePDL>();

  float ks = 0.0f;
  float vm = 0.0f;
  if (p.world == 8u) {
    // Match ATen's 4-lane unrolled sum(dim=0) association over 8 rows for bit-exact k_mean_global.
    const uint64_t koff = static_cast<uint64_t>(h) * kHeadDim + d;
    const uint64_t pr = p.per_rank;
    const float a0 = p.gathered[0 * pr + koff] + p.gathered[4 * pr + koff];
    const float a1 = p.gathered[1 * pr + koff] + p.gathered[5 * pr + koff];
    const float a2 = p.gathered[2 * pr + koff] + p.gathered[6 * pr + koff];
    const float a3 = p.gathered[3 * pr + koff] + p.gathered[7 * pr + koff];
    ks = ((a0 + a1) + a2) + a3;
    for (uint32_t r = 0; r < 8u; ++r) {
      vm = fmaxf(vm, p.gathered[static_cast<uint64_t>(r) * pr + stat_numel + koff]);
    }
  } else {
    for (uint32_t r = 0; r < p.world; ++r) {
      const uint64_t base = static_cast<uint64_t>(r) * p.per_rank;
      ks += p.gathered[base + h * kHeadDim + d];
      vm = fmaxf(vm, p.gathered[base + stat_numel + h * kHeadDim + d]);
    }
  }
  const float inv_used = 1.0f / static_cast<float>(p.used);
  const float inv_v_scale_max = 1.0f / kVScaleMax;
  const bf16_t k_mean_bf16 = __float2bfloat16_rn(ks * inv_used);
  p.k_mean_global[h * kHeadDim + d] = k_mean_bf16;
  p.v_scale_global[h * kHeadDim + d] = vm * inv_v_scale_max;

  if (d == 0) {
    const uint32_t my_q_first = (p.rank * p.shard) / kQGroup;
    const uint32_t my_q_last = (p.rank * p.shard + p.shard - 1u) / kQGroup;
    const uint32_t q_bgs[2] = {my_q_first, my_q_last};
    for (uint32_t b = 0; b < 2; ++b) {
      const uint32_t bg = q_bgs[b];
      float merged = 1e-7f;
      for (uint32_t other = 0; other < p.world; ++other) {
        const uint32_t of = (other * p.shard) / kQGroup;
        const uint32_t ol = (other * p.shard + p.shard - 1u) / kQGroup;
        if (bg < of || bg > ol) {
          continue;
        }
        const uint32_t oslot = (bg == of) ? 0u : 1u;
        const float v = p.gathered[static_cast<uint64_t>(other) * p.per_rank + q_desc_off + h * 2 + oslot];
        merged = fmaxf(merged, v);
      }
      p.q_boundary_final[h * 2 + b] = merged;
    }
  }

  const float mean32 = __bfloat162float(k_mean_bf16);
  const uint32_t my_k_first = (p.rank * p.shard) / kKGroup;
  const uint32_t my_k_last = (p.rank * p.shard + p.shard - 1u) / kKGroup;
  const uint32_t k_bgs[2] = {my_k_first, my_k_last};

  for (uint32_t b = 0; b < 2; ++b) {
    const uint32_t bg = k_bgs[b];
    float local_max = 1e-7f;
    for (uint32_t other = 0; other < p.world; ++other) {
      const uint32_t of = (other * p.shard) / kKGroup;
      const uint32_t ol = (other * p.shard + p.shard - 1u) / kKGroup;
      if (bg < of || bg > ol) {
        continue;
      }
      const uint32_t oslot = (bg == of) ? 0u : 1u;
      const uint64_t mbase = static_cast<uint64_t>(other) * p.per_rank + k_minmax_off +
                             ((static_cast<uint64_t>(h) * 2 + oslot) * 2) * kHeadDim + d;
      const float mn = p.gathered[mbase];
      const float mx = p.gathered[mbase + kHeadDim];
      local_max = fmaxf(local_max, fmaxf(mx - mean32, mean32 - mn));
    }
    const float block_max = block_reduce_max<kHeadDim>(local_max);
    if (d == 0) {
      p.k_boundary_final[h * 2 + b] = block_max;
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// Kernel 3B: Pack crossing Q boundary groups + zero surplus Q scale slots
// ============================================================================

struct QuantQBoundaryParams {
  const void* __restrict__ q_ptr;
  const float* __restrict__ q_boundary_final;
  const int64_t* __restrict__ send_band_ptrs;
  int64_t q_stride_t_bytes;
  int64_t q_stride_h_bytes;
  uint64_t chunk_bytes;
  uint64_t q_scale_offset;
  uint32_t shard;
  uint32_t global_offset;
  uint32_t local_heads;
  uint32_t q_first;
  uint32_t q_touched;
  uint32_t q_slots;
};

template <bool kUsePDL>
__global__ void quant_q_boundary_pack_kernel(const QuantQBoundaryParams __grid_constant__ p) {
  using namespace device;
  const uint32_t b = blockIdx.x;
  const uint32_t slot = (b == 0) ? 0u : (p.q_touched - 1u);
  const uint32_t head_id = blockIdx.y;
  const uint32_t group_id = p.q_first + slot;
  const uint32_t band = head_id % p.local_heads;
  const uint32_t dest = head_id / p.local_heads;
  auto* out = reinterpret_cast<uint8_t*>(p.send_band_ptrs[band]) +
              static_cast<uint64_t>(dest) * p.chunk_bytes;

  PDLWaitPrimary<kUsePDL>();

  if (b == 0 && threadIdx.x == 0) {
    auto* scales = reinterpret_cast<float*>(out + p.q_scale_offset);
    for (uint32_t s = p.q_touched; s < p.q_slots; ++s) {
      scales[s] = 0.0f;
    }
  }

  const bool crosses = (group_id * kQGroup < p.global_offset) ||
                       ((group_id + 1u) * kQGroup > p.global_offset + p.shard);
  if (!crosses) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const float amax_final = p.q_boundary_final[head_id * 2 + b];
  if (threadIdx.x == 0) {
    reinterpret_cast<float*>(out + p.q_scale_offset)[slot] = __fdividef(amax_final, 127.0f);
  }
  const uint32_t token_in_group = threadIdx.x >> 4;
  const uint32_t row_lane = threadIdx.x & 15u;
  const uint32_t global_token = group_id * kQGroup + token_in_group;
  if (global_token >= p.global_offset && global_token < p.global_offset + p.shard) {
    const uint32_t local_token = global_token - p.global_offset;
    const void* q_row =
        pointer::offset(p.q_ptr, local_token * p.q_stride_t_bytes, head_id * p.q_stride_h_bytes);
    const StorageBF16 qvec = load_as<StorageBF16>(q_row, row_lane);
    const float inv = __fdividef(127.0f, amax_final);
    quant_bf16_storage_and_store_int8(
        qvec, inv, out + static_cast<uint64_t>(local_token) * kHeadDim + row_lane * kElems);
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// Kernel 4A & 4B: Per-band fused K (in-CTA amax + INT8 pack) & V (FP8 pack)
// ============================================================================

struct QuantKVBandParams {
  const void* __restrict__ k_ptr;
  const void* __restrict__ v_ptr;
  const bf16_t* __restrict__ k_mean_global;
  const float* __restrict__ k_boundary_final;
  const float* __restrict__ v_scale_global;
  uint8_t* __restrict__ send_band;
  int64_t k_stride_t_bytes;
  int64_t k_stride_h_bytes;
  int64_t v_stride_t_bytes;
  int64_t v_stride_h_bytes;
  uint64_t main_bytes;
  uint64_t chunk_bytes;
  uint64_t k_scale_offset;
  uint32_t shard;
  uint32_t global_offset;
  uint32_t used;
  uint32_t local_heads;
  uint32_t band;
  uint32_t k_first;
  uint32_t k_touched;
  uint32_t k_slots;
};

template <bool kUsePDL>
__global__ void quant_k_fused_amax_pack_band_kernel(const QuantKVBandParams __grid_constant__ p) {
  using namespace device;
  constexpr uint32_t kThreads = kKGroup * kRowLanes;  // 1024
  const uint32_t slot = blockIdx.x;
  const uint32_t dest = blockIdx.y;
  const uint32_t head_id = dest * p.local_heads + p.band;
  const uint32_t group_id = p.k_first + slot;
  const uint32_t token_in_group = threadIdx.x >> 4;
  const uint32_t row_lane = threadIdx.x & 15u;
  const uint32_t global_token = group_id * kKGroup + token_in_group;
  const bool valid = global_token >= p.global_offset && global_token < p.global_offset + p.shard;
  const uint32_t local_token = valid ? (global_token - p.global_offset) : 0u;

  PDLWaitPrimary<kUsePDL>();

  float xf[kElems];
  float amax = 1e-7f;
  if (valid) {
    const void* k_row =
        pointer::offset(p.k_ptr, local_token * p.k_stride_t_bytes, head_id * p.k_stride_h_bytes);
    const StorageBF16 kvec = load_as<StorageBF16>(k_row, row_lane);
    const StorageBF16 mvec = load_as<StorageBF16>(p.k_mean_global + head_id * kHeadDim, row_lane);
    const bool live = global_token < p.used;
#pragma unroll
    for (uint32_t j = 0; j < kElems / 2; ++j) {
      const auto kf = cast<fp32x2_t>(kvec[j]);
      const auto mf = cast<fp32x2_t>(mvec[j]);
      const float x0 = kf.x - mf.x;
      const float x1 = kf.y - mf.y;
      xf[2 * j] = x0;
      xf[2 * j + 1] = x1;
      if (live) {
        amax = fmaxf(amax, fmaxf(fabsf(x0), fabsf(x1)));
      }
    }
  }

  const bool crosses = (group_id * kKGroup < p.global_offset) ||
                       ((group_id + 1u) * kKGroup > p.global_offset + p.shard);
  float amax_final;
  if (!crosses) {
    amax_final = block_reduce_max<kThreads>(amax);
  } else {
    amax_final = p.k_boundary_final[head_id * 2 + (slot == 0 ? 0u : 1u)];
  }

  uint8_t* out = p.send_band + static_cast<uint64_t>(dest) * p.chunk_bytes;
  if (threadIdx.x == 0) {
    auto* scales = reinterpret_cast<float*>(out + p.k_scale_offset);
    scales[slot] = __fdividef(amax_final, 127.0f);
    if (slot == 0) {
      for (uint32_t s = p.k_touched; s < p.k_slots; ++s) {
        scales[s] = 0.0f;
      }
    }
  }

  if (valid) {
    const float inv = __fdividef(127.0f, amax_final);
    alignas(8) char4 q[2];
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      q[j] = make_char4(
          float_to_int8_rn(xf[j * 4 + 0] * inv),
          float_to_int8_rn(xf[j * 4 + 1] * inv),
          float_to_int8_rn(xf[j * 4 + 2] * inv),
          float_to_int8_rn(xf[j * 4 + 3] * inv));
    }
    const uint64_t dst_off =
        p.main_bytes + static_cast<uint64_t>(local_token) * kHeadDim + row_lane * kElems;
    *reinterpret_cast<float2*>(out + dst_off) = *reinterpret_cast<const float2*>(&q[0]);
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
__global__ void quant_v_fp8_pack_band_kernel(const QuantKVBandParams __grid_constant__ p) {
  using namespace device;
  const uint64_t pack_id = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t num_packs = static_cast<uint64_t>(p.shard) * kRowLanes;
  if (pack_id >= num_packs) {
    return;
  }
  const uint32_t row_lane = static_cast<uint32_t>(pack_id % kRowLanes);
  const uint32_t local_token = static_cast<uint32_t>(pack_id / kRowLanes);
  const uint32_t dest = blockIdx.y;
  const uint32_t head_id = dest * p.local_heads + p.band;
  const uint32_t d_base = row_lane * kElems;

  PDLWaitPrimary<kUsePDL>();

  const void* v_row =
      pointer::offset(p.v_ptr, local_token * p.v_stride_t_bytes, head_id * p.v_stride_h_bytes);
  const StorageBF16 vvec = load_as<StorageBF16>(v_row, row_lane);
  const float* sptr = p.v_scale_global + head_id * kHeadDim + d_base;
  alignas(16) float sval[kElems];
  *reinterpret_cast<float4*>(&sval[0]) = *reinterpret_cast<const float4*>(sptr);
  *reinterpret_cast<float4*>(&sval[4]) = *reinterpret_cast<const float4*>(sptr + 4);

  float xf[kElems];
#pragma unroll
  for (uint32_t j = 0; j < kElems / 2; ++j) {
    const auto vf = cast<fp32x2_t>(vvec[j]);
    const float am0 = __bfloat162float(__float2bfloat16_rn(sval[2 * j] * kVScaleMax));
    const float am1 = __bfloat162float(__float2bfloat16_rn(sval[2 * j + 1] * kVScaleMax));
    xf[2 * j] = (am0 == 0.0f) ? 0.0f : vf.x * __fdividef(kVScaleMax, am0);
    xf[2 * j + 1] = (am1 == 0.0f) ? 0.0f : vf.y * __fdividef(kVScaleMax, am1);
  }
  alignas(8) uint32_t out_fp8[2];
  floatx4_to_e4m3x4(out_fp8, xf, xf + 2);
  floatx4_to_e4m3x4(out_fp8 + 1, xf + 4, xf + 6);

  uint8_t* out = p.send_band + static_cast<uint64_t>(dest) * p.chunk_bytes + 2 * p.main_bytes +
                 static_cast<uint64_t>(local_token) * kHeadDim + d_base;
  *reinterpret_cast<uint2*>(out) = *reinterpret_cast<const uint2*>(out_fp8);

  PDLTriggerSecondary<kUsePDL>();
}

inline uint32_t q_slots_for(uint32_t shard) {
  return (shard + 2 * kQGroup - 2) / kQGroup;
}

inline uint32_t k_slots_for(uint32_t shard) {
  return (shard + 2 * kKGroup - 2) / kKGroup;
}

inline void chunk_layout(
    uint32_t shard,
    uint64_t& main_bytes,
    uint64_t& q_scale_offset,
    uint64_t& k_scale_offset,
    uint64_t& chunk_bytes) {
  main_bytes = static_cast<uint64_t>(shard) * kHeadDim;
  q_scale_offset = 3 * main_bytes;
  k_scale_offset = q_scale_offset + static_cast<uint64_t>(q_slots_for(shard)) * sizeof(float);
  const uint64_t raw = k_scale_offset + static_cast<uint64_t>(k_slots_for(shard)) * sizeof(float);
  chunk_bytes = (raw + 127u) / 128u * 128u;
}

template <bool kUsePDL>
struct QKNormRopeSagePackOps {
  static void kv_stats_and_q_boundary(
      const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView v,
      const tvm::ffi::TensorView q_weight,
      const tvm::ffi::TensorView k_weight,
      const tvm::ffi::TensorView cos_sin_cache,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView send_band_ptrs,
      const tvm::ffi::TensorView k_partial,
      const tvm::ffi::TensorView v_partial,
      const tvm::ffi::TensorView send_stats,
      int64_t rank,
      int64_t world,
      int64_t used,
      float eps) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    auto id_type = SymbolicDType{};
    auto T = SymbolicSize{"shard"};
    auto H = SymbolicSize{"heads"};
    auto D = SymbolicSize{"dim"};
    D.set_value(kHeadDim);
    auto Qt = SymbolicSize{"qt"};
    auto Qh = SymbolicSize{"qh"};
    auto Kt = SymbolicSize{"kt"};
    auto Kh = SymbolicSize{"kh"};
    auto Vt = SymbolicSize{"vt"};
    auto Vh = SymbolicSize{"vh"};

    TensorMatcher({T, H, D}).with_strides({Qt, Qh, 1}).with_dtype<bf16_t>().with_device(device).verify(q);
    TensorMatcher({T, H, D}).with_strides({Kt, Kh, 1}).with_dtype<bf16_t>().with_device(device).verify(k);
    TensorMatcher({T, H, D}).with_strides({Vt, Vh, 1}).with_dtype<bf16_t>().with_device(device).verify(v);
    TensorMatcher({D}).with_dtype<bf16_t>().with_device(device).verify(q_weight).verify(k_weight);
    TensorMatcher({-1, kRopeDim}).with_dtype<bf16_t>().with_device(device).verify(cos_sin_cache);
    TensorMatcher({T}).with_dtype<int32_t, int64_t>(id_type).with_device(device).verify(positions);

    const uint32_t shard = static_cast<uint32_t>(T.unwrap());
    const uint32_t num_heads = static_cast<uint32_t>(H.unwrap());
    const uint32_t world_u = static_cast<uint32_t>(world);
    const uint32_t rank_u = static_cast<uint32_t>(rank);
    const uint32_t used_u = static_cast<uint32_t>(used);
    const uint32_t local_heads = num_heads / world_u;
    const uint32_t global_offset = rank_u * shard;
    const uint32_t local_used = (used_u > global_offset) ? min(shard, used_u - global_offset) : 0u;
    const uint32_t num_chunks = div_ceil(shard, kChunkTokens);
    const uint32_t q_first = global_offset / kQGroup;
    const uint32_t q_last = (global_offset + shard - 1u) / kQGroup;
    const uint32_t q_touched = q_last - q_first + 1u;

    uint64_t main_bytes, q_scale_offset, k_scale_offset, chunk_bytes;
    chunk_layout(shard, main_bytes, q_scale_offset, k_scale_offset, chunk_bytes);

    const KVStatsChunkParams kv_params{
        .k_ptr = k.data_ptr(),
        .v_ptr = v.data_ptr(),
        .k_weight_ptr = k_weight.data_ptr(),
        .cos_sin_cache_ptr = cos_sin_cache.data_ptr(),
        .positions = positions.data_ptr(),
        .k_partial = static_cast<float*>(k_partial.data_ptr()),
        .v_partial = static_cast<float*>(v_partial.data_ptr()),
        .k_stride_t_bytes = static_cast<int64_t>(Kt.unwrap() * sizeof(bf16_t)),
        .k_stride_h_bytes = static_cast<int64_t>(Kh.unwrap() * sizeof(bf16_t)),
        .v_stride_t_bytes = static_cast<int64_t>(Vt.unwrap() * sizeof(bf16_t)),
        .v_stride_h_bytes = static_cast<int64_t>(Vh.unwrap() * sizeof(bf16_t)),
        .shard = shard,
        .local_used = local_used,
        .num_heads = num_heads,
        .num_chunks = num_chunks,
        .eps = eps,
    };

    const bool is_i32 = id_type.is_type<int32_t>();
    const auto dev = device.unwrap();
    if (is_i32) {
      LaunchKernel(dim3(num_chunks, num_heads), 256, dev)
          .enable_pdl(kUsePDL)(k_norm_rope_sum_v_amax_chunk_kernel<int32_t, kUsePDL>, kv_params);
    } else {
      LaunchKernel(dim3(num_chunks, num_heads), 256, dev)
          .enable_pdl(kUsePDL)(k_norm_rope_sum_v_amax_chunk_kernel<int64_t, kUsePDL>, kv_params);
    }

    const KVCombineBoundaryParams comb_params{
        .k_partial = static_cast<const float*>(k_partial.data_ptr()),
        .v_partial = static_cast<const float*>(v_partial.data_ptr()),
        .k_ptr = k.data_ptr(),
        .send_stats = static_cast<float*>(send_stats.data_ptr()),
        .k_stride_t_bytes = kv_params.k_stride_t_bytes,
        .k_stride_h_bytes = kv_params.k_stride_h_bytes,
        .num_heads = num_heads,
        .num_chunks = num_chunks,
        .global_offset = global_offset,
        .shard = shard,
        .used = used_u,
    };
    LaunchKernel(dim3(num_heads), kHeadDim, dev)
        .enable_pdl(kUsePDL)(kv_combine_and_boundary_kernel<kUsePDL>, comb_params);

    const QNormRopePackParams q_params{
        .q_ptr = q.data_ptr(),
        .q_weight_ptr = q_weight.data_ptr(),
        .cos_sin_cache_ptr = cos_sin_cache.data_ptr(),
        .positions = positions.data_ptr(),
        .send_band_ptrs = static_cast<const int64_t*>(send_band_ptrs.data_ptr()),
        .send_stats = static_cast<float*>(send_stats.data_ptr()),
        .q_stride_t_bytes = static_cast<int64_t>(Qt.unwrap() * sizeof(bf16_t)),
        .q_stride_h_bytes = static_cast<int64_t>(Qh.unwrap() * sizeof(bf16_t)),
        .chunk_bytes = chunk_bytes,
        .q_scale_offset = q_scale_offset,
        .shard = shard,
        .local_used = local_used,
        .global_offset = global_offset,
        .num_heads = num_heads,
        .local_heads = local_heads,
        .q_first = q_first,
        .q_touched = q_touched,
        .eps = eps,
    };
    const uint32_t nb = (q_touched == 1u) ? 1u : 2u;
    if (is_i32) {
      LaunchKernel(dim3(nb, num_heads), kQGroup * kRowLanes, dev)
          .enable_pdl(kUsePDL)(q_norm_rope_pack_kernel<int32_t, true, kUsePDL>, q_params);
    } else {
      LaunchKernel(dim3(nb, num_heads), kQGroup * kRowLanes, dev)
          .enable_pdl(kUsePDL)(q_norm_rope_pack_kernel<int64_t, true, kUsePDL>, q_params);
    }
  }

  static void q_interior_pack(
      const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView q_weight,
      const tvm::ffi::TensorView cos_sin_cache,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView send_band_ptrs,
      int64_t rank,
      int64_t world,
      int64_t used,
      float eps) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    auto id_type = SymbolicDType{};
    auto T = SymbolicSize{"shard"};
    auto H = SymbolicSize{"heads"};
    auto D = SymbolicSize{"dim"};
    D.set_value(kHeadDim);
    auto Qt = SymbolicSize{"qt"};
    auto Qh = SymbolicSize{"qh"};

    TensorMatcher({T, H, D}).with_strides({Qt, Qh, 1}).with_dtype<bf16_t>().with_device(device).verify(q);
    TensorMatcher({D}).with_dtype<bf16_t>().with_device(device).verify(q_weight);
    TensorMatcher({-1, kRopeDim}).with_dtype<bf16_t>().with_device(device).verify(cos_sin_cache);
    TensorMatcher({T}).with_dtype<int32_t, int64_t>(id_type).with_device(device).verify(positions);

    const uint32_t shard = static_cast<uint32_t>(T.unwrap());
    const uint32_t num_heads = static_cast<uint32_t>(H.unwrap());
    const uint32_t world_u = static_cast<uint32_t>(world);
    const uint32_t rank_u = static_cast<uint32_t>(rank);
    const uint32_t used_u = static_cast<uint32_t>(used);
    const uint32_t local_heads = num_heads / world_u;
    const uint32_t global_offset = rank_u * shard;
    const uint32_t local_used = (used_u > global_offset) ? min(shard, used_u - global_offset) : 0u;
    const uint32_t q_first = global_offset / kQGroup;
    const uint32_t q_last = (global_offset + shard - 1u) / kQGroup;
    const uint32_t q_touched = q_last - q_first + 1u;
    if (q_touched <= 2u) {
      return;
    }

    uint64_t main_bytes, q_scale_offset, k_scale_offset, chunk_bytes;
    chunk_layout(shard, main_bytes, q_scale_offset, k_scale_offset, chunk_bytes);

    const QNormRopePackParams q_params{
        .q_ptr = q.data_ptr(),
        .q_weight_ptr = q_weight.data_ptr(),
        .cos_sin_cache_ptr = cos_sin_cache.data_ptr(),
        .positions = positions.data_ptr(),
        .send_band_ptrs = static_cast<const int64_t*>(send_band_ptrs.data_ptr()),
        .send_stats = nullptr,
        .q_stride_t_bytes = static_cast<int64_t>(Qt.unwrap() * sizeof(bf16_t)),
        .q_stride_h_bytes = static_cast<int64_t>(Qh.unwrap() * sizeof(bf16_t)),
        .chunk_bytes = chunk_bytes,
        .q_scale_offset = q_scale_offset,
        .shard = shard,
        .local_used = local_used,
        .global_offset = global_offset,
        .num_heads = num_heads,
        .local_heads = local_heads,
        .q_first = q_first,
        .q_touched = q_touched,
        .eps = eps,
    };
    const auto dev = device.unwrap();
    if (id_type.is_type<int32_t>()) {
      LaunchKernel(dim3(q_touched - 2u, num_heads), kQGroup * kRowLanes, dev)
          .enable_pdl(kUsePDL)(q_norm_rope_pack_kernel<int32_t, false, kUsePDL>, q_params);
    } else {
      LaunchKernel(dim3(q_touched - 2u, num_heads), kQGroup * kRowLanes, dev)
          .enable_pdl(kUsePDL)(q_norm_rope_pack_kernel<int64_t, false, kUsePDL>, q_params);
    }
  }

  static void finalize_and_pack_q_boundary(
      const tvm::ffi::TensorView gathered,
      const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView send_band_ptrs,
      const tvm::ffi::TensorView k_mean_global,
      const tvm::ffi::TensorView v_scale_global,
      const tvm::ffi::TensorView q_boundary_final,
      const tvm::ffi::TensorView k_boundary_final,
      int64_t rank,
      int64_t world,
      int64_t used) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    auto T = SymbolicSize{"shard"};
    auto H = SymbolicSize{"heads"};
    auto D = SymbolicSize{"dim"};
    D.set_value(kHeadDim);
    auto Qt = SymbolicSize{"qt"};
    auto Qh = SymbolicSize{"qh"};
    TensorMatcher({T, H, D}).with_strides({Qt, Qh, 1}).with_dtype<bf16_t>().with_device(device).verify(q);

    const uint32_t shard = static_cast<uint32_t>(T.unwrap());
    const uint32_t num_heads = static_cast<uint32_t>(H.unwrap());
    const uint32_t world_u = static_cast<uint32_t>(world);
    const uint32_t rank_u = static_cast<uint32_t>(rank);
    const uint32_t used_u = static_cast<uint32_t>(used);
    const uint32_t local_heads = num_heads / world_u;
    const uint32_t global_offset = rank_u * shard;
    const uint32_t per_rank = num_heads * (6 * kHeadDim + 2);
    const uint32_t q_first = global_offset / kQGroup;
    const uint32_t q_last = (global_offset + shard - 1u) / kQGroup;
    const uint32_t q_touched = q_last - q_first + 1u;

    uint64_t main_bytes, q_scale_offset, k_scale_offset, chunk_bytes;
    chunk_layout(shard, main_bytes, q_scale_offset, k_scale_offset, chunk_bytes);

    const FinalizeStatsParams f_params{
        .gathered = static_cast<const float*>(gathered.data_ptr()),
        .k_mean_global = static_cast<bf16_t*>(k_mean_global.data_ptr()),
        .v_scale_global = static_cast<float*>(v_scale_global.data_ptr()),
        .q_boundary_final = static_cast<float*>(q_boundary_final.data_ptr()),
        .k_boundary_final = static_cast<float*>(k_boundary_final.data_ptr()),
        .world = world_u,
        .rank = rank_u,
        .shard = shard,
        .used = used_u,
        .num_heads = num_heads,
        .per_rank = per_rank,
    };
    const auto dev = device.unwrap();
    LaunchKernel(dim3(num_heads), kHeadDim, dev)
        .enable_pdl(kUsePDL)(finalize_sage_stats_kernel<kUsePDL>, f_params);

    const QuantQBoundaryParams qb_params{
        .q_ptr = q.data_ptr(),
        .q_boundary_final = static_cast<const float*>(q_boundary_final.data_ptr()),
        .send_band_ptrs = static_cast<const int64_t*>(send_band_ptrs.data_ptr()),
        .q_stride_t_bytes = static_cast<int64_t>(Qt.unwrap() * sizeof(bf16_t)),
        .q_stride_h_bytes = static_cast<int64_t>(Qh.unwrap() * sizeof(bf16_t)),
        .chunk_bytes = chunk_bytes,
        .q_scale_offset = q_scale_offset,
        .shard = shard,
        .global_offset = global_offset,
        .local_heads = local_heads,
        .q_first = q_first,
        .q_touched = q_touched,
        .q_slots = q_slots_for(shard),
    };
    const uint32_t nb = (q_touched == 1u) ? 1u : 2u;
    LaunchKernel(dim3(nb, num_heads), kQGroup * kRowLanes, dev)
        .enable_pdl(kUsePDL)(quant_q_boundary_pack_kernel<kUsePDL>, qb_params);
  }

  static void quant_kv_fused_band(
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView v,
      const tvm::ffi::TensorView k_mean_global,
      const tvm::ffi::TensorView k_boundary_final,
      const tvm::ffi::TensorView v_scale_global,
      const tvm::ffi::TensorView send_band,
      int64_t band,
      int64_t rank,
      int64_t world,
      int64_t used) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    auto T = SymbolicSize{"shard"};
    auto H = SymbolicSize{"heads"};
    auto D = SymbolicSize{"dim"};
    D.set_value(kHeadDim);
    auto Kt = SymbolicSize{"kt"};
    auto Kh = SymbolicSize{"kh"};
    auto Vt = SymbolicSize{"vt"};
    auto Vh = SymbolicSize{"vh"};

    TensorMatcher({T, H, D}).with_strides({Kt, Kh, 1}).with_dtype<bf16_t>().with_device(device).verify(k);
    TensorMatcher({T, H, D}).with_strides({Vt, Vh, 1}).with_dtype<bf16_t>().with_device(device).verify(v);

    const uint32_t shard = static_cast<uint32_t>(T.unwrap());
    const uint32_t num_heads = static_cast<uint32_t>(H.unwrap());
    const uint32_t world_u = static_cast<uint32_t>(world);
    const uint32_t rank_u = static_cast<uint32_t>(rank);
    const uint32_t used_u = static_cast<uint32_t>(used);
    const uint32_t local_heads = num_heads / world_u;
    const uint32_t global_offset = rank_u * shard;
    const uint32_t k_first = global_offset / kKGroup;
    const uint32_t k_last = (global_offset + shard - 1u) / kKGroup;
    const uint32_t k_touched = k_last - k_first + 1u;

    uint64_t main_bytes, q_scale_offset, k_scale_offset, chunk_bytes;
    chunk_layout(shard, main_bytes, q_scale_offset, k_scale_offset, chunk_bytes);

    const QuantKVBandParams kv_params{
        .k_ptr = k.data_ptr(),
        .v_ptr = v.data_ptr(),
        .k_mean_global = static_cast<const bf16_t*>(k_mean_global.data_ptr()),
        .k_boundary_final = static_cast<const float*>(k_boundary_final.data_ptr()),
        .v_scale_global = static_cast<const float*>(v_scale_global.data_ptr()),
        .send_band = static_cast<uint8_t*>(send_band.data_ptr()),
        .k_stride_t_bytes = static_cast<int64_t>(Kt.unwrap() * sizeof(bf16_t)),
        .k_stride_h_bytes = static_cast<int64_t>(Kh.unwrap() * sizeof(bf16_t)),
        .v_stride_t_bytes = static_cast<int64_t>(Vt.unwrap() * sizeof(bf16_t)),
        .v_stride_h_bytes = static_cast<int64_t>(Vh.unwrap() * sizeof(bf16_t)),
        .main_bytes = main_bytes,
        .chunk_bytes = chunk_bytes,
        .k_scale_offset = k_scale_offset,
        .shard = shard,
        .global_offset = global_offset,
        .used = used_u,
        .local_heads = local_heads,
        .band = static_cast<uint32_t>(band),
        .k_first = k_first,
        .k_touched = k_touched,
        .k_slots = k_slots_for(shard),
    };

    const auto dev = device.unwrap();
    LaunchKernel(dim3(k_touched, world_u), kKGroup * kRowLanes, dev)
        .enable_pdl(kUsePDL)(quant_k_fused_amax_pack_band_kernel<kUsePDL>, kv_params);

    const uint32_t v_blocks = div_ceil(shard * kRowLanes, 256u);
    LaunchKernel(dim3(v_blocks, world_u), 256, dev)
        .enable_pdl(kUsePDL)(quant_v_fp8_pack_band_kernel<kUsePDL>, kv_params);
  }
};

}  // namespace qknorm_rope_sage_pack
}  // namespace sglang
