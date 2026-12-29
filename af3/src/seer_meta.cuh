// Gen-2 Per-rg4 SeerAttention (Q11_srK8+886) Producer Metadata & Selector Contract
// Compile-time opt-in ONLY (LF_FL_SP_SEER=0 default => 100% compiled out, SHA-256 bit-exact stock):
//   - spBufDev()   : 1,048,640 B (16 u32 header + 512 * 16 * 32 per-rg4 itemMask[(g * heads + h) * 32 + qt])
//   - buf[0] == 2u : per-rg4 itemMask mode (consumer unions g | (g+1) on PAIR8 tail before popcount)
//   - Producer     : vectorized zero-conflict SMEM reductions emit per-row FP16 qMean (256B) + exact E4M3 K box
//                    (256B {kMin,kMax} via 4-way uint32 LDS.32 + __vminu4/__vmaxu4) directly from Ys SMEM
//                    in parallel with TMA store (0 atomics, 0 cudaMemset, 0 extra SMEM, 0 extra barriers).
//   - v2 Selector  : biasTileK<BIAS_T> + biasMaskK + seerRg4MaskK (defined in flash90_4x4_8_tu.cu),
//                    with per-rg4 uncertain-row dense fallback (LF_FL_SP_SEER_FB_TAU=12 log2 units).
#pragma once

#ifndef LF_FL_SP_SEER
#define LF_FL_SP_SEER 1
#endif
#ifndef LF_FL16_SP_SEER
#define LF_FL16_SP_SEER 0
#endif

#if LF_FL_SP_SEER != 0
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <cstdio>
#include <cstdlib>

#ifndef LF_FL_SP_SEER_K
#define LF_FL_SP_SEER_K 8
#endif
#ifndef LF_FL_SP_SEER_FB_TAU
#define LF_FL_SP_SEER_FB_TAU 12
#endif
#ifndef LF_QK_BALANCE
#define LF_QK_BALANCE 0
#endif
#ifndef LF_TLS
#define LF_TLS thread_local
#endif

namespace seer {

static constexpr int MAX_N     = 2048;
static constexpr int MAX_TILES = 32;
static constexpr int MAX_RG4   = 512;
static constexpr int MAX_H     = 16;
static constexpr size_t SP_BUF_BYTES = (16u + (size_t)MAX_RG4 * MAX_H * MAX_TILES) * sizeof(uint32_t); // 1,048,640 B

// Q/K E4M3 scale contract matching tout90.cuh & goutggin90.cuh (#949 LF_QK_BALANCE):
//   LF_QK_BALANCE==0: Q scaled by 0.25*qs, K scaled by 4.0 -> product 1.0*qs.
//   LF_QK_BALANCE==1: Q scaled by 2.0*qs,  K scaled by 0.5 -> product 1.0*qs (product-invariant).
// Centralized here so any non-reciprocal Q/K scale change updates Seer in one place.
static constexpr float Q_SCALE_FACTOR = LF_QK_BALANCE ? 2.0f : 0.25f;
static constexpr float K_SCALE_FACTOR = LF_QK_BALANCE ? 0.5f : 4.0f;
static constexpr float QK_LOGIT_CORR  = 1.0f / (Q_SCALE_FACTOR * K_SCALE_FACTOR);

__device__ __forceinline__ float e4m3ToF(uint8_t b) {
  __nv_fp8_e4m3 x;
  *reinterpret_cast<uint8_t*>(&x) = b;
  return (float)x;
}

__device__ __forceinline__ void unpackE4m3x4ToF(uint32_t w, float& f0, float& f1, float& f2, float& f3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h01, h23;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h01) : "h"((uint16_t)(w & 0xffffu)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h23) : "h"((uint16_t)(w >> 16)));
  const float2 a = __half22float2(*reinterpret_cast<const half2*>(&h01));
  const float2 b = __half22float2(*reinterpret_cast<const half2*>(&h23));
  f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
#else
  f0 = e4m3ToF((uint8_t)(w & 0xffu));
  f1 = e4m3ToF((uint8_t)((w >> 8) & 0xffu));
  f2 = e4m3ToF((uint8_t)((w >> 16) & 0xffu));
  f3 = e4m3ToF((uint8_t)(w >> 24));
#endif
}

// Fused producer helper 1: FP8 Ys (pkQ=true: SW32 [4h][64][32B]; pkQ=false: SW128 [64][128B]) -> 256B coalesced FP16 qMean.
// 4-way row split + uint32 LDS.32 (16 steps vs 64, 0 SMEM bank conflicts, hardware cvt.rn.f16x2.e4m3x2, FP32 accumulation).
__device__ __forceinline__ void emitQ8(const uint8_t* Ys, half* seerQ, int row, int j0, int n, int T, int c, bool pkQ = true) {
  const int h = c >> 5, lane = c & 31;
  const int d4 = (lane & 7) << 2, rGrp = lane >> 3;
  const int tLen = min(64, n - j0);
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
  if (pkQ) {
    const uint8_t* base = Ys + (h << 11);
#pragma unroll 4
    for (int r = rGrp; r < tLen; r += 4) {
      const uint32_t w = *reinterpret_cast<const uint32_t*>(base + (r << 5) + (d4 ^ (((r >> 2) & 1) << 4)));
      float f0, f1, f2, f3;
      unpackE4m3x4ToF(w, f0, f1, f2, f3);
      s0 += f0; s1 += f1; s2 += f2; s3 += f3;
    }
  } else {
    const int c4 = (h << 5) + d4;
#pragma unroll 4
    for (int r = rGrp; r < tLen; r += 4) {
      const uint32_t w = *reinterpret_cast<const uint32_t*>(Ys + (r << 7) + (c4 ^ ((r & 7) << 4)));
      float f0, f1, f2, f3;
      unpackE4m3x4ToF(w, f0, f1, f2, f3);
      s0 += f0; s1 += f1; s2 += f2; s3 += f3;
    }
  }
#pragma unroll
  for (int o = 8; o <= 16; o <<= 1) {
    s0 += __shfl_xor_sync(0xffffffffu, s0, o);
    s1 += __shfl_xor_sync(0xffffffffu, s1, o);
    s2 += __shfl_xor_sync(0xffffffffu, s2, o);
    s3 += __shfl_xor_sync(0xffffffffu, s3, o);
  }
  const float sv = (rGrp < 2) ? ((rGrp == 0) ? s0 : s1) : ((rGrp == 2) ? s2 : s3);
  seerQ[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 128u + (size_t)((h << 5) + d4 + rGrp)] =
      __float2half_rn(sv / fmaxf((float)tLen, 1.f));
}

#ifndef LF_FL16_SEER_MIN_N
#define LF_FL16_SEER_MIN_N 900
#endif
#ifndef LF_FL16_SEER_K
#define LF_FL16_SEER_K 6
#endif

#if LF_FL16_SP_SEER != 0
// 16-bit Fused producer helper 1: FP16 Ys (pack16=true: SW64 [4h][64][64B]; pack16=false: SW128 2x[64][128B]) -> 256B FP16 qMean.
__device__ __forceinline__ void emitQ16(const uint8_t* Ys, half* seerQ, int row, int j0, int n, int T, int c, bool pack16, float qMul) {
  const int h = c >> 5, lane = c & 31;
  const int d2 = (lane & 15) << 1, rGrp = lane >> 4;
  const int tLen = min(64, n - j0);
  float s0 = 0.f, s1 = 0.f;
  const int chunk = d2 >> 3, sub = (d2 & 7) << 1;
  if (pack16) {
    const uint8_t* base = Ys + (h << 12) + sub;
#pragma unroll 4
    for (int r = rGrp; r < tLen; r += 2) {
      const uint32_t w = *reinterpret_cast<const uint32_t*>(base + (r << 6) + ((chunk ^ ((r >> 1) & 3)) << 4));
      const float2 f = __half22float2(*reinterpret_cast<const half2*>(&w));
      s0 += f.x; s1 += f.y;
    }
  } else {
    const uint8_t* base = Ys + ((h >> 1) << 13) + sub;
    const int ch = ((h & 1) << 2) + chunk;
#pragma unroll 4
    for (int r = rGrp; r < tLen; r += 2) {
      const uint32_t w = *reinterpret_cast<const uint32_t*>(base + (r << 7) + ((ch ^ (r & 7)) << 4));
      const float2 f = __half22float2(*reinterpret_cast<const half2*>(&w));
      s0 += f.x; s1 += f.y;
    }
  }
  s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
  const float sv = (rGrp == 0) ? s0 : s1;
  seerQ[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 128u + (size_t)((h << 5) + d2 + rGrp)] =
      __float2half_rn(sv * (qMul / fmaxf((float)tLen, 1.f)));
}
// 16-bit Fused producer helper 2: FP16 Ys -> 256B coalesced FP16 tile-mean k_mean (stored in seerK buffer).
__device__ __forceinline__ void emitK16(const uint8_t* Ys, uint16_t* seerK, int row, int j0, int n, int T, int c, bool pack16) {
  emitQ16(Ys, reinterpret_cast<half*>(seerK), row, j0, n, T, c, pack16, 1.f);
}
#endif
// Fused producer helper 2: FP8 SW32 Ys [4h][64][32B] -> 256B coalesced exact {kMin, kMax} E4M3.
// 4-way row split + uint32 LDS.32 (16 steps vs 64, 0 SMEM bank conflicts, SIMD sign-magnitude bijection + __vminu4/__vmaxu4).
__device__ __forceinline__ void emitK8(const uint8_t* Ys, uint16_t* seerK, int row, int j0, int n, int T, int c) {
  const int h = c >> 5, lane = c & 31;
  const int d4 = (lane & 7) << 2, rGrp = lane >> 3;
  const int tLen = min(64, n - j0);
  const uint8_t* base = Ys + (h << 11);
  uint32_t mn = 0xffffffffu, mx = 0x00000000u;
#pragma unroll 4
  for (int r = rGrp; r < tLen; r += 4) {
    const uint32_t w = *reinterpret_cast<const uint32_t*>(base + (r << 5) + (d4 ^ (((r >> 2) & 1) << 4)));
    const uint32_t s = w & 0x80808080u;
    const uint32_t m = s - (s >> 7);
    const uint32_t ord = w ^ (m | 0x80808080u);
    mn = __vminu4(mn, ord);
    mx = __vmaxu4(mx, ord);
  }
#pragma unroll
  for (int o = 8; o <= 16; o <<= 1) {
    mn = __vminu4(mn, __shfl_xor_sync(0xffffffffu, mn, o));
    mx = __vmaxu4(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  }
  auto invOrd4 = [](uint32_t ord) __attribute__((always_inline)) -> uint32_t {
    const uint32_t neg = (~ord) & 0x80808080u;
    const uint32_t m = neg - (neg >> 7);
    return ord ^ (m | 0x80808080u);
  };
  const uint32_t bMn4 = invOrd4(mn), bMx4 = invOrd4(mx);
  const uint32_t sh = (uint32_t)(rGrp << 3);
  const uint8_t bMn = (uint8_t)((bMn4 >> sh) & 0xffu);
  const uint8_t bMx = (uint8_t)((bMx4 >> sh) & 0xffu);
  seerK[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 128u + (size_t)((h << 5) + d4 + rGrp)] =
      (uint16_t)bMn | ((uint16_t)bMx << 8);
}

#if !defined(LF_TOUT90_TU) && !defined(LF_GOUT90_TU)
void launchSelectorTU(const half* bias, bool biasT, int n, int stride, int heads,
                      half* qMean, uint16_t* kBox, float* rowLse, float* bMax, uint8_t* tileBad,
                      uint32_t* mask886, uint32_t* spBuf, cudaStream_t stream);
#if LF_FL16_SP_SEER != 0
void launchMeanSelectorTU(const half* bias, bool biasT, int n, int stride, int heads, int topK,
                          half* qMean, const half* kMean, float* rowLse, float* bMax, uint8_t* tileBad,
                          uint32_t* spBuf, cudaStream_t stream);
#endif

inline void ckCuda(cudaError_t e) {
  if (e != cudaSuccess) {
    fprintf(stderr, "seer_meta: %s\n", cudaGetErrorString(e));
    exit(1);
  }
}

struct MetaBuf {
  half*     qMean   = nullptr; // [MAX_N][MAX_TILES][128] FP16 (16 MiB)
  uint16_t* kBox    = nullptr; // [MAX_N][MAX_TILES][128] u16 E4M3 {kMin, kMax} (16 MiB)
  float*    rowLse  = nullptr; // [MAX_H][MAX_N][MAX_TILES] FP32 (4 MiB)
  float*    bMax    = nullptr; // [MAX_H][MAX_TILES][MAX_TILES] FP32 (64 KiB)
  uint8_t*  tileBad = nullptr; // [MAX_H][MAX_TILES][MAX_TILES] (16 KiB)
  uint32_t* mask886 = nullptr; // [MAX_H][MAX_TILES] (2 KiB)
};

inline MetaBuf& metaDev() {
  static LF_TLS MetaBuf m{};
  if (!m.qMean) {
    const size_t elems = (size_t)MAX_N * MAX_TILES * 128u;
    ckCuda(cudaMalloc(&m.qMean,   elems * sizeof(half)));
    ckCuda(cudaMalloc(&m.kBox,    elems * sizeof(uint16_t)));
    ckCuda(cudaMalloc(&m.rowLse,  (size_t)MAX_H * MAX_N * MAX_TILES * sizeof(float)));
    ckCuda(cudaMalloc(&m.bMax,    (size_t)MAX_H * MAX_TILES * MAX_TILES * sizeof(float)));
    ckCuda(cudaMalloc(&m.tileBad, (size_t)MAX_H * MAX_TILES * MAX_TILES * sizeof(uint8_t)));
    ckCuda(cudaMalloc(&m.mask886, (size_t)MAX_H * MAX_TILES * sizeof(uint32_t)));
  }
  return m;
}

inline void launchSelector(const half* bias, bool biasT, int n, int stride, int heads,
                           uint32_t* spBuf, cudaStream_t stream) {
  auto& m = metaDev();
  launchSelectorTU(bias, biasT, n, stride, heads,
                   m.qMean, m.kBox, m.rowLse, m.bMax, m.tileBad, m.mask886, spBuf, stream);
}
#if LF_FL16_SP_SEER != 0
inline void launchMeanSelector(const half* bias, bool biasT, int n, int stride, int heads,
                               uint32_t* spBuf, cudaStream_t stream) {
  auto& m = metaDev();
  launchMeanSelectorTU(bias, biasT, n, stride, heads, LF_FL16_SEER_K,
                       m.qMean, reinterpret_cast<const half*>(m.kBox), m.rowLse, m.bMax, m.tileBad, spBuf, stream);
}
#endif
#endif

}  // namespace seer
#endif
