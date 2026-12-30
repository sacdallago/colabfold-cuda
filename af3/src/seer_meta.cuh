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
#define LF_FL16_SP_SEER 1   // --approx=2, OpenBind-0 in 16 bits; FoldBench, six seeds: DockQ x100 +0.83 [-0.24, +2.06]
#endif
#ifndef LF_FL8_SP_SEER_4K
#define LF_FL8_SP_SEER_4K 1   // --approx=2 in 8 bits; FoldBench, twelve seeds, DockQ x100: OpenBind-0 +0.44 [-0.07, +1.17], Boltz-2 +0.04, RoseTTAFold3 -0.01
#endif
#ifndef LF_FL8_SEER_4K_MIN_N
#define LF_FL8_SEER_4K_MIN_N 900
#endif
#ifndef LF_FL8_SEER_4K_K
#define LF_FL8_SEER_4K_K 6
#endif
// Wide gated pair attention. Bits 1 and 2 select the Mol-1 and OpenDDE
// pairformers. Bit 4 selects Mol-1 MSA blocks' 14-head pair attention.
// Bit 8 selects the Protenix-2 pairformer (eight heads).
#ifndef LF_FL8_SEER_WIDE
#define LF_FL8_SEER_WIDE 0
#endif
// #1366 uses every token in the means. The existing wide selector uses
// alternating tokens with opposite parity on adjacent rows.
#ifndef LF_FL8_SEER_WIDE_ALL
#define LF_FL8_SEER_WIDE_ALL 0
#endif
#ifndef LF_FL8_SEER_WIDE_MIN_N
#define LF_FL8_SEER_WIDE_MIN_N 900
#endif
#ifndef LF_FL8_SEER_WIDE_K
#define LF_FL8_SEER_WIDE_K 6
#endif
#ifndef LF_FL8_SEER_WIDE_REDUX
#define LF_FL8_SEER_WIDE_REDUX 0
#endif
#if LF_FL8_SEER_WIDE && LF_FL8_SEER_WIDE_MIN_N < 700
#error "LF_FL8_SEER_WIDE_MIN_N: the gated kernel's sparse form starts at 700 tokens"
#endif
#if LF_FL8_SEER_WIDE && !LF_FL8_SP_SEER_4K
#error "LF_FL8_SEER_WIDE needs LF_FL8_SP_SEER_4K (the 64-bit tile masks)"
#endif
#ifndef LF_FL16_SEER_WIDE
#define LF_FL16_SEER_WIDE 0
#endif
#ifndef LF_FL16_SEER_WIDE_MODELS
#define LF_FL16_SEER_WIDE_MODELS 7   // 1: protenix2, 2: mol1, 4: opendde
#endif
#ifndef LF_FL16_SEER_WIDE_MIN_N
#define LF_FL16_SEER_WIDE_MIN_N 961
#endif
#ifndef LF_FL16_SEER_WIDE_K
#define LF_FL16_SEER_WIDE_K 6
#endif
#ifndef LF_FL16_SEER_WIDE_STRIDE
#define LF_FL16_SEER_WIDE_STRIDE 4
#endif
#ifndef LF_FL64_SEER
#define LF_FL64_SEER 0
#endif
#ifndef LF_FL64_SEER_PACK
#define LF_FL64_SEER_PACK 0
#endif
#ifndef LF_FL64_SEER_PACK_MIN_N
#define LF_FL64_SEER_PACK_MIN_N 1025
#endif
#define LF_FL64_SEER_ANY (LF_FL64_SEER != 0 || LF_FL64_SEER_PACK != 0)
#ifndef LF_FL64_SEER_MIN_N
#define LF_FL64_SEER_MIN_N 961
#endif
#ifndef LF_FL64_SEER_K
#define LF_FL64_SEER_K 6
#endif
#ifndef LF_FL64_SEER_STRIDE
#define LF_FL64_SEER_STRIDE 4
#endif
#ifndef LF_FL8_SP_SEER_SM100
#define LF_FL8_SP_SEER_SM100 0  // #1355, B200
#endif
#ifndef LF_FL8_SP_SEER_SM12
#define LF_FL8_SP_SEER_SM12 0   // #1359, RTX Blackwell. 2 also opts in to the other C=128 models.
#endif
#ifndef LF_FL_SEER_JOINT
#define LF_FL_SEER_JOINT 0      // 1: fresh-every-call joint per-item softmax-mass selector (F/T policy, --approx=2 only)
#endif
#ifndef LF_FL8_SEER_JOINT_F
#define LF_FL8_SEER_JOINT_F 70  // 8-bit cumulative softmax mass floor (pct)
#endif
#ifndef LF_FL8_SEER_JOINT_T
#define LF_FL8_SEER_JOINT_T 75  // 8-bit marginal tile threshold past floor (mass * tiles >= T/100)
#endif
#ifndef LF_FL16_SEER_JOINT_F
#define LF_FL16_SEER_JOINT_F 70 // 16-bit cumulative softmax mass floor (pct)
#endif
#ifndef LF_FL16_SEER_JOINT_T
#define LF_FL16_SEER_JOINT_T 60 // 16-bit marginal tile threshold past floor (mass * tiles >= T/100)
#endif
#ifndef LF_FL_SEER_JOINT_MIN_K
#define LF_FL_SEER_JOINT_MIN_K 3
#endif
#ifndef LF_FL8_SEER_JOINT_MAX_K
#define LF_FL8_SEER_JOINT_MAX_K 64 // max tiles per item (64 = uncapped WARP F/T policy)
#endif
#ifndef LF_FL16_SEER_JOINT_MAX_K
#define LF_FL16_SEER_JOINT_MAX_K 64 // max tiles per item (64 = uncapped WARP F/T policy)
#endif
// Own-row 64-key tile forcing for 4-head LF_FL_SEER_JOINT (default 3 = both 8-bit & 16-bit own-row pinned,
// matching existing spDiag=2u / WARP C364 OWN=1; bit 0 = 8-bit, bit 1 = 16-bit; 0 disables own-row forcing).
#ifndef LF_FL_SEER_JOINT_OWN
#define LF_FL_SEER_JOINT_OWN 3
#endif
#ifndef LF_FL_SEER_WIDE_JOINT
#define LF_FL_SEER_WIDE_JOINT 0      // 1: joint per-item softmax-mass selector for wide 8-bit (LF_FL8_SEER_WIDE) & 16-bit (LF_FL16_SEER_WIDE)
#endif
#ifndef LF_FL8_SEER_WIDE_JOINT_F
#define LF_FL8_SEER_WIDE_JOINT_F 70  // wide 8-bit cumulative softmax mass floor (pct)
#endif
#ifndef LF_FL8_SEER_WIDE_JOINT_T
#define LF_FL8_SEER_WIDE_JOINT_T 75  // wide 8-bit marginal tile threshold past floor (mass * tiles >= T/100)
#endif
#ifndef LF_FL8_SEER_WIDE_JOINT_MAX_K
#define LF_FL8_SEER_WIDE_JOINT_MAX_K 64
#endif
#ifndef LF_FL16_SEER_WIDE_JOINT_F
#define LF_FL16_SEER_WIDE_JOINT_F 70 // wide 16-bit cumulative softmax mass floor (pct)
#endif
#ifndef LF_FL16_SEER_WIDE_JOINT_T
#define LF_FL16_SEER_WIDE_JOINT_T 60 // wide 16-bit marginal tile threshold past floor (mass * tiles >= T/100)
#endif
#ifndef LF_FL16_SEER_WIDE_JOINT_MAX_K
#define LF_FL16_SEER_WIDE_JOINT_MAX_K 64
#endif
#ifndef LF_FL_SEER_WIDE_JOINT_MIN_K
#define LF_FL_SEER_WIDE_JOINT_MIN_K 3
#endif
#define LF_FL_SEER_MEAN64 (LF_FL_SP_SEER != 0 && (LF_FL16_SP_SEER != 0 || LF_FL8_SP_SEER_4K != 0 || LF_FL16_SEER_WIDE != 0 || LF_FL64_SEER_ANY || LF_FL8_SP_SEER_SM100 || LF_FL8_SP_SEER_SM12))
#if (LF_FL_SEER_JOINT || LF_FL_SEER_WIDE_JOINT) && !LF_FL_SEER_MEAN64
#error "LF_FL_SEER_JOINT / LF_FL_SEER_WIDE_JOINT require LF_FL_SEER_MEAN64"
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
// The metadata selector only launches with four heads. Other paths share SP_BUF_BYTES.
static constexpr int SELECTOR_HEADS = 4;
static constexpr size_t SP_BUF_BYTES = (16u + (size_t)MAX_RG4 * MAX_H * MAX_TILES) * sizeof(uint32_t); // 1,048,640 B
#if LF_FL_SEER_MEAN64
static constexpr int MAX_N16     = 4096;
static constexpr int MAX_TILES16 = 64;
static constexpr int MAX_RG4_16  = 1024;
static constexpr size_t SP_BUF64_BYTES = 16u * sizeof(uint32_t) + (size_t)MAX_RG4_16 * SELECTOR_HEADS * MAX_TILES16 * sizeof(uint64_t); // 2,097,216 B
#endif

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
#define LF_FL16_SEER_MIN_N 961      // (OpenBind-0, H100: the trunk +1.5% at 900 tokens, -5% at 961, -4% at 1,000, -9% at 1,400)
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
template <bool Enabled>
__device__ __forceinline__ void emitK8Hot(const uint8_t* Ys, uint16_t* seerK, int row, int j0, int n, int T, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (Enabled) {
    const int h = c >> 5, lane = c & 31;
    const int d4 = (lane & 7) << 2, rGrp = lane >> 3;
    if (n - j0 < 64) return emitK8(Ys, seerK, row, j0, n, T, c);
    constexpr int tLen = 64;
    const uint8_t* base = Ys + (h << 11);
    auto ordered = [&](int r) {
      const uint32_t w = *reinterpret_cast<const uint32_t*>(base + (r << 5) + (d4 ^ (((r >> 2) & 1) << 4)));
      uint32_t sign;
      asm("prmt.b32 %0, %1, %1, 0xba98;" : "=r"(sign) : "r"(w));
      return w ^ (sign | 0x80808080u);
    };
    // Lanes 0/2 and 1/3 are independent pairs of unsigned 16-bit values.
    uint32_t lo02 = 0xffffffffu, lo13 = 0xffffffffu, hi02 = 0, hi13 = 0;
    // Each u16 selects its high byte regardless of the low-byte tie breaker.
  #pragma unroll 8
    for (int r = rGrp; r < tLen; r += 8) {
      const uint32_t a = ordered(r);
      const uint32_t b = ordered(r + 4);
      lo02 = __vimin3_u16x2(lo02, a << 8, b << 8);
      lo13 = __vimin3_u16x2(lo13, a, b);
      hi02 = __vimax3_u16x2(hi02, a << 8, b << 8);
      hi13 = __vimax3_u16x2(hi13, a, b);
    }
    uint32_t mn = __byte_perm(lo02, lo13, 0x7351), mx = __byte_perm(hi02, hi13, 0x7351);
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
    return;
  }
#endif
  emitK8(Ys, seerK, row, j0, n, T, c);
}
template <bool Enabled>
__device__ __forceinline__ void emitQ8Hot(const uint8_t* Ys, half* seerQ, int row, int j0, int n, int T, int c, bool pkQ = true) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (Enabled) {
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
    // A lane needs one of the four channel sums. Send the other lane its two partials first.
    const bool odd = rGrp & 1;
    const float a = (odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, odd ? s0 : s1, 8);
    const float b = (odd ? s3 : s2) + __shfl_xor_sync(0xffffffffu, odd ? s2 : s3, 8);
    const float sv = (rGrp < 2 ? a : b) + __shfl_xor_sync(0xffffffffu, rGrp < 2 ? b : a, 16);
    seerQ[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 128u + (size_t)((h << 5) + d4 + rGrp)] =
        __float2half_rn(sv / fmaxf((float)tLen, 1.f));
    return;
  }
#endif
  emitQ8(Ys, seerQ, row, j0, n, T, c, pkQ);
}

#if LF_FL8_SP_SEER_4K != 0
// 8-bit Fused producer helper 2b: FP8 SW32 Ys [4h][64][32B] -> 256B coalesced FP16 tile-mean k_mean (stored in seerK buffer).
__device__ __forceinline__ void emitK8Mean(const uint8_t* Ys, uint16_t* seerK, int row, int j0, int n, int T, int c) {
  emitQ8(Ys, reinterpret_cast<half*>(seerK), row, j0, n, T, c, true);
}
#endif

#if !defined(LF_TOUT90_TU) && !defined(LF_GOUT90_TU) && !defined(LF_SEER_KERNEL_TU)
void launchSelectorTU(const half* bias, bool biasT, int n, int stride, int heads,
                      half* qMean, uint16_t* kBox, float* rowLse, float* bMax, uint8_t* tileBad,
                      uint32_t* mask886, uint32_t* spBuf, cudaStream_t stream);
#if LF_FL_SEER_MEAN64
inline LF_TLS uint64_t FL16_CHAIN_FLOOR_MASK = 0ull;
void launchMeanSelectorTU(const half* bias, bool biasT, int n, int stride, int heads, int topK, uint64_t chainFloor,
                          half* qMean, const half* kMean, float* bMax,
                          uint32_t* spBuf, cudaStream_t stream);
#if LF_FL_SEER_JOINT
void launchJointMeanSelectorTU(const half* bias, bool biasT, int n, int stride, int heads,
                               uint32_t spDiag, int massFloorPct, int thrPct, int minKeep, int maxKeep, bool pinLast,
                               uint64_t chainFloor, half* qMean, const half* kMean,
                               float* bMax, uint32_t* spBuf, cudaStream_t stream);
#endif
#if LF_FL16_SEER_WIDE != 0
void launchWide16MeanSelectorTU(const half* qkvg, const half* bias, int n, int rows, int chunkRow0,
                                int stride, int heads, int topK, uint64_t chainFloor,
                                bool qBytes, float qScale, float* bMax, uint32_t* spBuf, cudaStream_t stream);
#endif
#if LF_FL64_SEER != 0
void launchD64MeanSelectorTU(const half* qkvg, const half* bias, int n, int rows, int chunkRow0,
                             int stride, int heads, int topK, uint64_t chainFloor,
                             bool f8, float qScale, float* bMax, uint32_t* spBuf, cudaStream_t stream);
#endif
#if LF_FL64_SEER_PACK != 0
void launchD64PackMeanSelectorTU(const uint8_t* q8, const uint8_t* kvPack, const half* bias,
                                 int n, int stride, int heads, int topK, uint64_t chainFloor,
                                 float qScale, float* bMax, uint32_t* spBuf, cudaStream_t stream);
#endif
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
  float*    rowLse  = nullptr; // [SELECTOR_HEADS][MAX_N][MAX_TILES] FP32 (1 MiB)
  float*    bMax    = nullptr; // [SELECTOR_HEADS][MAX_TILES][MAX_TILES] FP32 (16 KiB)
  uint8_t*  tileBad = nullptr; // [SELECTOR_HEADS][MAX_TILES][MAX_TILES] (4 KiB)
  uint32_t* mask886 = nullptr; // [SELECTOR_HEADS][MAX_TILES] (512 B)
};

inline MetaBuf& metaDev() {
  static LF_TLS MetaBuf m{};
  if (!m.qMean) {
    const size_t elems = (size_t)MAX_N * MAX_TILES * 128u;
    ckCuda(cudaMalloc(&m.qMean,   elems * sizeof(half)));
    ckCuda(cudaMalloc(&m.kBox,    elems * sizeof(uint16_t)));
    ckCuda(cudaMalloc(&m.rowLse,  (size_t)SELECTOR_HEADS * MAX_N * MAX_TILES * sizeof(float)));
    ckCuda(cudaMalloc(&m.bMax,    (size_t)SELECTOR_HEADS * MAX_TILES * MAX_TILES * sizeof(float)));
    ckCuda(cudaMalloc(&m.tileBad, (size_t)SELECTOR_HEADS * MAX_TILES * MAX_TILES * sizeof(uint8_t)));
    ckCuda(cudaMalloc(&m.mask886, (size_t)SELECTOR_HEADS * MAX_TILES * sizeof(uint32_t)));
  }
  return m;
}

inline void launchSelector(const half* bias, bool biasT, int n, int stride, int heads,
                           uint32_t* spBuf, cudaStream_t stream) {
  auto& m = metaDev();
  launchSelectorTU(bias, biasT, n, stride, heads,
                   m.qMean, m.kBox, m.rowLse, m.bMax, m.tileBad, m.mask886, spBuf, stream);
}
#if LF_FL_SEER_MEAN64
struct MetaBuf16 {
  half*     qMean   = nullptr; // [MAX_N16][MAX_TILES16][128] FP16 (64 MiB)
  half*     kMean   = nullptr; // [MAX_N16][MAX_TILES16][128] FP16 (64 MiB)
  float*    bMax    = nullptr; // [4][MAX_TILES16][MAX_TILES16] FP32 (64 KiB)
  uint32_t* spBuf64 = nullptr; // 16 u32 header + [MAX_RG4_16][4][64] u64 (2.1 MiB)
};
#if LF_FL8_SP_SEER_SM100 || LF_FL8_SP_SEER_SM12
bool meanSelectorBlackwellReady(int cc);
void launchMeanSelectorBlackwellTU(const half* bias, int n, int rows, int stride, int topK, uint64_t chainFloor,
                                    bool computeBias, half* qMean, const half* kMean, float* bMax,
                                    uint32_t* spBuf, cudaStream_t stream);
#endif
inline MetaBuf16& metaDev16() {
  static LF_TLS MetaBuf16 m{};
  return m;
}
#if LF_FL8_SEER_WIDE
// One allocation on the first eager packed call. Bias maxima precede the masks [ceil(n/4)][heads][64].
// Both stacks use the same stream, so each launch can reuse the maximum
// allocation. Match each enabled head count exactly, never by capacity.
struct MetaWide {
  float* bMax = nullptr;
  uint32_t* sp = nullptr;
  int n = 0, heads = 0, msaHeads = 0;
  bool (*prepare)(int, int, int) = nullptr;
  bool ready(int length, int h) {
    if (length != n || (h != heads && h != msaHeads)) return false;
    if (sp) return true;
    const auto alloc = prepare;
    prepare = nullptr;  // No retries after a refusal or inside capture.
    return alloc && alloc(n, heads, msaHeads);
  }
};
inline MetaWide& metaWide() { static LF_TLS MetaWide m{}; return m; }
void launchWideSelectorTU(const uint8_t* q8, const uint8_t* kv, const half* bias, int n, int stride, int heads, int topK,
                          uint64_t chainFloor, float* bMax, uint32_t* spBuf, cudaStream_t stream);
#endif
inline bool launchMeanSelector(const half* bias, bool biasT, int n, int stride, int heads, cudaStream_t stream,
                               int minN = LF_FL16_SEER_MIN_N, int topK = LF_FL16_SEER_K) {
  auto& m = metaDev16();
  if (!m.spBuf64 || !bias || heads != SELECTOR_HEADS || n < minN || n > MAX_N16 ||
      stride < n || (n + 63) / 64 < 4) return false;
  launchMeanSelectorTU(bias, biasT, n, stride, heads, topK, FL16_CHAIN_FLOOR_MASK,
                       m.qMean, m.kMean, m.bMax, m.spBuf64, stream);
  return true;
}
#if LF_FL_SEER_JOINT
inline bool launchJointMeanSelector(const half* bias, bool biasT, int n, int stride, int heads,
                                    bool is8, cudaStream_t stream,
                                    int minN = LF_FL16_SEER_MIN_N) {
  auto& m = metaDev16();
  if (!m.spBuf64 || !bias || heads != SELECTOR_HEADS || n < minN || n > MAX_N16 ||
      stride < n || (n + 63) / 64 < 4) return false;
  const int massFloorPct = is8 ? LF_FL8_SEER_JOINT_F : LF_FL16_SEER_JOINT_F;
  const int thrPct       = is8 ? LF_FL8_SEER_JOINT_T : LF_FL16_SEER_JOINT_T;
  const int maxKeep      = is8 ? LF_FL8_SEER_JOINT_MAX_K : LF_FL16_SEER_JOINT_MAX_K;
  const int last         = ((n - 1) & 63) + 1;
  const uint32_t spDiag  = ((LF_FL_SEER_JOINT_OWN & (is8 ? 1 : 2)) != 0) ? 2u : 0u;
  // Match consumer tail-tile pinning: 8-bit pins tiles-1 for LAST<64 (last<=48); 16-bit pins when n%64!=0.
  const bool pinLast     = is8 ? (last <= 48) : ((n & 63) != 0);
  launchJointMeanSelectorTU(bias, biasT, n, stride, heads, spDiag, massFloorPct, thrPct,
                            LF_FL_SEER_JOINT_MIN_K, maxKeep, pinLast, FL16_CHAIN_FLOOR_MASK,
                            m.qMean, m.kMean, m.bMax, m.spBuf64, stream);
  return true;
}
#endif
#if LF_FL16_SEER_WIDE || LF_FL64_SEER_ANY
// The host launchers live in the D32 and D16/64 units. Only AF3 owns
// the allocator. Other programs leave the callback empty and run dense.
template<class Meta>
inline bool chunkReady(Meta& m, int n, int row0) {
  if (row0 != 0) return m.biasReady;
  if (m.bMax) return true;
  if (!m.prepare || n != m.pendingN) return false;
  auto prepare = m.prepare;
  m.prepare = nullptr;  // never retry during capture
  return prepare(n);
}
#endif
#if LF_FL16_SEER_WIDE != 0
struct MetaBuf16Wide {
  float*    bMax    = nullptr; // [MAX_H][MAX_TILES16][MAX_TILES16] FP32 (256 KiB at H=16)
  uint32_t* spBuf64 = nullptr; // 16 u32 header + [maxRg4][maxH][MAX_TILES16] u64
  int       maxRg4  = 0;
  int       maxH    = 0;
  int       pendingN = 0;      // one allocation attempt, at the first eligible eager launch
  bool      (*prepare)(int) = nullptr;
  bool      biasReady = false; // chunk zero of this grid produced bMax
  bool      used = false;      // at least one selector was issued in this group
};
inline MetaBuf16Wide& metaDev16Wide() {
  static LF_TLS MetaBuf16Wide m{};
  return m;
}
inline bool launchWide16MeanSelector(const half* qkvg, const half* bias, int n, int rows, int chunkRow0,
                                     int stride, int heads, bool qBytes, float qScale, cudaStream_t stream,
                                     int minN = LF_FL16_SEER_WIDE_MIN_N, int topK = LF_FL16_SEER_WIDE_K) {
  auto& m = metaDev16Wide();
  const int rg4 = (rows + 3) / 4;
  if (!qkvg || !bias || heads <= 4 || heads > MAX_H ||
      rows < 1 || chunkRow0 < 0 || chunkRow0 + rows > n ||
      n < minN || n > MAX_N16 || stride < n || (n + 63) / 64 < 4) return false;
  if (!chunkReady(m, n, chunkRow0) || !m.spBuf64 || !m.bMax || rg4 > m.maxRg4 || heads > m.maxH) return false;
  launchWide16MeanSelectorTU(qkvg, bias, n, rows, chunkRow0, stride, heads, topK, FL16_CHAIN_FLOOR_MASK,
                             qBytes, qScale, m.bMax, m.spBuf64, stream);
  m.biasReady = m.used = true;
  return true;
}
#endif
#if LF_FL64_SEER_ANY
struct MetaBufD64 {
  float*    bMax    = nullptr; // [4][MAX_TILES16][MAX_TILES16] FP32 (64 KiB)
  uint32_t* spBuf64 = nullptr; // 16 u32 header + [maxRg4][4][MAX_TILES16] u64 (<= 2.1 MiB)
  int       maxRg4  = 0;
  int       pendingN = 0;      // one allocation attempt, at the first eligible eager launch
  bool      (*prepare)(int) = nullptr;
  bool      biasReady = false; // chunk zero of this grid produced bMax
  bool      used = false;      // at least one selector was issued in this group
};
inline MetaBufD64& metaDevD64() {
  static LF_TLS MetaBufD64 m{};
  return m;
}
#if LF_FL64_SEER != 0
inline bool launchD64MeanSelector(const half* qkvg, const half* bias, int n, int rows, int chunkRow0,
                                  int stride, int heads, bool f8, float qScale, cudaStream_t stream,
                                  int minN = LF_FL64_SEER_MIN_N, int topK = LF_FL64_SEER_K) {
  auto& m = metaDevD64();
  const int rg4 = (rows + 3) / 4;
  if (!qkvg || !bias || heads != SELECTOR_HEADS ||
      rows < 1 || chunkRow0 < 0 || chunkRow0 + rows > n ||
      n < minN || n > MAX_N16 || stride < n || (n + 63) / 64 < 4) return false;
  if (!chunkReady(m, n, chunkRow0) || !m.spBuf64 || !m.bMax || rg4 > m.maxRg4) return false;
  launchD64MeanSelectorTU(qkvg, bias, n, rows, chunkRow0, stride, heads, topK, FL16_CHAIN_FLOOR_MASK,
                          f8, qScale, m.bMax, m.spBuf64, stream);
  m.biasReady = m.used = true;
  return true;
}
#endif
#if LF_FL64_SEER_PACK != 0
inline bool launchD64PackMeanSelector(const uint8_t* q8, const uint8_t* kvPack, const half* bias,
                                      int n, int stride, int heads, float qScale, cudaStream_t stream,
                                      int minN = LF_FL64_SEER_PACK_MIN_N, int topK = LF_FL64_SEER_K) {
  auto& m = metaDevD64();
  const int tiles = (n + 63) / 64;
  const int rg4 = (n + 3) / 4;
  if (!q8 || !kvPack || !bias || heads != SELECTOR_HEADS ||
      n < minN || n > 2047 || stride < n || tiles < 4 || tiles > MAX_TILES16 ||
      rg4 < 1 || rg4 > MAX_RG4_16) return false;
  if (!chunkReady(m, n, 0) || !m.spBuf64 || !m.bMax || rg4 > m.maxRg4) return false;
  launchD64PackMeanSelectorTU(q8, kvPack, bias, n, stride, heads, topK, FL16_CHAIN_FLOOR_MASK,
                              qScale, m.bMax, m.spBuf64, stream);
  m.biasReady = m.used = true;
  return true;
}
#endif
#endif
#endif
#endif

}  // namespace seer
#endif
