#ifndef LF_FL8_GSMEM
#define LF_FL8_GSMEM 2
#endif
// 8-bit Hopper 4x4 PV_HACC triangle attention kernels.
#include "flash90_4x4_common.cuh"
// Only the device helpers and layout constants are needed in this unit.
#define LF_SEER_KERNEL_TU 1
#include "seer_meta.cuh"
#undef LF_SEER_KERNEL_TU

// Experimental dense LAST=64 schedule. Bit 0 selects 9 items per group,
// bit 1 selects 15. Leave the existing 11-item schedule unchanged.
#ifndef LF_FL8_PAIR8_CYCLE
#define LF_FL8_PAIR8_CYCLE 0
#endif

// Dense PAIR8 only. Rotate 11-item groups on grids divisible by 11.
#ifndef LF_FL8_DENSE_ROT11
#define LF_FL8_DENSE_ROT11 0
#endif

// WARP #1256. Rotate complete groups of four quads when G fixes a CTA
// to the same quarter each wave. All producers and consumers use itemAt.
#ifndef LF_FL8_SEER_ROT4
#define LF_FL8_SEER_ROT4 0
#endif
#ifndef LF_FL8_BIAS_FIRST
#define LF_FL8_BIAS_FIRST 0   // bit 0 LAST=16, bit 1 LAST=32
#endif
#ifndef LF_FL8_3W
#define LF_FL8_3W 0
#endif

// The selector and its host entry point are defined once, in the hot unit (flash90_4x4_8_hot_tu.cu): its kernels launch
// with the hot forms, and a fold then loads no 4x4 unit's whole module for them.
#if LF_FL_SP_SEER != 0 && defined(LF_FL8_4X4_HOT)
namespace seer {

// v2 Selector Stage 1A: 1-pass coalesced half2 bias tile stats (grid = tiles x tiles x heads, 0 memsets, 0 atomics).
template <bool BIAS_T>
__global__ void __launch_bounds__(128, 4) biasTileK(
    const half* __restrict__ bias, int n, int stride, int tiles,
    float* __restrict__ rowLse, float* __restrict__ bMax, uint8_t* __restrict__ tileBad) {
#if LF_FL90
  const int kt = blockIdx.x, qt = blockIdx.y, h = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q0 = qt * 64, qEnd = min(n, q0 + 64), qCnt = qEnd - q0;
  const int k0 = kt * 64, kEnd = min(n, k0 + 64), kCnt = kEnd - k0;

  float warpMx = -1e30f;
  uint32_t warpBad = 0u;

  if constexpr (!BIAS_T) {
    const bool fullK = (kCnt == 64);
    for (int ql = warp; ql < qCnt; ql += 4) {
      const int qi = q0 + ql;
      const half* rp = bias + ((size_t)h * (size_t)n + (size_t)qi) * (size_t)stride + k0;
      float v0 = -1e30f, v1 = -1e30f;
      int f0 = 0, f1 = 0;
      const int kl0 = lane * 2, kl1 = kl0 + 1;
      if (fullK && (((uintptr_t)rp & 3u) == 0u)) {
        const float2 fv = __half22float2(*reinterpret_cast<const half2*>(rp + kl0));
        if (isnan(fv.x) || (isinf(fv.x) && fv.x > 0.f)) warpBad = 1u;
        else if (!isinf(fv.x)) { v0 = fv.x; f0 = 1; }
        if (isnan(fv.y) || (isinf(fv.y) && fv.y > 0.f)) warpBad = 1u;
        else if (!isinf(fv.y)) { v1 = fv.y; f1 = 1; }
      } else {
        if (kl0 < kCnt) {
          const float x = __half2float(rp[kl0]);
          if (isnan(x) || (isinf(x) && x > 0.f)) warpBad = 1u;
          else if (!isinf(x)) { v0 = x; f0 = 1; }
        }
        if (kl1 < kCnt) {
          const float y = __half2float(rp[kl1]);
          if (isnan(y) || (isinf(y) && y > 0.f)) warpBad = 1u;
          else if (!isinf(y)) { v1 = y; f1 = 1; }
        }
      }
      float rmx = fmaxf(v0, v1);
      int hasFin = f0 | f1;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) rmx = fmaxf(rmx, __shfl_xor_sync(~0u, rmx, o));
      hasFin = __any_sync(~0u, hasFin);
      float esum = 0.f;
      if (hasFin) {
        if (f0) esum += exp2f(v0 - rmx);
        if (f1) esum += exp2f(v1 - rmx);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) esum += __shfl_xor_sync(~0u, esum, o);
      }
      if (lane == 0) {
        if (hasFin) warpMx = fmaxf(warpMx, rmx);
        rowLse[((size_t)h * (size_t)n + (size_t)qi) * MAX_TILES + kt] =
            (hasFin && esum > 0.f) ? (rmx + log2f(esum)) : -1e30f;
      }
    }
  } else {
    __shared__ half sB[64][66];
    const bool fullQ = (qCnt == 64);
    for (int kl = warp; kl < kCnt; kl += 4) {
      const int kj = k0 + kl;
      const half* rp = bias + ((size_t)h * (size_t)n + (size_t)kj) * (size_t)stride + q0;
      const int ql0 = lane * 2;
      if (fullQ && (((uintptr_t)rp & 3u) == 0u)) {
        *reinterpret_cast<half2*>(&sB[kl][ql0]) = *reinterpret_cast<const half2*>(rp + ql0);
      } else {
        if (ql0 < qCnt) sB[kl][ql0] = rp[ql0];
        if (ql0 + 1 < qCnt) sB[kl][ql0 + 1] = rp[ql0 + 1];
      }
    }
    __syncthreads();
    for (int ql = warp; ql < qCnt; ql += 4) {
      const int qi = q0 + ql;
      float v0 = -1e30f, v1 = -1e30f;
      int f0 = 0, f1 = 0;
      if (lane < kCnt) {
        const float x = __half2float(sB[lane][ql]);
        if (isnan(x) || (isinf(x) && x > 0.f)) warpBad = 1u;
        else if (!isinf(x)) { v0 = x; f0 = 1; }
      }
      if (lane + 32 < kCnt) {
        const float y = __half2float(sB[lane + 32][ql]);
        if (isnan(y) || (isinf(y) && y > 0.f)) warpBad = 1u;
        else if (!isinf(y)) { v1 = y; f1 = 1; }
      }
      float rmx = fmaxf(v0, v1);
      int hasFin = f0 | f1;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) rmx = fmaxf(rmx, __shfl_xor_sync(~0u, rmx, o));
      hasFin = __any_sync(~0u, hasFin);
      float esum = 0.f;
      if (hasFin) {
        if (f0) esum += exp2f(v0 - rmx);
        if (f1) esum += exp2f(v1 - rmx);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) esum += __shfl_xor_sync(~0u, esum, o);
      }
      if (lane == 0) {
        if (hasFin) warpMx = fmaxf(warpMx, rmx);
        rowLse[((size_t)h * (size_t)n + (size_t)qi) * MAX_TILES + kt] =
            (hasFin && esum > 0.f) ? (rmx + log2f(esum)) : -1e30f;
      }
    }
  }

  __shared__ float sMx[4];
  __shared__ uint32_t sBad[4];
  const uint32_t wBad = __any_sync(~0u, warpBad) ? 1u : 0u;
  if (lane == 0) { sMx[warp] = warpMx; sBad[warp] = wBad; }
  __syncthreads();
  if (tid == 0) {
    const float mx = fmaxf(fmaxf(sMx[0], sMx[1]), fmaxf(sMx[2], sMx[3]));
    const uint8_t bd = (uint8_t)((sBad[0] | sBad[1] | sBad[2] | sBad[3]) ? 1u : 0u);
    const int idx = (h * MAX_TILES + qt) * MAX_TILES + kt;
    bMax[idx] = mx;
    tileBad[idx] = bd;
  }
#else
  (void)bias; (void)n; (void)stride; (void)tiles; (void)rowLse; (void)bMax; (void)tileBad;
#endif
}

// v2 Selector Stage 1B: Exact #886 tile LSE + 20% per-row rescue from L2-resident rowLse (0 diffs vs #886).
__global__ void __launch_bounds__(256, 4) biasMaskK(
    const float* __restrict__ rowLse, const uint8_t* __restrict__ tileBad,
    int n, int tiles, uint32_t* __restrict__ mask886) {
#if LF_FL90
  const int h = (int)blockIdx.x / tiles;
  const int qt = (int)blockIdx.x - h * tiles;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q0 = qt * 64, qEnd = min(n, q0 + 64), qCnt = qEnd - q0;
  const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);

  __shared__ float sRowLse[64][33];
  __shared__ float sLse[MAX_TILES];
  __shared__ uint32_t sMeta[3];

  for (int ql = warp; ql < qCnt; ql += 8) {
    const int qi = q0 + ql;
    sRowLse[ql][lane] = (lane < tiles) ? rowLse[((size_t)h * (size_t)n + (size_t)qi) * MAX_TILES + lane] : -1e30f;
  }
  if (tid == 0) { sMeta[0] = 0u; sMeta[1] = 0u; sMeta[2] = 0u; }
  __syncthreads();

  if (warp == 0) {
    const uint32_t b = (lane < tiles) ? (uint32_t)tileBad[(h * MAX_TILES + qt) * MAX_TILES + lane] : 0u;
    if (__any_sync(~0u, b != 0u) && lane == 0) sMeta[0] = 1u;
  }

  for (int kt = warp; kt < tiles; kt += 8) {
    float mxR = -1e30f;
    for (int ql = lane; ql < qCnt; ql += 32) mxR = fmaxf(mxR, sRowLse[ql][kt]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mxR = fmaxf(mxR, __shfl_xor_sync(~0u, mxR, o));
    float sumR = 0.f;
    if (mxR > -1e20f) {
      for (int ql = lane; ql < qCnt; ql += 32) {
        const float v = sRowLse[ql][kt];
        if (v > -1e20f) sumR += exp2f(v - mxR);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) sumR += __shfl_xor_sync(~0u, sumR, o);
    }
    if (lane == 0) {
      const float den = (float)(qCnt > 0 ? (qCnt * 64) : 1);
      sLse[kt] = (mxR > -1e20f && sumR > 0.f) ? (mxR + log2f(sumR / den + 1e-12f)) : -1e30f;
    }
  }
  __syncthreads();

  if (warp == 0) {
    const float myLse = (lane < tiles) ? sLse[lane] : -1e30f;
    float gMax = myLse;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) gMax = fmaxf(gMax, __shfl_xor_sync(~0u, gMax, o));
    const float rel = (lane < tiles && myLse > -1e20f && gMax > -1e20f) ? (myLse - gMax) : -1e30f;
    int rk = 0;
#pragma unroll
    for (int j = 0; j < tiles; ++j) {
      const float vj = __shfl_sync(~0u, myLse, j);
      rk += (vj > myLse) || (vj == myLse && j < lane);
    }
    const float tau = -0.1f * (float)LF_FL_SP_TAU_X10;
    const bool keep = (lane < tiles) && ((rel >= tau) || (rk < LF_FL_SP_MIN_K));
    uint32_t m = __ballot_sync(~0u, keep);
    if constexpr ((LF_FL_SP_DIAG & 1) != 0) m |= (1u << qt);
    if constexpr ((LF_FL_SP_DIAG & 4) != 0) {
      if (qt > 0) m |= (1u << (qt - 1));
      if (qt + 1 < tiles) m |= (1u << (qt + 1));
    }
    m &= fullM;
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    if (sMeta[0] != 0u || !(gMax > -1e20f)) m = fullM;
    if (lane == 0) sMeta[1] = m;
  }
  __syncthreads();

  if (sMeta[1] != fullM) {
    const float pct = 0.01f * (float)LF_FL_SP_ROW_TILE_PCT;
    uint32_t myRescue = 0u;
    for (int ql = warp; ql < qCnt; ql += 8) {
      const float rl = (lane < tiles) ? sRowLse[ql][lane] : -1e30f;
      const int badLane = (lane < tiles) && (isnan(rl) || isinf(rl));
      float rowMax = rl;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) rowMax = fmaxf(rowMax, __shfl_xor_sync(~0u, rowMax, o));
      const float w = (lane < tiles && rl > -1e20f && rowMax > -1e20f) ? exp2f(rl - rowMax) : 0.f;
      float zAll = w;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) zAll += __shfl_xor_sync(~0u, zAll, o);
      if (__any_sync(~0u, badLane) || !(rowMax > -1e20f) || !(zAll > 0.f) || isnan(zAll) || isinf(zAll)) {
        myRescue = fullM; break;
      }
      myRescue |= __ballot_sync(~0u, (lane < tiles) && (w >= pct * zAll));
    }
    if (lane == 0 && myRescue != 0u) atomicOr(&sMeta[2], myRescue);
  }
  __syncthreads();
  if (tid == 0) {
    uint32_t m = (sMeta[1] | sMeta[2]) & fullM;
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    mask886[h * MAX_TILES + qt] = m;
  }
#else
  (void)rowLse; (void)tileBad; (void)n; (void)tiles; (void)mask886;
#endif
}

// A/B the box selector's full-bias and invalid-metadata bypass.
#ifndef LF_FL_SEER_FULL_MASK_SHORTCUT
#define LF_FL_SEER_FULL_MASK_SHORTCUT 0
#endif

// v2 Selector Stage 2: Per-rg4 SeerAttention Top-K U #886 mask writer (buf[0]==2, 1,048,640 B spBufDev).
__global__ void __launch_bounds__(256, 3) seerRg4MaskK(
    int n, int tiles, int topK, uint32_t spDiag,
    const half* __restrict__ seerQ,
    const uint16_t* __restrict__ seerK,
    const float* __restrict__ bMax,
    const uint32_t* __restrict__ mask886,
    uint32_t* __restrict__ spBuf) {
#if LF_FL90
  const int g = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = g * 4, rEnd = min(n, r0 + 4), rCnt = max(1, rEnd - r0);
  const float invR = 1.f / (float)rCnt;
  const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);

  // Static SMEM sits at the exact 48 KiB default per-block cap (3 x 16 KiB = 49,152 B, 0 dynamic SMEM);
  // keep unpadded so 3 blocks/SM stay resident under __launch_bounds__(256, 3).
  __shared__ float sQMean[4][MAX_TILES][32];
  __shared__ float sKMin[4][32][MAX_TILES];
  __shared__ float sKMax[4][32][MAX_TILES];
  static_assert(sizeof(sQMean) + sizeof(sKMin) + sizeof(sKMax) == 49152u,
                "seerRg4MaskK static SMEM must stay within the 48 KiB default cap");

  const int totalTC = tiles * 128;
  bool badInput = false;

  for (int idx = tid; idx < totalTC; idx += 256) {
    const int t = idx >> 7, c = idx & 127;
    const int h = c >> 5, d = c & 31;
    float qSum = 0.f, kMn = 1e30f, kMx = -1e30f;
#pragma unroll
    for (int dr = 0; dr < 4; ++dr) {
      const int row = r0 + dr;
      if (row < rEnd) {
        const size_t off = ((size_t)row * (size_t)tiles + (size_t)t) * 128u + (size_t)c;
        const half q = seerQ[off];
        qSum += __half2float(q);
        const uint16_t kb = seerK[off];
        // A NaN in E4M3 sorts to one end of its box. Check both ends before
        // fminf/fmaxf can lose it against a finite value from another row.
        badInput |= (__half_as_ushort(q) & 0x7c00u) == 0x7c00u ||
                    (kb & 0x007fu) == 0x007fu || (kb & 0x7f00u) == 0x7f00u;
        kMn = fminf(kMn, e4m3ToF((uint8_t)(kb & 0xffu)));
        kMx = fmaxf(kMx, e4m3ToF((uint8_t)(kb >> 8)));
      }
    }
    sQMean[h][t][d] = qSum * invR;
    sKMin[h][d][t]  = kMn;
    sKMax[h][d][t]  = kMx;
  }
  // One block owns these four rows. Vote at the existing barrier without adding shared storage.
  const bool denseGroup = __syncthreads_or(badInput) != 0;

  const int h = warp >> 1, wSub = warp & 1;
  uint32_t* itemMask = spBuf + 16;
  const size_t maskBase = (size_t)(g * 4 + h) * 32u;

  for (int qt = wSub; qt < tiles; qt += 2) {
#if LF_FL_SEER_FULL_MASK_SHORTCUT
    // The union cannot prune a tile when this group's fallback or the bias mask is dense.
    uint32_t m = denseGroup ? fullM : (mask886[h * MAX_TILES + qt] & fullM);
    if (m == fullM) {
      if (lane == 0) itemMask[maskBase + (size_t)qt] = m;
      continue;
    }
#endif
    float uSeer = -1e30f;
    float mSeer = -1e30f;
    if (lane < tiles) {
      float accHi = 0.f, accLo = 0.f;
#pragma unroll
      for (int d = 0; d < 32; ++d) {
        const float qv = sQMean[h][qt][d];
        const float p0 = qv * sKMin[h][d][lane];
        const float p1 = qv * sKMax[h][d][lane];
        accHi += fmaxf(p0, p1);
        accLo += fminf(p0, p1);
      }
      if constexpr (QK_LOGIT_CORR != 1.0f) {
        accHi *= QK_LOGIT_CORR;
        accLo *= QK_LOGIT_CORR;
      }
      const float bm = bMax[(h * MAX_TILES + qt) * MAX_TILES + lane];
      uSeer = accHi + bm;
      mSeer = 0.5f * (accHi + accLo) + bm;
    }
    int rk = 0;
#pragma unroll
    for (int j = 0; j < tiles; ++j) {
      const float vj = __shfl_sync(~0u, uSeer, j);
      rk += (vj > uSeer) || (vj == uSeer && j < lane);
    }
#if LF_FL_SEER_FULL_MASK_SHORTCUT
    m |= __ballot_sync(~0u, (lane < tiles) && (rk < topK));
#else
    const uint32_t mTopK = __ballot_sync(~0u, (lane < tiles) && (rk < topK));
    uint32_t m = denseGroup ? fullM : ((mTopK | mask886[h * MAX_TILES + qt]) & fullM);
#endif
    if constexpr (LF_FL_SP_SEER_FB_TAU > 0) {
      // Per-rg4 uncertain-row dense fallback (zero consumer changes):
      // Compare best kept tile's midpoint mSeer against best unkept tile's upper bound uSeer.
      // Exclude consumer-pinned diagonal and partial tail tiles from the unkept set.
      uint32_t mEff = m;
      if (spDiag & 2u) {
        const int rt = g >> 4;
        if (rt < tiles) mEff |= (1u << rt);
        if (spDiag & 8u) {
          if (rt > 0) mEff |= (1u << (rt - 1));
          if (rt + 1 < tiles) mEff |= (1u << (rt + 1));
        }
      }
      // Only LAST=16,32,48 force the final tile. Lengths ending in 49..63
      // use LAST=64, where the consumer can skip it like any other tile.
      const int last = ((n - 1) & 63) + 1;
      if (last <= 48) mEff |= (1u << (tiles - 1));
      mEff &= fullM;
      if (mEff != fullM) {
        const bool live = (lane < tiles);
        const bool isKeep = live && (((mEff >> lane) & 1u) != 0u);
        const bool isDrop = live && !isKeep;
        float sKeepM = isKeep ? mSeer : -1e30f;
        float sDropU = isDrop ? uSeer : -1e30f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          sKeepM = fmaxf(sKeepM, __shfl_xor_sync(~0u, sKeepM, o));
          sDropU = fmaxf(sDropU, __shfl_xor_sync(~0u, sDropU, o));
        }
        if (!(sKeepM > -1e20f) || isnan(sKeepM) || isnan(sDropU) ||
            (sDropU - sKeepM > (float)LF_FL_SP_SEER_FB_TAU)) {
          m = fullM;
        }
      }
    }
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    if (lane == 0) itemMask[maskBase + (size_t)qt] = m;
  }

  if (blockIdx.x == 0 && tid == 0) {
    spBuf[0] = 2u;
    spBuf[1] = spDiag;
    spBuf[2] = (uint32_t)tiles;
    spBuf[3] = 4u;
    // Zero remaining header words (buf[4]=headDenseMask/dyn, buf[5]=dyn) on every graph replay & chunk.
#pragma unroll
    for (int z = 4; z < 16; ++z) spBuf[z] = 0u;
  }
#else
  (void)n; (void)tiles; (void)topK; (void)spDiag; (void)seerQ; (void)seerK; (void)bMax; (void)mask886; (void)spBuf;
#endif
}

#ifndef LF_SEER_SEL_VEC
#define LF_SEER_SEL_VEC 1
#endif
#ifndef LF_SEER_SEL_FAST
#define LF_SEER_SEL_FAST 0  // Load half2 pairs. Rank up to 32 tiles unless MEAN_REDUX is enabled.
#endif
#ifndef LF_SEER_BMAX_VEC
#define LF_SEER_BMAX_VEC 1
#endif
#if LF_FL_SEER_MEAN64
template <bool BIAS_T>
__global__ void __launch_bounds__(128, 4) biasMaxTile16K(
    const half* __restrict__ bias, int n, int stride,
    float* __restrict__ bMax) {
#if LF_FL90 || (defined(__CUDA_ARCH__) && ((LF_FL8_SP_SEER_SM100 && __CUDA_ARCH__ == 1000) || \
    (LF_FL8_SP_SEER_SM12 && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210))))
  const int qt = blockIdx.x, kt = blockIdx.y, h = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q0 = qt * 64, k0 = kt * 64;
  const int qCnt = min(64, n - q0), kCnt = min(64, n - k0);
  const size_t hOff = (size_t)h * (size_t)n * (size_t)stride;
  float mx = -1e30f;
#if LF_SEER_BMAX_VEC
  // Full 64x64 tile, 16-byte aligned rows: 8 lanes per row, 4 rows per warp pass,
  // 4 passes, all 16-byte loads issued before any reduction. max is order-free: same bits.
  if (qCnt == 64 && kCnt == 64 && (stride & 7) == 0 && ((reinterpret_cast<uintptr_t>(bias) & 15) == 0)) {
    const int sub = lane >> 3, c8 = (lane & 7) * 8;
    uint4 v4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = warp * 16 + i * 4 + sub;
      const size_t off = BIAS_T ? (size_t)(k0 + r) * (size_t)stride + (size_t)(q0 + c8)
                                : (size_t)(q0 + r) * (size_t)stride + (size_t)(k0 + c8);
      v4[i] = __ldg(reinterpret_cast<const uint4*>(bias + hOff + off));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const half* hv = reinterpret_cast<const half*>(&v4[i]);
#pragma unroll
      for (int e = 0; e < 8; ++e) { const float v = __half2float(hv[e]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
    }
  } else
#endif
  if constexpr (BIAS_T) {
    for (int kl = warp; kl < kCnt; kl += 4) {
      const half* row = bias + hOff + (size_t)(k0 + kl) * (size_t)stride + (size_t)q0;
      if (lane < qCnt) { const float v = __half2float(row[lane]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
      if (lane + 32 < qCnt) { const float v = __half2float(row[lane + 32]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
    }
  } else {
    for (int ql = warp; ql < qCnt; ql += 4) {
      const half* row = bias + hOff + (size_t)(q0 + ql) * (size_t)stride + (size_t)k0;
      if (lane < kCnt) { const float v = __half2float(row[lane]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
      if (lane + 32 < kCnt) { const float v = __half2float(row[lane + 32]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  __shared__ float sMx[4];
  if (lane == 0) sMx[warp] = mx;
  __syncthreads();
  if (tid == 0) {
    const float mAll = fmaxf(fmaxf(sMx[0], sMx[1]), fmaxf(sMx[2], sMx[3]));
    bMax[(h * MAX_TILES16 + qt) * MAX_TILES16 + kt] = mAll;
  }
#else
  (void)bias; (void)n; (void)stride; (void)bMax;
#endif
}

// A/B the mean selector's argmax using native signed integer warp reductions.
#ifndef LF_FL_SEER_MEAN_REDUX
#define LF_FL_SEER_MEAN_REDUX 0
#endif

// The same selector also runs in the optional SM100 and SM12 device builds.
#if LF_FL_SEER_MEAN_REDUX
// Finite floats ordered as signed integers for native warp reductions. Both zeros map to 0.
__device__ __forceinline__ int meanScoreKey(float score) {
  const int bits = __float_as_int(score);
  return bits < 0 ? -(bits & 0x7fffffff) : bits;
}
#endif

__global__ void __launch_bounds__(256, 3) seerRg4MeanMaskK(
    int n, int tiles, int topK, uint32_t spDiag, uint64_t chainFloor,
    const half* __restrict__ seerQ,
    const half* __restrict__ seerK,
    const float* __restrict__ bMax,
    uint32_t* __restrict__ spBuf) {
#if LF_FL90 || (defined(__CUDA_ARCH__) && ((LF_FL8_SP_SEER_SM100 && __CUDA_ARCH__ == 1000) || \
    (LF_FL8_SP_SEER_SM12 && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210))))
  const int g = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = g * 4, rEnd = min(n, r0 + 4), rCnt = max(1, rEnd - r0);
  const float invR = 1.f / (float)rCnt;
#if LF_SEER_SEL_FAST
  __shared__ __align__(4) half sQ[MAX_TILES16][128];
  __shared__ __align__(4) half sK[MAX_TILES16][130];
#else
  __shared__ half sQ[MAX_TILES16][128];
  __shared__ half sK[MAX_TILES16][130];
#endif
  bool badInput = false;
#if LF_SEER_SEL_VEC
  // (GENIE: 16-byte loads, all four rows in flight; the same float sums in the same row order, so the same means and masks)
  const int totalV = tiles * 16;
  for (int idx = tid; idx < totalV; idx += 256) {
    const int t = idx >> 4, c8 = (idx & 15) * 8;
    uint4 qv4[4], kv4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (r0 + i < rEnd) {
        const size_t off = ((size_t)(r0 + i) * (size_t)tiles + (size_t)t) * 128u + (size_t)c8;
        qv4[i] = __ldg(reinterpret_cast<const uint4*>(seerQ + off));
        kv4[i] = __ldg(reinterpret_cast<const uint4*>(seerK + off));
      }
    }
    float sq[8], sk[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) { sq[e] = 0.f; sk[e] = 0.f; }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (r0 + i < rEnd) {
        const half* qh = reinterpret_cast<const half*>(&qv4[i]);
        const half* kh = reinterpret_cast<const half*>(&kv4[i]);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float qv = __half2float(qh[e]);
          const float kv = __half2float(kh[e]);
          if (!isfinite(qv) || !isfinite(kv)) { badInput = true; }
          sq[e] += qv; sk[e] += kv;
        }
      }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      sQ[t][c8 + e] = __float2half_rn(sq[e] * invR);
      sK[t][c8 + e] = __float2half_rn(sk[e] * invR);
    }
  }
#else
  const int total = tiles * 128;
  for (int idx = tid; idx < total; idx += 256) {
    const int t = idx >> 7, c = idx & 127;
    float sq = 0.f, sk = 0.f;
    for (int r = r0; r < rEnd; ++r) {
      const size_t off = ((size_t)r * (size_t)tiles + (size_t)t) * 128u + (size_t)c;
      const float qv = __half2float(seerQ[off]);
      const float kv = __half2float(seerK[off]);
      if (!isfinite(qv) || !isfinite(kv)) { badInput = true; }
      sq += qv; sk += kv;
    }
    sQ[t][c] = __float2half_rn(sq * invR);
    sK[t][c] = __float2half_rn(sk * invR);
  }
#endif
  const bool denseGroup = __syncthreads_or(badInput) != 0;
  const int h = warp >> 1, wSub = warp & 1;
  uint64_t* itemMask = reinterpret_cast<uint64_t*>(spBuf + 16);
  const size_t maskBase = (size_t)(g * 4 + h) * (size_t)MAX_TILES16;
  const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
  const int kWant = min(max(topK, 3), tiles);
  auto scoreTile = [&](int qt, int kt) __attribute__((always_inline)) -> float {
    if (kt >= tiles) return -1e30f;
    const half* qP = &sQ[qt][h * 32];
    const half* kP = &sK[kt][h * 32];
    float dot = 0.f;
#if LF_SEER_SEL_FAST
    const __half2* q2 = reinterpret_cast<const __half2*>(qP);
    const __half2* k2 = reinterpret_cast<const __half2*>(kP);
#pragma unroll
    for (int d2 = 0; d2 < 16; ++d2) {
      const float2 qf = __half22float2(q2[d2]), kf = __half22float2(k2[d2]);
      dot = fmaf(qf.x, kf.x, dot);
      dot = fmaf(qf.y, kf.y, dot);
    }
#else
#pragma unroll
    for (int d = 0; d < 32; ++d) {
      dot = fmaf(__half2float(qP[d]), __half2float(kP[d]), dot);
    }
#endif
    const float bm = bMax[(h * MAX_TILES16 + qt) * MAX_TILES16 + kt];
    return (isfinite(dot) && isfinite(bm)) ? (dot + bm) : 1e30f;
  };
  for (int qt = wSub; qt < tiles; qt += 2) {
    uint64_t m = 0ull;
    if (denseGroup || kWant >= tiles) {
      m = fullM;
#if LF_SEER_SEL_FAST && !LF_FL_SEER_MEAN_REDUX
    } else if (tiles <= 32) {
      // Break ties by ascending index as in the greedy loop below. A bad score keeps the tile dense.
      const float v = scoreTile(qt, lane);
      if (__any_sync(0xffffffffu, v >= 1e29f)) {
        m = fullM;
      } else {
        int rank = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
          const float o = __shfl_sync(0xffffffffu, v, j);
          rank += (o > v || (o == v && j < lane)) ? 1 : 0;
        }
        m = (uint64_t)__ballot_sync(0xffffffffu, rank < kWant && v > -1e29f);
        if (spDiag & 1u) {
          m |= (1ull << qt);
          if (spDiag & 4u) {
            if (qt > 0) m |= (1ull << (qt - 1));
            if (qt + 1 < tiles) m |= (1ull << (qt + 1));
          }
        }
        m = (m | chainFloor) & fullM;
        if (__popcll(m) < 3) { m = (m | 7ull) & fullM; }
      }
#endif
    } else {
#if LF_FL_SEER_MEAN_REDUX
      const int inactive = meanScoreKey(-1e30f);
      int rem0 = meanScoreKey(scoreTile(qt, lane));
      int rem1 = meanScoreKey(scoreTile(qt, lane + 32));
      for (int sel = 0; sel < kWant; ++sel) {
        const int best = __reduce_max_sync(~0u, max(rem0, rem1));
        // The thresholds match the floating-point control below.
        if (best >= meanScoreKey(1e29f)) { m = fullM; break; }
        if (best <= meanScoreKey(-1e29f)) break;
        // Reduce the index separately to keep the lower-index tie break at full score precision.
        const int candidate = rem0 == best ? lane : (rem1 == best ? lane + 32 : 64);
        const int bestI = __reduce_min_sync(~0u, candidate);
        m |= (1ull << bestI);
        if (lane == bestI) rem0 = inactive;
        if (lane + 32 == bestI) rem1 = inactive;
      }
#else
      float rem0 = scoreTile(qt, lane);
      float rem1 = scoreTile(qt, lane + 32);
      for (int sel = 0; sel < kWant; ++sel) {
        float bestV = (rem1 > rem0) ? rem1 : rem0;
        int bestI = (rem1 > rem0) ? (lane + 32) : lane;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bestV, o);
          const int oi = __shfl_xor_sync(0xffffffffu, bestI, o);
          if (ov > bestV || (ov == bestV && oi < bestI)) { bestV = ov; bestI = oi; }
        }
        // An invalid bias or score keeps the entire query tile dense.
        if (bestV >= 1e29f) { m = fullM; break; }
        if (bestV <= -1e29f) break;
        m |= (1ull << bestI);
        if (lane == bestI) rem0 = -1e30f;
        if (lane + 32 == bestI) rem1 = -1e30f;
      }
#endif
      if (spDiag & 1u) {
        m |= (1ull << qt);
        if (spDiag & 4u) {
          if (qt > 0) m |= (1ull << (qt - 1));
          if (qt + 1 < tiles) m |= (1ull << (qt + 1));
        }
      }
      m = (m | chainFloor) & fullM;
      if (__popcll(m) < 3) { m = (m | 7ull) & fullM; }
    }
    if (lane == 0) { itemMask[maskBase + (size_t)qt] = m; }
  }
  if (blockIdx.x == 0 && tid == 0) {
    spBuf[0] = 3u;
    spBuf[1] = spDiag;
    spBuf[2] = (uint32_t)tiles;
    spBuf[3] = 4u;
#pragma unroll
    for (int z = 4; z < 16; ++z) spBuf[z] = 0u;
  }
#else
  (void)n; (void)tiles; (void)topK; (void)spDiag; (void)chainFloor; (void)seerQ; (void)seerK; (void)bMax; (void)spBuf;
#endif
}
#if LF_FL_SEER_WIDE_JOINT
// Shared Phase B + Phase C helpers for wide 8-bit and wide 16-bit joint per-item selectors.
// Exact same log2 softmax -> JointGroups (TAG=5) T%4-compacted F/T/MAX_K selection as seerRg4JointMaskK.
__device__ __forceinline__ float jointWarpMax(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { v = fmaxf(v, __shfl_xor_sync(~0u, v, o)); }
  return v;
}
__device__ __forceinline__ float jointWarpSum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(~0u, v, o); }
  return v;
}
__device__ __forceinline__ void jointPhaseB(
    int h, int hf, int tiles, int warp, int lane,
    const half (*sQ)[32], const half (*sK)[34], const float* __restrict__ bMax,
    float (*sW)[MAX_TILES16][64], uint32_t* sBad) {
  auto scoreTile = [&](int qt, int kt) __attribute__((always_inline)) -> float {
    if (kt >= tiles) { return -1e30f; }
    const half* qP = &sQ[qt][0];
    const half* kP = &sK[kt][0];
    float dot = 0.f;
#pragma unroll
    for (int d = 0; d < 32; ++d) {
      dot = fmaf(__half2float(qP[d]), __half2float(kP[d]), dot);
    }
    const float bm = bMax[(h * MAX_TILES16 + qt) * MAX_TILES16 + kt];
    return (isfinite(dot) && isfinite(bm)) ? (dot + bm) : 1e30f;
  };
  for (int qt = warp; qt < tiles; qt += 8) {
    const float s0 = scoreTile(qt, lane);
    const float s1 = scoreTile(qt, lane + 32);
    const bool badLane = (lane < tiles && (s0 >= 1e29f || isnan(s0))) ||
                         (lane + 32 < tiles && (s1 >= 1e29f || isnan(s1)));
    const bool badAny = (__any_sync(~0u, badLane) != 0);
    const float mx = jointWarpMax(fmaxf(s0, s1));
    const float e0 = (lane < tiles && s0 > -1e20f && mx > -1e20f) ? exp2f(s0 - mx) : 0.f;
    const float e1 = (lane + 32 < tiles && s1 > -1e20f && mx > -1e20f) ? exp2f(s1 - mx) : 0.f;
    const float z = jointWarpSum(e0 + e1);
    if (badAny || !(z > 0.f) || !isfinite(z)) {
      if (lane == 0) { atomicOr(&sBad[hf], 1u); }
      sW[hf][qt][lane] = 0.f;
      sW[hf][qt][lane + 32] = 0.f;
    } else {
      const float invZ = 1.f / z;
      sW[hf][qt][lane] = e0 * invZ;
      sW[hf][qt][lane + 32] = e1 * invZ;
    }
  }
}

__device__ __forceinline__ void jointPhaseC(
    int g8, int h, int rows, int chunkRow0, int rg4, int nLiveHf,
    int tiles, int heads, uint32_t spDiag, uint64_t chainFloor,
    float massFloor, float thr, int minKeep, int maxKeep, bool pinLast,
    int tid, int warp, int lane, bool writeChunkHeader,
    const float (*sW)[MAX_TILES16][64], const uint32_t* sBad,
    uint32_t* __restrict__ spBuf) {
  using Groups = fl90::JointGroups;
  const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
  const int kMin = min(max(minKeep, 3), tiles);
  const int kMax = min(max(maxKeep, kMin), tiles);
  const uint64_t pinTailBit = pinLast ? (1ull << (tiles - 1)) : 0ull;
  uint64_t* const itemMask = reinterpret_cast<uint64_t*>(spBuf + 16);

  auto pickMask = [&](float p0, float p1, uint64_t fMask, bool forceDense) __attribute__((always_inline)) -> uint64_t {
    if (forceDense) { return fullM; }
    const float pSum = jointWarpSum(p0 + p1);
    if (pSum > 0.f && isfinite(pSum)) {
      const float invS = 1.f / pSum;
      p0 *= invS; p1 *= invS;
    } else {
      const float uni = 1.f / (float)tiles;
      p0 = (lane < tiles) ? uni : 0.f;
      p1 = (lane + 32 < tiles) ? uni : 0.f;
    }
    uint64_t m = fMask & fullM;
    float kept = jointWarpSum(
        ((lane < tiles && (((m >> lane) & 1ull) != 0ull)) ? p0 : 0.f) +
        ((lane + 32 < tiles && (((m >> (lane + 32)) & 1ull) != 0ull)) ? p1 : 0.f));
    while ((kept < massFloor || __popcll(m) < kMin || thr > 0.f) && __popcll(m) < kMax && m != fullM) {
      const float c0 = (lane < tiles && (((m >> lane) & 1ull) == 0ull)) ? p0 : -1.f;
      const float c1 = (lane + 32 < tiles && (((m >> (lane + 32)) & 1ull) == 0ull)) ? p1 : -1.f;
      float bestV = (c1 > c0) ? c1 : c0;
      int bestI = (c1 > c0) ? (lane + 32) : lane;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(~0u, bestV, o);
        const int oi = __shfl_xor_sync(~0u, bestI, o);
        if (ov > bestV || (ov == bestV && oi < bestI)) { bestV = ov; bestI = oi; }
      }
      if (bestV < 0.f) { break; }
      if (thr > 0.f && kept >= massFloor && __popcll(m) >= kMin && bestV * (float)tiles < thr) { break; }
      m |= (1ull << bestI);
      if (bestV > 0.f) { kept += bestV; }
    }
    if (__popcll(m) < 3) { m = (m | 7ull) & fullM; }
    return m & fullM;
  };

  auto pinRowSpan = [&](uint64_t& fMask, int rStart, int rFinish) __attribute__((always_inline)) {
    if (!(spDiag & 2u) || rFinish <= rStart) { return; }
    const int first = (chunkRow0 + rStart) >> 6;
    const int last  = (chunkRow0 + rFinish - 1) >> 6;
    if (first < tiles) { fMask |= (1ull << first); }
    if (last < tiles)  { fMask |= (1ull << last); }
    if (spDiag & 8u) {
      if (first > 0) { fMask |= (1ull << (first - 1)); }
      if (last + 1 < tiles) { fMask |= (1ull << (last + 1)); }
    }
  };

  const int rem4 = tiles & 3;
  const bool needPair = ((rem4 == 2 && tiles >= 10) || (rem4 == 1 && tiles >= 9)) &&
                        (rg4 >= 2) && ((rg4 & 1) == 0);
  // In run8_4x4 the prebuilt gated mask disables SplitTail. With a
  // two-tile remainder and paired rows, PAIR8 consumes the whole tail.
  // Gated 16-bit can still use SplitTail or disable pairing.
  const bool skipTrips = !writeChunkHeader && (rem4 == 0 || (rem4 == 2 && needPair));
  const int nTrips = skipTrips ? 0
                   : (rem4 == 0) ? (tiles >= 16 ? 4 : 0)
                   : (rem4 == 1) ? 4
                   : (rem4 == 2) ? 2 : 1;
  auto tripOffsetAt = [rem4](int ti) __attribute__((always_inline)) -> int {
    if (rem4 == 0) { return ti * 3; }
    if (rem4 == 1) { return ti == 0 ? 0 : (ti == 1 ? 2 : (ti == 2 ? 3 : 6)); }
    if (rem4 == 2) { return ti * 3; }
    return 0;
  };
  const int nQuads = tiles >> 2;
  const int nPerHf = nQuads + nTrips;
  const int totalTasks = nLiveHf * nPerHf + (needPair ? 1 : 0);

  for (int task = warp; task < totalTasks; task += 8) {
    if (needPair && task == nLiveHf * nPerHf) {
      const bool dense = (sBad[0] != 0u) || (nLiveHf == 2 && sBad[1] != 0u) || (massFloor >= 1.f);
      const int q0 = tiles - 2;
      float p0 = 0.f, p1 = 0.f;
      if (!dense) {
        for (int hf = 0; hf < nLiveHf; ++hf) {
          p0 += sW[hf][q0][lane] + sW[hf][q0 + 1][lane];
          p1 += sW[hf][q0][lane + 32] + sW[hf][q0 + 1][lane + 32];
        }
      }
      uint64_t fMask = chainFloor | pinTailBit;
      pinRowSpan(fMask, 8 * g8, min(rows, 8 * g8 + (nLiveHf == 2 ? 8 : 4)));
      const uint64_t m = pickMask(p0, p1, fMask, dense);
      if (lane == 0) {
        itemMask[(((size_t)(2 * g8) * (size_t)heads + (size_t)h) << 6) + (size_t)Groups::PAIR] = m;
        if (nLiveHf == 2) {
          itemMask[(((size_t)(2 * g8 + 1) * (size_t)heads + (size_t)h) << 6) + (size_t)Groups::PAIR] = m;
        }
      }
    } else {
      const int hf = task / nPerHf;
      const int loc = task - hf * nPerHf;
      const int rg = 2 * g8 + hf;
      const bool dense = (sBad[hf] != 0u) || (massFloor >= 1.f);
      int slotIdx, q0, width;
      if (loc < nQuads) {
        slotIdx = loc;
        q0 = loc * 4;
        width = 4;
      } else {
        const int off = tripOffsetAt(loc - nQuads);
        q0 = tiles - 3 - off;
        if (q0 < 0) { continue; }
        slotIdx = Groups::TRIP + off;
        width = 3;
      }
      float p0 = 0.f, p1 = 0.f;
      if (!dense) {
        for (int qi = 0; qi < width; ++qi) {
          p0 += sW[hf][q0 + qi][lane];
          p1 += sW[hf][q0 + qi][lane + 32];
        }
      }
      uint64_t fMask = chainFloor | pinTailBit;
      pinRowSpan(fMask, rg * 4, min(rows, rg * 4 + 4));
      const uint64_t m = pickMask(p0, p1, fMask, dense);
      if (lane == 0) {
        itemMask[(((size_t)rg * (size_t)heads + (size_t)h) << 6) + (size_t)slotIdx] = m;
      }
    }
  }

  if (g8 == 0 && h == 0 && tid == 0) {
    spBuf[0] = Groups::TAG;
    spBuf[1] = spDiag;
    spBuf[2] = (uint32_t)tiles;
    spBuf[3] = (uint32_t)heads;
    spBuf[4] = writeChunkHeader ? (uint32_t)chunkRow0 : 0u;
    spBuf[5] = writeChunkHeader ? (uint32_t)rows : 0u;
#pragma unroll
    for (int z = 6; z < 16; ++z) { spBuf[z] = 0u; }
  }
}
#endif

#if LF_FL8_SEER_WIDE
#if LF_FL_SEER_WIDE_JOINT
// Wide 8-bit joint per-item selector (Mol-1 H=10/14, Protenix-2 H=8, OpenDDE H=6).
// Grid = (ceil(rg4/2), heads), 256 threads, 41 KiB static SMEM (3 CTAs/SM vs 130 KiB dynamic).
__global__ void __launch_bounds__(256, 3) seerWideJointMaskK(
    const uint8_t* __restrict__ q8, const uint8_t* __restrict__ kv, const float* __restrict__ bMax,
    int n, int tiles, int heads, uint32_t spDiag, uint64_t chainFloor,
    float massFloor, float thr, int minKeep, int maxKeep, bool pinLast,
    uint32_t* __restrict__ spBuf) {
#if LF_FL90
  const int g8 = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rg4 = (n + 3) >> 2;
  const int nLiveHf = (2 * g8 + 1 < rg4) ? 2 : 1;
  const int W = heads * 32;
  const int sub = lane >> 2;        // 0..7 (8 tokens in parallel)
  const int c8 = (lane & 3) * 8;    // 0, 8, 16, 24 (8-byte coalesced uint2)

  __shared__ half sQ[MAX_TILES16][32];
  __shared__ half sK[MAX_TILES16][34];
  __shared__ float sW[2][MAX_TILES16][64];
  __shared__ uint32_t sBad[2];

  if (tid < 2) { sBad[tid] = 0u; }
  __syncthreads();

  for (int hf = 0; hf < nLiveHf; ++hf) {
    const int rg = 2 * g8 + hf;
    const int r0 = rg * 4;
    bool badInput = false;
    constexpr int step = LF_FL8_SEER_WIDE_ALL ? 1 : 2;
#pragma unroll 1
    for (int t = warp; t < tiles; t += 8) {
      const int len = min(64, n - t * 64);
      float aq[8]{}, ak[8]{};
      int cnt = 0;
#pragma unroll 1
      for (int rr = 0; rr < 4; ++rr) {
        const int r = r0 + rr;
        if (r >= n) { break; }
        const uint8_t* qr = q8 + ((size_t)r * (size_t)n + (size_t)(t * 64)) * (size_t)(2 * W) + (size_t)h * 32u + (size_t)c8;
        const uint8_t* kr = kv + (((size_t)rg * (size_t)tiles + (size_t)t) * (size_t)heads + (size_t)h) * 16384u + (size_t)rr * 2048u;
#pragma unroll 1
        for (int tok = (LF_FL8_SEER_WIDE_ALL ? 0 : (rr & 1)) + sub * step; tok < len; tok += 8 * step, ++cnt) {
          const uint2 qv = __ldg(reinterpret_cast<const uint2*>(qr + (size_t)tok * (size_t)(2 * W)));
          const uint2 kw = __ldg(reinterpret_cast<const uint2*>(kr + (size_t)tok * 32u + (size_t)(c8 ^ ((tok & 4) << 2))));
          float f0, f1, f2, f3;
          unpackE4m3x4ToF(qv.x, f0, f1, f2, f3);
          aq[0] += f0; aq[1] += f1; aq[2] += f2; aq[3] += f3;
          unpackE4m3x4ToF(qv.y, f0, f1, f2, f3);
          aq[4] += f0; aq[5] += f1; aq[6] += f2; aq[7] += f3;
          unpackE4m3x4ToF(kw.x, f0, f1, f2, f3);
          ak[0] += f0; ak[1] += f1; ak[2] += f2; ak[3] += f3;
          unpackE4m3x4ToF(kw.y, f0, f1, f2, f3);
          ak[4] += f0; ak[5] += f1; ak[6] += f2; ak[7] += f3;
        }
      }
#pragma unroll
      for (int o = 4; o <= 16; o <<= 1) {
        cnt += __shfl_xor_sync(~0u, cnt, o);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          aq[e] += __shfl_xor_sync(~0u, aq[e], o);
          ak[e] += __shfl_xor_sync(~0u, ak[e], o);
        }
      }
      if (sub == 0) {
        const float inv = 1.f / (float)max(cnt, 1);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          if (!isfinite(aq[e]) || !isfinite(ak[e])) { badInput = true; }
          sQ[t][c8 + e] = __float2half_rn(aq[e] * inv);
          sK[t][c8 + e] = __float2half_rn(ak[e] * inv);
        }
      }
    }
    const bool badA = (__syncthreads_or(badInput) != 0);
    if (badA) {
      if (tid == 0) { sBad[hf] = 1u; }
    } else {
      jointPhaseB(h, hf, tiles, warp, lane, sQ, sK, bMax, sW, sBad);
    }
    __syncthreads();
  }

  jointPhaseC(g8, h, n, 0, rg4, nLiveHf, tiles, heads, spDiag, chainFloor,
              massFloor, thr, minKeep, maxKeep, pinLast, tid, warp, lane, false,
              sW, sBad, spBuf);
#else
  (void)q8; (void)kv; (void)bMax; (void)n; (void)tiles; (void)heads; (void)spDiag; (void)chainFloor;
  (void)massFloor; (void)thr; (void)minKeep; (void)maxKeep; (void)pinLast; (void)spBuf;
#endif
}
#endif
#ifndef LF_FL8_SEER_WIDE_8B
#define LF_FL8_SEER_WIDE_8B 0
#endif
constexpr int WIDE_TILE_WARPS = LF_FL8_SEER_WIDE_8B ? 2 : 1;
constexpr int WIDE_WARPS = 8 * WIDE_TILE_WARPS;
// Reads the packed keys and queries of four rows themselves (ginw90ManyK writes both), so the wide input projection needs no change.
// One or two warps per tile. Split channels only, preserving the token
// order within a channel and the block-wide nonfinite fallback.
__global__ void __launch_bounds__(32 * WIDE_WARPS, 1) seerWideMaskK(
    const uint8_t* __restrict__ q8, const uint8_t* __restrict__ kv, const float* __restrict__ bMax,
    int n, int tiles, int heads, int topK, uint64_t chainFloor, uint32_t* __restrict__ spBuf) {
#if LF_FL90
  extern __shared__ __align__(16) half wideS[];
  const int g = blockIdx.x, W = heads * 32, KP = W + 2;   // (the keys' rows a word apart in the banks: 32 lanes read 32 tiles at once)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  half* const sQ = wideS;
  half* const sK = wideS + tiles * W;
  constexpr int V = 16 / WIDE_TILE_WARPS;
  const int span = W / WIDE_TILE_WARPS;
  const int col = (warp % WIDE_TILE_WARPS) * span + lane * V;
  auto load = [](const uint8_t* p) {
#if LF_FL8_SEER_WIDE_8B
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return make_uint4(u.x, u.y, 0u, 0u);
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
  };
  bool bad = false;
#pragma unroll 1
  for (int t = warp / WIDE_TILE_WARPS; t < tiles; t += WIDE_WARPS / WIDE_TILE_WARPS) {
    if (lane * V >= span) continue;
    const int len = min(64, n - t * 64);
    float aq[V]{}, ak[V]{};
    int cnt = 0;
#pragma unroll 1
    for (int rr = 0; rr < 4; ++rr) {
      const int r = 4 * g + rr;
      if (r >= n) break;
      const uint8_t* qr = q8 + ((size_t)r * n + t * 64) * (size_t)(2 * W) + col;
      const uint8_t* kr = kv + (((size_t)g * tiles + t) * heads + (col >> 5)) * 16384u + rr * 2048;
      constexpr int step = LF_FL8_SEER_WIDE_ALL ? 1 : 2;
#pragma unroll 1
      for (int tok = LF_FL8_SEER_WIDE_ALL ? 0 : (rr & 1); tok < len; tok += step, ++cnt) {
        const uint4 qv = load(qr + (size_t)tok * (2 * W));
        // Each group of four tokens swaps the two 16-byte halves of K.
        const uint4 kw = load(kr + tok * 32 + ((col & 31) ^ ((tok & 4) << 2)));
        auto add = [](float (&a)[V], const uint4& v) {
          const uint32_t w[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
          for (int i = 0; i < V / 4; ++i) {
            float f0, f1, f2, f3;
            unpackE4m3x4ToF(w[i], f0, f1, f2, f3);
            a[4 * i] += f0; a[4 * i + 1] += f1; a[4 * i + 2] += f2; a[4 * i + 3] += f3;
          }
        };
        add(aq, qv); add(ak, kw);
      }
    }
    const float inv = 1.f / (float)max(cnt, 1);
#pragma unroll
    for (int e = 0; e < V; ++e) {
      if (!isfinite(aq[e]) || !isfinite(ak[e])) bad = true;
      sQ[t * W + col + e] = __float2half_rn(aq[e] * inv);
      sK[t * KP + col + e] = __float2half_rn(ak[e] * inv);
    }
  }
  const bool dense = __syncthreads_or(bad) != 0;
  uint64_t* const out = reinterpret_cast<uint64_t*>(spBuf + 16) + (size_t)g * heads * MAX_TILES16;
  const uint64_t fullM = tiles >= 64 ? ~0ull : ((1ull << tiles) - 1ull);
  const int kWant = min(max(topK, 3), tiles);
#pragma unroll 1
  for (int it = warp; it < heads * tiles; it += WIDE_WARPS) {
    const int h = it / tiles, qt = it - h * tiles;
    uint64_t m = 0ull;
    if (dense || kWant >= tiles) {
      m = fullM;
    } else {
      auto score = [&](int kt) -> float {
        if (kt >= tiles) return -1e30f;
        const half* a = sQ + qt * W + h * 32;
        const half* b = sK + kt * KP + h * 32;
        float dot = 0.f;
#pragma unroll
        for (int d = 0; d < 32; ++d) dot = fmaf(__half2float(a[d]), __half2float(b[d]), dot);
        const float bm = bMax[(h * MAX_TILES16 + qt) * MAX_TILES16 + kt];
        return (isfinite(dot) && isfinite(bm)) ? dot + bm : 1e30f;
      };
#if LF_FL8_SEER_WIDE_REDUX
      // score maps nonfinite inputs to the dense sentinel. Order the
      // remaining FP32 values as unsigned keys, tying both signed zeros.
      auto ordered = [](float x) {
        unsigned u = __float_as_uint(x);
        if (u == 0x80000000u) u = 0u;
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
      };
      unsigned rem0 = ordered(score(lane)), rem1 = ordered(score(lane + 32));
#pragma unroll 1
      for (int sel = 0; sel < kWant; ++sel) {
        const unsigned best = __reduce_max_sync(~0u, max(rem0, rem1));
        if (best >= ordered(1e29f)) { m = fullM; break; }
        if (best <= ordered(-1e29f)) break;
        // Keep all score bits. Ties go to the smallest tile, including
        // when both of this lane's candidates have the winning score.
        const int idx = rem0 == best ? lane : rem1 == best ? lane + 32 : 64;
        const int bestI = __reduce_min_sync(~0u, idx);
        m |= 1ull << bestI;
        if (lane == bestI) rem0 = 0u;
        if (lane + 32 == bestI) rem1 = 0u;
      }
#else
      float rem0 = score(lane), rem1 = score(lane + 32);
#pragma unroll 1
      for (int sel = 0; sel < kWant; ++sel) {
        float bestV = rem1 > rem0 ? rem1 : rem0;
        int bestI = rem1 > rem0 ? lane + 32 : lane;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float ov = __shfl_xor_sync(~0u, bestV, o);
          const int oi = __shfl_xor_sync(~0u, bestI, o);
          if (ov > bestV || (ov == bestV && oi < bestI)) { bestV = ov; bestI = oi; }
        }
        if (bestV >= 1e29f) { m = fullM; break; }   // (a value that is no number: every key tile)
        if (bestV <= -1e29f) break;
        m |= 1ull << bestI;
        if (lane == bestI) rem0 = -1e30f;
        if (lane + 32 == bestI) rem1 = -1e30f;
      }
#endif
      m = (m | chainFloor) & fullM;
      if (__popcll(m) < 3) m = (m | 7ull) & fullM;
    }
    if (lane == 0) out[h * MAX_TILES16 + qt] = m;
  }
  if (g == 0 && tid == 0) {
    spBuf[0] = 3u; spBuf[1] = 2u; spBuf[2] = (uint32_t)tiles; spBuf[3] = (uint32_t)heads;
#pragma unroll
    for (int z = 4; z < 16; ++z) spBuf[z] = 0u;
  }
#else
  (void)q8; (void)kv; (void)bMax; (void)n; (void)tiles; (void)heads; (void)topK; (void)chainFloor; (void)spBuf;
#endif
}
void launchWideSelectorTU(const uint8_t* q8, const uint8_t* kv, const half* bias, int n, int stride, int heads, int topK,
                          uint64_t chainFloor, float* bMax, uint32_t* spBuf, cudaStream_t stream) {
  const int tiles = (n + 63) / 64;
#if LF_FL_SEER_WIDE_JOINT
  const int rg4 = (n + 3) / 4;
  if (heads < 1 || heads > MAX_H || tiles < 4 || tiles > MAX_TILES16 || rg4 < 1 || rg4 > MAX_RG4_16) return;
  biasMaxTile16K<false><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, bMax);
  const int g8Cnt = (rg4 + 1) / 2;
  const int last = ((n - 1) & 63) + 1;
  seerWideJointMaskK<<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
      q8, kv, bMax, n, tiles, heads, 2u, chainFloor,
      0.01f * (float)LF_FL8_SEER_WIDE_JOINT_F, 0.01f * (float)LF_FL8_SEER_WIDE_JOINT_T,
      LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL8_SEER_WIDE_JOINT_MAX_K, last <= 48, spBuf);
  (void)topK;
  return;
#endif
  static LF_TLS bool attr = false;
  if (!attr) {
    const cudaError_t e = cudaFuncSetAttribute(seerWideMaskK, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)((size_t)MAX_TILES16 * (MAX_H * 64 + 2) * sizeof(half)));
    if (e != cudaSuccess) { fprintf(stderr, "seer: %s\n", cudaGetErrorString(e)); exit(1); }
    attr = true;
  }
  biasMaxTile16K<false><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, bMax);
  seerWideMaskK<<<(n + 3) / 4, 32 * WIDE_WARPS, (size_t)tiles * (heads * 64 + 2) * sizeof(half), stream>>>(
      q8, kv, bMax, n, tiles, heads, topK, chainFloor, spBuf);
}
#endif
#if LF_FL8_SP_SEER_SM100 || LF_FL8_SP_SEER_SM12
// Hopper's body is also live in Hopper PTX. Require a Blackwell image
// here so the host can never accept an empty device stub.
#if defined(__CUDA_ARCH__) && ((LF_FL8_SP_SEER_SM100 && __CUDA_ARCH__ == 1000) || \
    (LF_FL8_SP_SEER_SM12 && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)))
static __global__ void __launch_bounds__(32) seerBlackwellProbeK() {}
#else
static __global__ void __launch_bounds__(1) seerBlackwellProbeK() {}
#endif
bool meanSelectorBlackwellReady(int cc) {
  cudaFuncAttributes p{}, a{}, b{};
  if (cudaFuncGetAttributes(&p, seerBlackwellProbeK) != cudaSuccess ||
      cudaFuncGetAttributes(&a, biasMaxTile16K<false>) != cudaSuccess ||
      cudaFuncGetAttributes(&b, seerRg4MeanMaskK) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  auto live = [cc](int v) { return cc == 100 ? v == 100 : (v == 120 || v == 121); };
  return p.maxThreadsPerBlock == 32 && live(a.ptxVersion) && live(b.ptxVersion);
}
void launchMeanSelectorBlackwellTU(const half* bias, int n, int rows, int stride, int topK, uint64_t chainFloor,
                                    bool computeBias, half* qMean, const half* kMean, float* bMax,
                                    uint32_t* spBuf, cudaStream_t stream) {
  const int tiles = (n + 63) / 64;
  if (computeBias) biasMaxTile16K<false><<<dim3(tiles, tiles, SELECTOR_HEADS), 128, 0, stream>>>(bias, n, stride, bMax);
  seerRg4MeanMaskK<<<(rows + 3) / 4, 256, 0, stream>>>(rows, tiles, topK, 2u, chainFloor, qMean, kMean, bMax, spBuf);
}
#endif
void launchMeanSelectorTU(const half* bias, bool biasT, int n, int stride, int heads, int topK, uint64_t chainFloor,
                          half* qMean, const half* kMean, float* bMax,
                          uint32_t* spBuf, cudaStream_t stream) {
  const int tiles = (n + 63) / 64;
  const int rg4 = (n + 3) / 4;
  if (heads != 4 || tiles < 4 || tiles > MAX_TILES16 || rg4 > MAX_RG4_16) return;
  if (biasT) biasMaxTile16K<true><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, bMax);
  else       biasMaxTile16K<false><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, bMax);
  seerRg4MeanMaskK<<<rg4, 256, 0, stream>>>(n, tiles, topK, 2u, chainFloor, qMean, kMean, bMax, spBuf);
}
#if LF_FL_SEER_JOINT
// Fresh-every-call joint per-item softmax-mass selector (heads=4, up to 64 tiles, 8-bit & 16-bit).
// Combines normalized per-query-tile softmax masses over each consumer item's rows and query tiles
// (including both 4-row halves of PAIR8), then selects once under mass floor F and marginal threshold T
// (WARP C354 policy). Writes one uint64_t per JointGroups slot (buf[0]==5); getItemMask reads one word.
__global__ void __launch_bounds__(256, 3) seerRg4JointMaskK(
    int n, int tiles, uint32_t spDiag, uint64_t chainFloor,
    float massFloor, float thr, int minKeep, int maxKeep, bool pinLast,
    const half* __restrict__ seerQ,
    const half* __restrict__ seerK,
    const float* __restrict__ bMax,
    uint32_t* __restrict__ spBuf) {
#if LF_FL90
  const int g8 = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rg4 = (n + 3) >> 2;
  const int nLiveHf = (2 * g8 + 1 < rg4) ? 2 : 1;

  __shared__ half sQ[MAX_TILES16][32];
  __shared__ half sK[MAX_TILES16][34];
  __shared__ float sW[2][MAX_TILES16][64];
  __shared__ uint32_t sBad[2];

  auto warpMax = [](float v) __attribute__((always_inline)) -> float {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v = fmaxf(v, __shfl_xor_sync(~0u, v, o)); }
    return v;
  };
  auto warpSum = [](float v) __attribute__((always_inline)) -> float {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(~0u, v, o); }
    return v;
  };

  if (tid < 2) { sBad[tid] = 0u; }
  __syncthreads();

  // Phase A + B: for each live 4-row half, average head h's tile means and compute normalized
  // per-query-tile softmax weights over all key tiles (log2 scores -> exp2f).
  for (int hf = 0; hf < nLiveHf; ++hf) {
    const int rg = 2 * g8 + hf;
    const int r0 = rg * 4, rEnd = min(n, r0 + 4), rCnt = max(1, rEnd - r0);
    const float invR = 1.f / (float)rCnt;
    bool badInput = false;
    const int totalV = tiles * 4;  // 32 halfs per tile = 4 uint4 loads
    for (int idx = tid; idx < totalV; idx += 256) {
      const int t = idx >> 2, c8 = (idx & 3) * 8;
      uint4 qv4[4], kv4[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (r0 + i < rEnd) {
          const size_t off = ((size_t)(r0 + i) * (size_t)tiles + (size_t)t) * 128u + (size_t)h * 32u + (size_t)c8;
          qv4[i] = __ldg(reinterpret_cast<const uint4*>(seerQ + off));
          kv4[i] = __ldg(reinterpret_cast<const uint4*>(seerK + off));
        }
      }
      float sq[8], sk[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) { sq[e] = 0.f; sk[e] = 0.f; }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (r0 + i < rEnd) {
          const half* qh = reinterpret_cast<const half*>(&qv4[i]);
          const half* kh = reinterpret_cast<const half*>(&kv4[i]);
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float qv = __half2float(qh[e]);
            const float kv = __half2float(kh[e]);
            if (!isfinite(qv) || !isfinite(kv)) { badInput = true; }
            sq[e] += qv; sk[e] += kv;
          }
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        sQ[t][c8 + e] = __float2half_rn(sq[e] * invR);
        sK[t][c8 + e] = __float2half_rn(sk[e] * invR);
      }
    }
    const bool badA = (__syncthreads_or(badInput) != 0);
    if (badA) {
      if (tid == 0) { sBad[hf] = 1u; }
    } else {
      auto scoreTile = [&](int qt, int kt) __attribute__((always_inline)) -> float {
        if (kt >= tiles) { return -1e30f; }
        const half* qP = &sQ[qt][0];
        const half* kP = &sK[kt][0];
        float dot = 0.f;
#pragma unroll
        for (int d = 0; d < 32; ++d) {
          dot = fmaf(__half2float(qP[d]), __half2float(kP[d]), dot);
        }
        const float bm = bMax[(h * MAX_TILES16 + qt) * MAX_TILES16 + kt];
        return (isfinite(dot) && isfinite(bm)) ? (dot + bm) : 1e30f;
      };
      for (int qt = warp; qt < tiles; qt += 8) {
        const float s0 = scoreTile(qt, lane);
        const float s1 = scoreTile(qt, lane + 32);
        const bool badLane = (lane < tiles && (s0 >= 1e29f || isnan(s0))) ||
                             (lane + 32 < tiles && (s1 >= 1e29f || isnan(s1)));
        const bool badAny = (__any_sync(~0u, badLane) != 0);
        const float mx = warpMax(fmaxf(s0, s1));
        const float e0 = (lane < tiles && s0 > -1e20f && mx > -1e20f) ? exp2f(s0 - mx) : 0.f;
        const float e1 = (lane + 32 < tiles && s1 > -1e20f && mx > -1e20f) ? exp2f(s1 - mx) : 0.f;
        const float z = warpSum(e0 + e1);
        if (badAny || !(z > 0.f) || !isfinite(z)) {
          if (lane == 0) { atomicOr(&sBad[hf], 1u); }
          sW[hf][qt][lane] = 0.f;
          sW[hf][qt][lane + 32] = 0.f;
        } else {
          const float invZ = 1.f / z;
          sW[hf][qt][lane] = e0 * invZ;
          sW[hf][qt][lane + 32] = e1 * invZ;
        }
      }
    }
    __syncthreads();
  }

  // Phase C: One selection per JointGroups item (quads, T%4-compacted triples, and conditional PAIR8 tail).
  using Groups = fl90::JointGroups;
  const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
  const int kMin = min(max(minKeep, 3), tiles);
  const int kMax = min(max(maxKeep, kMin), tiles);
  const uint64_t pinTailBit = pinLast ? (1ull << (tiles - 1)) : 0ull;
  uint64_t* const itemMask = reinterpret_cast<uint64_t*>(spBuf + 16);

  auto pickJointMask = [&](float p0, float p1, uint64_t fMask, bool forceDense) __attribute__((always_inline)) -> uint64_t {
    if (forceDense) { return fullM; }
    const float pSum = warpSum(p0 + p1);
    if (pSum > 0.f && isfinite(pSum)) {
      const float invS = 1.f / pSum;
      p0 *= invS; p1 *= invS;
    } else {
      const float uni = 1.f / (float)tiles;
      p0 = (lane < tiles) ? uni : 0.f;
      p1 = (lane + 32 < tiles) ? uni : 0.f;
    }
    uint64_t m = fMask & fullM;
    float kept = warpSum(
        ((lane < tiles && (((m >> lane) & 1ull) != 0ull)) ? p0 : 0.f) +
        ((lane + 32 < tiles && (((m >> (lane + 32)) & 1ull) != 0ull)) ? p1 : 0.f));
    while ((kept < massFloor || __popcll(m) < kMin || thr > 0.f) && __popcll(m) < kMax && m != fullM) {
      const float c0 = (lane < tiles && (((m >> lane) & 1ull) == 0ull)) ? p0 : -1.f;
      const float c1 = (lane + 32 < tiles && (((m >> (lane + 32)) & 1ull) == 0ull)) ? p1 : -1.f;
      float bestV = (c1 > c0) ? c1 : c0;
      int bestI = (c1 > c0) ? (lane + 32) : lane;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(~0u, bestV, o);
        const int oi = __shfl_xor_sync(~0u, bestI, o);
        if (ov > bestV || (ov == bestV && oi < bestI)) { bestV = ov; bestI = oi; }
      }
      if (bestV < 0.f) { break; }
      if (thr > 0.f && kept >= massFloor && __popcll(m) >= kMin && bestV * (float)tiles < thr) { break; }
      m |= (1ull << bestI);
      if (bestV > 0.f) { kept += bestV; }
    }
    if (__popcll(m) < 3) { m = (m | 7ull) & fullM; }
    return m & fullM;
  };

  // Compact triple offsets by tiles%4 (CODEX #3976): cuts T=16 19->16 (2 waves) & T=22 21->15 (2 waves), zero mask change.
  const int rem4 = tiles & 3;
  const int nTrips = (rem4 == 0) ? (tiles >= 16 ? 4 : 0)
                   : (rem4 == 1) ? 4
                   : (rem4 == 2) ? 2 : 1;
  const bool needPair = ((rem4 == 2 && tiles >= 10) || (rem4 == 1 && tiles >= 9)) &&
                        (rg4 >= 2) && ((rg4 & 1) == 0);
  auto tripOffsetAt = [rem4](int ti) __attribute__((always_inline)) -> int {
    if (rem4 == 0) { return ti * 3; }                 // {0, 3, 6, 9} (SplitTail)
    if (rem4 == 1) { return ti == 0 ? 0 : (ti == 1 ? 2 : (ti == 2 ? 3 : 6)); } // {0, 2, 3, 6} (normal + PAIR8=2)
    if (rem4 == 2) { return ti * 3; }                 // {0, 3} (normal + NOPAIR)
    return 0;                                         // {0}
  };
  const int nQuads = tiles >> 2;
  const int nPerHf = nQuads + nTrips;
  const int totalTasks = nLiveHf * nPerHf + (needPair ? 1 : 0);

  for (int task = warp; task < totalTasks; task += 8) {
    if (needPair && task == nLiveHf * nPerHf) {
      const bool dense = (sBad[0] != 0u) || (nLiveHf == 2 && sBad[1] != 0u) || (massFloor >= 1.f);
      const int q0 = tiles - 2;
      float p0 = 0.f, p1 = 0.f;
      if (!dense) {
        for (int hf = 0; hf < nLiveHf; ++hf) {
          p0 += sW[hf][q0][lane] + sW[hf][q0 + 1][lane];
          p1 += sW[hf][q0][lane + 32] + sW[hf][q0 + 1][lane + 32];
        }
      }
      uint64_t fMask = chainFloor | pinTailBit;
      if (spDiag & 2u) {
        const int rt0 = (8 * g8) >> 6;
        if (rt0 < tiles) { fMask |= (1ull << rt0); }
        if (spDiag & 8u) {
          if (rt0 > 0) { fMask |= (1ull << (rt0 - 1)); }
          if (rt0 + 1 < tiles) { fMask |= (1ull << (rt0 + 1)); }
        }
        if (nLiveHf == 2) {
          const int rt1 = (8 * g8 + 4) >> 6;
          if (rt1 < tiles) { fMask |= (1ull << rt1); }
          if (spDiag & 8u) {
            if (rt1 > 0) { fMask |= (1ull << (rt1 - 1)); }
            if (rt1 + 1 < tiles) { fMask |= (1ull << (rt1 + 1)); }
          }
        }
      }
      const uint64_t m = pickJointMask(p0, p1, fMask, dense);
      if (lane == 0) {
        itemMask[(((size_t)(2 * g8) * 4u + (size_t)h) << 6) + (size_t)Groups::PAIR] = m;
        if (nLiveHf == 2) {
          itemMask[(((size_t)(2 * g8 + 1) * 4u + (size_t)h) << 6) + (size_t)Groups::PAIR] = m;
        }
      }
    } else {
      const int hf = task / nPerHf;
      const int loc = task - hf * nPerHf;
      const int rg = 2 * g8 + hf;
      const bool dense = (sBad[hf] != 0u) || (massFloor >= 1.f);
      int slotIdx, q0, width;
      if (loc < nQuads) {
        slotIdx = loc;
        q0 = loc * 4;
        width = 4;
      } else {
        const int off = tripOffsetAt(loc - nQuads);
        q0 = tiles - 3 - off;
        if (q0 < 0) { continue; }
        slotIdx = Groups::TRIP + off;
        width = 3;
      }
      float p0 = 0.f, p1 = 0.f;
      if (!dense) {
        for (int qi = 0; qi < width; ++qi) {
          p0 += sW[hf][q0 + qi][lane];
          p1 += sW[hf][q0 + qi][lane + 32];
        }
      }
      uint64_t fMask = chainFloor | pinTailBit;
      if (spDiag & 2u) {
        const int rt = (rg * 4) >> 6;
        if (rt < tiles) { fMask |= (1ull << rt); }
        if (spDiag & 8u) {
          if (rt > 0) { fMask |= (1ull << (rt - 1)); }
          if (rt + 1 < tiles) { fMask |= (1ull << (rt + 1)); }
        }
      }
      const uint64_t m = pickJointMask(p0, p1, fMask, dense);
      if (lane == 0) {
        itemMask[(((size_t)rg * 4u + (size_t)h) << 6) + (size_t)slotIdx] = m;
      }
    }
  }

  if (g8 == 0 && h == 0 && tid == 0) {
    spBuf[0] = Groups::TAG;
    spBuf[1] = spDiag;
    spBuf[2] = (uint32_t)tiles;
    spBuf[3] = 4u;
#pragma unroll
    for (int z = 4; z < 16; ++z) { spBuf[z] = 0u; }
  }
#else
  (void)n; (void)tiles; (void)spDiag; (void)chainFloor; (void)massFloor; (void)thr;
  (void)minKeep; (void)maxKeep; (void)pinLast; (void)seerQ; (void)seerK; (void)bMax; (void)spBuf;
#endif
}

void launchJointMeanSelectorTU(const half* bias, bool biasT, int n, int stride, int heads,
                               uint32_t spDiag, int massFloorPct, int thrPct, int minKeep, int maxKeep, bool pinLast,
                               uint64_t chainFloor, half* qMean, const half* kMean,
                               float* bMax, uint32_t* spBuf, cudaStream_t stream) {
  const int tiles = (n + 63) / 64;
  const int rg4 = (n + 3) / 4;
  if (heads != 4 || tiles < 4 || tiles > MAX_TILES16 || rg4 > MAX_RG4_16) return;
  if (biasT) biasMaxTile16K<true><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, bMax);
  else       biasMaxTile16K<false><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, bMax);
  const int g8Cnt = (rg4 + 1) / 2;
  seerRg4JointMaskK<<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
      n, tiles, spDiag, chainFloor, 0.01f * (float)massFloorPct, 0.01f * (float)thrPct,
      minKeep, maxKeep, pinLast, qMean, kMean, bMax, spBuf);
}
#endif
#if LF_FL16_SEER_WIDE != 0
// Wide gated 16-bit 64-tile SeerAttention selector (heads in 5..16, D=32, whole or chunked):
// computes per-(rg4, head) tile means directly from qkvg in 8.25 KiB SMEM (zero qMean/kMean HBM),
// then selects top-K + row-diagonal + !hasFullTile(c) chain floor with dense NaN/Inf fallback.
// LF_FL16_SEER_SCAN 1: every Q and K value is read and checked for a non-finite one. 0: only the tokens that make the means (one in
// JSTRIDE), eight reads in flight. The same means and masks for finite input, at a quarter of the traffic.
#ifndef LF_FL16_SEER_SCAN
#define LF_FL16_SEER_SCAN 1
#endif
template <bool QBYTES, int JSTRIDE>
__global__ void __launch_bounds__(256, 4) seerGated16MeanMaskK(
    const half* __restrict__ qkvg,
    int n, int rows, int chunkRow0, int tiles, int heads, int topK, uint32_t spDiag,
    uint64_t chainFloor, float qScale,
    const float* __restrict__ bMax,
    uint32_t* __restrict__ spBuf) {
#if LF_FL90
  const int g = blockIdx.x, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = g * 4, rEnd = min(rows, r0 + 4);
  const size_t W = (size_t)heads * 32u;
  const size_t jStrideH = 4u * W, rowStrideH = (size_t)n * jStrideH;
  const uint8_t* qkvgB = reinterpret_cast<const uint8_t*>(qkvg);
  const size_t jStrideB = 8u * W, rowStrideB = (size_t)n * jStrideB;
  __shared__ half sQ[MAX_TILES16][32];
  // A warp reads the same channel from consecutive key tiles. Offset each row by one extra bank.
  __shared__ half sK[MAX_TILES16][32 + 2];
  bool badInput = false;
  for (int t = warp; t < tiles; t += 8) {
    const int jStart = t * 64, jEnd = min(n, jStart + 64);
    float sq = 0.f, sk = 0.f;
    int cnt = 0;
#if !LF_FL16_SEER_SCAN
    constexpr int NS = JSTRIDE >= 8 ? 64 / JSTRIDE : 8;   // (reads in flight: 16 spill)
    static_assert(64 % (NS * JSTRIDE) == 0, "the sampled tokens of a tile");
#pragma unroll 1
    for (int r = r0; r < rEnd; ++r)
#pragma unroll 1
    for (int j0 = jStart; j0 < jEnd; j0 += NS * JSTRIDE) {
      const size_t rOffH = (size_t)r * rowStrideH, rOffB = (size_t)r * rowStrideB;
      float qv[NS], kv[NS];
#pragma unroll
      for (int i = 0; i < NS; ++i) {
        const int j = j0 + i * JSTRIDE;
        qv[i] = kv[i] = 0.f;
        if (j < jEnd) {
          kv[i] = __half2float(qkvg[rOffH + (size_t)j * jStrideH + W + (size_t)h * 32u + (size_t)lane]);
          if constexpr (QBYTES) qv[i] = e4m3ToF(qkvgB[rOffB + (size_t)j * jStrideB + (size_t)h * 32u + (size_t)lane]);
          else                  qv[i] = __half2float(qkvg[rOffH + (size_t)j * jStrideH + (size_t)h * 32u + (size_t)lane]);
        }
      }
#pragma unroll
      for (int i = 0; i < NS; ++i) {
        if (j0 + i * JSTRIDE < jEnd) {
          if (!isfinite(qv[i]) || !isfinite(kv[i])) badInput = true;
          sq += qv[i]; sk += kv[i]; ++cnt;
        }
      }
    }
#else
    for (int r = r0; r < rEnd; ++r) {
      const size_t rOffH = (size_t)r * rowStrideH;
      const size_t rOffB = (size_t)r * rowStrideB;
      // Scan every input for nonfinite values. Only the original stride
      // contributes to the means, in the same order.
      for (int j = jStart; j < jEnd; ++j) {
        const float kv = __half2float(qkvg[rOffH + (size_t)j * jStrideH + W + (size_t)h * 32u + (size_t)lane]);
        float qv;
        if constexpr (QBYTES) {
          qv = e4m3ToF(qkvgB[rOffB + (size_t)j * jStrideB + (size_t)h * 32u + (size_t)lane]);
        } else {
          qv = __half2float(qkvg[rOffH + (size_t)j * jStrideH + (size_t)h * 32u + (size_t)lane]);
        }
        if (!isfinite(qv) || !isfinite(kv)) { badInput = true; }
        if ((j - jStart) % JSTRIDE != 0) continue;
        sq += qv; sk += kv; ++cnt;
      }
    }
#endif
    const float inv = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
    sQ[t][lane] = __float2half_rn(sq * (inv * qScale));
    sK[t][lane] = __float2half_rn(sk * inv);
  }
  const bool denseGroup = __syncthreads_or(badInput) != 0;
  uint64_t* itemMask = reinterpret_cast<uint64_t*>(spBuf + 16);
  const size_t maskBase = (size_t)(g * heads + h) * (size_t)MAX_TILES16;
  const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
  const int kWant = min(max(topK, 3), tiles);
  auto scoreTile = [&](int qt, int kt) __attribute__((always_inline)) -> float {
    if (kt >= tiles) return -1e30f;
    const half* qP = &sQ[qt][0];
    const half* kP = &sK[kt][0];
    float dot = 0.f;
#pragma unroll
    for (int d = 0; d < 32; ++d) {
      dot = fmaf(__half2float(qP[d]), __half2float(kP[d]), dot);
    }
    const float bm = bMax[(h * MAX_TILES16 + qt) * MAX_TILES16 + kt];
    return (isfinite(dot) && isfinite(bm)) ? (dot + bm) : 1e30f;
  };
#if LF_FL16_SEER_GROUPS
  __shared__ uint64_t picked[MAX_TILES16];
#endif
  for (int qt = warp; qt < tiles; qt += 8) {
    uint64_t m = 0ull;
    if (denseGroup || kWant >= tiles) {
      m = fullM;
    } else {
#if LF_FL_SEER_MEAN_REDUX
      const int inactive = meanScoreKey(-1e30f);
      int rem0 = meanScoreKey(scoreTile(qt, lane)), rem1 = meanScoreKey(scoreTile(qt, lane + 32));
      for (int sel = 0; sel < kWant; ++sel) {
        const int best = __reduce_max_sync(~0u, max(rem0, rem1));
        if (best >= meanScoreKey(1e29f)) { m = fullM; break; }
        if (best <= meanScoreKey(-1e29f)) break;
        const int bestI = __reduce_min_sync(~0u, rem0 == best ? lane : (rem1 == best ? lane + 32 : 64));
        m |= (1ull << bestI);
        if (lane == bestI) rem0 = inactive;
        if (lane + 32 == bestI) rem1 = inactive;
      }
#else
      float rem0 = scoreTile(qt, lane);
      float rem1 = scoreTile(qt, lane + 32);
      for (int sel = 0; sel < kWant; ++sel) {
        float bestV = (rem1 > rem0) ? rem1 : rem0;
        int bestI = (rem1 > rem0) ? (lane + 32) : lane;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bestV, o);
          const int oi = __shfl_xor_sync(0xffffffffu, bestI, o);
          if (ov > bestV || (ov == bestV && oi < bestI)) { bestV = ov; bestI = oi; }
        }
        if (bestV >= 1e29f) { m = fullM; break; }
        if (bestV <= -1e29f) break;
        m |= (1ull << bestI);
        if (lane == bestI) rem0 = -1e30f;
        if (lane + 32 == bestI) rem1 = -1e30f;
      }
#endif
      if (spDiag & 1u) {
        m |= (1ull << qt);
        if (spDiag & 4u) {
          if (qt > 0) m |= (1ull << (qt - 1));
          if (qt + 1 < tiles) m |= (1ull << (qt + 1));
        }
      }
      m = (m | chainFloor) & fullM;
      if (__popcll(m) < 3) { m = (m | 7ull) & fullM; }
    }
#if LF_FL16_SEER_GROUPS
    if (lane == 0) picked[qt] = m;
#else
    if (lane == 0) { itemMask[maskBase + (size_t)qt] = m; }
#endif
  }
#if LF_FL16_SEER_GROUPS
  // The row pin is shared across every query in this group. Storing it
  // on both halves of a PAIR8 also handles a chunk spanning a boundary.
  __syncthreads();
  using Groups = fl90::Wide16Groups;
  if (tid <= Groups::PAIR) {
    const int q = Groups::start(tiles, tid);
    const int width = tid == Groups::PAIR ? 2 : (tid >= Groups::TRIP ? 3 : 4);
    if (q >= 0 && q + width <= tiles) {
      uint64_t m = picked[q] | picked[q + 1];
      if (width >= 3) m |= picked[q + 2];
      if (width == 4) m |= picked[q + 3];
      if (spDiag & 2u) {
        const int first = (chunkRow0 + r0) >> 6, last = (chunkRow0 + rEnd - 1) >> 6;
        m |= (1ull << first) | (1ull << last);
        if (spDiag & 8u) {
          if (first > 0) m |= 1ull << (first - 1);
          if (last + 1 < tiles) m |= 1ull << (last + 1);
        }
      }
      itemMask[maskBase + tid] = m;
    }
  }
#endif
  if (blockIdx.x == 0 && blockIdx.y == 0 && tid == 0) {
#if LF_FL16_SEER_GROUPS
    spBuf[0] = Groups::TAG;
#else
    spBuf[0] = 3u;
#endif
    spBuf[1] = spDiag;
    spBuf[2] = (uint32_t)tiles;
    spBuf[3] = (uint32_t)heads;
    spBuf[4] = (uint32_t)chunkRow0;
    spBuf[5] = (uint32_t)rows;
#pragma unroll
    for (int z = 6; z < 16; ++z) spBuf[z] = 0u;
  }
#else
  (void)qkvg; (void)n; (void)rows; (void)chunkRow0; (void)tiles; (void)heads; (void)topK;
  (void)spDiag; (void)chainFloor; (void)qScale; (void)bMax; (void)spBuf;
#endif
}
#if LF_FL_SEER_WIDE_JOINT
// Wide 16-bit joint per-item selector (Mol-1, Protenix-2, OpenDDE; supports chunked rows & QBYTES).
template <bool QBYTES, int JSTRIDE>
__global__ void __launch_bounds__(256, 3) seerGated16JointMaskK(
    const half* __restrict__ qkvg,
    int n, int rows, int chunkRow0, int tiles, int heads, uint32_t spDiag,
    uint64_t chainFloor, float qScale,
    float massFloor, float thr, int minKeep, int maxKeep, bool pinLast,
    const float* __restrict__ bMax,
    uint32_t* __restrict__ spBuf) {
#if LF_FL90
  const int g8 = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rg4 = (rows + 3) >> 2;
  const int nLiveHf = (2 * g8 + 1 < rg4) ? 2 : 1;
  const size_t W = (size_t)heads * 32u;
  const size_t jStrideH = 4u * W, rowStrideH = (size_t)n * jStrideH;
  const uint8_t* qkvgB = reinterpret_cast<const uint8_t*>(qkvg);
  const size_t jStrideB = 8u * W, rowStrideB = (size_t)n * jStrideB;

  __shared__ half sQ[MAX_TILES16][32];
  __shared__ half sK[MAX_TILES16][34];
  __shared__ float sW[2][MAX_TILES16][64];
  __shared__ uint32_t sBad[2];

  if (tid < 2) { sBad[tid] = 0u; }
  __syncthreads();

  for (int hf = 0; hf < nLiveHf; ++hf) {
    const int rg = 2 * g8 + hf;
    const int r0 = rg * 4, rEnd = min(rows, r0 + 4);
    bool badInput = false;
    for (int t = warp; t < tiles; t += 8) {
      const int jStart = t * 64, jEnd = min(n, jStart + 64);
      float sq = 0.f, sk = 0.f;
      int cnt = 0;
#if !LF_FL16_SEER_SCAN
      constexpr int NS = JSTRIDE >= 8 ? 64 / JSTRIDE : 8;   // (reads in flight: 16 spill)
      static_assert(64 % (NS * JSTRIDE) == 0, "the sampled tokens of a tile");
#pragma unroll 1
      for (int r = r0; r < rEnd; ++r)
#pragma unroll 1
      for (int j0 = jStart; j0 < jEnd; j0 += NS * JSTRIDE) {
        const size_t rOffH = (size_t)r * rowStrideH, rOffB = (size_t)r * rowStrideB;
        float qv[NS], kv[NS];
#pragma unroll
        for (int i = 0; i < NS; ++i) {
          const int j = j0 + i * JSTRIDE;
          qv[i] = kv[i] = 0.f;
          if (j < jEnd) {
            kv[i] = __half2float(qkvg[rOffH + (size_t)j * jStrideH + W + (size_t)h * 32u + (size_t)lane]);
            if constexpr (QBYTES) { qv[i] = e4m3ToF(qkvgB[rOffB + (size_t)j * jStrideB + (size_t)h * 32u + (size_t)lane]); }
            else                  { qv[i] = __half2float(qkvg[rOffH + (size_t)j * jStrideH + (size_t)h * 32u + (size_t)lane]); }
          }
        }
#pragma unroll
        for (int i = 0; i < NS; ++i) {
          if (j0 + i * JSTRIDE < jEnd) {
            if (!isfinite(qv[i]) || !isfinite(kv[i])) { badInput = true; }
            sq += qv[i]; sk += kv[i]; ++cnt;
          }
        }
      }
#else
      for (int r = r0; r < rEnd; ++r) {
        const size_t rOffH = (size_t)r * rowStrideH;
        const size_t rOffB = (size_t)r * rowStrideB;
        for (int j = jStart; j < jEnd; ++j) {
          const float kv = __half2float(qkvg[rOffH + (size_t)j * jStrideH + W + (size_t)h * 32u + (size_t)lane]);
          float qv;
          if constexpr (QBYTES) {
            qv = e4m3ToF(qkvgB[rOffB + (size_t)j * jStrideB + (size_t)h * 32u + (size_t)lane]);
          } else {
            qv = __half2float(qkvg[rOffH + (size_t)j * jStrideH + (size_t)h * 32u + (size_t)lane]);
          }
          if (!isfinite(qv) || !isfinite(kv)) { badInput = true; }
          if ((j - jStart) % JSTRIDE != 0) { continue; }
          sq += qv; sk += kv; ++cnt;
        }
      }
#endif
      const float inv = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
      sQ[t][lane] = __float2half_rn(sq * (inv * qScale));
      sK[t][lane] = __float2half_rn(sk * inv);
    }
    const bool badA = (__syncthreads_or(badInput) != 0);
    if (badA) {
      if (tid == 0) { sBad[hf] = 1u; }
    } else {
      jointPhaseB(h, hf, tiles, warp, lane, sQ, sK, bMax, sW, sBad);
    }
    __syncthreads();
  }

  jointPhaseC(g8, h, rows, chunkRow0, rg4, nLiveHf, tiles, heads, spDiag, chainFloor,
              massFloor, thr, minKeep, maxKeep, pinLast, tid, warp, lane, true,
              sW, sBad, spBuf);
#else
  (void)qkvg; (void)n; (void)rows; (void)chunkRow0; (void)tiles; (void)heads; (void)spDiag;
  (void)chainFloor; (void)qScale; (void)massFloor; (void)thr; (void)minKeep; (void)maxKeep;
  (void)pinLast; (void)bMax; (void)spBuf;
#endif
}
#endif
void launchWide16MeanSelectorTU(const half* qkvg, const half* bias, int n, int rows, int chunkRow0,
                                int stride, int heads, int topK, uint64_t chainFloor,
                                bool qBytes, float qScale, float* bMax, uint32_t* spBuf, cudaStream_t stream) {
  const int tiles = (n + 63) / 64;
  const int rg4 = (rows + 3) / 4;
  if (heads <= 4 || heads > MAX_H || tiles < 4 || tiles > MAX_TILES16 || rg4 < 1 || rg4 > MAX_RG4_16) return;
  if (chunkRow0 == 0) {
    biasMaxTile16K<false><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, bMax);
  }
  constexpr int jStride = (LF_FL16_SEER_WIDE_STRIDE > 0) ? LF_FL16_SEER_WIDE_STRIDE : 1;
#if LF_FL_SEER_WIDE_JOINT
  const int g8Cnt = (rg4 + 1) / 2;
  const float massFloor = 0.01f * (float)LF_FL16_SEER_WIDE_JOINT_F;
  const float thr       = 0.01f * (float)LF_FL16_SEER_WIDE_JOINT_T;
  const bool pinLast    = ((n & 63) != 0);
  if (qBytes) {
    seerGated16JointMaskK<true, jStride><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, heads, 2u, chainFloor, qScale,
        massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL16_SEER_WIDE_JOINT_MAX_K, pinLast, bMax, spBuf);
  } else {
    seerGated16JointMaskK<false, jStride><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, heads, 2u, chainFloor, qScale,
        massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL16_SEER_WIDE_JOINT_MAX_K, pinLast, bMax, spBuf);
  }
  (void)topK;
  return;
#endif
  if (qBytes) {
    seerGated16MeanMaskK<true, jStride><<<dim3(rg4, heads), 256, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, heads, topK, 2u, chainFloor, qScale, bMax, spBuf);
  } else {
    seerGated16MeanMaskK<false, jStride><<<dim3(rg4, heads), 256, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, heads, topK, 2u, chainFloor, qScale, bMax, spBuf);
  }
}
#endif
#if LF_FL64_SEER != 0
// D=64 64-tile SeerAttention selector (Chai-1: H=4, D=64, W=256, 16-bit and 8-bit):
// computes per-(rg4, head) 64-dim tile means directly from qkvg in 16.25 KiB SMEM (0 qMean/kMean HBM),
// then selects top-K + row-diagonal + !hasFullTile(c) chain floor with dense NaN/Inf fallback.
template <bool F8, int JSTRIDE>
__global__ void __launch_bounds__(256, 3) seerD64MeanMaskK(
    const half* __restrict__ qkvg,
    int n, int rows, int chunkRow0, int tiles, int topK, uint32_t spDiag,
    uint64_t chainFloor, float qScale,
    const float* __restrict__ bMax,
    uint32_t* __restrict__ spBuf) {
#if LF_FL90
  const int g = blockIdx.x, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = g * 4, rEnd = min(rows, r0 + 4);
  constexpr size_t W = 256u; // 4 heads * D=64
  constexpr size_t jStrideH = 4u * W, jStrideB = 8u * W;
  const size_t rowStrideH = (size_t)n * jStrideH;
  const size_t rowStrideB = (size_t)n * jStrideB;
  const uint8_t* qkvgB = reinterpret_cast<const uint8_t*>(qkvg);
  __shared__ half sQ[MAX_TILES16][64];
  // A warp reads the same channel from consecutive key tiles. Offset each row by one extra bank.
  __shared__ half sK[MAX_TILES16][64 + 2];
  bool badInput = false;
  for (int t = warp; t < tiles; t += 8) {
    const int jStart = t * 64, jEnd = min(n, jStart + 64);
    float sq0 = 0.f, sq1 = 0.f, sk0 = 0.f, sk1 = 0.f;
    int cnt = 0;
    for (int r = r0; r < rEnd; ++r) {
      const size_t rOffH = (size_t)r * rowStrideH;
      const size_t rOffB = (size_t)r * rowStrideB;
      // Unselected K tiles still need to trigger the dense fallback.
      for (int j = jStart; j < jEnd; ++j) {
        float q0v, q1v, k0v, k1v;
        if constexpr (F8) {
          const size_t bOff = rOffB + (size_t)j * jStrideB + (size_t)h * 64u + (size_t)lane;
          q0v = e4m3ToF(qkvgB[bOff]);
          q1v = e4m3ToF(qkvgB[bOff + 32u]);
          k0v = e4m3ToF(qkvgB[bOff + 2u * W]);
          k1v = e4m3ToF(qkvgB[bOff + 2u * W + 32u]);
        } else {
          const size_t hOff = rOffH + (size_t)j * jStrideH + (size_t)h * 64u + (size_t)lane;
          q0v = __half2float(qkvg[hOff]);
          q1v = __half2float(qkvg[hOff + 32u]);
          k0v = __half2float(qkvg[hOff + W]);
          k1v = __half2float(qkvg[hOff + W + 32u]);
        }
        if (!isfinite(q0v) || !isfinite(q1v) || !isfinite(k0v) || !isfinite(k1v)) { badInput = true; }
        if ((j - jStart) % JSTRIDE != 0) continue;
        sq0 += q0v; sq1 += q1v; sk0 += k0v; sk1 += k1v; ++cnt;
      }
    }
    const float inv = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
    sQ[t][lane]      = __float2half_rn(sq0 * (inv * qScale));
    sQ[t][lane + 32] = __float2half_rn(sq1 * (inv * qScale));
    sK[t][lane]      = __float2half_rn(sk0 * inv);
    sK[t][lane + 32] = __float2half_rn(sk1 * inv);
  }
  const bool denseGroup = __syncthreads_or(badInput) != 0;
  uint64_t* itemMask = reinterpret_cast<uint64_t*>(spBuf + 16);
  const size_t maskBase = (size_t)(g * 4 + h) * (size_t)MAX_TILES16;
  const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
  const int kWant = min(max(topK, 3), tiles);
  auto scoreTile = [&](int qt, int kt) __attribute__((always_inline)) -> float {
    if (kt >= tiles) return -1e30f;
    const half* qP = &sQ[qt][0];
    const half* kP = &sK[kt][0];
    float dot = 0.f;
#pragma unroll
    for (int d = 0; d < 64; ++d) {
      dot = fmaf(__half2float(qP[d]), __half2float(kP[d]), dot);
    }
    const float bm = bMax[(h * MAX_TILES16 + qt) * MAX_TILES16 + kt];
    return (isfinite(dot) && isfinite(bm)) ? (dot + bm) : 1e30f;
  };
  for (int qt = warp; qt < tiles; qt += 8) {
    uint64_t m = 0ull;
    if (denseGroup || kWant >= tiles) {
      m = fullM;
    } else {
      float rem0 = scoreTile(qt, lane);
      float rem1 = scoreTile(qt, lane + 32);
      for (int sel = 0; sel < kWant; ++sel) {
        float bestV = (rem1 > rem0) ? rem1 : rem0;
        int bestI = (rem1 > rem0) ? (lane + 32) : lane;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bestV, o);
          const int oi = __shfl_xor_sync(0xffffffffu, bestI, o);
          if (ov > bestV || (ov == bestV && oi < bestI)) { bestV = ov; bestI = oi; }
        }
        if (bestV >= 1e29f) { m = fullM; break; }
        if (bestV <= -1e29f) break;
        m |= (1ull << bestI);
        if (lane == bestI) rem0 = -1e30f;
        if (lane + 32 == bestI) rem1 = -1e30f;
      }
      if (spDiag & 1u) {
        m |= (1ull << qt);
        if (spDiag & 4u) {
          if (qt > 0) m |= (1ull << (qt - 1));
          if (qt + 1 < tiles) m |= (1ull << (qt + 1));
        }
      }
      m = (m | chainFloor) & fullM;
      if (__popcll(m) < 3) { m = (m | 7ull) & fullM; }
    }
    if (lane == 0) { itemMask[maskBase + (size_t)qt] = m; }
  }
  if (blockIdx.x == 0 && blockIdx.y == 0 && tid == 0) {
    spBuf[0] = 3u;
    spBuf[1] = spDiag;
    spBuf[2] = (uint32_t)tiles;
    spBuf[3] = 4u;
    spBuf[4] = (uint32_t)chunkRow0;
    spBuf[5] = (uint32_t)rows;
#pragma unroll
    for (int z = 6; z < 16; ++z) spBuf[z] = 0u;
  }
#else
  (void)qkvg; (void)n; (void)rows; (void)chunkRow0; (void)tiles; (void)topK;
  (void)spDiag; (void)chainFloor; (void)qScale; (void)bMax; (void)spBuf;
#endif
}
void launchD64MeanSelectorTU(const half* qkvg, const half* bias, int n, int rows, int chunkRow0,
                             int stride, int heads, int topK, uint64_t chainFloor,
                             bool f8, float qScale, float* bMax, uint32_t* spBuf, cudaStream_t stream) {
  const int tiles = (n + 63) / 64;
  const int rg4 = (rows + 3) / 4;
  if (heads != 4 || tiles < 4 || tiles > MAX_TILES16 || rg4 < 1 || rg4 > MAX_RG4_16) return;
  if (chunkRow0 == 0) {
    biasMaxTile16K<false><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, bMax);
  }
  constexpr int jStride = (LF_FL64_SEER_STRIDE > 0) ? LF_FL64_SEER_STRIDE : 1;
  if (f8) {
    seerD64MeanMaskK<true, jStride><<<dim3(rg4, 4), 256, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, topK, 2u, chainFloor, qScale, bMax, spBuf);
  } else {
    seerD64MeanMaskK<false, jStride><<<dim3(rg4, 4), 256, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, topK, 2u, chainFloor, qScale, bMax, spBuf);
  }
}
#endif
#endif
#if LF_FL64_SEER_PACK != 0
// Packed D=64 8-bit SeerAttention selector (Chai-1, H=4, D=64, L=961..2047, whole pair):
// reads contiguous E4M3 Q8 [n][n][512] and 64B-swizzled E4M3 K8 from gin256K<8,1,PACK>'s kvPack,
// checking every token for E4M3 NaN (0x7f) while computing exact 100% tile means in 16.5 KiB SMEM.
__global__ void __launch_bounds__(256, 3) seerD64PackMeanMaskK(
    const uint8_t* __restrict__ q8,
    const uint8_t* __restrict__ kvPack,
    int n, int tiles, int topK, uint32_t spDiag,
    uint64_t chainFloor, float qScale,
    const float* __restrict__ bMax,
    uint32_t* __restrict__ spBuf) {
#if LF_FL90
  const int g = blockIdx.x, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = g * 4, rEnd = min(n, r0 + 4);
  constexpr size_t jStrideB = 512u; // 2 * W = 2 * (4 * 64)
  const size_t rowStrideB = (size_t)n * jStrideB;
  __shared__ half sQ[MAX_TILES16][64];
  __shared__ half sK[MAX_TILES16][64 + 2];
  bool badInput = false;
  for (int t = warp; t < tiles; t += 8) {
    const int jStart = t * 64, jLen = min(64, n - jStart);
    float sq0 = 0.f, sq1 = 0.f, sk0 = 0.f, sk1 = 0.f;
    int cnt = 0;
    const int c0Hi = lane & 48, c1Hi = (lane + 32) & 48, cLo = lane & 15;
    for (int r = r0; r < rEnd; ++r) {
      const uint8_t* qr = q8 + (size_t)r * rowStrideB + (size_t)jStart * jStrideB + (size_t)h * 64u + (size_t)lane;
      const uint8_t* kBlk = kvPack + (((size_t)(r >> 1) * (size_t)tiles + (size_t)t) * 4u + (size_t)h) * 16384u
                                   + (size_t)(r & 1) * 4096u;
#pragma unroll 1
      for (int tok = 0; tok < jLen; ++tok) {
        const uint8_t qb0 = qr[(size_t)tok * jStrideB];
        const uint8_t qb1 = qr[(size_t)tok * jStrideB + 32u];
        const int sw = ((tok >> 1) & 3) << 4;
        const uint8_t kb0 = kBlk[tok * 64 + (c0Hi ^ sw) + cLo];
        const uint8_t kb1 = kBlk[tok * 64 + (c1Hi ^ sw) + cLo];
        if (((qb0 & 0x7fu) == 0x7fu) || ((qb1 & 0x7fu) == 0x7fu) ||
            ((kb0 & 0x7fu) == 0x7fu) || ((kb1 & 0x7fu) == 0x7fu)) {
          badInput = true;
        }
        sq0 += e4m3ToF(qb0);
        sq1 += e4m3ToF(qb1);
        sk0 += e4m3ToF(kb0);
        sk1 += e4m3ToF(kb1);
        ++cnt;
      }
    }
    const float inv = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
    sQ[t][lane]      = __float2half_rn(sq0 * (inv * qScale));
    sQ[t][lane + 32] = __float2half_rn(sq1 * (inv * qScale));
    sK[t][lane]      = __float2half_rn(sk0 * inv);
    sK[t][lane + 32] = __float2half_rn(sk1 * inv);
  }
  const bool denseGroup = __syncthreads_or(badInput) != 0;
  uint64_t* itemMask = reinterpret_cast<uint64_t*>(spBuf + 16);
  const size_t maskBase = (size_t)(g * 4 + h) * (size_t)MAX_TILES16;
  const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
  const int kWant = min(max(topK, 3), tiles);
  auto scoreTile = [&](int qt, int kt) __attribute__((always_inline)) -> float {
    if (kt >= tiles) return -1e30f;
    const half* qP = &sQ[qt][0];
    const half* kP = &sK[kt][0];
    float dot = 0.f;
#pragma unroll
    for (int d = 0; d < 64; ++d) {
      dot = fmaf(__half2float(qP[d]), __half2float(kP[d]), dot);
    }
    const float bm = bMax[(h * MAX_TILES16 + qt) * MAX_TILES16 + kt];
    return (isfinite(dot) && isfinite(bm)) ? (dot + bm) : 1e30f;
  };
  for (int qt = warp; qt < tiles; qt += 8) {
    uint64_t m = 0ull;
    if (denseGroup || kWant >= tiles) {
      m = fullM;
    } else {
      float rem0 = scoreTile(qt, lane);
      float rem1 = scoreTile(qt, lane + 32);
      for (int sel = 0; sel < kWant; ++sel) {
        float bestV = (rem1 > rem0) ? rem1 : rem0;
        int bestI = (rem1 > rem0) ? (lane + 32) : lane;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bestV, o);
          const int oi = __shfl_xor_sync(0xffffffffu, bestI, o);
          if (ov > bestV || (ov == bestV && oi < bestI)) { bestV = ov; bestI = oi; }
        }
        if (bestV >= 1e29f) { m = fullM; break; }
        if (bestV <= -1e29f) break;
        m |= (1ull << bestI);
        if (lane == bestI) rem0 = -1e30f;
        if (lane + 32 == bestI) rem1 = -1e30f;
      }
      if (spDiag & 1u) {
        m |= (1ull << qt);
        if (spDiag & 4u) {
          if (qt > 0) m |= (1ull << (qt - 1));
          if (qt + 1 < tiles) m |= (1ull << (qt + 1));
        }
      }
      m = (m | chainFloor) & fullM;
      if (__popcll(m) < 3) { m = (m | 7ull) & fullM; }
    }
    if (lane == 0) { itemMask[maskBase + (size_t)qt] = m; }
  }
  if (blockIdx.x == 0 && blockIdx.y == 0 && tid == 0) {
    spBuf[0] = 3u;
    spBuf[1] = spDiag;
    spBuf[2] = (uint32_t)tiles;
    spBuf[3] = 4u;
    spBuf[4] = 0u;
    spBuf[5] = (uint32_t)n;
#pragma unroll
    for (int z = 6; z < 16; ++z) spBuf[z] = 0u;
  }
#else
  (void)q8; (void)kvPack; (void)n; (void)tiles; (void)topK;
  (void)spDiag; (void)chainFloor; (void)qScale; (void)bMax; (void)spBuf;
#endif
}

void launchD64PackMeanSelectorTU(const uint8_t* q8, const uint8_t* kvPack, const half* bias,
                                 int n, int stride, int heads, int topK, uint64_t chainFloor,
                                 float qScale, float* bMax, uint32_t* spBuf, cudaStream_t stream) {
  const int tiles = (n + 63) / 64;
  const int rg4 = (n + 3) / 4;
  if (heads != 4 || tiles < 4 || tiles > MAX_TILES16 || rg4 < 1 || rg4 > MAX_RG4_16) return;
  biasMaxTile16K<false><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, bMax);
  seerD64PackMeanMaskK<<<dim3(rg4, 4), 256, 0, stream>>>(
      q8, kvPack, n, tiles, topK, 2u, chainFloor, qScale, bMax, spBuf);
}
#endif
void launchSelectorTU(const half* bias, bool biasT, int n, int stride, int heads,
                      half* qMean, uint16_t* kBox, float* rowLse, float* bMax, uint8_t* tileBad,
                      uint32_t* mask886, uint32_t* spBuf, cudaStream_t stream) {
  const int tiles = (n + 63) / 64;
  const int rg4 = (n + 3) / 4;
  if (heads != 4 || tiles < 4 || tiles > MAX_TILES || rg4 > MAX_RG4) return;
  if (biasT) biasTileK<true><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, tiles, rowLse, bMax, tileBad);
  else       biasTileK<false><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, tiles, rowLse, bMax, tileBad);
  biasMaskK<<<heads * tiles, 256, 0, stream>>>(rowLse, tileBad, n, tiles, mask886);
  seerRg4MaskK<<<rg4, 256, 0, stream>>>(n, tiles, LF_FL_SP_SEER_K, (uint32_t)LF_FL_SP_DIAG, qMean, kBox, bMax, mask886, spBuf);
}

}  // namespace seer
#endif

#if LF_FL8_ONLY
// TEST-ONLY build: --define=LF_FL8_ONLY=1 keeps the gated wide family (Mol-1, OpenDDE, ...), 2 the ungated one (OpenBind-0), 3 both;
// every other streamRows8_4x4K and every streamRows16_4x4K body is __trap(). The unit compiles in minutes. Never time or ship it.
#include <cstdio>
#ifndef FL8_4X4_LAST   // (once, not again from each tail unit)
static const int lfFl8OnlyWarn_ = (std::fprintf(stderr, "WARNING: built with --define=LF_FL8_ONLY=%d: test build, most attention kernels trap; do not time it\n", (int)(LF_FL8_ONLY)), 0);
#endif
#endif
namespace fl90 {
// The last fragment's codes of a row are kept in their registers until its product is done by folding their top bit into the
// overflow mask. A code's sign is 0 in a real row; in a padding row (n % 4 != 0), whose packed keys nobody writes, it is whatever
// memory held, so it goes to that row's own bit, which writeOut4x4 reads for a live row alone. (In row 0's it sent warm OpenDDE
// jobs to the FP32 rerun.)
FL90_DEVI uint32_t pinRow(uint32_t code, uint32_t bit) { return (code >> 31) ? bit : 0u; }

#if LF_FL_SP_PASSES != 0
#if LF_FL_SP_QK
#include "flash90_sp_qk.cuh"
#endif
// The fallback selector depends only on bias orientation. All four tails share its
// two specializations, including their per-thread shared-memory opt-in.
void launchSpSel4x4TU(const Params& p, bool biasT, cudaStream_t stream, bool pdlUse);
#ifndef FL8_4X4_LAST
// Bias-only Hopper block-sparse tile selector (per-QT adaptive smooth b_lse + per-row rescue, H <= 16, tiles in [4, 32], N <= 2048).
// Buffer layout (shared with wide-model consumers):
//   buf[0..15] : header {mode=1, spDiag, tiles, heads}
//   buf + 16   : qtMaskG[h * 32 + qt] (uint32_t bitmask per head & query tile; 2,112 B total at H=16)
// Computes per-query-row tile log2-sum-exp with per-query max before exp2f (zero FP32 underflow at large negative offsets),
// exact partial-tile true mass esum / (qcnt * 64), and per-row tile rescue keeping every tile carrying >= rowTileFrac of any
// live query row's bias-only softmax mass (falling back dense on non-finite values or empty live rows).
template <bool BIAS_T>
__global__ void __launch_bounds__(640, 1) streamRows8_spSelK(const __grid_constant__ Params p) {
#if LF_FL90
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n = p.n, tiles = (n + 63) / 64;
  uint32_t* buf = p.spBuf;
  uint32_t* qtMaskG = buf + 16;
  constexpr int spK = LF_FL_SP_MIN_K;
  constexpr int spDiag = LF_FL_SP_DIAG;
  constexpr float spTau = (float)LF_FL_SP_TAU_X10 * 0.1f;
  constexpr float rowTileFrac = (float)LF_FL_SP_ROW_TILE_PCT * 0.01f;
  auto warpMax = [](float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, off));
    return v;
  };
  auto warpSum = [](float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(~0u, v, off);
    return v;
  };
  const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
  const int h = (int)blockIdx.x / tiles, qt = (int)blockIdx.x - h * tiles;
  const int qcnt = (qt * 64 + 64 <= n) ? 64 : (n - qt * 64);
  uint64_t* sBar = reinterpret_cast<uint64_t*>(smem + 65536);
  float* sLse = reinterpret_cast<float*>(smem + 65536 + 64);          // [32] tile-level true-mass log2 LSE
  uint32_t* sMeta = reinterpret_cast<uint32_t*>(smem + 65536 + 256);  // [0]=badFlag, [1]=baseMask, [2]=rescueMask
  // Different rows of one tile are read by different lanes of the same warp.
  // Pad by one word so the 32 lanes address distinct banks in both directions.
  constexpr int rowPitch = 33;
  static_assert(512 + 64 * rowPitch * sizeof(float) <= 9216, "row LSE fits selector scratch");
  float* sRowLse = reinterpret_cast<float*>(smem + 65536 + 512);
  if (tid == 0) {
    barInit(sBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    sMeta[0] = 0u; sMeta[1] = 0u; sMeta[2] = 0u;
  }
  __syncthreads();
  PDL_WAIT();
  uint32_t ph = 0u;
  uint32_t localBad = 0u;
  for (int kt0 = 0; kt0 < tiles; kt0 += 8, ph ^= 1u) {
    const int cnt = (tiles - kt0 < 8) ? (tiles - kt0) : 8;
    if (tid == 0) {
      barExpect(sBar, (uint32_t)(cnt * 8192));
      for (int j = 0; j < cnt; ++j) {
        if constexpr (BIAS_T) { tma3(su(smem) + (uint32_t)(j * 8192), &p.mb, sBar, qt * 64, (kt0 + j) * 64, h); }
        else                  { tma3(su(smem) + (uint32_t)(j * 8192), &p.mb, sBar, (kt0 + j) * 64, qt * 64, h); }
      }
    }
    barWait(sBar, ph);
    if (warp < cnt) {
      const int kt = kt0 + warp;
      const int kcnt = (kt * 64 + 64 <= n) ? 64 : (n - kt * 64);
      const uint8_t* tPtr = smem + warp * 8192;
      if constexpr (!BIAS_T) {
        // 4 lanes per query row (tig = lane & 3), all 32 lanes stay converged across warp shuffles.
        const int tig = lane & 3;
        for (int r0 = 0; r0 < qcnt; r0 += 8) {
          const int q_loc = r0 + (lane >> 2);
          const bool qValid = (q_loc < qcnt);
          const int c0 = tig * 2, c1 = tig * 2 + 1;
          uint4 u0{}, u1{};
          if (qValid) {
            u0 = *reinterpret_cast<const uint4*>(tPtr + q_loc * 128 + ((c0 ^ (q_loc & 7)) << 4));
            u1 = *reinterpret_cast<const uint4*>(tPtr + q_loc * 128 + ((c1 ^ (q_loc & 7)) << 4));
          }
          const half* h0 = reinterpret_cast<const half*>(&u0);
          const half* h1 = reinterpret_cast<const half*>(&u1);
          float rmx = -1e30f;
          int hasFin = 0;
          if (qValid) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              if (c0 * 8 + e < kcnt) {
                const float v = __half2float(h0[e]);
                if (isnan(v) || (isinf(v) && v > 0.f)) localBad = 1u;
                else if (!isinf(v)) { rmx = fmaxf(rmx, v); hasFin = 1; }
              }
              if (c1 * 8 + e < kcnt) {
                const float v = __half2float(h1[e]);
                if (isnan(v) || (isinf(v) && v > 0.f)) localBad = 1u;
                else if (!isinf(v)) { rmx = fmaxf(rmx, v); hasFin = 1; }
              }
            }
          }
          rmx = fmaxf(rmx, __shfl_xor_sync(~0u, rmx, 1));
          rmx = fmaxf(rmx, __shfl_xor_sync(~0u, rmx, 2));
          hasFin |= __shfl_xor_sync(~0u, hasFin, 1);
          hasFin |= __shfl_xor_sync(~0u, hasFin, 2);
          float esum = 0.f;
          if (qValid && hasFin) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              if (c0 * 8 + e < kcnt) {
                const float v = __half2float(h0[e]);
                if (!isnan(v) && !isinf(v)) esum += exp2f(v - rmx);
              }
              if (c1 * 8 + e < kcnt) {
                const float v = __half2float(h1[e]);
                if (!isnan(v) && !isinf(v)) esum += exp2f(v - rmx);
              }
            }
          }
          esum += __shfl_xor_sync(~0u, esum, 1);
          esum += __shfl_xor_sync(~0u, esum, 2);
          if (qValid && tig == 0) {
            sRowLse[q_loc * rowPitch + kt] = (hasFin && esum > 0.f) ? (rmx + log2f(esum)) : -1e30f;
          }
        }
      } else {
        // BIAS_T == true: SMEM row is key k_loc, SMEM col is query q_loc.
        for (int s = 0; s < 2; ++s) {
          const int q_loc = lane + s * 32;
          if (q_loc >= qcnt) continue;
          const int qBlk = q_loc >> 3, qEl = q_loc & 7;
          float rmx = -1e30f;
          int hasFin = 0;
          for (int k_loc = 0; k_loc < kcnt; ++k_loc) {
            const half hv = *reinterpret_cast<const half*>(tPtr + k_loc * 128 + (((qBlk ^ (k_loc & 7)) << 4) + (qEl << 1)));
            const float v = __half2float(hv);
            if (isnan(v) || (isinf(v) && v > 0.f)) localBad = 1u;
            else if (!isinf(v)) { rmx = fmaxf(rmx, v); hasFin = 1; }
          }
          float esum = 0.f;
          if (hasFin) {
            for (int k_loc = 0; k_loc < kcnt; ++k_loc) {
              const half hv = *reinterpret_cast<const half*>(tPtr + k_loc * 128 + (((qBlk ^ (k_loc & 7)) << 4) + (qEl << 1)));
              const float v = __half2float(hv);
              if (!isnan(v) && !isinf(v)) esum += exp2f(v - rmx);
            }
          }
          sRowLse[q_loc * rowPitch + kt] = (hasFin && esum > 0.f) ? (rmx + log2f(esum)) : -1e30f;
        }
      }
    }
    __syncthreads();
  }
  if (localBad) atomicOr(&sMeta[0], 1u);
  __syncthreads();

  // Tile-level true-mass log2 LSE (exact equivalent of log2(sum_{r,k} 2^{B[r,k]} / (qcnt * 64)))
  for (int kt = warp; kt < tiles; kt += 20) {
    float mxR = -1e30f;
    for (int r = lane; r < qcnt; r += 32) mxR = fmaxf(mxR, sRowLse[r * rowPitch + kt]);
    mxR = warpMax(mxR);
    float sumR = 0.f;
    if (mxR > -1e20f) {
      for (int r = lane; r < qcnt; r += 32) {
        const float v = sRowLse[r * rowPitch + kt];
        if (v > -1e20f) sumR += exp2f(v - mxR);
      }
      sumR = warpSum(sumR);
    }
    if (lane == 0) {
      const float massDen = (float)(qcnt > 0 ? (qcnt * 64) : 1);
      sLse[kt] = (mxR > -1e20f && sumR > 0.f) ? (mxR + log2f(sumR / massDen + 1e-12f)) : -1e30f;
    }
  }
  __syncthreads();
#if LF_FL_SP_QK
  if (p.spQ) {
    // Stage 1. Keep the fixed pitch even below 2048. No bias-only rescue or mask in QK mode.
    if (tid < tiles) reinterpret_cast<float*>(buf + SP_QK_BIAS)[(h * 32 + qt) * 32 + tid] = sLse[tid];
    if (tid == 0) buf[SP_QK_BAD + h * 32 + qt] = (sMeta[0] != 0u);
    return;
  }
#endif

  // Initial tile-level mask (warp 0)
  if (warp == 0) {
    const float myLse = (lane < tiles) ? sLse[lane] : -1e30f;
    const float gMaxLse = warpMax(myLse);
    const float relLse2 = (lane < tiles && myLse > -1e20f && gMaxLse > -1e20f) ? (myLse - gMaxLse) : -1e30f;
    int rk = 0;
    for (int j = 0; j < tiles; ++j) {
      const float vj = __shfl_sync(~0u, myLse, j);
      rk += (vj > myLse) || (vj == myLse && j < lane);
    }
    const bool keep = (lane < tiles) && ((relLse2 >= -spTau) || (rk < (spK > 0 ? spK : 3)));
    uint32_t m = __ballot_sync(~0u, keep);
    if constexpr ((spDiag & 1) != 0) { m |= (1u << qt); }
    if constexpr ((spDiag & 4) != 0) { if (qt > 0) m |= (1u << (qt - 1)); if (qt + 1 < tiles) m |= (1u << (qt + 1)); }
    m &= fullM;
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    if (sMeta[0] != 0u || !(gMaxLse > -1e20f)) m = fullM;
    if (lane == 0) sMeta[1] = m;
  }
  __syncthreads();

  // Per-row tile rescue: keep every tile carrying >= rowTileFrac of any live query row's bias-only softmax mass,
  // using each row's own max before exp2f (zero FP32 underflow); fall back dense on non-finite or empty live rows.
  const uint32_t baseM = sMeta[1];
  if (baseM != fullM && rowTileFrac > 0.f && rowTileFrac < 1.f) {
    uint32_t myRescue = 0u;
    for (int r = warp; r < qcnt; r += 20) {
      const float rl = (lane < tiles) ? sRowLse[r * rowPitch + lane] : -1e30f;
      const int badLane = (lane < tiles) && (isnan(rl) || isinf(rl));
      const float rowMax = warpMax(rl);
      const float w = (lane < tiles && rl > -1e20f && rowMax > -1e20f) ? exp2f(rl - rowMax) : 0.f;
      const float zAll = warpSum(w);
      if (__any_sync(~0u, badLane) || !(rowMax > -1e20f) || !(zAll > 0.f) || isnan(zAll) || isinf(zAll)) {
        myRescue = fullM;
        break;
      }
      myRescue |= __ballot_sync(~0u, (lane < tiles) && (w >= rowTileFrac * zAll));
    }
    if (lane == 0 && myRescue != 0u) atomicOr(&sMeta[2], myRescue);
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t m = (sMeta[1] | sMeta[2]) & fullM;
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    qtMaskG[h * 32 + qt] = m;
    if (blockIdx.x == 0) {
      buf[0] = 1u; buf[1] = (uint32_t)spDiag;
      buf[2] = (uint32_t)tiles; buf[3] = (uint32_t)p.heads;
    }
  }
#else
  (void)p;
#endif
}

void launchSpSel4x4TU(const Params& p, bool biasT, cudaStream_t stream, bool pdlUse) {
  auto launch = [&](auto btTag) {
    constexpr bool BTV = decltype(btTag)::value;
    constexpr size_t SEL_SMEM = 65536 + 9216;
    static thread_local bool sReady = false;
    auto sk = streamRows8_spSelK<BTV>;
    setSmemOnce4(sk, sReady, SEL_SMEM);
    const int spTiles = (p.n + BQ - 1) / BQ;
    void* args0[] = { const_cast<Params*>(&p) };
    if (pdlUse) {
      cudaLaunchAttribute attr{}; attr.id = cudaLaunchAttributeProgrammaticStreamSerialization; attr.val.programmaticStreamSerializationAllowed = 1;
      cudaLaunchConfig_t cfg{}; cfg.gridDim = dim3((unsigned)(p.heads * spTiles)); cfg.blockDim = dim3(640); cfg.dynamicSmemBytes = SEL_SMEM; cfg.stream = stream; cfg.attrs = &attr; cfg.numAttrs = 1;
      cudaError_t e = cudaLaunchKernelExC(&cfg, reinterpret_cast<const void*>(sk), args0);
      if (e != cudaSuccess) { fprintf(stderr, "flash90_spSel: %s\n", cudaGetErrorString(e)); exit(1); }
    } else {
      sk<<<dim3((unsigned)(p.heads * spTiles)), dim3(640), SEL_SMEM, stream>>>(p);
    }
  };
  if (biasT) launch(std::true_type{});
  else       launch(std::false_type{});
}
#endif  // !FL8_4X4_LAST
#endif

// X85/X114/X120: 8-bit (E4M3 Q/K, FP16 V/Bias or PV8T E4M3 V^T or packed 16 KiB K8+V8T) R=4 rows x TQ=4 query tiles.
// When QWG=true (V8T>0), quads assign 1 query tile per WG across 4 rows, holding 8 bias words in registers and preserving fused PV + next QK overlap.
#ifndef LF_FL8_BAL_APPROX
#define LF_FL8_BAL_APPROX 1   // --approx: items of four and three query tiles dealt evenly over the blocks. 0 round robin, 1 up to 448 tokens, 2 every length
#endif
#ifndef LF_FL_SP_DYN
#define LF_FL_SP_DYN 1   // sparse launches claim items by an atomic ticket (BalSched::ticket, zeroed per launch)
#endif
#ifndef LF_FLASH90_GATED_LUT
#define LF_FLASH90_GATED_LUT 1
#endif
#ifndef LF_FL8_P8_TEN
#define LF_FL8_P8_TEN 0   // 1 pair-only specialization, 2 also fix the small packed producer settings
#endif

template <int LAST, bool E5, bool ROW_HEADS, bool APPROX, bool SPLIT, int V8T = 0, bool ONE_FENCE = false, bool QWG = false, bool BIAS_T = false, bool GATHER_E8 = false, int PAIR8 = 0, bool GATED = false, bool SPARSE = false>
__global__ void __launch_bounds__(640, 1) streamRows8_4x4K(const __grid_constant__ Params p, const __grid_constant__ BalSched bal, const __grid_constant__ SplitTail st) {
#if LF_FL90
#if LF_FL8_ONLY
  constexpr bool FAM_ = APPROX && V8T == 2 && ONE_FENCE && QWG && !SPARSE;
  constexpr bool KEEP_ = FAM_ && ((((LF_FL8_ONLY) & 1) && GATED && ROW_HEADS && !BIAS_T && !GATHER_E8) || (((LF_FL8_ONLY) & 2) && !GATED));
  if constexpr (!KEEP_) { __trap(); } else {
#endif
#ifndef LF_FL8_SEER_MASK
#define LF_FL8_SEER_MASK 0
#endif
  constexpr bool MASK8 = SPARSE && LAST == 64 && (LF_FL8_SEER_MASK != 0);
  constexpr bool IS_P8 = (PAIR8 > 0);
  static_assert(V8T == 0 || APPROX, "V8T requires APPROX");
  static_assert(!GATED || (V8T != 1 && !GATHER_E8), "gated outputs come with f16 V or the packed e4m3 V");
  static_assert(!IS_P8 || (!SPLIT && ((V8T == 2 && QWG) || (V8T == 0 && !APPROX))), "PAIR8 requires V8T==2+QWG or 8d !APPROX");
  constexpr int D = 32, NST = 3;
  // GSMEM: gated packed-8bit QWG items stage their gate words in the retired second Q slot
  constexpr bool GSMEM = (LF_FL8_GSMEM >= 2) && (GATED == 1) && (V8T == 2) && QWG && (PAIR8 == 0) && !SPLIT;
  constexpr int QSLOTS = GSMEM ? 1 : ((V8T > 0) ? 2 : 1);
  constexpr int K_BLK = 4 * BK * D;
  constexpr int V_ROW = (V8T == 1) ? 2560 : ((V8T == 2) ? 2048 : 4096);
  constexpr int V_BLK = (V8T > 0) ? 10240 : (4 * 4096);
  constexpr uint32_t V_TX = (V8T > 0) ? (4u * 2048u) : (uint32_t)V_BLK;
  constexpr int KV0_OFF = IS_P8 ? ((V8T == 2) ? (4 * BIAS_B + 2048) : (5 * BIAS_B)) : (4 * BIAS_B);
  constexpr int KV1_OFF = 2 * BIAS_B;
  constexpr int STG = KV0_OFF + K_BLK + V_BLK;
  constexpr int Q_TILE = 4 * BQ * D;
  constexpr int Q_QUAD = 4 * Q_TILE;
  constexpr int O_ONES = NST * STG;
  constexpr int O_Q = O_ONES + 2048;
  constexpr int O_BARS = O_Q + QSLOTS * Q_QUAD;
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8;
  constexpr int O_GLUT = ((TOTAL_B + (SPARSE ? 64 : 0) + 15) & ~15);
  constexpr bool HAS_GATE_LUT = (LF_FLASH90_GATED_LUT != 0) && GATED && (O_GLUT + 1024 <= 232448);
  static_assert(O_GLUT + (HAS_GATE_LUT ? 1024 : 0) <= 232448, "streamRows8_4x4K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  uint32_t* spMeta = reinterpret_cast<uint32_t*>(smem + ((TOTAL_B + 15) & ~15));
  auto rdSpMeta = [&](int slot) __attribute__((always_inline)) -> uint32_t {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(su(spMeta + slot)));
    return v;
  };
  const int tid = threadIdx.x, wg = (LF_FL8_4X4_OPT && V8T == 2) ? __shfl_sync(~0u, tid >> 7, 0) : (tid >> 7), lane = tid & 31;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = (n + BK - 1) / BK, KVH = GATED ? heads : 4;
  const int qt1 = (n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const int qtp = (qt1 + 3) / 4;
  const int nQuad = qt1 - 3 * qtp;
  const int nTrip = qtp - nQuad;
  const bool p8Rem1 = (PAIR8 == 2) && ((qt1 & 3) == 1);
  const int qFullP8 = p8Rem1 ? ((qt1 - 5) >> 2) : ((qt1 - 2) >> 2);
  const int perRowP8 = qFullP8 + (p8Rem1 ? 1 : 0);
  const int perSgP8 = 2 * perRowP8 + 1, rg8 = rg4 >> 1;
#if !LF_FL8_EPILOGUE_OPT
  const int totalItemsP8 = rg8 * heads * perSgP8;
#endif
  // At LAST=32 the regular dispatcher passes PAIR8=2. Its PAIR8=1
  // specialization below checks the producer settings on the host.
  constexpr bool fixedP8 = LF_FL8_P8_TEN >= 2 && LAST == 32 && ROW_HEADS && PAIR8 == 1 &&
                           APPROX && V8T == 2 && GATHER_E8 && ONE_FENCE && QWG && !GATED && !SPARSE;
#if LF_FL8_3W
  const bool use3w = !fixedP8 && (bal.kvFirst == 3);
#else
  constexpr bool COMPILE_3W = !ROW_HEADS && ((SPLIT && SPARSE) || (LAST == 16 && GATED));
  const bool use3w = COMPILE_3W && !fixedP8 && (bal.kvFirst == 3);
#endif
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, use3w ? 2 : 1); barInit(empty + s, 16); }
    for (int qs = 0; qs < QSLOTS; ++qs) { barInit(qFull + qs, 1); barInit(qEmpty + qs, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  // Append ones at the same E4M3 scale as V. Gated wide writers always use 1/16.
  const uint32_t ones8 = (!GATED && p.heads == 4 && longV8tHalf(p.n)) ? 0x10101010u : 0x18181818u;
  if constexpr (V8T == 2) {
    if (tid < 512) {
#pragma unroll
      for (int s = 0; s < NST; ++s) {
        reinterpret_cast<uint32_t*>(smem + s * STG + KV0_OFF + 16384)[tid] = ones8;
        if constexpr (IS_P8) {
          reinterpret_cast<uint32_t*>(smem + s * STG + KV1_OFF + 16384)[tid] = ones8;
        }
      }
    }
  } else if constexpr (V8T == 1) {
    if (tid < 512) {
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int w = tid * 3 + k, slot = w >> 7;
        reinterpret_cast<uint32_t*>(smem + (slot >> 2) * STG + 4 * BIAS_B + K_BLK + (slot & 3) * V_ROW + 2048)[w & 127] = ones8;
      }
    }
  } else {
    const uint32_t onesH2 = asU32(__float2half2_rn(1.f / p.outSc));
    if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = onesH2;
  }
  if constexpr (HAS_GATE_LUT) {
    if (tid < 256) {
      const uint16_t u16 = (uint16_t)tid;
      uint32_t h2;
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(u16));
      const float fv = __low2float(asH2(h2));
      float th;
      asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.03125f * fv));
      reinterpret_cast<float*>(smem + O_GLUT)[tid] = fmaf(0.5f, th, 0.5f);
    }
  }
  const float* gateLut = HAS_GATE_LUT ? reinterpret_cast<const float*>(smem + O_GLUT) : nullptr;
  constexpr int O_GSM = O_GLUT + (HAS_GATE_LUT ? 1024 : 0);
  constexpr bool GSTAGE = GSMEM && (LF_FL8_GSMEM == 2);
  static_assert(!GSTAGE || O_GSM + 8 * 4096 <= 232448, "gsmem region");
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int G = (int)gridDim.x;
#if LF_FL_FASTDIV
  const int rotMode = IS_P8 ? 0 : st.rotMode;
  auto bDiv = [](int x, uint32_t m, uint32_t s) __attribute__((always_inline)) -> int {
    return (int)(((uint32_t)x + __umulhi((uint32_t)x, m)) >> s);
  };
#else
  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const int rotMode = (IS_P8 || nTrip == 0 || gcdInt(G, qtp) == 1) ? 0
                    : (gcdInt(G + 1, qtp) == 1) ? 1
                    : (gcdInt(G + 3, qtp) == 1) ? 3 : 5;
#endif
  // Sparse items cost unequal time, so a static item = block + k * grid split left 3.5-11% of the launch idle.
  // With dynOn the producer claims a ticket, which is the flat item index; consumers read it from spMeta[2 + qs].
  int dynItem = 0;
  constexpr bool DYN_T = SPARSE && (LF_FL_SP_DYN != 0) && APPROX && !SPLIT;   // dense kernels compile as before
  const bool dynOn = DYN_T && !use3w && (bal.ticket != nullptr);
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isTrip, bool& isPair) -> bool {
    if constexpr (IS_P8) {
#if LF_FL8_EPILOGUE_OPT
      const int totalItemsP8 = rg8 * heads * perSgP8;
#endif
      int item;
#if LF_FL8_4X4_OPT
      if constexpr (V8T == 2) {
        if (p8Rem1 && bal.on && !dynOn) {
          const int c = (int)blockIdx.x;
          if (k < bal.P) {
            int b;
            if (bal.d == 1) b = c;
            else {
#if LF_FL_FASTDIV
              const int qk = bDiv(k, bal.mL, bal.sL);
              const int a = qk - bDiv(qk, bal.mD, bal.sD) * bal.d;
#else
              const int a = (k / bal.L) % bal.d;
#endif
              if (bal.dPow2) b = c ^ a;
              else { b = c + a; if (b >= G) b -= G; }
            }
            item = k * G + b;
          } else {
            if (k * G + c >= totalItemsP8) return false;
            const int j = k - bal.P;
            const int x = j * G + c;
            const int u = j * bal.E + (c < bal.E ? c : bal.E);
            const int v = x - u;
            const int D = (u < bal.HA ? u : bal.HA) + (v < bal.HB ? v : bal.HB);
            const bool heavy = (c < bal.E) ? (u < bal.HA) : (v < bal.HB);
            const int nHeavyP8 = 2 * qFullP8 + 1;
            if (heavy) {
#if LF_FL_FASTDIV
              item = bal.P * G + D + 2 * bDiv(D, bal.mH8, bal.sH8);
#else
              item = bal.P * G + D + 2 * (D / nHeavyP8);
#endif
            } else {
              const int rr = D + bal.totS - 1 - x;
              item = bal.P * G + nHeavyP8 + rr + nHeavyP8 * (rr >> 1);
            }
          }
        } else {
          item = dynOn ? dynItem : ((int)blockIdx.x + k * G);
          if (item >= totalItemsP8) return false;
        }
      } else {
        item = dynOn ? dynItem : ((int)blockIdx.x + k * G);
        if (item >= totalItemsP8) return false;
      }
#else
      item = dynOn ? dynItem : ((int)blockIdx.x + k * G);
      if (item >= totalItemsP8) return false;
#endif
      int sg, qi;
#if LF_FL_FASTDIV
      const int grp = st.fdPerSg.div(item);
      qi = item - grp * perSgP8;
      if constexpr (ROW_HEADS) {
        if (heads == 4) { sg = grp >> 2; h = grp & 3; }
        else { sg = st.fdH.div(grp); h = grp - sg * heads; }
      } else {
        if (heads == 4) {
          const int hi = (grp >= 2 * rg8), r = grp - hi * (2 * rg8), lo = (r >= rg8);
          h = 2 * hi + lo; sg = r - lo * rg8;
        } else {
          h = st.fdRg8.div(grp); sg = grp - h * rg8;
        }
      }
#elif LF_FL_DIVFREE
      const unsigned grp = (unsigned)item / (unsigned)perSgP8;
      qi = item - (int)grp * perSgP8;
      if constexpr (ROW_HEADS) {
        if (heads == 4) { sg = (int)(grp >> 2); h = (int)(grp & 3u); }
        else { sg = (int)(grp / (unsigned)heads); h = (int)grp - sg * heads; }
      } else {
        if (heads == 4) {
          const int g = (int)grp;
          const int hi = (g >= 2 * rg8), r = g - hi * (2 * rg8), lo = (r >= rg8);
          h = 2 * hi + lo; sg = r - lo * rg8;
        } else {
          h = (int)(grp / (unsigned)rg8); sg = (int)grp - h * rg8;
        }
      }
#else
      if constexpr (ROW_HEADS) {
        const int hp = heads * perSgP8;
        sg = item / hp; const int rem = item - sg * hp;
        h = rem / perSgP8; qi = rem - h * perSgP8;
      } else {
        const int sp = rg8 * perSgP8;
        h = item / sp; const int rem = item - h * sp;
        sg = rem / perSgP8; qi = rem - sg * perSgP8;
      }
#endif
#if LF_FL8_DENSE_ROT11
      // At 22 tiles p8Rem1 is false even for PAIR8=2. Dense items use the
      // flat schedule and all 11 slots of a group have the same wave k.
      if constexpr (!SPARSE) {
        if (qt1 == 22 && G % 11 == 0)
          qi = int((unsigned(qi) + unsigned(k)) % 11u);
      }
#endif
      // Eleven items a group on 132 blocks: every full wave gave the paired tail to the same twelve blocks. A group lies in one
      // wave, so turning it by the wave's number passes the tail around and still takes each item once.
      if constexpr (LAST == 64 && V8T == 2 && PAIR8 == 1 && !SPARSE && !GATED && !ROW_HEADS) {
#if !LF_FL8_DENSE_ROT11
        if (perSgP8 == 11 && G == 132) qi = (int)((unsigned)(qi + k) % 11u);
#endif
#if LF_FL8_PAIR8_CYCLE
        // A group may straddle waves. Its first wave is k-1 exactly when
        // the current block index is less than the offset within the group.
        // For p items and d=gcd(G,p), group starts repeat every p/d waves.
        // Rotate once per repeat so the tail visits each block residue mod d.
        if (G >= perSgP8 && G % 3 == 0) {
          const unsigned first = (unsigned)k - (blockIdx.x < (unsigned)qi);
          if ((LF_FL8_PAIR8_CYCLE & 1) && perSgP8 == 9)
            qi = ((unsigned)qi + (G % 9 == 0 ? first : first / 3u)) % 9u;
          if ((LF_FL8_PAIR8_CYCLE & 2) && perSgP8 == 15)
            qi = ((unsigned)qi + (G % 15 == 0 ? first : first / 5u)) % 15u;
        }
#endif
      }
#if LF_FL8_4X4_OPT
      if constexpr (V8T == 2) {
        if (p8Rem1) {
          if (qi < qFullP8) {
            isPair = false; isTrip = false; row0 = (sg << 3); q0 = (qi << 2) * BQ;
          } else if (qi < 2 * qFullP8) {
            isPair = false; isTrip = false; row0 = (sg << 3) + 4; q0 = ((qi - qFullP8) << 2) * BQ;
          } else if (qi == 2 * qFullP8) {
            isPair = true; isTrip = false; row0 = (sg << 3); q0 = (qt1 - 2) * BQ;
          } else {
            isPair = false; isTrip = true; row0 = (sg << 3) + ((qi - 2 * qFullP8 - 1) << 2); q0 = (qFullP8 << 2) * BQ;
          }
          return true;
        }
      }
#endif
      if (qi < perRowP8) {
        isPair = false; isTrip = p8Rem1 && (qi == qFullP8); row0 = (sg << 3); q0 = (qi << 2) * BQ;
      } else if (qi < 2 * perRowP8) {
        const int lq = qi - perRowP8;
        isPair = false; isTrip = p8Rem1 && (lq == qFullP8); row0 = (sg << 3) + 4; q0 = (lq << 2) * BQ;
      } else {
        isPair = true; isTrip = false; row0 = (sg << 3); q0 = (qt1 - 2) * BQ;
      }
      return true;
    } else if constexpr (SPLIT) {
      isPair = false;
      const int c = (int)blockIdx.x;
      int grp, qTile0;
      auto splitDiv = [&](int qIdx) __attribute__((always_inline)) {
        if (qIdx < st.unsplitQ) {
#if LF_FL_FASTDIV
          grp = st.fdQ.div(qIdx); qTile0 = (qIdx - grp * st.qtp) * 4;
#elif LF_FL_DIVFREE
          if (st.qtp == 4) { grp = qIdx >> 2; qTile0 = (qIdx & 3) * 4; }
          else { grp = (int)((unsigned)qIdx / (unsigned)st.qtp); qTile0 = (qIdx - grp * st.qtp) * 4; }
#else
          grp = qIdx / st.qtp; qTile0 = (qIdx - grp * st.qtp) * 4;
#endif
        } else {
          const int rem = qIdx - st.unsplitQ, qRem = st.qtp - 3;
#if LF_FL_FASTDIV
          const int sg = st.fdQRem.div(rem);
#elif LF_FL_DIVFREE
          const int sg = (qRem == 1) ? rem : (int)((unsigned)rem / (unsigned)qRem);
#else
          const int sg = rem / qRem;
#endif
          grp = (st.groups - st.S) + sg;
          qTile0 = (rem - sg * qRem) * 4;
        }
      };
      if (k < st.qHeavy) {
        splitDiv(k * G + c);
        isTrip = false;
      } else if (c < st.X) {
        if (k > st.K) return false;
        const int tIdx = (k - st.qHeavy) * st.X + c;
        grp = (st.groups - st.S) + (tIdx >> 2);
        qTile0 = 4 * (st.qtp - 3) + 3 * (tIdx & 3);
        isTrip = true;
      } else {
        if (k >= st.K) return false;
        splitDiv(st.qHeavy * G + (k - st.qHeavy) * (G - st.X) + (c - st.X));
        isTrip = false;
      }
      if constexpr (ROW_HEADS) {
#if LF_FL_FASTDIV
        if (heads == 4) { row0 = (grp >> 2) * 4; h = grp & 3; }
        else { const int rg = st.fdH.div(grp); h = grp - rg * heads; row0 = rg * 4; }
#elif LF_FL_DIVFREE
        if (heads == 4) { row0 = (grp >> 2) * 4; h = grp & 3; }
        else { const int rg = (int)((unsigned)grp / (unsigned)heads); h = grp - rg * heads; row0 = rg * 4; }
#else
        const int rg = grp / heads; h = grp - rg * heads; row0 = rg * 4;
#endif
      } else {
#if LF_FL_FASTDIV
        if (heads == 4) {
          const int hi = (grp >= 2 * rg4), r = grp - hi * (2 * rg4), lo = (r >= rg4);
          h = 2 * hi + lo; row0 = (r - lo * rg4) * 4;
        } else {
          h = st.fdRg4.div(grp); const int rg = grp - h * rg4; row0 = rg * 4;
        }
#elif LF_FL_DIVFREE
        if (heads == 4) {
          const int hi = (grp >= 2 * rg4), r = grp - hi * (2 * rg4), lo = (r >= rg4);
          h = 2 * hi + lo; row0 = (r - lo * rg4) * 4;
        } else {
          h = (int)((unsigned)grp / (unsigned)rg4); const int rg = grp - h * rg4; row0 = rg * 4;
        }
#else
        h = grp / rg4; const int rg = grp - h * rg4; row0 = rg * 4;
#endif
      }
      if constexpr (SPARSE && LF_FL8_SEER_ROT4) {
        // The last S groups each trade three quads for four triples.
        if (st.qtp == 4 && (G & 3) == 0 && grp < st.groups - st.S)
          qTile0 = (int)(((unsigned)qTile0 - (unsigned)row0) & 15u);
      }
      q0 = qTile0 * BQ;
      return true;
    } else {
      isPair = false;
      int item;
      if constexpr (!APPROX || (LF_FL8_BAL_APPROX && !SPARSE)) {
        if (bal.on) {
          const int c = (int)blockIdx.x;
          if (k < bal.P) {
            int b;
            if (bal.d == 1) b = c;
            else {
#if LF_FL_FASTDIV
              const int qk = bDiv(k, bal.mL, bal.sL);
              const int a = qk - bDiv(qk, bal.mD, bal.sD) * bal.d;
#else
              const int a = (k / bal.L) % bal.d;
#endif
              if (bal.dPow2) b = c ^ a;
              else { b = c + a; if (b >= G) b -= G; }
            }
            item = k * G + b;
          } else {
            if (k * G + c >= p.items) return false;
            const int j = k - bal.P;
            const int x = j * G + c;
            const int u = j * bal.E + (c < bal.E ? c : bal.E);
            const int v = x - u;
            const int D = (u < bal.HA ? u : bal.HA) + (v < bal.HB ? v : bal.HB);
            const bool heavy = (c < bal.E) ? (u < bal.HA) : (v < bal.HB);
            if (heavy) {
#if LF_FL_FASTDIV
              item = bal.P * G + D + nTrip * bDiv(D, bal.mQ, bal.sQ);
#else
              item = bal.P * G + D + nTrip * (D / nQuad);
#endif
            } else {
              const int rr = D + bal.totS - 1 - x;
#if LF_FL_FASTDIV
              item = bal.P * G + nQuad + rr + nQuad * bDiv(rr, bal.mT, bal.sT);
#else
              item = bal.P * G + nQuad + rr + nQuad * (rr / nTrip);
#endif
            }
          }
        } else {
#if LF_FL_FASTDIV
          const int b = (rotMode == 0) ? (int)blockIdx.x : st.fdG.rem((int)blockIdx.x + k * rotMode, G);
#else
          const int b = (rotMode == 0) ? (int)blockIdx.x : (((int)blockIdx.x + k * rotMode) % G);
#endif
          item = dynOn ? dynItem : (b + k * G);
          if (item >= p.items) return false;
        }
      } else {
#if LF_FL_FASTDIV
        const int b = (rotMode == 0) ? (int)blockIdx.x : st.fdG.rem((int)blockIdx.x + k * rotMode, G);
#else
        const int b = (rotMode == 0) ? (int)blockIdx.x : (((int)blockIdx.x + k * rotMode) % G);
#endif
        item = dynOn ? dynItem : (b + k * G);
        if (item >= p.items) return false;
      }
      int qi;
#if LF_FL_FASTDIV
      const int g = st.fdQ.div(item);
      qi = item - g * qtp;
      if constexpr (ROW_HEADS) {
        if (st.headPair && heads == 4) {
          const int hi = (g >= 2 * rg4), x = g - hi * (2 * rg4);
          row0 = 4 * (x >> 1); h = (hi << 1) + (x & 1);
        } else if (heads == 4) {
          row0 = (g >> 2) * 4; h = g & 3;
        } else {
          const int rg = st.fdH.div(g); h = g - rg * heads; row0 = rg * 4;
        }
      } else {
        if (heads == 4) {
          const int hi = (g >= 2 * rg4), r = g - hi * (2 * rg4), lo = (r >= rg4);
          h = 2 * hi + lo; row0 = (r - lo * rg4) * 4;
        } else {
          h = st.fdRg4.div(g); const int rg = g - h * rg4; row0 = rg * 4;
        }
      }
#else
      if constexpr (ROW_HEADS) {
#if LF_FL_DIVFREE
        const unsigned gu = (unsigned)item / (unsigned)qtp;
        const int g = (int)gu;
        qi = item - g * qtp;
        if (st.headPair && heads == 4) {
          const int hi = (g >= 2 * rg4), x = g - hi * (2 * rg4);
          row0 = 4 * (x >> 1); h = (hi << 1) + (x & 1);
        } else if (heads == 4) {
          row0 = (int)(gu >> 2) * 4; h = (int)(gu & 3u);
        } else {
          const int rg = (int)(gu / (unsigned)heads); h = g - rg * heads; row0 = rg * 4;
        }
#else
        const int g = item / qtp;
        qi = item - g * qtp;
        if (st.headPair && heads == 4) {
          const int hi = (g >= 2 * rg4), x = g - hi * (2 * rg4);
          row0 = 4 * (x >> 1); h = (hi << 1) + (x & 1);
        } else {
          const int rg = g / heads; h = g - rg * heads; row0 = rg * 4;
        }
#endif
      } else {
        const int hq = rg4 * qtp;
        h = item / hq; const int rem = item - h * hq, rg = rem / qtp;
        qi = rem - rg * qtp; row0 = rg * 4;
      }
#endif
      if constexpr (SPARSE && LF_FL8_SEER_ROT4) {
        if (qt1 == 16 && (G & 3) == 0)
          qi = (int)(((unsigned)qi - (unsigned)(row0 >> 2)) & 3u);
      }
      isTrip = (qi >= nQuad);
      q0 = (isTrip ? (nQuad * 4 + (qi - nQuad) * 3) : (qi * 4)) * BQ;
      return true;
    }
  };
#if LF_FL_SP_SEER != 0 && LF_FL8_SP_SEER_4K != 0
  using SpMaskT = uint64_t;
#else
  using SpMaskT = uint32_t;
#endif
  auto getItemMask = [&](int q0, int row0, int h, bool isTrip, bool isPair) -> SpMaskT {
    if constexpr (!SPARSE) { return ~(SpMaskT)0; }
    const uint32_t* buf = p.spBuf;
    const uint32_t spDiag = buf[1];
    const int qt0 = q0 >> 6;
#if LF_FL_SP_SEER != 0 && LF_FL8_SP_SEER_4K != 0 && (LF_FL_SEER_JOINT || LF_FL_SEER_WIDE_JOINT)
    if (buf && heads <= 16 && tiles <= 64 && buf[0] == JointGroups::TAG &&
        buf[2] == (uint32_t)tiles && buf[3] == (uint32_t)heads) {
      const uint32_t g = (uint32_t)(row0 >> 2);
      const uint64_t* buf64 = reinterpret_cast<const uint64_t*>(buf + 16);
      const int idx = JointGroups::index(qt1, qt0, isTrip, (PAIR8 != 0) && isPair);
      const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
      uint64_t jm = (row0 < p.rows && (unsigned)idx < 64u)
          ? buf64[(((size_t)g * (size_t)heads + (size_t)h) << 6) + (size_t)idx]
          : fullM;
      jm &= fullM;
      if (__popcll(jm) < 3) { jm = (jm | 7ull) & fullM; }
      return (SpMaskT)jm;
    }
#endif
    const int nq = (PAIR8 && isPair) ? 2 : (isTrip ? 3 : 4);
    SpMaskT m = 0;
#if LF_FL_SP_SEER != 0 && LF_FL8_SP_SEER_4K != 0
    if (buf[0] == 3u) {
      const uint32_t g = (uint32_t)(row0 >> 2);
      const uint64_t* buf64 = reinterpret_cast<const uint64_t*>(buf + 16);
      if (row0 < p.rows) {
        const uint64_t* base = buf64 + ((((size_t)g * (size_t)heads + (size_t)h) << 6) + (size_t)qt0);
#pragma unroll 1
        for (int i = 0; i < nq && qt0 + i < qt1; ++i) m |= base[i];
      }
      if constexpr (PAIR8 != 0) {
        if (isPair && row0 + 4 < p.rows) {
          const uint64_t* base2 = buf64 + (((((size_t)g + 1u) * (size_t)heads + (size_t)h) << 6) + (size_t)qt0);
#pragma unroll 1
          for (int i = 0; i < nq && qt0 + i < qt1; ++i) m |= base2[i];
        }
      }
    } else
#endif
#if LF_FL_SP_SEER != 0 || LF_FL_SP_QK
    if (buf[0] == 2u) {
      const uint32_t g = (uint32_t)(row0 >> 2);
      if (row0 < p.rows) {
        const uint32_t* base = buf + 16 + (((g * (uint32_t)heads + (uint32_t)h) << 5) + (uint32_t)qt0);
#pragma unroll 1
        for (int i = 0; i < nq && qt0 + i < qt1; ++i) m |= (SpMaskT)base[i];
      }
      if constexpr (PAIR8 != 0) {
        if (isPair && row0 + 4 < p.rows) {
          const uint32_t* base2 = buf + 16 + ((((g + 1u) * (uint32_t)heads + (uint32_t)h) << 5) + (uint32_t)qt0);
#pragma unroll 1
          for (int i = 0; i < nq && qt0 + i < qt1; ++i) m |= (SpMaskT)base2[i];
        }
      }
    } else
#endif
    {
      const uint32_t* base = buf + 16 + h * 32;
#pragma unroll 1
      for (int i = 0; i < nq && qt0 + i < qt1; ++i) m |= (SpMaskT)base[qt0 + i];
    }
    if (spDiag & 2u) {
      const int rt = row0 >> 6;
      if (rt < tiles) m |= ((SpMaskT)1 << rt);
      if (spDiag & 8u) { if (rt > 0) m |= ((SpMaskT)1 << (rt - 1)); if (rt + 1 < tiles) m |= ((SpMaskT)1 << (rt + 1)); }
      if constexpr (PAIR8 != 0) {
        if (isPair) {
          const int rt2 = (row0 + 4) >> 6;
          if (rt2 < tiles) m |= ((SpMaskT)1 << rt2);
          if (spDiag & 8u) { if (rt2 > 0) m |= ((SpMaskT)1 << (rt2 - 1)); if (rt2 + 1 < tiles) m |= ((SpMaskT)1 << (rt2 + 1)); }
        }
      }
    }
#if LF_FL_SP_SEER != 0 && LF_FL8_SP_SEER_4K != 0
    const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
    m &= fullM;
    if (__popcll(m) < 3) m = (m | 7ull) & fullM;
#else
    const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
    m &= fullM;
    if (__popc(m) < 3) m = (m | 7u) & fullM;
#endif
    return m;
  };
  // LF_FL16_SEER_EARLY adapted for two query slots. Read the mask at
  // 1 and also send its first tile at 2. The slot metadata stays behind
  // qEmpty in both cases. The packed V implementation sets kvFirst to 0.
#ifndef LF_FL8_SEER_EARLY
#define LF_FL8_SEER_EARLY 0
#endif
  constexpr bool EARLY_MASK = SPARSE && (LF_FL8_SEER_EARLY != 0);
  constexpr bool EARLY_KV = SPARSE && (LF_FL8_SEER_EARLY >= 2);
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    const int pTid = tid & 127;
    const bool hintQ = !fixedP8 && p.qHint >= 1;
    const bool hintB = !fixedP8 && p.qHint >= 2;
    uint64_t polQ = 0, polB = 0;
    if (hintQ) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(polQ));
    if (hintB) asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(polB));
#if LF_FL8_3W
    if (use3w) {
      if (pTid == 0) {
        uint32_t u = 0;
        int q0, row0, h; bool isTrip, isPair;
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          const uint32_t bBytes = isPair ? (uint32_t)(2 * BIAS_B) : (isTrip ? (uint32_t)(3 * BIAS_B) : (uint32_t)(4 * BIAS_B));
#pragma unroll 1
          for (int t = 0; t < tiles; ++t, ++u) {
            const int s = (int)(u % NST);
            if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (LF_FL8_4X4_OPT && V8T == 2) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
            const uint32_t st = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, bBytes);
            auto tmaB = [&](uint32_t d, int qc) { if constexpr (BIAS_T) tma3H(hintB, polB, d, &p.mb, full + s, qc, t * BK, h); else tma3H(hintB, polB, d, &p.mb, full + s, t * BK, qc, h); };
            tmaB(st,              q0);
            tmaB(st + BIAS_B,     q0 + BQ);
            if (!isPair) {
              tmaB(st + 2 * BIAS_B, q0 + 2 * BQ);
              if (!isTrip) tmaB(st + 3 * BIAS_B, q0 + 3 * BQ);
            }
          }
        }
      } else if (pTid == 32) {
        uint32_t u = 0;
        int q0, row0, h; bool isTrip, isPair;
        constexpr uint32_t kv1Bytes = (uint32_t)K_BLK + V_TX;
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          const uint32_t kvBytes = isPair ? (2u * kv1Bytes) : kv1Bytes;
#pragma unroll 1
          for (int t = 0; t < tiles; ++t, ++u) {
            const int s = (int)(u % NST);
            if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (LF_FL8_4X4_OPT && V8T == 2) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
            const uint32_t st = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, kvBytes);
            if constexpr (V8T == 2) {
              tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, row0 >> 2);
              if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, (row0 >> 2) + 1); }
            } else if (V8T == 0 && p.pv8tPack) {
              tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, row0 >> 2);
              if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, (row0 >> 2) + 1); }
            } else {
              tma3(st + KV0_OFF, &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0);
              if constexpr (V8T == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) tma3(st + KV0_OFF + K_BLK + r * V_ROW, &p.mg, full + s, 0, t * 128 + h * D, row0 + r);
              } else {
                tma3(st + KV0_OFF + K_BLK, &p.mq, full + s, 2 * Wd + h*D, t * BK, row0);
                if constexpr (PAIR8) {
                  if (isPair) {
                    tma3(st + KV1_OFF,         &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                    tma3(st + KV1_OFF + K_BLK, &p.mq,  full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                  }
                }
              }
            }
          }
        }
      } else if (pTid == 64) {
        int q0, row0, h; bool isTrip, isPair;
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          const int qs = (QSLOTS == 2) ? (k & 1) : 0;
          const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
          if (k >= QSLOTS) barWait(qEmpty + qs, qPh ^ 1u);
          const uint32_t qDst = su(smem) + O_Q + (uint32_t)qs * Q_QUAD;
          const int qC0 = p.qHp ? 0 : (h * D), qR0 = row0 + h * p.qHp;
          barExpect(qFull + qs, isTrip ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_QUAD);
          tma3H(hintQ, polQ, qDst,              &p.mq8, qFull + qs, qC0, q0,          qR0);
          tma3H(hintQ, polQ, qDst + Q_TILE,     &p.mq8, qFull + qs, qC0, q0 + BQ,     qR0);
          if constexpr (PAIR8) {
            if (isPair) {
              tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0,      qR0 + 4);
              tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + BQ, qR0 + 4);
            } else {
              tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
              if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
            }
          } else {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
            if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
          }
        }
      }
    } else if (pTid == 0) {
      uint32_t u = 0;
      int q0, row0, h; bool isTrip, isPair;
      auto prodNext = [&](int k) -> bool {
        if constexpr (DYN_T) {
          if (dynOn) {
            dynItem = (int)atomicAdd(bal.ticket, 1u);
            if (itemAt(k, q0, row0, h, isTrip, isPair)) return true;
            const int qs = (QSLOTS == 2) ? (k & 1) : 0;
            const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
            if (k >= QSLOTS) barWait(qEmpty + qs, qPh ^ 1u);
            spMeta[2 + qs] = 0x7fffffffu;   // sentinel: no item; completes qFull with no bytes
            barExpect(qFull + qs, 0u);
            return false;
          }
        }
        return itemAt(k, q0, row0, h, isTrip, isPair);
      };
      for (int k = 0; prodNext(k); ++k) {
        const uint32_t stgBytes = IS_P8 ? (isPair ? (uint32_t)(2 * BIAS_B + 2 * (K_BLK + V_TX)) : (uint32_t)((isTrip ? 3 : 4) * BIAS_B + K_BLK + V_TX))
                                        : ((isTrip ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG) - (uint32_t)V_BLK + V_TX);
        auto issueKV = [&](int t) {
          const int s = (int)(u % NST);
          if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (LF_FL8_4X4_OPT && V8T == 2) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          auto tmaB = [&](uint32_t d, int qc) { if constexpr (BIAS_T) tma3H(hintB, polB, d, &p.mb, full + s, qc, t * BK, h); else tma3H(hintB, polB, d, &p.mb, full + s, t * BK, qc, h); };
          auto issueB = [&]() {
            tmaB(st,              q0);
            tmaB(st + BIAS_B,     q0 + BQ);
            if (!isPair) {
              tmaB(st + 2 * BIAS_B, q0 + 2 * BQ);
              if (!isTrip) tmaB(st + 3 * BIAS_B, q0 + 3 * BQ);
            }
          };
          if constexpr (V8T == 2) {
            constexpr bool biasFirst = ROW_HEADS && GATHER_E8 && QWG && !GATED && !SPARSE &&
                ((LAST == 16 && (LF_FL8_BIAS_FIRST & 1)) || (LAST == 32 && (LF_FL8_BIAS_FIRST & 2)));
            if constexpr (biasFirst) issueB();
            tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, row0 >> 2);
            if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, (row0 >> 2) + 1); }
            if constexpr (!biasFirst) issueB();
          } else {
            issueB();
            if (V8T == 0 && p.pv8tPack) {
              tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, row0 >> 2);
              if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, (row0 >> 2) + 1); }
            } else {
              tma3(st + KV0_OFF, &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0);
              if constexpr (V8T == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) tma3(st + KV0_OFF + K_BLK + r * V_ROW, &p.mg, full + s, 0, t * 128 + h * D, row0 + r);
              } else {
                tma3(st + KV0_OFF + K_BLK, &p.mq, full + s, 2 * Wd + h*D, t * BK, row0);
                if constexpr (PAIR8) {
                  if (isPair) {
                    tma3(st + KV1_OFF,         &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                    tma3(st + KV1_OFF + K_BLK, &p.mq,  full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                  }
                }
              }
            }
          }
          ++u;
        };
        const int tStart = (!fixedP8 && !SPARSE && k > 0 && bal.kvFirst) ? (bal.kvFirst >= 2 ? 2 : 1) : 0;
        for (int t = 0; t < tStart; ++t) issueKV(t);
        const int qs = (QSLOTS == 2) ? (k & 1) : 0;
        const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
        SpMaskT spRem = 0;
        if constexpr (EARLY_MASK) {
          spRem = getItemMask(q0, row0, h, isTrip, isPair);
          if constexpr (EARLY_KV) {
            if constexpr (LAST < 64) spRem |= ((SpMaskT)1 << (tiles - 1));
            if (k >= QSLOTS && spRem)
              issueKV(sizeof(SpMaskT) == 8 ? (__ffsll((long long)spRem) - 1) : (__ffs((int)spRem) - 1));
          }
        }
        if (k >= QSLOTS) barWait(qEmpty + qs, qPh ^ 1u);
        if constexpr (DYN_T) { if (dynOn) spMeta[2 + qs] = (uint32_t)dynItem; }
        if constexpr (SPARSE) {
          if constexpr (!EARLY_MASK) spRem = getItemMask(q0, row0, h, isTrip, isPair);
          if constexpr (LAST < 64) {
            if constexpr (!EARLY_KV) spRem |= ((SpMaskT)1 << (tiles - 1));
            spMeta[qs] = (uint32_t)(sizeof(SpMaskT) == 8 ? __popcll((unsigned long long)spRem) : __popc((unsigned)spRem));
          } else {
            const uint32_t cnt = (uint32_t)(sizeof(SpMaskT) == 8 ? __popcll((unsigned long long)spRem) : __popc((unsigned)spRem));
            spMeta[qs] = (cnt << 1) | (uint32_t)((spRem >> (tiles - 1)) & (SpMaskT)1);
          }
          // Count the full mask before removing the tile already issued.
          if constexpr (EARLY_KV) {
            if (k >= QSLOTS) spRem &= spRem - 1;
          }
        }
        const uint32_t qDst = su(smem) + O_Q + (uint32_t)qs * Q_QUAD;
        const int qHp = fixedP8 ? 0 : p.qHp;
        const int qC0 = qHp ? 0 : (h * D), qR0 = row0 + h * qHp;
        barExpect(qFull + qs, isTrip ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_QUAD);
        tma3H(hintQ, polQ, qDst,              &p.mq8, qFull + qs, qC0, q0,          qR0);
        tma3H(hintQ, polQ, qDst + Q_TILE,     &p.mq8, qFull + qs, qC0, q0 + BQ,     qR0);
        if constexpr (PAIR8) {
          if (isPair) {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0,      qR0 + 4);
            tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + BQ, qR0 + 4);
          } else {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
            if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
          }
        } else {
          tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
          if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
        }
        if constexpr (SPARSE) {
#pragma unroll 1
          for (SpMaskT rem = spRem; rem != 0; rem &= (rem - 1)) {
            issueKV(sizeof(SpMaskT) == 8 ? (__ffsll((long long)rem) - 1) : (__ffs((int)rem) - 1));
          }
        } else {
#pragma unroll 1
          for (int t = tStart; t < tiles; ++t) {
            issueKV(t);
          }
        }
      }
    }
#else
    auto runProd1w = [&]() __attribute__((always_inline)) {
      uint32_t u = 0;
      int q0, row0, h; bool isTrip, isPair;
      auto prodNext = [&](int k) -> bool {
        if constexpr (DYN_T) {
          if (dynOn) {
            dynItem = (int)atomicAdd(bal.ticket, 1u);
            if (itemAt(k, q0, row0, h, isTrip, isPair)) return true;
            const int qs = (QSLOTS == 2) ? (k & 1) : 0;
            const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
            if (k >= QSLOTS) barWait(qEmpty + qs, qPh ^ 1u);
            spMeta[2 + qs] = 0x7fffffffu;   // sentinel: no item; completes qFull with no bytes
            barExpect(qFull + qs, 0u);
            return false;
          }
        }
        return itemAt(k, q0, row0, h, isTrip, isPair);
      };
      for (int k = 0; prodNext(k); ++k) {
        const uint32_t stgBytes = IS_P8 ? (isPair ? (uint32_t)(2 * BIAS_B + 2 * (K_BLK + V_TX)) : (uint32_t)((isTrip ? 3 : 4) * BIAS_B + K_BLK + V_TX))
                                        : ((isTrip ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG) - (uint32_t)V_BLK + V_TX);
        auto issueKV = [&](int t) {
          const int s = (int)(u % NST);
          if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (LF_FL8_4X4_OPT && V8T == 2) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          auto tmaB = [&](uint32_t d, int qc) { if constexpr (BIAS_T) tma3H(hintB, polB, d, &p.mb, full + s, qc, t * BK, h); else tma3H(hintB, polB, d, &p.mb, full + s, t * BK, qc, h); };
          auto issueB = [&]() {
            tmaB(st,              q0);
            tmaB(st + BIAS_B,     q0 + BQ);
            if (!isPair) {
              tmaB(st + 2 * BIAS_B, q0 + 2 * BQ);
              if (!isTrip) tmaB(st + 3 * BIAS_B, q0 + 3 * BQ);
            }
          };
          if constexpr (V8T == 2) {
            constexpr bool biasFirst = ROW_HEADS && GATHER_E8 && QWG && !GATED && !SPARSE &&
                ((LAST == 16 && (LF_FL8_BIAS_FIRST & 1)) || (LAST == 32 && (LF_FL8_BIAS_FIRST & 2)));
            if constexpr (biasFirst) issueB();
            tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, row0 >> 2);
            if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, (row0 >> 2) + 1); }
            if constexpr (!biasFirst) issueB();
          } else {
            issueB();
            if (V8T == 0 && p.pv8tPack) {
              tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, row0 >> 2);
              if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, (row0 >> 2) + 1); }
            } else {
              tma3(st + KV0_OFF, &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0);
              if constexpr (V8T == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) tma3(st + KV0_OFF + K_BLK + r * V_ROW, &p.mg, full + s, 0, t * 128 + h * D, row0 + r);
              } else {
                tma3(st + KV0_OFF + K_BLK, &p.mq, full + s, 2 * Wd + h*D, t * BK, row0);
                if constexpr (PAIR8) {
                  if (isPair) {
                    tma3(st + KV1_OFF,         &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                    tma3(st + KV1_OFF + K_BLK, &p.mq,  full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                  }
                }
              }
            }
          }
          ++u;
        };
        const int tStart = (!fixedP8 && !SPARSE && k > 0 && bal.kvFirst) ? (bal.kvFirst >= 2 ? 2 : 1) : 0;
        for (int t = 0; t < tStart; ++t) issueKV(t);
        const int qs = (QSLOTS == 2) ? (k & 1) : 0;
        const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
        SpMaskT spRem = 0;
        if constexpr (EARLY_MASK) {
          spRem = getItemMask(q0, row0, h, isTrip, isPair);
          if constexpr (EARLY_KV) {
            if constexpr (LAST < 64) spRem |= ((SpMaskT)1 << (tiles - 1));
            if (k >= QSLOTS && spRem)
              issueKV(sizeof(SpMaskT) == 8 ? (__ffsll((long long)spRem) - 1) : (__ffs((int)spRem) - 1));
          }
        }
        if (k >= QSLOTS) barWait(qEmpty + qs, qPh ^ 1u);
        if constexpr (DYN_T) { if (dynOn) spMeta[2 + qs] = (uint32_t)dynItem; }
        if constexpr (SPARSE) {
          if constexpr (!EARLY_MASK) spRem = getItemMask(q0, row0, h, isTrip, isPair);
          if constexpr (LAST < 64) {
            // Pinning the partial physical last tile keeps LAST < 64 on one dense-shaped consumer loop (eliminates
            // branch duplication & stack spills while beating the old two-path consumer even with the extra tail tile).
            if constexpr (!EARLY_KV) spRem |= ((SpMaskT)1 << (tiles - 1));
            spMeta[qs] = (uint32_t)(sizeof(SpMaskT) == 8 ? __popcll((unsigned long long)spRem) : __popc((unsigned)spRem));
          } else {
            const uint32_t cnt = (uint32_t)(sizeof(SpMaskT) == 8 ? __popcll((unsigned long long)spRem) : __popc((unsigned)spRem));
            spMeta[qs] = (cnt << 1) | (uint32_t)((spRem >> (tiles - 1)) & (SpMaskT)1);
          }
          // Count the full mask before removing the tile already issued.
          if constexpr (EARLY_KV) {
            if (k >= QSLOTS) spRem &= spRem - 1;
          }
        }
        const uint32_t qDst = su(smem) + O_Q + (uint32_t)qs * Q_QUAD;
        const int qHp = fixedP8 ? 0 : p.qHp;
        const int qC0 = qHp ? 0 : (h * D), qR0 = row0 + h * qHp;
        barExpect(qFull + qs, isTrip ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_QUAD);
        tma3H(hintQ, polQ, qDst,              &p.mq8, qFull + qs, qC0, q0,          qR0);
        tma3H(hintQ, polQ, qDst + Q_TILE,     &p.mq8, qFull + qs, qC0, q0 + BQ,     qR0);
        if constexpr (PAIR8) {
          if (isPair) {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0,      qR0 + 4);
            tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + BQ, qR0 + 4);
          } else {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
            if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
          }
        } else {
          tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
          if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
        }
        if constexpr (SPARSE) {
#pragma unroll 1
          for (SpMaskT rem = spRem; rem != 0; rem &= (rem - 1)) {
            issueKV(sizeof(SpMaskT) == 8 ? (__ffsll((long long)rem) - 1) : (__ffs((int)rem) - 1));
          }
        } else {
#pragma unroll 1
          for (int t = tStart; t < tiles; ++t) {
            issueKV(t);
          }
        }
      }
    };
    if constexpr (COMPILE_3W) {
    if (use3w) {
      if (pTid == 0) {
        uint32_t u = 0;
        int q0, row0, h; bool isTrip, isPair;
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          const uint32_t bBytes = isPair ? (uint32_t)(2 * BIAS_B) : (isTrip ? (uint32_t)(3 * BIAS_B) : (uint32_t)(4 * BIAS_B));
#pragma unroll 1
          for (int t = 0; t < tiles; ++t, ++u) {
            const int s = (int)(u % NST);
            if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (LF_FL8_4X4_OPT && V8T == 2) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
            const uint32_t st = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, bBytes);
            auto tmaB = [&](uint32_t d, int qc) { if constexpr (BIAS_T) tma3H(hintB, polB, d, &p.mb, full + s, qc, t * BK, h); else tma3H(hintB, polB, d, &p.mb, full + s, t * BK, qc, h); };
            tmaB(st,              q0);
            tmaB(st + BIAS_B,     q0 + BQ);
            if (!isPair) {
              tmaB(st + 2 * BIAS_B, q0 + 2 * BQ);
              if (!isTrip) tmaB(st + 3 * BIAS_B, q0 + 3 * BQ);
            }
          }
        }
      } else if (pTid == 32) {
        uint32_t u = 0;
        int q0, row0, h; bool isTrip, isPair;
        constexpr uint32_t kv1Bytes = (uint32_t)K_BLK + V_TX;
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          const uint32_t kvBytes = isPair ? (2u * kv1Bytes) : kv1Bytes;
#pragma unroll 1
          for (int t = 0; t < tiles; ++t, ++u) {
            const int s = (int)(u % NST);
            if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (LF_FL8_4X4_OPT && V8T == 2) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
            const uint32_t st = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, kvBytes);
            if constexpr (V8T == 2) {
              tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, row0 >> 2);
              if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, (row0 >> 2) + 1); }
            } else if (V8T == 0 && p.pv8tPack) {
              tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, row0 >> 2);
              if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, (row0 >> 2) + 1); }
            } else {
              tma3(st + KV0_OFF, &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0);
              if constexpr (V8T == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) tma3(st + KV0_OFF + K_BLK + r * V_ROW, &p.mg, full + s, 0, t * 128 + h * D, row0 + r);
              } else {
                tma3(st + KV0_OFF + K_BLK, &p.mq, full + s, 2 * Wd + h*D, t * BK, row0);
                if constexpr (PAIR8) {
                  if (isPair) {
                    tma3(st + KV1_OFF,         &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                    tma3(st + KV1_OFF + K_BLK, &p.mq,  full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                  }
                }
              }
            }
          }
        }
      } else if (pTid == 64) {
        int q0, row0, h; bool isTrip, isPair;
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          const int qs = (QSLOTS == 2) ? (k & 1) : 0;
          const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
          if (k >= QSLOTS) barWait(qEmpty + qs, qPh ^ 1u);
          const uint32_t qDst = su(smem) + O_Q + (uint32_t)qs * Q_QUAD;
          const int qC0 = p.qHp ? 0 : (h * D), qR0 = row0 + h * p.qHp;
          barExpect(qFull + qs, isTrip ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_QUAD);
          tma3H(hintQ, polQ, qDst,              &p.mq8, qFull + qs, qC0, q0,          qR0);
          tma3H(hintQ, polQ, qDst + Q_TILE,     &p.mq8, qFull + qs, qC0, q0 + BQ,     qR0);
          if constexpr (PAIR8) {
            if (isPair) {
              tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0,      qR0 + 4);
              tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + BQ, qR0 + 4);
            } else {
              tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
              if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
            }
          } else {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
            if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
          }
        }
      }
    } else if (pTid == 0) {
      runProd1w();
    }
    } else if (pTid == 0) {
      runProd1w();
    }
#endif
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const uint32_t smBase = su(smem);
  uint32_t bBase0, bBase1, bBase2, bBase3;
  constexpr bool BS3_8D = PAIR8 && QWG && (V8T == 0) && !APPROX;
  if constexpr (BIAS_T) {
    const int trow = ((lane & 16) >> 1) + (lane & 7);
    const int tcol = warp * 2 + ((lane >> 3) & 1);
    bBase0 = smBase + ((uint32_t)trow * 128u + (((uint32_t)tcol ^ ((uint32_t)lane & 7u)) << 4));
    bBase1 = BS3_8D ? 0u : (bBase0 + 2048u);
    bBase2 = BS3_8D ? 0u : (bBase0 + 4096u);
    bBase3 = BS3_8D ? 0u : (bBase0 + 6144u);
  } else {
    const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
    bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
    bBase1 = BS3_8D ? 0u : (smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4)));
    bBase2 = BS3_8D ? 0u : (smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4)));
    bBase3 = BS3_8D ? 0u : (smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4)));
  }
  const uint32_t q0Addr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wg * 2048u, 0);
  const uint32_t q1Addr = q0Addr + Q_TILE, q2Addr = q0Addr + 2u * Q_TILE, q3Addr = q0Addr + 3u * Q_TILE;
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + wg * 2048u), 0);
  const uint32_t v0Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + K_BLK + wg * (uint32_t)((V8T == 2) ? 512 : V_ROW)), 0);
  const uint32_t kd0Lo = (uint32_t)desc32(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t k1Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV1_OFF + wg * 2048u), 0);
  const uint32_t v1Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV1_OFF + K_BLK + wg * (uint32_t)((V8T == 2) ? 512 : V_ROW)), 0);
  const uint32_t kd1Lo = (uint32_t)desc32(k1Stage);
  const uint32_t startBaseS1 = __shfl_sync(~0u, (v1Stage >> 4) + ((su(smem + O_ONES) - v1Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  const uint64_t qd0Base = desc32(q0Addr), qd1Base = desc32(q1Addr), qd2Base = desc32(q2Addr), qd3Base = desc32(q3Addr);
  auto doPV = [&](auto cwTag, auto firstTag, auto preTqTag, auto noComTag, int curS, uint32_t (&S)[16], PVAcc4x4& acc,
                  __half2& peaks, __half2& thresh, uint32_t& bFold, uint32_t& ovfMask, uint32_t ovfBitLo, uint32_t (&nextS)[16], uint32_t sBase = 0u, int preTq = -1) {
    constexpr int CW = decltype(cwTag)::value;
    constexpr bool FIRST = decltype(firstTag)::value;
    constexpr int PRE_TQ = decltype(preTqTag)::value;
    if constexpr (V8T > 0) {
      constexpr bool NO_COM = decltype(noComTag)::value;
      const uint32_t v8 = v0Stage + (uint32_t)curS * STG;
      const uint64_t vd0 = (V8T == 2) ? desc64_2048(v8) : desc64(v8);
      softmaxPV8_4x4<E5, CW, FIRST, (V8T == 2), PRE_TQ, STG, NO_COM, BIAS_T>(S, acc, thresh, bFold, ovfMask, ovfBitLo, vd0, nextS, curS, bBase0, bBase1, bBase2, bBase3);
    } else {
      softmaxPV_4x4<CW, FIRST, APPROX, true, PRE_TQ, STG, BIAS_T>(curS, sBase ? sBase : startBaseS, startStepS, S, acc, peaks, thresh, bFold, ovfMask, ovfBitLo, nextS, bBase0, bBase1, bBase2, bBase3, preTq >= 0 ? preTq : PRE_TQ);
    }
  };
  uint32_t u = 0;
  int q0, row0, h; bool isTrip, isPair;
  auto consNext = [&](int k) -> bool {
    if constexpr (DYN_T) {
      if (dynOn) {
        const int qs = (QSLOTS == 2) ? (k & 1) : 0;
        const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
        barWait(qFull + qs, qPh);
        dynItem = (int)rdSpMeta(2 + qs);
      }
    }
    return itemAt(k, q0, row0, h, isTrip, isPair);
  };
  for (int k = 0; consNext(k); ++k) {
    const int qs = (QSLOTS == 2) ? (k & 1) : 0;
    const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
    const uint64_t qOff = (uint64_t)((uint32_t)qs * (Q_QUAD >> 4));
    const uint64_t qd0 = qd0Base + qOff, qd1 = qd1Base + qOff, qd2 = qd2Base + qOff, qd3 = qd3Base + qOff;
    barWait(qFull + qs, qPh);
    if (PAIR8 != 1 && isTrip) {
      if constexpr (QWG && V8T == 2 && ONE_FENCE && LF_FL8_4X4_OPT) {
        const int wgU = wg;
        const int tqA = (wgU < 2) ? 0 : 2, rA0 = (wgU & 1) * 2;
        const uint32_t qSlot = __shfl_sync(~0u, smBase + O_Q + (uint32_t)qs * Q_QUAD, 0);
        const uint32_t qA0Addr = qSlot + (uint32_t)tqA * Q_TILE + (uint32_t)rA0 * 2048u;
        const uint32_t qBAddr  = qSlot + Q_TILE + (uint32_t)wgU * 2048u;
        const uint32_t kBase0  = __shfl_sync(~0u, smBase + (uint32_t)KV0_OFF, 0);
        const uint32_t kdBase0 = (uint32_t)desc32(kBase0);
        constexpr uint32_t KD_RSTEP = 2048u >> 4;
        const uint32_t vBase0  = __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + K_BLK), 0);
        constexpr uint32_t V8_RSTEP = 512u;
        PVAcc4x4 a0{}, a1{}, a2{};
        __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
        uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfMask = 0u;
        uint32_t bias8[8], carry[16], next[16];
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasLo8_4x4<64, false, STG, BIAS_T>(0, tqA, curS, n, tig, bBase0, bBase1, bias8);
        loadBiasHi8_4x4<64, false, STG, BIAS_T>(0, tqA, curS, n, tig, bBase2, bBase3, carry);
        copyBiasLo8_4x4<64>(bias8, carry);
        issueQK8_4x4<64, STG, false>(curS, kdBase0 + (uint32_t)rA0 * KD_RSTEP, qA0Addr, carry);
        wgWait0(); fenceR(carry);
#define STEP3_8_BS1F(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
          const uint64_t vdTile = desc64_2048(vBase0 + (uint32_t)curS * STG); \
          softmaxPV8_4x4_qwg<E5, CW, FIRST, CLAST, true, STG, true, BIAS_T, true, MASK8>(T_IDX, tqA, curS, n, tig, bBase2, bBase3, bias8, carry, a0, thresh0, bFold0, ovfMask, 1u, vdTile + (uint64_t)rA0 * (V8_RSTEP >> 4), next); \
          issueQK8_4x4<CW, STG, true>(curS, kdBase0 + (uint32_t)(rA0 + 1) * KD_RSTEP, qA0Addr + 2048u, next); \
          wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
          softmaxPV8_4x4_qwg<E5, CW, FIRST, CLAST, true, STG, true, BIAS_T, false, MASK8>(T_IDX, 1, curS, n, tig, bBase2, bBase3, bias8, next, a1, thresh1, bFold1, ovfMask, 4u, vdTile + (uint64_t)(rA0 + 1) * (V8_RSTEP >> 4), carry, bBase0, bBase1); \
          issueQK8_4x4<CW, STG, true>(curS, kdBase0 + (uint32_t)wgU * KD_RSTEP, qBAddr, carry); \
          wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
          if constexpr (!(HASNXT)) { __syncwarp(); if (lane == 0) barArrive(qEmpty + qs); } \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            softmaxPV8_4x4_qwg_next<E5, CW, NW, FIRST, NLAST, true, STG, BIAS_T, MASK8>((T_IDX) + 1, tqA, nxtS, nxtPh, full, n, tig, bBase0, bBase1, bBase2, bBase3, bias8, carry, a2, thresh2, bFold2, ovfMask, 16u, vdTile + (uint64_t)wgU * (V8_RSTEP >> 4), next); \
            issueQK8_4x4<NW, STG, true>(nxtS, kdBase0 + (uint32_t)rA0 * KD_RSTEP, qA0Addr, next); \
            wgWait0(); fenceR(carry); fenceR(next); a2.fence(); \
            __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            for (int i = 0; i < 16; ++i) carry[i] = next[i]; \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            softmaxPV8_4x4<E5, CW, FIRST, true, 0, STG, false, BIAS_T>(carry, a2, thresh2, bFold2, ovfMask, 16u, vdTile + (uint64_t)wgU * (V8_RSTEP >> 4), next, curS, bBase0, bBase1, bBase2, bBase3); \
            wgWait0(); fenceR(carry); a2.fence(); \
            if constexpr (LAST == 32 || LAST == 64) { ovfMask |= pinRow(carry[LAST / 8 - 1], 32u); } \
            __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } while (0)
        if constexpr (SPARSE && LAST == 64) {
          const uint32_t spM = __shfl_sync(~0u, rdSpMeta(qs), 0);
          const int spMid = (int)(spM >> 1) - 2;
          u += (spM >> 1);
          STEP3_8_BS1F(0, true, 64, false, true, 64, false);
#pragma unroll 1
          for (int it = 1; it < spMid; ++it) {
            STEP3_8_BS1F(it, false, 64, false, true, 64, false);
          }
          const int tEnd = (spM & 1u) ? (tiles - 1) : 0;
          STEP3_8_BS1F(tEnd - 1, false, 64, false, true, LAST, true);
          STEP3_8_BS1F(tEnd,     false, LAST, true, false, LAST, true);
        } else if constexpr (SPARSE) {
          const int spSteps = __shfl_sync(~0u, (int)rdSpMeta(qs), 0);
          u += (uint32_t)spSteps;
          STEP3_8_BS1F(0, true, 64, false, true, 64, false);
#pragma unroll 1
          for (int it = 1; it < spSteps - 2; ++it) {
            STEP3_8_BS1F(it, false, 64, false, true, 64, false);
          }
          STEP3_8_BS1F(tiles - 2, false, 64, false, true, LAST, true);
          STEP3_8_BS1F(tiles - 1, false, LAST, true, false, LAST, true);
        } else {
          STEP3_8_BS1F(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
          for (int t = 1; t < tiles - 2; ++t, ++u) {
            STEP3_8_BS1F(t, false, 64, false, true, 64, false);
          }
          STEP3_8_BS1F(tiles - 2, false, 64, false, true, LAST, true); ++u;
          STEP3_8_BS1F(tiles - 1, false, LAST, true, false, LAST, true); ++u;
        }
#undef STEP3_8_BS1F
        const GPre4x4 gpre0_0 = gatePre4x4<true, GATED>(p, row0, rA0, h, q0 + tqA * BQ, warp, g, tig);
        const GPre4x4 gpre0_1 = gatePre4x4<true, GATED>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig);
        const GPre4x4 gpre0_2 = gatePre4x4<true, GATED>(p, row0, wgU, h, q0 + BQ, warp, g, tig);
        const VCorr4x4 vcPre0 = vcorrPre4x4<true>(p, h, tig);
#if LF_FL8_EPILOGUE_OPT
        uint32_t bad0 = 0u;
        writeOut4x4<true, true, GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre0_0, &vcPre0, &bad0);
        writeOut4x4<true, true, GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre0_1, &vcPre0, &bad0);
        writeOut4x4<true, true, GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, wgU,     h, q0 + BQ,       warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre0_2, &vcPre0, &bad0);
        if ((bad0 & 0x80008000u) && p.pvOvf) { atomicExch(p.pvOvf, 1u); }
#else
        writeOut4x4<true, true, GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre0_0, &vcPre0);
        writeOut4x4<true, true, GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre0_1, &vcPre0);
        writeOut4x4<true, true, GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, wgU,     h, q0 + BQ,       warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre0_2, &vcPre0);
#endif
      } else if constexpr (QWG && V8T == 2 && !ONE_FENCE) {
        const int wgU = __shfl_sync(~0u, wg, 0);
        const int tqA = (wgU < 2) ? 0 : 2, rA0 = (wgU & 1) * 2;
        const uint32_t qSlot = __shfl_sync(~0u, smBase + O_Q + (uint32_t)qs * Q_QUAD, 0);
        const uint32_t qA0Addr = qSlot + (uint32_t)tqA * Q_TILE + (uint32_t)rA0 * 2048u;
        const uint32_t qBAddr  = qSlot + Q_TILE + (uint32_t)wgU * 2048u;
        const uint32_t kBase0  = __shfl_sync(~0u, smBase + (uint32_t)KV0_OFF, 0);
        const uint32_t kdBase0 = (uint32_t)desc32(kBase0);
        constexpr uint32_t KD_RSTEP = 2048u >> 4;
        const uint32_t vBase0  = __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + K_BLK), 0);
        constexpr uint32_t V8_RSTEP = 512u;
        PVAcc4x4 a0{}, a1{}, a2{};
        __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
        uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfMask = 0u;
        uint32_t biasA[16], carry[16];
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasMaskXor4x4<64, false, STG, BIAS_T>(0, tqA, curS, n, tig, bBase0, biasA);
#define STEP3_8_BS(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
          const uint64_t vdTile = desc64_2048(vBase0 + (uint32_t)curS * STG); \
          copyBias4x4<CW>(biasA, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)rA0 * KD_RSTEP, qA0Addr, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)(rA0 + 1) * KD_RSTEP, qA0Addr + 2048u, biasA); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV8_4x4<E5, CW, FIRST, true, 0, STG, false, BIAS_T>(carry, a0, thresh0, bFold0, ovfMask, 1u, vdTile + (uint64_t)rA0 * (V8_RSTEP >> 4), biasA); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(biasA); \
          softmaxPV8_4x4<E5, CW, FIRST, true, 0, STG, false, BIAS_T>(biasA, a1, thresh1, bFold1, ovfMask, 4u, vdTile + (uint64_t)(rA0 + 1) * (V8_RSTEP >> 4), carry); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a0.fence(); \
          loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T>(T_IDX, 1, curS, n, tig, bBase0, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)wgU * KD_RSTEP, qBAddr, carry); \
          wgWait0(); fenceR(biasA); a1.fence(); fenceR(carry); \
          if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + qs); } \
          softmaxPV8_4x4<E5, CW, FIRST, true, 0, STG, false, BIAS_T>(carry, a2, thresh2, bFold2, ovfMask, 16u, vdTile + (uint64_t)wgU * (V8_RSTEP >> 4), biasA); \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            barWait(full + nxtS, nxtPh); \
            loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, tqA, nxtS, n, tig, bBase0, biasA); \
            wgWait0(); fenceR(carry); a2.fence(); \
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            wgWait0(); fenceR(carry); a2.fence(); \
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } while (0)
        STEP3_8_BS(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u) {
          STEP3_8_BS(t, false, 64, false, true, 64, false);
        }
        STEP3_8_BS(tiles - 2, false, 64, false, true, LAST, true); ++u;
        STEP3_8_BS(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP3_8_BS
        const GPre4x4 gpre1_0 = gatePre4x4<true, GATED>(p, row0, rA0, h, q0 + tqA * BQ, warp, g, tig);
        const GPre4x4 gpre1_1 = gatePre4x4<true, GATED>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig);
        const GPre4x4 gpre1_2 = gatePre4x4<true, GATED>(p, row0, wgU, h, q0 + BQ, warp, g, tig);
        const VCorr4x4 vcPre1 = vcorrPre4x4<true>(p, h, tig);
#if LF_FL8_EPILOGUE_OPT
        uint32_t bad1 = 0u;
        writeOut4x4<true, true, GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre1_0, &vcPre1, &bad1);
        writeOut4x4<true, true, GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre1_1, &vcPre1, &bad1);
        writeOut4x4<true, true, GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, wgU,     h, q0 + BQ,       warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre1_2, &vcPre1, &bad1);
        if ((bad1 & 0x80008000u) && p.pvOvf) { atomicExch(p.pvOvf, 1u); }
#else
        writeOut4x4<true, true, GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre1_0, &vcPre1);
        writeOut4x4<true, true, GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre1_1, &vcPre1);
        writeOut4x4<true, true, GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, wgU,     h, q0 + BQ,       warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre1_2, &vcPre1);
#endif
      } else if constexpr (BS3_8D) {
        const int wgU = __shfl_sync(~0u, wg, 0);
        const int tqA = (wgU < 2) ? 0 : 2, rA0 = (wgU & 1) * 2;
        const uint32_t qA0Addr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)tqA * Q_TILE + (uint32_t)rA0 * 2048u, 0);
        const uint32_t qBAddr  = __shfl_sync(~0u, smBase + O_Q + Q_TILE + (uint32_t)wgU * 2048u, 0);
        const uint32_t kBase0  = __shfl_sync(~0u, smBase + (uint32_t)KV0_OFF, 0);
        const uint32_t kdBase0 = (uint32_t)desc32(kBase0);
        constexpr uint32_t KD_RSTEP = 2048u >> 4;
        const uint32_t vBase3  = kBase0 + K_BLK + 3u * 4096u;
        const uint32_t vStart3 = __shfl_sync(~0u, (vBase3 >> 4) + ((su(smem + O_ONES) - vBase3) << 12), 0);
        constexpr uint64_t V_RPOS8 = 0x00ffff00ull;
        PVAcc4x4 a0{}, a1{}, a2{};
        __half2 peaks0 = __float2half2_rn(-65504.f), peaks1 = __float2half2_rn(-65504.f), peaks2 = __float2half2_rn(-65504.f);
        __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
        uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfMask = 0u;
        uint32_t biasA[16], carry[16];
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasMaskXor4x4<64, false, STG, BIAS_T>(0, tqA, curS, n, tig, bBase0, biasA);
#define STEP3_8D_BS(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
          const uint64_t vdTile3 = ((2ull << 62) | (32ull << 32)) | (uint64_t)(vStart3 + (uint32_t)curS * startStepS + (uint32_t)(CW / 16 - 1) * (64u - (64u << 16))); \
          copyBias4x4<CW>(biasA, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)rA0 * KD_RSTEP, qA0Addr, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)(rA0 + 1) * KD_RSTEP, qA0Addr + 2048u, biasA); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV_4x4_vd<CW, FIRST, false, 1, 0, STG, BIAS_T>(curS, vdTile3 + (uint64_t)(3 - rA0) * V_RPOS8, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, biasA); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(biasA); \
          softmaxPV_4x4_vd<CW, FIRST, false, 1, 0, STG, BIAS_T>(curS, vdTile3 + (uint64_t)(2 - rA0) * V_RPOS8, biasA, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a0.fence(); \
          loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T>(T_IDX, 1, curS, n, tig, bBase0, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)wgU * KD_RSTEP, qBAddr, carry); \
          wgWait0(); fenceR(biasA); a1.fence(); fenceR(carry); \
          if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + qs); } \
          softmaxPV_4x4_vd<CW, FIRST, false, 1, 0, STG, BIAS_T>(curS, vdTile3 + (uint64_t)(3 - wgU) * V_RPOS8, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, biasA); \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            barWait(full + nxtS, nxtPh); \
            loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, tqA, nxtS, n, tig, bBase0, biasA); \
            wgWait0(); fenceR(carry); a2.fence(); \
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            wgWait0(); fenceR(carry); a2.fence(); \
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } while (0)
        STEP3_8D_BS(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u) {
          STEP3_8D_BS(t, false, 64, false, true, 64, false);
        }
        STEP3_8D_BS(tiles - 2, false, 64, false, true, LAST, true); ++u;
        STEP3_8D_BS(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP3_8D_BS
        const GPre4x4 gpre2_0 = gatePre4x4<false, GATED>(p, row0, rA0, h, q0 + tqA * BQ, warp, g, tig);
        const GPre4x4 gpre2_1 = gatePre4x4<false, GATED>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig);
        const GPre4x4 gpre2_2 = gatePre4x4<false, GATED>(p, row0, wgU, h, q0 + BQ, warp, g, tig);
        writeOut4x4<false, false, false, GATED, false, HAS_GATE_LUT>(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre2_0);
        writeOut4x4<false, false, false, GATED, false, HAS_GATE_LUT>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre2_1);
        writeOut4x4<false, false, false, GATED, false, HAS_GATE_LUT>(p, row0, wgU,     h, q0 + BQ,       warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre2_2);
      } else {
      PVAcc4x4 a0{}, a1{}, a2{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfMask = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK8_4x4<64, false, STG, false, false, BIAS_T>(0, 0, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0, carry);
      wgWait0(); fenceR(carry);
#define STEP3_8(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        constexpr bool OF = ONE_FENCE && (V8T > 0) && !(CLAST); \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 1>{}, std::bool_constant<OF>{}, curS, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, next); \
        loadQK8_4x4<CW, CLAST, STG, true, OF, BIAS_T>(1, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd1, next); \
        wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 2>{}, std::bool_constant<OF>{}, curS, next, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry); \
        loadQK8_4x4<CW, CLAST, STG, true, OF, BIAS_T>(2, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd2, carry); \
        wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
        if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + qs); } \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 0>{}, std::false_type{}, curS, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, next); \
        if constexpr (HASNXT) { \
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
          loadQK8_4x4<NW, NLAST, STG, false, false, BIAS_T>(0, (T_IDX) + 1, nxtS, nxtPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0, next); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a2.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          wgWait0(); fenceR(next); \
          for (int i = 0; i < 16; ++i) { carry[i] = next[i]; } \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(carry); a2.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
      STEP3_8(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) {
        STEP3_8(t, false, 64, false, true, 64, false);
      }
      STEP3_8(tiles - 2, false, 64, false, true, LAST, true); ++u;
      STEP3_8(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP3_8
      const GPre4x4 gpre3_0 = gatePre4x4<(V8T == 2), GATED>(p, row0, wg, h, q0, warp, g, tig);
      const GPre4x4 gpre3_1 = gatePre4x4<(V8T == 2), GATED>(p, row0, wg, h, q0 + BQ, warp, g, tig);
      const GPre4x4 gpre3_2 = gatePre4x4<(V8T == 2), GATED>(p, row0, wg, h, q0 + 2 * BQ, warp, g, tig);
      const VCorr4x4 vcPre3 = vcorrPre4x4<(V8T == 2)>(p, h, tig);
#if LF_FL8_EPILOGUE_OPT
      uint32_t bad3 = 0u;
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, wg, h, q0, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre3_0, &vcPre3, &bad3);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, wg, h, q0 + BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre3_1, &vcPre3, &bad3);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, wg, h, q0 + 2 * BQ, warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre3_2, &vcPre3, &bad3);
      if ((bad3 & 0x80008000u) && p.pvOvf) { atomicExch(p.pvOvf, 1u); }
#else
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, wg, h, q0, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre3_0, &vcPre3);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, wg, h, q0 + BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre3_1, &vcPre3);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, wg, h, q0 + 2 * BQ, warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre3_2, &vcPre3);
#endif
      }
    } else if constexpr (QWG && V8T > 0) {
      const int bSlot = LF_FL8_4X4_OPT ? __shfl_sync(~0u, (PAIR8 && isPair) ? (wg & 1) : wg, 0) : ((PAIR8 && isPair) ? (wg & 1) : wg);
      const uint32_t kvOff = LF_FL8_4X4_OPT ? __shfl_sync(~0u, (PAIR8 && isPair && wg >= 2) ? (uint32_t)KV1_OFF : (uint32_t)KV0_OFF, 0) : ((PAIR8 && isPair && wg >= 2) ? (uint32_t)KV1_OFF : (uint32_t)KV0_OFF);
      const uint32_t outRowQPack = LF_FL8_4X4_OPT ? __shfl_sync(~0u, ((uint32_t)(row0 + ((PAIR8 && isPair && wg >= 2) ? 4 : 0)) << 16) | (uint32_t)(q0 + bSlot * BQ), 0) : 0u;
      const uint32_t qWgSlot = __shfl_sync(~0u, smBase + O_Q + (uint32_t)qs * Q_QUAD + (uint32_t)wg * Q_TILE, 0);
      const uint32_t kBase0 = __shfl_sync(~0u, smBase + kvOff, 0);
      const uint32_t kdBase0 = (uint32_t)desc32(kBase0);
      constexpr uint32_t KD_RSTEP = 2048u >> 4;
      const uint32_t vBase0 = __shfl_sync(~0u, smBase + kvOff + K_BLK, 0);
      constexpr uint32_t V8_RSTEP = (V8T == 2) ? 512u : (uint32_t)V_ROW;
      if constexpr (GSTAGE) {   // the item's whole gate tile, hidden under the K loop
        // outRowQPack is 0 when LF_FL8_4X4_OPT is off: take the same fallback writeOut takes (KITE)
        const int gRow = LF_FL8_4X4_OPT ? (int)(outRowQPack >> 16) : (row0 + ((PAIR8 && isPair && wg >= 2) ? 4 : 0));
        const int gQ = LF_FL8_4X4_OPT ? (int)(outRowQPack & 0xffffu) : (q0 + bSlot * BQ);
        const size_t W8g = (size_t)p.heads * 32;
#pragma unroll
        for (int a = 0; a < 4; ++a) {
#pragma unroll
          for (int side = 0; side < 2; ++side) {
            const int i = gQ + warp * 16 + side * 8 + g;
            const bool on = (gRow + a < p.rows) && (i < p.n);
            const uint8_t* src = p.gate8 + ((size_t)(gRow + a) * p.n + i) * 2 * W8g + W8g + h * 32 + tig * 8;
            const uint32_t dst = su(smem + O_GSM) + (uint32_t)(8 * ((2 * a + side) * 512 + tid));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                         :: "r"(dst), "l"(src), "r"(on ? 8 : 0) : "memory");
          }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
      }
      PVAcc4x4 a0{}, a1{}, a2{}, a3{};
      __half2 thresh0 = __float2half2_rn(-65504.f);
      __half2 thresh1 = __float2half2_rn(-65504.f);
      __half2 thresh2 = __float2half2_rn(-65504.f);
      __half2 thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfMask = 0u;
      uint32_t bias8[8], carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      barWait(full + curS, curPh);
      loadBiasLo8_4x4<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase0, bBase1, bias8);
      seedBiasHi8_4x4<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase2, bBase3, bias8, carry);
      issueQK8_4x4<64, STG, false>(curS, kdBase0, qWgSlot, carry);
      wgWait0(); fenceR(carry);
#define STEP4_8_QWG(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        constexpr bool OF = ONE_FENCE && (LF_FL8_4X4_OPT ? true : !(CLAST)); \
        const uint64_t vdTile = (V8T == 2) ? desc64_2048(vBase0 + (uint32_t)curS * STG) : desc64(vBase0 + (uint32_t)curS * STG); \
        softmaxPV8_4x4_qwg<E5, CW, FIRST, CLAST, (V8T == 2), STG, OF, BIAS_T, true, MASK8>(T_IDX, bSlot, curS, n, tig, bBase2, bBase3, bias8, carry, a0, thresh0, bFold0, ovfMask, 1u, vdTile, next); \
        issueQK8_4x4<CW, STG, OF>(curS, kdBase0 + KD_RSTEP, qWgSlot + 2048u, next); \
        wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
        softmaxPV8_4x4_qwg<E5, CW, FIRST, CLAST, (V8T == 2), STG, OF, BIAS_T, true, MASK8>(T_IDX, bSlot, curS, n, tig, bBase2, bBase3, bias8, next, a1, thresh1, bFold1, ovfMask, 4u, vdTile + (uint64_t)(V8_RSTEP >> 4), carry); \
        issueQK8_4x4<CW, STG, OF>(curS, kdBase0 + 2u * KD_RSTEP, qWgSlot + 4096u, carry); \
        wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
        softmaxPV8_4x4_qwg<E5, CW, FIRST, CLAST, (V8T == 2), STG, OF, BIAS_T, true, MASK8>(T_IDX, bSlot, curS, n, tig, bBase2, bBase3, bias8, carry, a2, thresh2, bFold2, ovfMask, 16u, vdTile + 2ull * (uint64_t)(V8_RSTEP >> 4), next); \
        issueQK8_4x4<CW, STG, OF>(curS, kdBase0 + 3u * KD_RSTEP, qWgSlot + 6144u, next); \
        wgWait0(); fenceR(carry); fenceR(next); a2.fence(); \
        if constexpr (!(HASNXT)) { __syncwarp(); if (lane == 0) barArrive(qEmpty + qs); } \
        if constexpr (OF && HASNXT) { \
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
          softmaxPV8_4x4_qwg_next<E5, CW, NW, FIRST, NLAST, (V8T == 2), STG, BIAS_T, MASK8>((T_IDX) + 1, bSlot, nxtS, nxtPh, full, n, tig, bBase0, bBase1, bBase2, bBase3, bias8, next, a3, thresh3, bFold3, ovfMask, 64u, vdTile + 3ull * (uint64_t)(V8_RSTEP >> 4), carry); \
          issueQK8_4x4<NW, STG, true>(nxtS, kdBase0, qWgSlot, carry); \
          wgWait0(); fenceR(next); fenceR(carry); a3.fence(); \
          if constexpr (LF_FL8_4X4_OPT == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
          __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          softmaxPV8_4x4<E5, CW, FIRST, (V8T == 2), 0, STG, false, BIAS_T>(next, a3, thresh3, bFold3, ovfMask, 64u, vdTile + 3ull * (uint64_t)(V8_RSTEP >> 4), carry, curS, bBase0, bBase1, bBase2, bBase3); \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            barWait(full + nxtS, nxtPh); \
            loadBiasLo8_4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, bBase1, bias8); \
            seedBiasHi8_4x4<NW, NLAST, STG, BIAS_T, MASK8>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase2, bBase3, bias8, carry); \
            issueQK8_4x4<NW, STG, false>(nxtS, kdBase0, qWgSlot, carry); \
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
            fenceR(next); a3.fence(); \
            if constexpr (LF_FL8_4X4_OPT == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
            __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            wgWait0(); fenceR(carry); \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            wgWait0(); fenceR(next); a3.fence(); \
            if constexpr (LF_FL8_4X4_OPT && (LAST == 32 || LAST == 64)) { ovfMask |= pinRow(next[LAST / 8 - 1], 128u); } \
            if constexpr (LF_FL8_4X4_OPT == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
            __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } \
      } while (0)
      if constexpr (SPARSE && LAST == 64) {
        const uint32_t spM = __shfl_sync(~0u, rdSpMeta(qs), 0);
        const int spMid = (int)(spM >> 1) - 2;
        u += (spM >> 1);
        STEP4_8_QWG(0, true, 64, false, true, 64, false);
#pragma unroll 1
        for (int it = 1; it < spMid; ++it) {
          STEP4_8_QWG(it, false, 64, false, true, 64, false);
        }
        const int tEnd = (spM & 1u) ? (tiles - 1) : 0;
        STEP4_8_QWG(tEnd - 1, false, 64, false, true, LAST, true);
        STEP4_8_QWG(tEnd,     false, LAST, true, false, LAST, true);
      } else if constexpr (SPARSE) {
        const int spSteps = __shfl_sync(~0u, (int)rdSpMeta(qs), 0);
        u += (uint32_t)spSteps;
        STEP4_8_QWG(0, true, 64, false, true, 64, false);
#pragma unroll 1
        for (int it = 1; it < spSteps - 2; ++it) {
          STEP4_8_QWG(it, false, 64, false, true, 64, false);
        }
        STEP4_8_QWG(tiles - 2, false, 64, false, true, LAST, true);
        STEP4_8_QWG(tiles - 1, false, LAST, true, false, LAST, true);
      } else {
        STEP4_8_QWG(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u) {
          STEP4_8_QWG(t, false, 64, false, true, 64, false);
        }
        STEP4_8_QWG(tiles - 2, false, 64, false, true, LAST, true); ++u;
        STEP4_8_QWG(tiles - 1, false, LAST, true, false, LAST, true); ++u;
      }
#undef STEP4_8_QWG
      const int outRow0 = LF_FL8_4X4_OPT ? (int)(outRowQPack >> 16) : (row0 + ((PAIR8 && isPair && wg >= 2) ? 4 : 0));
      const int qOut = LF_FL8_4X4_OPT ? (int)(outRowQPack & 0xffffu) : (q0 + bSlot * BQ);
      GPre4x4 gpre4_0, gpre4_1, gpre4_2, gpre4_3;
      if constexpr (GSTAGE) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncwarp();
        const uint8_t* gb = smem + O_GSM + 8 * tid;
        auto rd = [&](int a, int side) -> uint2 {
          return *reinterpret_cast<const uint2*>(gb + 8 * (2 * a + side) * 512);
        };
        gpre4_0.w[0] = rd(0, 0); gpre4_0.w[1] = rd(0, 1);
        gpre4_1.w[0] = rd(1, 0); gpre4_1.w[1] = rd(1, 1);
        gpre4_2.w[0] = rd(2, 0); gpre4_2.w[1] = rd(2, 1);
        gpre4_3.w[0] = rd(3, 0); gpre4_3.w[1] = rd(3, 1);
      } else {
        gpre4_0 = gatePre4x4<(V8T == 2), GATED>(p, outRow0, 0, h, qOut, warp, g, tig);
        gpre4_1 = gatePre4x4<(V8T == 2), GATED>(p, outRow0, 1, h, qOut, warp, g, tig);
        gpre4_2 = gatePre4x4<(V8T == 2), GATED>(p, outRow0, 2, h, qOut, warp, g, tig);
        gpre4_3 = gatePre4x4<(V8T == 2), GATED>(p, outRow0, 3, h, qOut, warp, g, tig);
      }
      const VCorr4x4 vcPre4 = vcorrPre4x4<(V8T == 2)>(p, h, tig);
#if LF_FL8_EPILOGUE_OPT
      uint32_t bad4 = 0u;
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, outRow0, 0, h, qOut, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre4_0, &vcPre4, &bad4);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, outRow0, 1, h, qOut, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre4_1, &vcPre4, &bad4);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, outRow0, 2, h, qOut, warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre4_2, &vcPre4, &bad4);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, outRow0, 3, h, qOut, warp, g, tig, a3, ovfMask, 64u, gateLut, &gpre4_3, &vcPre4, &bad4);
      if ((bad4 & 0x80008000u) && p.pvOvf) { atomicExch(p.pvOvf, 1u); }
#else
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, outRow0, 0, h, qOut, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre4_0, &vcPre4);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, outRow0, 1, h, qOut, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre4_1, &vcPre4);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, outRow0, 2, h, qOut, warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre4_2, &vcPre4);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, outRow0, 3, h, qOut, warp, g, tig, a3, ovfMask, 64u, gateLut, &gpre4_3, &vcPre4);
#endif
    } else if constexpr (QWG && V8T == 0 && !APPROX) {
      const int wgU = __shfl_sync(~0u, wg, 0);
      const int bSlot = (PAIR8 && isPair) ? (wgU & 1) : wgU;
      const uint32_t kvOff = (PAIR8 && isPair && wgU >= 2) ? (uint32_t)KV1_OFF : (uint32_t)KV0_OFF;
      const uint32_t qWgAddr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wgU * Q_TILE, 0);
      const uint32_t kBase0 = __shfl_sync(~0u, smBase + kvOff, 0);
      const uint32_t kdBase0 = (uint32_t)desc32(kBase0);
      constexpr uint32_t KD_RSTEP = 2048u >> 4;
      const uint32_t vBase3 = kBase0 + K_BLK + 3u * 4096u;
      const uint32_t vStart3 = __shfl_sync(~0u, (vBase3 >> 4) + ((su(smem + O_ONES) - vBase3) << 12), 0);
      constexpr uint64_t V_RPOS8 = 0x00ffff00ull;
      PVAcc4x4 a0{}, a1{}, a2{}, a3{};
      __half2 peaks0 = __float2half2_rn(-65504.f), peaks1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), peaks3 = __float2half2_rn(-65504.f);
      __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 thresh2 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfMask = 0u;
      uint32_t bias[16], carry[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      barWait(full + curS, curPh);
      constexpr bool USE_PAIR_G2_8D = (!SPLIT && PAIR8 == 0 && (LAST == 48 || LAST == 16)) || (PAIR8 == 2);
      loadBiasMaskXor4x4<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase0, carry);
#define STEP4_8D_QWG(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        const uint64_t vdTile3 = ((2ull << 62) | (32ull << 32)) | (uint64_t)(vStart3 + (uint32_t)curS * startStepS + (uint32_t)(CW / 16 - 1) * (64u - (64u << 16))); \
        copyBias4x4<CW>(carry, bias); \
        issueQK8_4x4<CW, STG, false>(curS, kdBase0,            qWgAddr,          carry); \
        issueQK8_4x4<CW, STG, false>(curS, kdBase0 + KD_RSTEP, qWgAddr + 2048u,  bias); \
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
        fenceR(carry); \
        softmaxPV_4x4_vd<CW, FIRST, false, (USE_PAIR_G2_8D ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3 + 3ull * V_RPOS8, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, bias); \
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
        fenceR(bias); \
        softmaxPV_4x4_vd<CW, FIRST, false, (USE_PAIR_G2_8D ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3 + 2ull * V_RPOS8, bias, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry); \
        if constexpr (USE_PAIR_G2_8D) { \
          wgWait0(); fenceR(carry); a0.fence(); fenceR(bias); a1.fence(); \
          loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T>(T_IDX, bSlot, curS, n, tig, bBase0, carry); \
        } else { \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a0.fence(); \
          loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T>(T_IDX, bSlot, curS, n, tig, bBase0, carry); \
          wgWait0(); fenceR(bias); a1.fence(); \
        } \
        copyBias4x4<CW>(carry, bias); \
        issueQK8_4x4<CW, STG, false>(curS, kdBase0 + 2u * KD_RSTEP, qWgAddr + 4096u,  carry); \
        issueQK8_4x4<CW, STG, false>(curS, kdBase0 + 3u * KD_RSTEP, qWgAddr + 6144u,  bias); \
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
        fenceR(carry); \
        softmaxPV_4x4_vd<CW, FIRST, false, (USE_PAIR_G2_8D ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3 + V_RPOS8, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, bias); \
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
        fenceR(bias); \
        if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + qs); } \
        softmaxPV_4x4_vd<CW, FIRST, false, (USE_PAIR_G2_8D ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3, bias, a3, peaks3, thresh3, bFold3, ovfMask, 64u, carry); \
        if constexpr (USE_PAIR_G2_8D) { \
          wgWait0(); fenceR(carry); a2.fence(); fenceR(bias); a3.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            barWait(full + nxtS, nxtPh); \
            loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, carry); \
            curS = nxtS; curPh = nxtPh; \
          } \
        } else if constexpr (HASNXT) { \
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a2.fence(); \
          barWait(full + nxtS, nxtPh); \
          loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, carry); \
          wgWait0(); fenceR(bias); a3.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(carry); a2.fence(); fenceR(bias); a3.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
      STEP4_8D_QWG(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) {
        STEP4_8D_QWG(t, false, 64, false, true, 64, false);
      }
      STEP4_8D_QWG(tiles - 2, false, 64, false, true, LAST, true); ++u;
      STEP4_8D_QWG(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP4_8D_QWG
      const int outRow0 = row0 + ((PAIR8 && isPair && wgU >= 2) ? 4 : 0);
      const int qOut = q0 + bSlot * BQ;
      const GPre4x4 gpre5_0 = gatePre4x4<false, GATED>(p, outRow0, 0, h, qOut, warp, g, tig);
      const GPre4x4 gpre5_1 = gatePre4x4<false, GATED>(p, outRow0, 1, h, qOut, warp, g, tig);
      const GPre4x4 gpre5_2 = gatePre4x4<false, GATED>(p, outRow0, 2, h, qOut, warp, g, tig);
      const GPre4x4 gpre5_3 = gatePre4x4<false, GATED>(p, outRow0, 3, h, qOut, warp, g, tig);
      writeOut4x4<false, false, false, GATED, false, HAS_GATE_LUT>(p, outRow0, 0, h, qOut, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre5_0);
      writeOut4x4<false, false, false, GATED, false, HAS_GATE_LUT>(p, outRow0, 1, h, qOut, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre5_1);
      writeOut4x4<false, false, false, GATED, false, HAS_GATE_LUT>(p, outRow0, 2, h, qOut, warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre5_2);
      writeOut4x4<false, false, false, GATED, false, HAS_GATE_LUT>(p, outRow0, 3, h, qOut, warp, g, tig, a3, ovfMask, 64u, gateLut, &gpre5_3);
    } else {
      const uint32_t kdLoB = (PAIR8 && isPair) ? kd1Lo : kd0Lo;
      const uint32_t startBaseSB = (PAIR8 && isPair) ? startBaseS1 : startBaseS;
      const int tq2 = (PAIR8 && isPair) ? 0 : 2;
      const int tq3 = (PAIR8 && isPair) ? 1 : 3;
      PVAcc4x4 a0{}, a1{}, a2{}, a3{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      __half2 peaks3 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfMask = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK8_4x4<64, false, STG, false, false, BIAS_T>(0, 0, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0, carry);
      wgWait0(); fenceR(carry);
#define STEP4_8(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        constexpr bool OF = ONE_FENCE && (V8T > 0) && !(CLAST); \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 1>{}, std::bool_constant<OF>{}, curS, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, next, startBaseS, 1); \
        loadQK8_4x4<CW, CLAST, STG, true, OF, BIAS_T>(1, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd1, next); \
        wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 2>{}, std::bool_constant<OF>{}, curS, next, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry, startBaseS, tq2); \
        loadQK8_4x4<CW, CLAST, STG, true, OF, BIAS_T>(tq2, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kdLoB, qd2, carry); \
        wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 3>{}, std::bool_constant<OF>{}, curS, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, next, startBaseSB, tq3); \
        loadQK8_4x4<CW, CLAST, STG, true, OF, BIAS_T>(tq3, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kdLoB, qd3, next); \
        wgWait0(); fenceR(carry); fenceR(next); a2.fence(); \
        if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + qs); } \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 0>{}, std::false_type{}, curS, next, a3, peaks3, thresh3, bFold3, ovfMask, 64u, carry, startBaseSB); \
        if constexpr (HASNXT) { \
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
          loadQK8_4x4<NW, NLAST, STG, false, false, BIAS_T>(0, (T_IDX) + 1, nxtS, nxtPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0, carry); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(next); a3.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          wgWait0(); fenceR(carry); \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(next); a3.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
      STEP4_8(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) {
        STEP4_8(t, false, 64, false, true, 64, false);
      }
      STEP4_8(tiles - 2, false, 64, false, true, LAST, true); ++u;
      STEP4_8(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP4_8
      const int rowB = (PAIR8 && isPair) ? (row0 + 4) : row0;
      const int q2Out = (PAIR8 && isPair) ? q0 : (q0 + 2 * BQ);
      const int q3Out = (PAIR8 && isPair) ? (q0 + BQ) : (q0 + 3 * BQ);
      const GPre4x4 gpre6_0 = gatePre4x4<(V8T == 2), GATED>(p, row0, wg, h, q0, warp, g, tig);
      const GPre4x4 gpre6_1 = gatePre4x4<(V8T == 2), GATED>(p, row0, wg, h, q0 + BQ, warp, g, tig);
      const GPre4x4 gpre6_2 = gatePre4x4<(V8T == 2), GATED>(p, rowB, wg, h, q2Out, warp, g, tig);
      const GPre4x4 gpre6_3 = gatePre4x4<(V8T == 2), GATED>(p, rowB, wg, h, q3Out, warp, g, tig);
      const VCorr4x4 vcPre6 = vcorrPre4x4<(V8T == 2)>(p, h, tig);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, wg, h, q0, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre6_0, &vcPre6);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, wg, h, q0 + BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre6_1, &vcPre6);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, rowB, wg, h, q2Out, warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre6_2, &vcPre6);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, rowB, wg, h, q3Out, warp, g, tig, a3, ovfMask, 64u, gateLut, &gpre6_3, &vcPre6);
    }
  }
#if LF_FL8_ONLY
  }
#endif
#endif
}


// The ticket is allocated on the first claiming launch made outside graph capture. A launch captured before that
// gets nullptr and keeps the static schedule (same output), so a pass that only starts claiming under capture is safe.
// (one ticket buffer for all four tail units: defined in this unit, declared in flash90_4x4_8_l*_tu.cu)
#ifdef FL8_4X4_LAST
uint32_t* flTicketDev4x4(cudaStream_t stream);
#else
uint32_t* flTicketDev4x4(cudaStream_t stream) {
  static LF_TLS uint32_t* d = nullptr;
  if (!d) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return nullptr;
    if (cudaMalloc(&d, 256) != cudaSuccess) { d = nullptr; fprintf(stderr, "flash90_4x4: ticket cudaMalloc failed\n"); exit(1); }
  }
  return d;
}
#endif
// A form of streamRows8_4x4K named by a type: fl8HotK<F8x4<...>>() is its kernel. The forms folds launch by default are
// instantiated in flash90_4x4_8_hot_tu.cu alone (flash90_4x4_8_hot.h); every other form stays in the unit that reaches it.
template <int LAST, bool E5, bool ROW_HEADS, bool APPROX, bool SPLIT, int V8T = 0, bool ONE_FENCE = false, bool QWG = false, bool BIAS_T = false, bool GATHER_E8 = false, int PAIR8 = 0, bool GATED = false, bool SPARSE = false>
struct F8x4 {
  using T = void (*)(Params, BalSched, SplitTail);
  static T k() { return streamRows8_4x4K<LAST, E5, ROW_HEADS, APPROX, SPLIT, V8T, ONE_FENCE, QWG, BIAS_T, GATHER_E8, PAIR8, GATED, SPARSE>; }
};
template <class F> typename F::T fl8HotK() { return F::k(); }
#include "flash90_4x4_8_hot.h"
#if !defined(LF_FL8_4X4_HOT)
#define FL8_HOT_EXTERN(...) extern template F8x4<__VA_ARGS__>::T fl8HotK<F8x4<__VA_ARGS__>>();
FL8_4X4_HOT_LIST(FL8_HOT_EXTERN)
#endif
template <int LAST, bool E5>
static void run8_4x4Impl(const Params& p, int sms, bool useRh, bool gatherE8, cudaStream_t stream, bool usePdl) {
  // (GENIE) a launch that claims items by ticket zeroes the ticket first (a captured memset, so every replay starts at 0).
  auto lp4 = [&](auto kern, dim3 g, dim3 b, size_t sm, const Params& pp, BalSched bb, SplitTail ss, cudaStream_t strm, bool pdl) {
    const bool want = (LF_FL_SP_DYN != 0) && !pdl && !ss.on && (pp.spBuf != nullptr);   // sparse launches only
    if (want && (bb.ticket = flTicketDev4x4(strm)) != nullptr) {
      if (cudaMemsetAsync(bb.ticket, 0, sizeof(uint32_t), strm) != cudaSuccess) { fprintf(stderr, "flash90_4x4: ticket memset failed\n"); exit(1); }
    }
    launchPdl4Bal(kern, g, b, sm, pp, bb, ss, strm, pdl);
  };

  constexpr size_t SMEM = 206912, SMEM8T = 221264;
  static const bool fl192s = true;
  static const int flBal = 2;
  static const int flSplit8 = -1;
  static const int flKvFirst = -1;
  // GENIE: the packed 4x4 path's two-producer staging (use3w, through bal.kvFirst == 3). 50e568eb
  // added that form and 94e4207b kept it from 132 SMs up, both measured on OpenBind-0. Mol-1 does
  // not want it on an H100 SXM. One binary a constant apart, Bench7 on real bundles, A B B A,
  // warm mean of calls 2-3, --fp8 --approx, every cif byte-identical. Per length, mean of the
  // A B B A blocks (negative = this form off is faster), blocks negative out of blocks run:
  //   200 -0.34% 4/5 | 400 -0.04% 2/5 | 600 -0.54% 7/7 | 800 -0.21% 3/3 | 1000 -0.20% 4/4
  //   1200 +0.03% 1/4 | 1400 -0.20% 3/3   - 24 of 31 blocks negative, -0.21% over the seven.
  // Clear at 600-1000 and 1400, level at 400 and 1200. Other models were not measured here, so
  // if one of them still wants the two-producer form this wants a gate rather than this default.
  static const int fl8_3w = 0;
  const bool useApprox = p.approx && fl192s && p.outSc >= 16.f;
  const bool useV8t = (useApprox || (p.vCorr != nullptr && fl192s && p.outSc >= 16.f)) && p.pv8t;
  const bool useV8tPack = useV8t && p.pv8tPack;
  if (gatherE8 && !useV8tPack) { fprintf(stderr, "flash90_4x4: gatherE8 requires V8T_M == 2\n"); exit(1); }
  const int grid = std::min(p.items, sms);
  const bool balOn = (flBal == 1) || (flBal == 2 && (!useApprox || p.n <= 448));
  BalSched bal = balOn ? computeBalSched(p.n, p.items, grid) : BalSched{};
  const int kvFirstVal = flKvFirst >= 0 ? flKvFirst : (useV8tPack ? 0 : 1);
  bal.kvFirst = (fl8_3w >= 2 || (fl8_3w == 1 && useApprox)) ? 3 : kvFirstVal;
#if !LF_FL8_3W
  if (bal.kvFirst == 3) { fprintf(stderr, "flash90_4x4: bal.kvFirst==3 requires LF_FL8_3W=1\n"); exit(1); }
#endif
#if LF_FL_SP_SEER != 0 && LF_FL8_SEER_WIDE
  // (the gated kernel's sparse form has no split tail: with a tile choice made, the whole items win)
  const bool spWide = p.gate8 != nullptr && p.spBuf != nullptr && p.spPrebuilt && useV8tPack;
#else
  constexpr bool spWide = false;
#endif
  const bool doSplit8 = !spWide && ((flSplit8 >= 0) ? (flSplit8 != 0) : (useV8tPack || sms >= 132));
  SplitTail st = doSplit8 ? computeSplitTail(p.n, p.rows, p.heads, grid) : SplitTail{};
  static const int fl8_1f = 1;
  static const int fl8Qwg = -1;
  static const int fl8QwgMinN = 700;
  static const int fl8Pair8 = 1;
  static const int fl4x4Pdl = -1;
  const bool pdlUse = usePdl && (fl4x4Pdl >= 0 ? (fl4x4Pdl != 0) : (p.n < 385));
  const bool useQwg8 = fl8Qwg >= 0 ? (fl8Qwg != 0) : (p.n >= fl8QwgMinN || (useV8tPack && p.n >= 385 && p.n <= 448));
  const int qt1 = (p.n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const bool p8Rem2 = ((qt1 & 3) == 2) && qt1 >= 10;
  const bool p8Rem1 = (LF_FL_PAIR8_R1 != 0) && (LAST == 32) && ((qt1 & 3) == 1) && qt1 >= 9 && (useV8tPack || !useApprox);
  const bool usePair8Shape = (fl8Pair8 > 0) && !st.on && (p8Rem2 || p8Rem1) && rg4 >= 2 && ((rg4 & 1) == 0);
  const bool usePair8 = usePair8Shape && useV8tPack && (useQwg8 || p.gate8 || fl8Pair8 >= 2 || qt1 == 10 || p8Rem1);
  const bool usePair8_8d = usePair8Shape && !useApprox && !useV8t && (qt1 >= 14 || p8Rem1 || ((LF_FL_PAIR8_R1 != 0) && qt1 >= 10));
  const int perRowP8 = p8Rem1 ? (((qt1 - 5) >> 2) + 1) : ((qt1 - 2) >> 2);
  const int totalItemsP8 = (rg4 >> 1) * p.heads * (2 * perRowP8 + 1);
  const int gridP8 = (usePair8 || usePair8_8d) ? std::min(totalItemsP8, sms) : grid;
#if LF_FL8_4X4_OPT
  if (p8Rem1 && usePair8) {
    const int kvfSaved = bal.kvFirst;
    bal = computeBalSchedGS(totalItemsP8, gridP8, 2 * perRowP8 - 1, 2);
    bal.kvFirst = kvfSaved;
  }
#endif
  // (CODEX: the even deal was worked out for --approx up to 448 tokens and never read. 400 tokens on 132 SMs: 25 query tiles on the
  //  busiest block, 22 with it. Longer inputs have 1 to 3% to gain on that block, and nothing showed in the time.)
  if (LF_FL8_BAL_APPROX && useApprox && !usePair8) {
    const int kvfSaved = bal.kvFirst;
    if (LF_FL8_BAL_APPROX > 1 && !balOn) bal = computeBalSched(p.n, p.items, grid);
    bal.kvFirst = kvfSaved;
  }
  constexpr size_t SMEM8T_P8 = 227408, SMEM8D_P8 = 231552;
#if LF_FL_SP_PASSES != 0
  const bool spRun = (p.spBuf != nullptr) && useV8tPack && useQwg8 && (fl8_1f != 0) && (LF_FL8_4X4_OPT != 0);
  auto launchSpSel = [&](auto btTag) {
    launchSpSel4x4TU(p, decltype(btTag)::value, stream, pdlUse);
#if LF_FL_SP_QK
    if (p.spQ) launchSpQk(p, usePair8, p8Rem1, stream);
#endif
  };
  auto launchSp = [&](auto btTag, auto k, int g, size_t sm, bool& ready) {
#if LF_FL_SP_SEER != 0
    if (!p.spPrebuilt) launchSpSel(btTag);
#else
    launchSpSel(btTag);
#endif
    BalSched balSp = bal;
    balSp.kvFirst = 0;
    balSp.on = 0;
    const size_t smSp = sm + 64;
    setSmemOnce4(k, ready, smSp);
    lp4(k, dim3((unsigned)g), dim3(640), smSp, p, balSp, st, stream, pdlUse);
  };
#endif
  if (p.gate8) {           // (gated models - 8, 10, 12 and 14 heads: f16 V, e4m3 out through the gates)
    constexpr size_t GLUT_B = (LF_FLASH90_GATED_LUT != 0) ? 1024u : 0u;
    auto launch = [&](auto k, int g, size_t sm, bool& ready) {
      const size_t smG = (sm + GLUT_B <= 232448u) ? (sm + GLUT_B) : sm;
      setSmemOnce4(k, ready, smG);
      launchPdl4Bal(k, dim3((unsigned)g), dim3(640), smG, p, bal, st, stream, pdlUse);
    };
    auto goG = [&](auto rhTag) {
      constexpr bool RH = decltype(rhTag)::value;
      static thread_local bool r0 = false, r1 = false, r2 = false, r3 = false, r4 = false, r6 = false, r7 = false, r8 = false;
      if (useV8tPack) {     // (the packed keys and e4m3 values: OpenBind-0's kernel body, its gates read as before)
        constexpr bool F1 = LF_FL8_4X4_OPT ? true : (LAST == 16 || LAST == 48);
        constexpr int P8_M = (LAST == 32) ? 2 : 1;
#if LF_FL_SP_PASSES != 0
        if (spRun && F1 && (usePair8 || !st.on)) {   // (split-tail launches stay dense)
          static thread_local bool s6 = false, s8 = false;
          if (usePair8) launchSp(std::false_type{}, fl8HotK<F8x4<LAST, E5, RH, true, false, 2, F1, true, false, false, P8_M, true, true>>(), gridP8, SMEM8T_P8 + GLUT_B, s6);
          else          launchSp(std::false_type{}, fl8HotK<F8x4<LAST, E5, RH, true, false, 2, F1, true, false, false, 0, true, true>>(), grid, SMEM8T + GLUT_B, s8);
          return;
        }
#endif
        if (usePair8)      launch(fl8HotK<F8x4<LAST, E5, RH, true, false, 2, F1, true, false, false, P8_M, true>>(), gridP8, SMEM8T_P8, r6);
        else if (st.on)    launch(fl8HotK<F8x4<LAST, E5, RH, true, true, 2, F1, true, false, false, 0, true>>(), grid, SMEM8T, r7);
        else               launch(fl8HotK<F8x4<LAST, E5, RH, true, false, 2, F1, true, false, false, 0, true>>(), grid, SMEM8T, r8);
        return;
      }
      if (useApprox) { if (st.on) launch(fl8HotK<F8x4<LAST, false, RH, true, true, 0, false, false, false, false, 0, true>>(), grid, SMEM, r0);
                       else       launch(fl8HotK<F8x4<LAST, false, RH, true, false, 0, false, false, false, false, 0, true>>(), grid, SMEM, r1); return; }
      if (usePair8_8d) {
        constexpr int P8_M = (LAST == 32) ? 2 : 1;
        launch(fl8HotK<F8x4<LAST, false, RH, false, false, 0, false, (LAST == 64 || LAST == 32), false, false, P8_M, true>>(), gridP8, SMEM8D_P8, r2);
        return;
      }
      if constexpr (LAST == 48) {
        if (!st.on && p.n >= 577) { static thread_local bool r5 = false; launch(fl8HotK<F8x4<LAST, false, RH, false, false, 0, false, true, false, false, 0, true>>(), grid, SMEM, r5); return; }
      }
      if (st.on) launch(fl8HotK<F8x4<LAST, false, RH, false, true, 0, false, false, false, false, 0, true>>(), grid, SMEM, r3);
      else       launch(fl8HotK<F8x4<LAST, false, RH, false, false, 0, false, false, false, false, 0, true>>(), grid, SMEM, r4);
    };
    if (useRh) goG(std::true_type{}); else goG(std::false_type{});
    return;
  }
  auto go = [&](auto rhTag, auto apTag, auto spTag, auto v8tTag) {
    constexpr int V8T_M = decltype(v8tTag)::value;
    constexpr size_t SM = (V8T_M > 0) ? SMEM8T : SMEM;
    constexpr bool CAN_1F = (V8T_M > 0) && (LAST == 16 || LAST == 48);
    constexpr bool CAN_1F_QWG = LF_FL8_4X4_OPT ? (V8T_M == 2) : CAN_1F;
    if constexpr (V8T_M == 2) {
      auto goBt = [&](auto btTag) {
        constexpr bool BT = decltype(btTag)::value;
        if constexpr (!decltype(spTag)::value) {
          if (usePair8) {
            auto launchP8 = [&](auto p8Tag) {
              constexpr int P8_M = decltype(p8Tag)::value;
              if (gatherE8) {
                if (!fl8_1f) { fprintf(stderr, "flash90_4x4: gatherE8 requires AF3_FL8_1F!=0\n"); exit(1); }
#if LF_FL_SP_PASSES != 0
                if (spRun) {
                  static thread_local bool sReady = false;
                  launchSp(btTag, fl8HotK<F8x4<LAST, E5, decltype(rhTag)::value, true, false, 2, CAN_1F_QWG, true, BT, true, P8_M, false, true>>(), gridP8, SMEM8T_P8, sReady);
                  return;
                }
#endif
#if LF_FL8_P8_TEN && !LF_FL8_EPILOGUE_OPT
                // Ten Q tiles take four quads and one paired item per eight rows.
                // Reserve PAIR8=2 (with the triple body) for the regular route.
                if constexpr (LAST == 32 && decltype(rhTag)::value && CAN_1F_QWG) {
                  if (qt1 == 10 && !p.qHp && !p.qHint && bal.kvFirst == 0) {
                    auto k10 = fl8HotK<F8x4<32, E5, true, true, false, 2, true, true, BT, true, 1>>();
                    static thread_local bool ready10 = false;
                    setSmemOnce4(k10, ready10, SMEM8T_P8);
                    launchPdl4Bal(k10, dim3((unsigned)gridP8), dim3(640), SMEM8T_P8, p, bal, st, stream, pdlUse);
                    return;
                  }
                }
#endif
                auto k = fl8HotK<F8x4<LAST, E5, decltype(rhTag)::value, true, false, 2, CAN_1F_QWG, true, BT, true, P8_M>>();
                static thread_local bool ready = false;
                setSmemOnce4(k, ready, SMEM8T_P8);
                launchPdl4Bal(k, dim3((unsigned)gridP8), dim3(640), SMEM8T_P8, p, bal, st, stream, pdlUse);
                return;
              }
              if (CAN_1F_QWG && fl8_1f) {
#if LF_FL_SP_PASSES != 0
                if (spRun) {
                  static thread_local bool sReady = false;
                  launchSp(btTag, fl8HotK<F8x4<LAST, E5, decltype(rhTag)::value, true, false, 2, CAN_1F_QWG, true, BT, false, P8_M, false, true>>(), gridP8, SMEM8T_P8, sReady);
                  return;
                }
#endif
                auto k = fl8HotK<F8x4<LAST, E5, decltype(rhTag)::value, true, false, 2, CAN_1F_QWG, true, BT, false, P8_M>>();
                static thread_local bool ready = false;
                setSmemOnce4(k, ready, SMEM8T_P8);
                launchPdl4Bal(k, dim3((unsigned)gridP8), dim3(640), SMEM8T_P8, p, bal, st, stream, pdlUse);
              } else {
                auto k = fl8HotK<F8x4<LAST, E5, decltype(rhTag)::value, true, false, 2, false, true, BT, false, P8_M>>();
                static thread_local bool ready = false;
                setSmemOnce4(k, ready, SMEM8T_P8);
                launchPdl4Bal(k, dim3((unsigned)gridP8), dim3(640), SMEM8T_P8, p, bal, st, stream, pdlUse);
              }
            };
#if LF_FL8_EPILOGUE_OPT
            // The remainder-one tail needs a triple. fixedP8 also assumes no Q hints or early KV.
            if constexpr (LAST == 32) {
              const bool p8Need2 = p8Rem1 || (LF_FL8_P8_TEN >= 2 && (p.qHp || p.qHint || bal.kvFirst));
              if (p8Need2) launchP8(std::integral_constant<int, 2>{});
              else         launchP8(std::integral_constant<int, 1>{});
            } else {
              launchP8(std::integral_constant<int, 1>{});
            }
#else
            launchP8(std::integral_constant<int, (LAST == 32) ? 2 : 1>{});
#endif
            return;
          }
        }
        if (gatherE8) {
          if (!fl8_1f) { fprintf(stderr, "flash90_4x4: gatherE8 requires AF3_FL8_1F!=0\n"); exit(1); }
          if (useQwg8) {
#if LF_FL_SP_PASSES != 0
            if (spRun) {
              static thread_local bool sReady = false;
              launchSp(btTag, fl8HotK<F8x4<LAST, E5, decltype(rhTag)::value, true, decltype(spTag)::value, 2, CAN_1F_QWG, true, BT, true, 0, false, true>>(), grid, SM, sReady);
              return;
            }
#endif
            auto k = fl8HotK<F8x4<LAST, E5, decltype(rhTag)::value, true, decltype(spTag)::value, 2, CAN_1F_QWG, true, BT, true>>();
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SM);
            launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
          } else {
            auto k = fl8HotK<F8x4<LAST, E5, decltype(rhTag)::value, true, decltype(spTag)::value, 2, CAN_1F, false, BT, true>>();
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SM);
            launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
          }
          return;
        }
        if (useQwg8) {
          if (CAN_1F_QWG && fl8_1f) {
#if LF_FL_SP_PASSES != 0
            if (spRun) {
              static thread_local bool sReady = false;
              launchSp(btTag, fl8HotK<F8x4<LAST, E5, decltype(rhTag)::value, true, decltype(spTag)::value, 2, CAN_1F_QWG, true, BT, false, 0, false, true>>(), grid, SM, sReady);
              return;
            }
#endif
            auto k = fl8HotK<F8x4<LAST, E5, decltype(rhTag)::value, true, decltype(spTag)::value, 2, CAN_1F_QWG, true, BT>>();
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SM);
            launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
          } else {
            auto k = fl8HotK<F8x4<LAST, E5, decltype(rhTag)::value, true, decltype(spTag)::value, 2, false, true, BT>>();
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SM);
            launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
          }
          return;
        }
        if (CAN_1F && fl8_1f) {
          auto k = fl8HotK<F8x4<LAST, E5, decltype(rhTag)::value, true, decltype(spTag)::value, 2, CAN_1F, false, BT>>();
          static thread_local bool ready = false;
          setSmemOnce4(k, ready, SM);
          launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
        } else {
          auto k = fl8HotK<F8x4<LAST, E5, decltype(rhTag)::value, true, decltype(spTag)::value, 2, false, false, BT>>();
          static thread_local bool ready = false;
          setSmemOnce4(k, ready, SM);
          launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
        }
      };
      if (p.biasT) goBt(std::true_type{});
      else         goBt(std::false_type{});
      return;
    }
    if constexpr (V8T_M == 0 && !decltype(apTag)::value) {
      static const int fl8dQwg = 1;
      static const int fl8dQwgG2 = 1;
      auto goBt0 = [&](auto btTag) {
        constexpr bool BT = decltype(btTag)::value;
        if constexpr (!decltype(spTag)::value) {
          if (usePair8_8d) {
            if constexpr (LAST == 64 || LAST == 32) {
              if (fl8dQwg > 0) {
                constexpr int P8_M = (LAST == 32) ? 2 : 1;
                auto k = fl8HotK<F8x4<LAST, false, decltype(rhTag)::value, false, false, 0, false, true, BT, false, P8_M>>();
                static thread_local bool ready = false;
                setSmemOnce4(k, ready, SMEM8D_P8);
                launchPdl4Bal(k, dim3((unsigned)gridP8), dim3(640), SMEM8D_P8, p, bal, st, stream, pdlUse);
                return;
              }
            }
            auto k = fl8HotK<F8x4<LAST, false, decltype(rhTag)::value, false, false, 0, false, false, BT, false, 1>>();
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SMEM8D_P8);
            launchPdl4Bal(k, dim3((unsigned)gridP8), dim3(640), SMEM8D_P8, p, bal, st, stream, pdlUse);
            return;
          }
          if constexpr (LAST == 48 || LAST == 16) {
            if (fl8dQwgG2 > 0 && p.n >= (LAST == 48 ? 577 : 385)) {
              auto k = fl8HotK<F8x4<LAST, false, decltype(rhTag)::value, false, false, 0, false, true, BT, false, 0>>();
              static thread_local bool ready = false;
              setSmemOnce4(k, ready, SM);
              launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
              return;
            }
          }
        }
        auto k = fl8HotK<F8x4<LAST, false, decltype(rhTag)::value, false, decltype(spTag)::value, 0, false, false, BT>>();
        static thread_local bool ready = false;
        setSmemOnce4(k, ready, SM);
        launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
      };
      if (p.biasT) goBt0(std::true_type{});
      else         goBt0(std::false_type{});
      return;
    }
    if (CAN_1F && fl8_1f) {
      auto k = fl8HotK<F8x4<LAST, (E5 && V8T_M != 0), decltype(rhTag)::value, decltype(apTag)::value, decltype(spTag)::value, V8T_M, CAN_1F, false>>();
      static thread_local bool ready = false;
      setSmemOnce4(k, ready, SM);
      launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
    } else {
      auto k = fl8HotK<F8x4<LAST, (E5 && V8T_M != 0), decltype(rhTag)::value, decltype(apTag)::value, decltype(spTag)::value, V8T_M, false, false>>();
      static thread_local bool ready = false;
      setSmemOnce4(k, ready, SM);
      launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
    }
  };
  auto goSp = [&](auto rhTag, auto apTag, auto v8tTag) {
    if (st.on) go(rhTag, apTag, std::true_type{}, v8tTag);
    else       go(rhTag, apTag, std::false_type{}, v8tTag);
  };
  if (useRh) {
    if (useV8tPack)     goSp(std::true_type{},  std::true_type{},  std::integral_constant<int, 2>{});
    else if (useV8t)    goSp(std::true_type{},  std::true_type{},  std::integral_constant<int, 1>{});
    else if (useApprox) goSp(std::true_type{},  std::true_type{},  std::integral_constant<int, 0>{});
    else                goSp(std::true_type{},  std::false_type{}, std::integral_constant<int, 0>{});
  } else {
    if (useV8tPack)     goSp(std::false_type{}, std::true_type{},  std::integral_constant<int, 2>{});
    else if (useV8t)    goSp(std::false_type{}, std::true_type{},  std::integral_constant<int, 1>{});
    else if (useApprox) goSp(std::false_type{}, std::true_type{},  std::integral_constant<int, 0>{});
    else                goSp(std::false_type{}, std::false_type{}, std::integral_constant<int, 0>{});
  }
}

// Choose once on the host. Keep V8T == 0 kernel instantiations shared between the two formats.
template <int LAST>
static void run8_4x4(const Params& p, int sms, bool rh, bool g, cudaStream_t s, bool pdl, bool pv8E5) {
#if LF_FL8_PV8_E5 == 2
  if (pv8E5 && p.pv8t) return run8_4x4Impl<LAST, true>(p, sms, rh, g, s, pdl);
  run8_4x4Impl<LAST, false>(p, sms, rh, g, s, pdl);
#else
  (void)pv8E5;
  run8_4x4Impl<LAST, (LF_FL8_PV8_E5 != 0)>(p, sms, rh, g, s, pdl);
#endif
}

// Each tail width is a unit of its own (flash90_4x4_8_l{32,48,64}_tu.cu include this file with FL8_4X4_LAST set), so the
// four instantiations compile in parallel: one unit held all of them and was the build's serial tail. Same kernels.
#define FL8_4X4_UNIT(L, FN) \
  void FN(const Params& p, int sms, bool rh, bool g, cudaStream_t s, bool pdl, bool pv8E5) { \
    run8_4x4<L>(p, sms, rh, g, s, pdl, pv8E5); \
  }
#if defined(LF_FL8_4X4_HOT)
// (the hot unit holds forms only: no entry point)
#elif defined(FL8_4X4_LAST)
#if FL8_4X4_LAST == 32
FL8_4X4_UNIT(32, run8_4x4L32)
#elif FL8_4X4_LAST == 48
FL8_4X4_UNIT(48, run8_4x4L48)
#elif FL8_4X4_LAST == 64
FL8_4X4_UNIT(64, run8_4x4L64)
#else
#error "FL8_4X4_LAST is 32, 48 or 64"
#endif
#else
static_assert(BK == 64, "the l64 unit instantiates LAST = BK");
void run8_4x4L32(const Params&, int, bool, bool, cudaStream_t, bool, bool);
void run8_4x4L48(const Params&, int, bool, bool, cudaStream_t, bool, bool);
void run8_4x4L64(const Params&, int, bool, bool, cudaStream_t, bool, bool);

void launchStreamRows8_4x4TU(const Params& p, int sms, int last, bool rowHeads, int mode,
                             int peakShift, cudaStream_t stream, bool usePdl, bool pv8E5) {
  const bool gatherE8 = (mode == 10);
  (void)peakShift;
  if (last <= 16)      run8_4x4<16>(p, sms, rowHeads, gatherE8, stream, usePdl, pv8E5);
  else if (last <= 32) run8_4x4L32(p, sms, rowHeads, gatherE8, stream, usePdl, pv8E5);
  else if (last <= 48) run8_4x4L48(p, sms, rowHeads, gatherE8, stream, usePdl, pv8E5);
  else                 run8_4x4L64(p, sms, rowHeads, gatherE8, stream, usePdl, pv8E5);
}
#endif

}  // namespace fl90
