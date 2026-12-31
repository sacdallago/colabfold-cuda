// tok90_0_tu.cu - compiles tok90_5s3q_pv8tK, tok90R4_128ctaK, tok90_6wg_pv8tK, tok90R3OneWaveK, tok90R3FullW128K, tok90R400_128ctaK, alone
// One line an instance the launchers (in af3.cu) use. A missing line is a link error that names the kernel.
#ifndef AF3_ONE_UNIT
#ifndef AF3_Z_F16
#define AF3_Z_F16 1          // (the pair stream's format, the same line as in af3.cu and fp8pair.cu: the units share the pair)
#endif
#define LF_TOK90_UNIT 0
// THIS unit's overflow words. The kernels raise them by name; the driver reads and clears every unit's (tok90.cuh: tokOvfWords)
#include <cuda_runtime.h>
namespace fl90 { static __device__ unsigned LF_FL_PVOVF = 0u; }
namespace tk90 { static __device__ unsigned TOK_S192_OVF_MASK = 0u; static __device__ int TOK_S192_OVF_MAX = 0; }
#include "tok90_kernels.cuh"
namespace tk90 {
TokWords tokWords0() {
  void *o = nullptr, *a = nullptr, *b = nullptr;
  cudaError_t e = cudaGetSymbolAddress(&o, fl90::LF_FL_PVOVF);
  if (!e) e = cudaGetSymbolAddress(&a, TOK_S192_OVF_MASK);
  if (!e) e = cudaGetSymbolAddress(&b, TOK_S192_OVF_MAX);
  return { (unsigned*)o, (unsigned*)a, (int*)b, e };
}
// (the list holds on every architecture, as the launchers' own instantiations did in one unit: below sm_90a the bodies are empty)
template __global__ void tok90_5s3q_pv8tK<false, 16, false, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<false, 16, true, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<false, 32, false, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<false, 32, true, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<false, 48, false, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<false, 48, true, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<false, 64, false, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<false, 64, true, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 116, false, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 116, false, true, false, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 116, false, true, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 116, false, true, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 116, true, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 116, true, true, false, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 116, true, true, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 116, true, true, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 132, false, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 132, false, true, false, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 132, false, true, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 132, false, true, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 132, true, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 132, true, true, false, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 132, true, true, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 132, true, true, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 148, false, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 148, false, true, false, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 148, false, true, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 148, false, true, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 148, true, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 148, true, true, false, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 148, true, true, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 148, true, true, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 16, false, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 16, false, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 16, true, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 16, true, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 164, false, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 164, false, true, false, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 164, false, true, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 164, false, true, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 164, true, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 164, true, true, false, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 164, true, true, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 164, true, true, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 32, true, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 32, true, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 48, false, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 48, false, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 48, true, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 48, true, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 64, false, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 64, false, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 64, true, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3q_pv8tK<true, 64, true, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90R4_128ctaK<false, 0, false, false, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128ctaK<false, 0, false, false, true>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128ctaK<false, 0, true, false, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128ctaK<false, 0, true, false, true>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128ctaK<false, 1, false, false, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128ctaK<false, 1, false, false, true>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128ctaK<false, 2, false, false, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128ctaK<false, 2, false, false, true>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128ctaK<false, 2, true, false, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128ctaK<false, 2, true, false, true>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128ctaK<false, 2, true, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128ctaK<true, 0, false, false, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128ctaK<true, 0, false, false, true>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128ctaK<true, 0, true, false, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128ctaK<true, 0, true, false, true>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128ctaK<true, 1, false, false, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128ctaK<true, 1, false, false, true>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128ctaK<true, 2, false, false, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128ctaK<true, 2, false, false, true>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128ctaK<true, 2, true, false, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128ctaK<true, 2, true, false, true>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128ctaK<true, 2, true, true, false>(const __grid_constant__ R2TailParams p);
// (not a template: tok90R4_128ctaK_B8)
template __global__ void tok90_6wg_pv8tK<false, 16, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg_pv8tK<false, 32, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg_pv8tK<false, 48, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg_pv8tK<false, 64, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg_pv8tK<true, 16, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg_pv8tK<true, 16, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg_pv8tK<true, 16, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg_pv8tK<true, 32, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg_pv8tK<true, 32, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg_pv8tK<true, 32, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg_pv8tK<true, 48, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg_pv8tK<true, 48, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg_pv8tK<true, 48, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg_pv8tK<true, 64, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg_pv8tK<true, 64, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_6wg_pv8tK<true, 64, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90R3OneWaveK<false, tk90::Params, false, 9, 0, false>(const __grid_constant__ Params p);
template __global__ void tok90R3OneWaveK<false, tk90::R2TailParams, false, 9, 0, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R3OneWaveK<false, tk90::R2TailParams, false, 9, 1, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R3OneWaveK<false, tk90::R2TailParams, true, 7, 0, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R3OneWaveK<false, tk90::R2TailParams, true, 7, 1, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R3OneWaveK<false, tk90::R2TailParams, true, 7, 2, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R3OneWaveK<false, tk90::R2TailParams, true, 9, 0, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R3OneWaveK<false, tk90::R2TailParams, true, 9, 1, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R3OneWaveK<true, tk90::Params, false, 9, 0, false>(const __grid_constant__ Params p);
template __global__ void tok90R3OneWaveK<true, tk90::R2TailParams, false, 9, 0, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R3OneWaveK<true, tk90::R2TailParams, false, 9, 1, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R3OneWaveK<true, tk90::R2TailParams, true, 7, 0, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R3OneWaveK<true, tk90::R2TailParams, true, 7, 1, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R3OneWaveK<true, tk90::R2TailParams, true, 7, 102, true>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R3OneWaveK<true, tk90::R2TailParams, true, 7, 2, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R3OneWaveK<true, tk90::R2TailParams, true, 7, 2, true>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R3OneWaveK<true, tk90::R2TailParams, true, 9, 0, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R3OneWaveK<true, tk90::R2TailParams, true, 9, 1, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R3FullW128K<false>(const __grid_constant__ Params p);
template __global__ void tok90R3FullW128K<true>(const __grid_constant__ Params p);
// (not a template: tok90R400_128ctaK)
}
#endif  // AF3_ONE_UNIT
