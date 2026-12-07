// CPU MoE expert FFNs for the bf16 parent reference (Alder Lake: AVX2 + FMA, no AVX-512 / AMX).
// Weights stay bf16 in host RAM; each weight row is loaded once per step and upcast in registers (bf16 -> fp32 is a
// 16-bit shift), dot products in fp32 FMA. Rounding mirrors the torch bf16 reference op (oops.model.ref_ops.moe):
//   g, u = bf16(x Wg^T), bf16(x Wu^T); a = bf16(bf16(silu(g)) * u); y = bf16(a Wd^T); yw = bf16(y * gate);
//   out[token] = bf16(out + yw) accumulated in ascending expert order (HF index_add order).
// Accumulation order inside each dot product differs from cuBLAS/oneDNN (fp32), i.e. results agree within bf16
// rounding of the GEMM outputs.
#include <torch/extension.h>
#include <immintrin.h>
#include <omp.h>
#include <cmath>
#include <cstdint>
#include <vector>

static inline float bf2f(uint16_t v) { uint32_t u = ((uint32_t)v) << 16; float f; std::memcpy(&f, &u, 4); return f; }
static inline uint16_t f2bf(float f) {  // round to nearest even (NaN not expected)
  uint32_t u; std::memcpy(&u, &f, 4);
  u += 0x7FFF + ((u >> 16) & 1);
  return (uint16_t)(u >> 16);
}
static inline float rbf(float f) { return bf2f(f2bf(f)); }
static inline __m256 ld8(const uint16_t* p) {
  __m128i v = _mm_loadu_si128((const __m128i*)p);
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16));
}
static inline float hsum(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_add_ps(lo, hi);
  lo = _mm_hadd_ps(lo, lo);
  lo = _mm_hadd_ps(lo, lo);
  return _mm_cvtss_f32(lo);
}

// rows: m token vectors X [m, K] fp32 (row stride K), W rows bf16 [N, K]; Y[t, n] = dot(X[t], W[n]) for n in [0, N)
static void gemm_small(const float* X, int m, const uint16_t* W, int N, int K, float* Y, int ldy) {
  constexpr int TB = 4;
  for (int t0 = 0; t0 < m; t0 += TB) {
    int tb = std::min(TB, m - t0);
    for (int n = 0; n < N; ++n) {
      const uint16_t* w = W + (size_t)n * K;
      __m256 acc[TB];
      for (int i = 0; i < TB; ++i) acc[i] = _mm256_setzero_ps();
      for (int k = 0; k < K; k += 8) {
        __m256 wv = ld8(w + k);
        for (int i = 0; i < tb; ++i) acc[i] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(X + (size_t)(t0 + i) * K + k), acc[i]);
      }
      for (int i = 0; i < tb; ++i) Y[(size_t)(t0 + i) * ldy + n] = hsum(acc[i]);
    }
  }
}

// h: fp32 [n, d] (bf16 values); order: pair indices sorted by (expert, token) [P]; ptok/pexp/pgate per pair;
// segs: [A+1] offsets into `order` per active expert (ascending expert id); Wg, Wu [E1, f, d], Wd [E1, d, f] bf16.
// Returns out bf16-valued fp32 [n, d] (routed experts only).
torch::Tensor moe_experts(torch::Tensor h, torch::Tensor order, torch::Tensor ptok, torch::Tensor pexp,
                          torch::Tensor pgate, torch::Tensor segs, torch::Tensor Wg, torch::Tensor Wu, torch::Tensor Wd,
                          int64_t nthreads) {
  TORCH_CHECK(h.dtype() == torch::kFloat32 && Wg.dtype() == torch::kBFloat16);
  const int n = h.size(0), d = h.size(1), f = Wg.size(1), P = order.size(0), A = segs.size(0) - 1;
  TORCH_CHECK(d % 8 == 0 && f % 8 == 0);
  auto Yp = torch::empty({P, d}, h.options());  // per-pair bf16-rounded, gated outputs
  const float* H = h.data_ptr<float>();
  const int64_t* ord = order.data_ptr<int64_t>();
  const int64_t* tok = ptok.data_ptr<int64_t>();
  const int64_t* ex = pexp.data_ptr<int64_t>();
  const float* gt = pgate.data_ptr<float>();
  const int64_t* sg = segs.data_ptr<int64_t>();
  const uint16_t* wg = (const uint16_t*)Wg.data_ptr();
  const uint16_t* wu = (const uint16_t*)Wu.data_ptr();
  const uint16_t* wd = (const uint16_t*)Wd.data_ptr();
  float* yp = Yp.data_ptr<float>();
  {
    pybind11::gil_scoped_release nogil;
#pragma omp parallel num_threads(nthreads)
    {
      std::vector<float> X, G, U, Y;
#pragma omp for schedule(dynamic, 1)
      for (int a = 0; a < A; ++a) {
        const int s0 = sg[a], m = sg[a + 1] - s0;
        if (m <= 0) continue;
        const int e = ex[ord[s0]];
        X.resize((size_t)m * d); G.resize((size_t)m * f); U.resize((size_t)m * f); Y.resize((size_t)m * d);
        for (int i = 0; i < m; ++i) std::memcpy(&X[(size_t)i * d], H + (size_t)tok[ord[s0 + i]] * d, d * sizeof(float));
        gemm_small(X.data(), m, wg + (size_t)e * f * d, f, d, G.data(), f);
        gemm_small(X.data(), m, wu + (size_t)e * f * d, f, d, U.data(), f);
        for (size_t i = 0; i < (size_t)m * f; ++i) {
          float g = rbf(G[i]), u = rbf(U[i]);
          float s = rbf(g / (1.0f + std::exp(-g)));
          G[i] = rbf(s * u);  // a
        }
        gemm_small(G.data(), m, wd + (size_t)e * d * f, d, f, Y.data(), d);
        for (int i = 0; i < m; ++i) {
          const int64_t p = ord[s0 + i];
          const float w = gt[p];
          float* dst = yp + (size_t)p * d;
          for (int j = 0; j < d; ++j) dst[j] = rbf(rbf(Y[(size_t)i * d + j]) * w);
        }
      }
    }
  }
  // accumulate per token in ascending expert order (pairs of a token sorted by expert): bf16 index_add semantics
  auto out = torch::zeros({n, d}, h.options());
  float* o = out.data_ptr<float>();
  {
    pybind11::gil_scoped_release nogil;
    // per-token pair lists in expert order: walk `order` (sorted by expert) and bucket by token
    std::vector<std::vector<int64_t>> per(n);
    for (int i = 0; i < P; ++i) per[tok[ord[i]]].push_back(ord[i]);
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int t = 0; t < n; ++t)
      for (int64_t p : per[t]) {
        const float* src = yp + (size_t)p * d;
        float* dst = o + (size_t)t * d;
        for (int j = 0; j < d; ++j) dst[j] = rbf(dst[j] + src[j]);
      }
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("moe_experts", &moe_experts); }
