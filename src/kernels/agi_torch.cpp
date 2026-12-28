// AGI-Torch Native C++23 AVX-512 + OpenMP AI Training Engine (src/kernels/agi_torch.cpp)
// Zero libpython dependency. 64-byte aligned float32 buffers, AVX-512 micro-kernel SGEMM,
// fused forward/backward operators (Linear, ReLU, GELU, SiLU, LayerNorm, RMSNorm,
// CrossEntropy, MSE, Embedding, SDPA), and fused SGD/AdamW optimizer steps.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_WIN32)
#define AGINN_API __declspec(dllexport)
#else
#define AGINN_API __attribute__((visibility("default")))
#endif

static constexpr int64_t OMP_ELEM_THRESH = 32768;

extern "C" {

// ============================================================================
// 1. Memory Management (64-byte aligned for AVX-512)
// ============================================================================

AGINN_API void* agi_nn_alloc(int64_t n_floats) {
    if (n_floats < 0) return nullptr;
    int64_t alloc_n = (n_floats == 0) ? 1 : n_floats;
    constexpr uint64_t MAX_FLOATS = (static_cast<uint64_t>(PTRDIFF_MAX) - 63u) / sizeof(float);
    if (static_cast<uint64_t>(alloc_n) > MAX_FLOATS) return nullptr;
    size_t bytes = static_cast<size_t>(alloc_n) * sizeof(float);
    size_t aligned = (bytes + 63u) & ~static_cast<size_t>(63u);
    void* ptr = std::aligned_alloc(64, aligned);
    if (ptr) std::memset(ptr, 0, bytes);
    return ptr;
}

AGINN_API void agi_nn_free(void* ptr) {
    std::free(ptr);
}

AGINN_API void agi_nn_zero(float* __restrict dst, int64_t n) {
    if (!dst || n <= 0) return;
    std::memset(dst, 0, static_cast<size_t>(n) * sizeof(float));
}

AGINN_API void agi_nn_fill(float* __restrict dst, int64_t n, float val) {
    if (!dst || n <= 0) return;
    #pragma omp parallel for simd if(n >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < n; ++i) dst[i] = val;
}

AGINN_API void agi_nn_copy(const float* __restrict src, float* __restrict dst, int64_t n) {
    if (!src || !dst || n <= 0) return;
    std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
}

// ============================================================================
// 2. High-Performance AVX-512 + OpenMP SGEMM
//    C[M x N] = alpha * op(A) @ op(B) + beta * C
//    trans_a: 0 => A is [M x K], 1 => A is [K x M]
//    trans_b: 0 => B is [K x N], 1 => B is [N x K]
// ============================================================================

static inline void sgemm_nn_kernel(
    const float* __restrict A, const float* __restrict B, float* __restrict C,
    int64_t M, int64_t N, int64_t K, float alpha, float beta)
{
    if (beta == 0.0f) {
        std::memset(C, 0, static_cast<size_t>(M * N) * sizeof(float));
    } else if (beta != 1.0f) {
        int64_t total = M * N;
        #pragma omp parallel for simd if(total >= OMP_ELEM_THRESH)
        for (int64_t i = 0; i < total; ++i) C[i] *= beta;
    }
    if (K <= 0 || alpha == 0.0f) return;

    constexpr int64_t BM = 64;
    constexpr int64_t BN = 128;
    constexpr int64_t BK = 128;
    const bool use_omp = (M * N * K >= 65536);

    #pragma omp parallel for collapse(2) schedule(static) if(use_omp)
    for (int64_t i0 = 0; i0 < M; i0 += BM) {
        for (int64_t j0 = 0; j0 < N; j0 += BN) {
            int64_t imax = std::min(i0 + BM, M);
            int64_t jmax = std::min(j0 + BN, N);
            for (int64_t k0 = 0; k0 < K; k0 += BK) {
                int64_t kmax = std::min(k0 + BK, K);
#if defined(__AVX512F__)
                int64_t i = i0;
                for (; i + 3 < imax; i += 4) {
                    float* c0 = C + (i + 0) * N;
                    float* c1 = C + (i + 1) * N;
                    float* c2 = C + (i + 2) * N;
                    float* c3 = C + (i + 3) * N;
                    int64_t j = j0;
                    for (; j + 15 < jmax; j += 16) {
                        __m512 v0 = _mm512_loadu_ps(c0 + j);
                        __m512 v1 = _mm512_loadu_ps(c1 + j);
                        __m512 v2 = _mm512_loadu_ps(c2 + j);
                        __m512 v3 = _mm512_loadu_ps(c3 + j);
                        for (int64_t k = k0; k < kmax; ++k) {
                            __m512 vb = _mm512_loadu_ps(B + k * N + j);
                            v0 = _mm512_fmadd_ps(_mm512_set1_ps(alpha * A[(i + 0) * K + k]), vb, v0);
                            v1 = _mm512_fmadd_ps(_mm512_set1_ps(alpha * A[(i + 1) * K + k]), vb, v1);
                            v2 = _mm512_fmadd_ps(_mm512_set1_ps(alpha * A[(i + 2) * K + k]), vb, v2);
                            v3 = _mm512_fmadd_ps(_mm512_set1_ps(alpha * A[(i + 3) * K + k]), vb, v3);
                        }
                        _mm512_storeu_ps(c0 + j, v0);
                        _mm512_storeu_ps(c1 + j, v1);
                        _mm512_storeu_ps(c2 + j, v2);
                        _mm512_storeu_ps(c3 + j, v3);
                    }
                    for (; j < jmax; ++j) {
                        float s0 = c0[j], s1 = c1[j], s2 = c2[j], s3 = c3[j];
                        for (int64_t k = k0; k < kmax; ++k) {
                            float bkj = B[k * N + j];
                            s0 += alpha * A[(i + 0) * K + k] * bkj;
                            s1 += alpha * A[(i + 1) * K + k] * bkj;
                            s2 += alpha * A[(i + 2) * K + k] * bkj;
                            s3 += alpha * A[(i + 3) * K + k] * bkj;
                        }
                        c0[j] = s0; c1[j] = s1; c2[j] = s2; c3[j] = s3;
                    }
                }
                for (; i < imax; ++i) {
                    float* ci = C + i * N;
                    for (int64_t k = k0; k < kmax; ++k) {
                        float aik = alpha * A[i * K + k];
                        const float* bk = B + k * N;
                        #pragma omp simd
                        for (int64_t j = j0; j < jmax; ++j) ci[j] += aik * bk[j];
                    }
                }
#else
                for (int64_t i = i0; i < imax; ++i) {
                    float* ci = C + i * N;
                    for (int64_t k = k0; k < kmax; ++k) {
                        float aik = alpha * A[i * K + k];
                        const float* bk = B + k * N;
                        #pragma omp simd
                        for (int64_t j = j0; j < jmax; ++j) ci[j] += aik * bk[j];
                    }
                }
#endif
            }
        }
    }
}

static inline void sgemm_nt_kernel(
    const float* __restrict A, const float* __restrict B, float* __restrict C,
    int64_t M, int64_t N, int64_t K, float alpha, float beta)
{
    // A: [M x K], B: [N x K], C: [M x N]
    const bool use_omp = (M * N * K >= 65536);
    #pragma omp parallel for collapse(2) schedule(static) if(use_omp)
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            const float* ai = A + i * K;
            const float* bj = B + j * K;
            float sum = 0.0f;
#if defined(__AVX512F__)
            __m512 acc = _mm512_setzero_ps();
            int64_t k = 0;
            for (; k + 15 < K; k += 16) {
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(ai + k), _mm512_loadu_ps(bj + k), acc);
            }
            sum = _mm512_reduce_add_ps(acc);
            for (; k < K; ++k) sum += ai[k] * bj[k];
#else
            #pragma omp simd reduction(+:sum)
            for (int64_t k = 0; k < K; ++k) sum += ai[k] * bj[k];
#endif
            if (beta == 0.0f) C[i * N + j] = alpha * sum;
            else C[i * N + j] = beta * C[i * N + j] + alpha * sum;
        }
    }
}

static inline void sgemm_tn_kernel(
    const float* __restrict A, const float* __restrict B, float* __restrict C,
    int64_t M, int64_t N, int64_t K, float alpha, float beta)
{
    // A: [K x M], B: [K x N], C: [M x N]
    if (beta == 0.0f) {
        std::memset(C, 0, static_cast<size_t>(M * N) * sizeof(float));
    } else if (beta != 1.0f) {
        int64_t total = M * N;
        #pragma omp parallel for simd if(total >= OMP_ELEM_THRESH)
        for (int64_t i = 0; i < total; ++i) C[i] *= beta;
    }
    if (K <= 0 || alpha == 0.0f) return;

    constexpr int64_t BM = 64;
    constexpr int64_t BN = 128;
    constexpr int64_t BK = 128;
    const bool use_omp = (M * N * K >= 65536);

    #pragma omp parallel for collapse(2) schedule(static) if(use_omp)
    for (int64_t i0 = 0; i0 < M; i0 += BM) {
        for (int64_t j0 = 0; j0 < N; j0 += BN) {
            int64_t imax = std::min(i0 + BM, M);
            int64_t jmax = std::min(j0 + BN, N);
            for (int64_t k0 = 0; k0 < K; k0 += BK) {
                int64_t kmax = std::min(k0 + BK, K);
                for (int64_t k = k0; k < kmax; ++k) {
                    const float* ak = A + k * M;
                    const float* bk = B + k * N;
                    for (int64_t i = i0; i < imax; ++i) {
                        float aki = alpha * ak[i];
                        float* ci = C + i * N;
                        #pragma omp simd
                        for (int64_t j = j0; j < jmax; ++j) {
                            ci[j] += aki * bk[j];
                        }
                    }
                }
            }
        }
    }
}

AGINN_API void agi_nn_sgemm(
    const float* __restrict A, const float* __restrict B, float* __restrict C,
    int64_t M, int64_t N, int64_t K,
    int32_t trans_a, int32_t trans_b,
    float alpha, float beta)
{
    if (!A || !B || !C || M <= 0 || N <= 0) return;
    if (trans_a == 0 && trans_b == 0) {
        sgemm_nn_kernel(A, B, C, M, N, K, alpha, beta);
    } else if (trans_a == 0 && trans_b == 1) {
        sgemm_nt_kernel(A, B, C, M, N, K, alpha, beta);
    } else if (trans_a == 1 && trans_b == 0) {
        sgemm_tn_kernel(A, B, C, M, N, K, alpha, beta);
    } else {
        // TT: A is [K x M], B is [N x K]
        const bool use_omp = (M * N * K >= 65536);
        #pragma omp parallel for collapse(2) schedule(static) if(use_omp)
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                float sum = 0.0f;
                for (int64_t k = 0; k < K; ++k) {
                    sum += A[k * M + i] * B[j * K + k];
                }
                C[i * N + j] = (beta == 0.0f) ? (alpha * sum) : (beta * C[i * N + j] + alpha * sum);
            }
        }
    }
}

// ============================================================================
// 3. Elementwise & Reduction Ops
// ============================================================================

AGINN_API void agi_nn_add(const float* __restrict a, const float* __restrict b, float* __restrict out, int64_t n) {
    #pragma omp parallel for simd if(n >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] + b[i];
}

AGINN_API void agi_nn_sub(const float* __restrict a, const float* __restrict b, float* __restrict out, int64_t n) {
    #pragma omp parallel for simd if(n >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] - b[i];
}

AGINN_API void agi_nn_mul(const float* __restrict a, const float* __restrict b, float* __restrict out, int64_t n) {
    #pragma omp parallel for simd if(n >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] * b[i];
}

AGINN_API void agi_nn_div(const float* __restrict a, const float* __restrict b, float* __restrict out, int64_t n) {
    #pragma omp parallel for simd if(n >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] / b[i];
}

AGINN_API void agi_nn_add_inplace(float* __restrict a, const float* __restrict b, int64_t n) {
    #pragma omp parallel for simd if(n >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < n; ++i) a[i] += b[i];
}

AGINN_API void agi_nn_add_scalar(const float* __restrict a, float s, float* __restrict out, int64_t n) {
    #pragma omp parallel for simd if(n >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] + s;
}

AGINN_API void agi_nn_mul_scalar(const float* __restrict a, float s, float* __restrict out, int64_t n) {
    #pragma omp parallel for simd if(n >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] * s;
}

AGINN_API float agi_nn_sum(const float* __restrict a, int64_t n) {
    double s = 0.0;
    #pragma omp parallel for simd reduction(+:s) if(n >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < n; ++i) s += static_cast<double>(a[i]);
    return static_cast<float>(s);
}

// Add 1D bias [N] to each row of [M x N]
AGINN_API void agi_nn_add_bias_row(float* __restrict y, const float* __restrict bias, int64_t M, int64_t N) {
    #pragma omp parallel for if(M * N >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < M; ++i) {
        float* yi = y + i * N;
        #pragma omp simd
        for (int64_t j = 0; j < N; ++j) yi[j] += bias[j];
    }
}

// Sum rows of [M x N] into db [N] (accumulates into db)
AGINN_API void agi_nn_sum_rows_acc(const float* __restrict dy, float* __restrict db, int64_t M, int64_t N) {
    #pragma omp parallel for if(M * N >= OMP_ELEM_THRESH)
    for (int64_t j = 0; j < N; ++j) {
        double acc = 0.0;
        for (int64_t i = 0; i < M; ++i) acc += static_cast<double>(dy[i * N + j]);
        db[j] += static_cast<float>(acc);
    }
}

// ============================================================================
// 4. Linear Forward & Backward (Fused)
//    Y[M x Out] = X[M x In] @ W[Out x In]^T + b[Out]
// ============================================================================

AGINN_API void agi_nn_linear_fwd(
    const float* __restrict X, const float* __restrict W, const float* __restrict b,
    float* __restrict Y, int64_t M, int64_t In, int64_t Out)
{
    sgemm_nt_kernel(X, W, Y, M, Out, In, 1.0f, 0.0f);
    if (b) agi_nn_add_bias_row(Y, b, M, Out);
}

AGINN_API void agi_nn_linear_bwd(
    const float* __restrict dY, const float* __restrict X, const float* __restrict W,
    float* __restrict dX, float* __restrict dW, float* __restrict db,
    int64_t M, int64_t In, int64_t Out)
{
    // dX[M x In] += dY[M x Out] @ W[Out x In]
    if (dX) sgemm_nn_kernel(dY, W, dX, M, In, Out, 1.0f, 1.0f);
    // dW[Out x In] += dY[M x Out]^T @ X[M x In]
    if (dW) sgemm_tn_kernel(dY, X, dW, Out, In, M, 1.0f, 1.0f);
    // db[Out] += sum_rows(dY)
    if (db) agi_nn_sum_rows_acc(dY, db, M, Out);
}

// ============================================================================
// 5. Activations: ReLU, GELU (exact erf), SiLU (Swish)
// ============================================================================

AGINN_API void agi_nn_relu_fwd(const float* __restrict x, float* __restrict y, int64_t n) {
    #pragma omp parallel for simd if(n >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < n; ++i) y[i] = x[i] > 0.0f ? x[i] : 0.0f;
}

AGINN_API void agi_nn_relu_bwd(const float* __restrict dy, const float* __restrict x, float* __restrict dx, int64_t n) {
    #pragma omp parallel for simd if(n >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < n; ++i) dx[i] += (x[i] > 0.0f) ? dy[i] : 0.0f;
}

AGINN_API void agi_nn_gelu_fwd(const float* __restrict x, float* __restrict y, int64_t n) {
    constexpr float INV_SQRT2 = 0.70710678118654752440f;
    #pragma omp parallel for simd if(n >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < n; ++i) {
        float v = x[i];
        y[i] = 0.5f * v * (1.0f + std::erff(v * INV_SQRT2));
    }
}

AGINN_API void agi_nn_gelu_bwd(const float* __restrict dy, const float* __restrict x, float* __restrict dx, int64_t n) {
    constexpr float INV_SQRT2 = 0.70710678118654752440f;
    constexpr float INV_SQRT2PI = 0.39894228040143267794f;
    #pragma omp parallel for simd if(n >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < n; ++i) {
        float v = x[i];
        float cdf = 0.5f * (1.0f + std::erff(v * INV_SQRT2));
        float pdf = INV_SQRT2PI * std::exp(-0.5f * v * v);
        dx[i] += dy[i] * (cdf + v * pdf);
    }
}

AGINN_API void agi_nn_silu_fwd(const float* __restrict x, float* __restrict y, int64_t n) {
    #pragma omp parallel for simd if(n >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < n; ++i) {
        float v = x[i];
        float sig = 1.0f / (1.0f + std::exp(-v));
        y[i] = v * sig;
    }
}

AGINN_API void agi_nn_silu_bwd(const float* __restrict dy, const float* __restrict x, float* __restrict dx, int64_t n) {
    #pragma omp parallel for simd if(n >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < n; ++i) {
        float v = x[i];
        float sig = 1.0f / (1.0f + std::exp(-v));
        dx[i] += dy[i] * (sig * (1.0f + v * (1.0f - sig)));
    }
}

// ============================================================================
// 6. LayerNorm & RMSNorm (Forward + Backward)
// ============================================================================

AGINN_API void agi_nn_layernorm_fwd(
    const float* __restrict x, const float* __restrict gamma, const float* __restrict beta,
    float* __restrict y, float* __restrict mean_out, float* __restrict rstd_out,
    int64_t rows, int64_t cols, float eps)
{
    #pragma omp parallel for if(rows * cols >= OMP_ELEM_THRESH)
    for (int64_t r = 0; r < rows; ++r) {
        const float* xr = x + r * cols;
        float* yr = y + r * cols;
        double sum = 0.0;
        for (int64_t c = 0; c < cols; ++c) sum += static_cast<double>(xr[c]);
        double mean = sum / static_cast<double>(cols);
        double vsum = 0.0;
        for (int64_t c = 0; c < cols; ++c) {
            double d = static_cast<double>(xr[c]) - mean;
            vsum += d * d;
        }
        double rstd = 1.0 / std::sqrt(vsum / static_cast<double>(cols) + static_cast<double>(eps));
        if (mean_out) mean_out[r] = static_cast<float>(mean);
        if (rstd_out) rstd_out[r] = static_cast<float>(rstd);
        float fm = static_cast<float>(mean);
        float fr = static_cast<float>(rstd);
        for (int64_t c = 0; c < cols; ++c) {
            float xhat = (xr[c] - fm) * fr;
            float g = gamma ? gamma[c] : 1.0f;
            float b = beta ? beta[c] : 0.0f;
            yr[c] = xhat * g + b;
        }
    }
}

AGINN_API void agi_nn_layernorm_bwd(
    const float* __restrict dy, const float* __restrict x,
    const float* __restrict gamma, const float* __restrict mean, const float* __restrict rstd,
    float* __restrict dx, float* __restrict dgamma, float* __restrict dbeta,
    int64_t rows, int64_t cols)
{
    // Accumulate dgamma and dbeta across rows
    if (dgamma || dbeta) {
        for (int64_t r = 0; r < rows; ++r) {
            const float* dyr = dy + r * cols;
            const float* xr = x + r * cols;
            float m = mean[r];
            float rs = rstd[r];
            for (int64_t c = 0; c < cols; ++c) {
                float xhat = (xr[c] - m) * rs;
                if (dgamma) dgamma[c] += dyr[c] * xhat;
                if (dbeta) dbeta[c] += dyr[c];
            }
        }
    }
    if (dx) {
        #pragma omp parallel for if(rows * cols >= OMP_ELEM_THRESH)
        for (int64_t r = 0; r < rows; ++r) {
            const float* dyr = dy + r * cols;
            const float* xr = x + r * cols;
            float* dxr = dx + r * cols;
            float m = mean[r];
            float rs = rstd[r];
            double sum1 = 0.0, sum2 = 0.0;
            for (int64_t c = 0; c < cols; ++c) {
                float g = gamma ? gamma[c] : 1.0f;
                float dxhat = dyr[c] * g;
                float xhat = (xr[c] - m) * rs;
                sum1 += static_cast<double>(dxhat);
                sum2 += static_cast<double>(dxhat * xhat);
            }
            double inv_cols = 1.0 / static_cast<double>(cols);
            for (int64_t c = 0; c < cols; ++c) {
                float g = gamma ? gamma[c] : 1.0f;
                float dxhat = dyr[c] * g;
                float xhat = (xr[c] - m) * rs;
                dxr[c] += static_cast<float>(rs * (dxhat - (sum1 + xhat * sum2) * inv_cols));
            }
        }
    }
}

AGINN_API void agi_nn_rmsnorm_fwd(
    const float* __restrict x, const float* __restrict gamma,
    float* __restrict y, float* __restrict rstd_out,
    int64_t rows, int64_t cols, float eps)
{
    #pragma omp parallel for if(rows * cols >= OMP_ELEM_THRESH)
    for (int64_t r = 0; r < rows; ++r) {
        const float* xr = x + r * cols;
        float* yr = y + r * cols;
        double ssq = 0.0;
        for (int64_t c = 0; c < cols; ++c) ssq += static_cast<double>(xr[c]) * static_cast<double>(xr[c]);
        float rstd = static_cast<float>(1.0 / std::sqrt(ssq / static_cast<double>(cols) + static_cast<double>(eps)));
        if (rstd_out) rstd_out[r] = rstd;
        for (int64_t c = 0; c < cols; ++c) {
            float g = gamma ? gamma[c] : 1.0f;
            yr[c] = xr[c] * rstd * g;
        }
    }
}

AGINN_API void agi_nn_rmsnorm_bwd(
    const float* __restrict dy, const float* __restrict x,
    const float* __restrict gamma, const float* __restrict rstd,
    float* __restrict dx, float* __restrict dgamma,
    int64_t rows, int64_t cols)
{
    if (dgamma) {
        for (int64_t r = 0; r < rows; ++r) {
            const float* dyr = dy + r * cols;
            const float* xr = x + r * cols;
            float rs = rstd[r];
            for (int64_t c = 0; c < cols; ++c) {
                dgamma[c] += dyr[c] * xr[c] * rs;
            }
        }
    }
    if (dx) {
        #pragma omp parallel for if(rows * cols >= OMP_ELEM_THRESH)
        for (int64_t r = 0; r < rows; ++r) {
            const float* dyr = dy + r * cols;
            const float* xr = x + r * cols;
            float* dxr = dx + r * cols;
            float rs = rstd[r];
            double dot = 0.0;
            for (int64_t c = 0; c < cols; ++c) {
                float g = gamma ? gamma[c] : 1.0f;
                dot += static_cast<double>(dyr[c] * g * xr[c]);
            }
            double coeff = dot * static_cast<double>(rs * rs) / static_cast<double>(cols);
            for (int64_t c = 0; c < cols; ++c) {
                float g = gamma ? gamma[c] : 1.0f;
                dxr[c] += static_cast<float>(rs * (dyr[c] * g - xr[c] * coeff));
            }
        }
    }
}

// ============================================================================
// 7. Softmax, CrossEntropy (Fused Forward + Backward), MSE
// ============================================================================

AGINN_API void agi_nn_softmax_fwd(const float* __restrict x, float* __restrict out, int64_t rows, int64_t cols) {
    #pragma omp parallel for if(rows * cols >= OMP_ELEM_THRESH)
    for (int64_t r = 0; r < rows; ++r) {
        const float* xr = x + r * cols;
        float* orow = out + r * cols;
        float mx = xr[0];
        for (int64_t c = 1; c < cols; ++c) if (xr[c] > mx) mx = xr[c];
        double sum = 0.0;
        for (int64_t c = 0; c < cols; ++c) {
            float e = std::exp(xr[c] - mx);
            orow[c] = e;
            sum += static_cast<double>(e);
        }
        float inv = static_cast<float>(1.0 / sum);
        #pragma omp simd
        for (int64_t c = 0; c < cols; ++c) orow[c] *= inv;
    }
}

// Fused CrossEntropy: computes mean loss AND optionally writes dLogits directly.
AGINN_API float agi_nn_cross_entropy_fwd_bwd(
    const float* __restrict logits, const int64_t* __restrict targets,
    float* __restrict dlogits_out, int64_t N, int64_t C)
{
    if (N <= 0 || C <= 0) return 0.0f;
    double total_loss = 0.0;
    float inv_n = 1.0f / static_cast<float>(N);

    #pragma omp parallel for reduction(+:total_loss) if(N * C >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < N; ++i) {
        const float* row = logits + i * C;
        int64_t tgt = targets[i];
        float mx = row[0];
        for (int64_t c = 1; c < C; ++c) if (row[c] > mx) mx = row[c];
        double sum_exp = 0.0;
        for (int64_t c = 0; c < C; ++c) sum_exp += std::exp(static_cast<double>(row[c] - mx));
        double log_sum_exp = static_cast<double>(mx) + std::log(sum_exp);
        total_loss += (log_sum_exp - static_cast<double>(row[tgt]));
        if (dlogits_out) {
            float* drow = dlogits_out + i * C;
            double inv_sum = 1.0 / sum_exp;
            for (int64_t c = 0; c < C; ++c) {
                float prob = static_cast<float>(std::exp(static_cast<double>(row[c] - mx)) * inv_sum);
                drow[c] = (prob - (c == tgt ? 1.0f : 0.0f)) * inv_n;
            }
        }
    }
    return static_cast<float>(total_loss / static_cast<double>(N));
}

AGINN_API float agi_nn_mse_fwd_bwd(
    const float* __restrict pred, const float* __restrict target,
    float* __restrict dpred_out, int64_t n)
{
    if (n <= 0) return 0.0f;
    double sum_sq = 0.0;
    float scale = 2.0f / static_cast<float>(n);
    #pragma omp parallel for simd reduction(+:sum_sq) if(n >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < n; ++i) {
        float diff = pred[i] - target[i];
        sum_sq += static_cast<double>(diff) * static_cast<double>(diff);
        if (dpred_out) dpred_out[i] = diff * scale;
    }
    return static_cast<float>(sum_sq / static_cast<double>(n));
}

// ============================================================================
// 8. Embedding Lookup Forward & Backward
// ============================================================================

AGINN_API void agi_nn_embedding_fwd(
    const float* __restrict weight, const int64_t* __restrict indices,
    float* __restrict out, int64_t N, int64_t D)
{
    #pragma omp parallel for if(N * D >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < N; ++i) {
        int64_t idx = indices[i];
        std::memcpy(out + i * D, weight + idx * D, static_cast<size_t>(D) * sizeof(float));
    }
}

AGINN_API void agi_nn_embedding_bwd(
    const float* __restrict dout, const int64_t* __restrict indices,
    float* __restrict dweight, int64_t N, int64_t D)
{
    for (int64_t i = 0; i < N; ++i) {
        int64_t idx = indices[i];
        float* dw = dweight + idx * D;
        const float* dy = dout + i * D;
        #pragma omp simd
        for (int64_t d = 0; d < D; ++d) dw[d] += dy[d];
    }
}

// ============================================================================
// 9. Fused Scaled Dot-Product Attention (SDPA) Forward & Backward
//    Q, K, V, Out: [BH, T, D] (contiguous)
// ============================================================================

AGINN_API void agi_nn_sdpa_fwd(
    const float* __restrict Q, const float* __restrict K, const float* __restrict V,
    float* __restrict Out, float* __restrict P_out,
    int64_t BH, int64_t T, int64_t D, int32_t is_causal)
{
    float scale = 1.0f / std::sqrt(static_cast<float>(D));
    #pragma omp parallel for if(BH * T >= 64)
    for (int64_t bh = 0; bh < BH; ++bh) {
        const float* q_bh = Q + bh * T * D;
        const float* k_bh = K + bh * T * D;
        const float* v_bh = V + bh * T * D;
        float* o_bh = Out + bh * T * D;
        float* p_bh = P_out + bh * T * T;

        for (int64_t i = 0; i < T; ++i) {
            const float* qi = q_bh + i * D;
            float* pi = p_bh + i * T;
            int64_t j_end = is_causal ? (i + 1) : T;
            float mx = -std::numeric_limits<float>::infinity();
            for (int64_t j = 0; j < j_end; ++j) {
                const float* kj = k_bh + j * D;
                float dot = 0.0f;
                #pragma omp simd reduction(+:dot)
                for (int64_t d = 0; d < D; ++d) dot += qi[d] * kj[d];
                float s = dot * scale;
                pi[j] = s;
                if (s > mx) mx = s;
            }
            double sum = 0.0;
            for (int64_t j = 0; j < j_end; ++j) {
                float e = std::exp(pi[j] - mx);
                pi[j] = e;
                sum += static_cast<double>(e);
            }
            float inv = static_cast<float>(1.0 / sum);
            for (int64_t j = 0; j < j_end; ++j) pi[j] *= inv;
            for (int64_t j = j_end; j < T; ++j) pi[j] = 0.0f;

            float* oi = o_bh + i * D;
            std::memset(oi, 0, static_cast<size_t>(D) * sizeof(float));
            for (int64_t j = 0; j < j_end; ++j) {
                float pij = pi[j];
                const float* vj = v_bh + j * D;
                #pragma omp simd
                for (int64_t d = 0; d < D; ++d) oi[d] += pij * vj[d];
            }
        }
    }
}

AGINN_API void agi_nn_sdpa_bwd(
    const float* __restrict dOut, const float* __restrict Q, const float* __restrict K,
    const float* __restrict V, const float* __restrict P,
    float* __restrict dQ, float* __restrict dK, float* __restrict dV,
    int64_t BH, int64_t T, int64_t D, int32_t is_causal)
{
    float scale = 1.0f / std::sqrt(static_cast<float>(D));
    #pragma omp parallel for if(BH >= 2)
    for (int64_t bh = 0; bh < BH; ++bh) {
        const float* do_bh = dOut + bh * T * D;
        const float* q_bh = Q + bh * T * D;
        const float* k_bh = K + bh * T * D;
        const float* v_bh = V + bh * T * D;
        const float* p_bh = P + bh * T * T;
        float* dq_bh = dQ ? (dQ + bh * T * D) : nullptr;
        float* dk_bh = dK ? (dK + bh * T * D) : nullptr;
        float* dv_bh = dV ? (dV + bh * T * D) : nullptr;

        std::vector<float> dp(static_cast<size_t>(T));
        std::vector<float> ds(static_cast<size_t>(T));

        for (int64_t i = 0; i < T; ++i) {
            const float* doi = do_bh + i * D;
            const float* qi = q_bh + i * D;
            const float* pi = p_bh + i * T;
            int64_t j_end = is_causal ? (i + 1) : T;

            // dV += P^T @ dOut, and compute dP[i, j] = dot(dOut[i], V[j])
            double sum_p_dp = 0.0;
            for (int64_t j = 0; j < j_end; ++j) {
                const float* vj = v_bh + j * D;
                float pij = pi[j];
                if (dv_bh) {
                    float* dvj = dv_bh + j * D;
                    #pragma omp simd
                    for (int64_t d = 0; d < D; ++d) dvj[d] += pij * doi[d];
                }
                float dot = 0.0f;
                #pragma omp simd reduction(+:dot)
                for (int64_t d = 0; d < D; ++d) dot += doi[d] * vj[d];
                dp[j] = dot;
                sum_p_dp += static_cast<double>(pij * dot);
            }
            // dS[i, j] = P[i, j] * (dP[i, j] - sum_p_dp) * scale
            for (int64_t j = 0; j < j_end; ++j) {
                ds[j] = pi[j] * (dp[j] - static_cast<float>(sum_p_dp)) * scale;
            }
            if (dq_bh) {
                float* dqi = dq_bh + i * D;
                for (int64_t j = 0; j < j_end; ++j) {
                    float dsij = ds[j];
                    const float* kj = k_bh + j * D;
                    #pragma omp simd
                    for (int64_t d = 0; d < D; ++d) dqi[d] += dsij * kj[d];
                }
            }
            if (dk_bh) {
                for (int64_t j = 0; j < j_end; ++j) {
                    float dsij = ds[j];
                    float* dkj = dk_bh + j * D;
                    #pragma omp simd
                    for (int64_t d = 0; d < D; ++d) dkj[d] += dsij * qi[d];
                }
            }
        }
    }
}

// ============================================================================
// 10. Fused Optimizers (SGD + Momentum, AdamW)
// ============================================================================

AGINN_API void agi_nn_sgd_step(
    float* __restrict param, const float* __restrict grad, float* __restrict vel,
    int64_t n, float lr, float momentum, float weight_decay)
{
    if (momentum == 0.0f) {
        #pragma omp parallel for simd if(n >= OMP_ELEM_THRESH)
        for (int64_t i = 0; i < n; ++i) {
            float g = grad[i] + weight_decay * param[i];
            param[i] -= lr * g;
        }
    } else {
        #pragma omp parallel for simd if(n >= OMP_ELEM_THRESH)
        for (int64_t i = 0; i < n; ++i) {
            float g = grad[i] + weight_decay * param[i];
            float v = momentum * vel[i] + g;
            vel[i] = v;
            param[i] -= lr * v;
        }
    }
}

AGINN_API void agi_nn_adamw_step(
    float* __restrict param, const float* __restrict grad,
    float* __restrict m, float* __restrict v,
    int64_t n, float lr, float beta1, float beta2, float eps, float weight_decay, int64_t step)
{
    float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step));
    float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step));
    float step_size = lr / bc1;
    float inv_sqrt_bc2 = 1.0f / std::sqrt(bc2);
    float decay_factor = 1.0f - lr * weight_decay;
    float one_m_b1 = 1.0f - beta1;
    float one_m_b2 = 1.0f - beta2;

    #pragma omp parallel for simd if(n >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < n; ++i) {
        float g = grad[i];
        float mi = beta1 * m[i] + one_m_b1 * g;
        float vi = beta2 * v[i] + one_m_b2 * g * g;
        m[i] = mi;
        v[i] = vi;
        float p = param[i] * decay_factor;
        param[i] = p - step_size * mi / (std::sqrt(vi) * inv_sqrt_bc2 + eps);
    }
}

}  // extern "C"
