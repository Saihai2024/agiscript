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
#include <mutex>
#include <unordered_map>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_WIN32)
#include <malloc.h>
#define AGINN_API __declspec(dllexport)
#else
#define AGINN_API __attribute__((visibility("default")))
#endif

static constexpr int64_t OMP_ELEM_THRESH = 32768;

extern "C" {

// ============================================================================
// 1. Memory Management (64-byte aligned pool for AVX-512, zero-syscall reuse)
// ============================================================================

namespace {
struct AlignedPool {
    std::mutex mu;
    std::unordered_map<size_t, std::vector<void*>> buckets;
    std::unordered_map<void*, size_t> sizes;
    static constexpr size_t MAX_BUCKET_ITEMS = 64;
    static constexpr size_t MAX_POOL_BYTES = 16u * 1024u * 1024u;

    void* alloc(size_t aligned_bytes) {
        if (aligned_bytes <= MAX_POOL_BYTES) {
            std::lock_guard<std::mutex> lk(mu);
            auto it = buckets.find(aligned_bytes);
            if (it != buckets.end() && !it->second.empty()) {
                void* p = it->second.back();
                it->second.pop_back();
                return p;
            }
        }
#if defined(_WIN32)
        void* p = _aligned_malloc(aligned_bytes, 64);
#else
        void* p = std::aligned_alloc(64, aligned_bytes);
#endif
        if (p && aligned_bytes <= MAX_POOL_BYTES) {
            std::lock_guard<std::mutex> lk(mu);
            sizes[p] = aligned_bytes;
        }
        return p;
    }

    void dealloc(void* p) {
        if (!p) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            auto it = sizes.find(p);
            if (it != sizes.end()) {
                auto& vec = buckets[it->second];
                if (vec.size() < MAX_BUCKET_ITEMS) {
                    vec.push_back(p);
                    return;
                }
                sizes.erase(it);
            }
        }
#if defined(_WIN32)
        _aligned_free(p);
#else
        std::free(p);
#endif
    }
};

AlignedPool& get_pool() {
    static AlignedPool pool;
    return pool;
}
}  // namespace

AGINN_API void* agi_nn_alloc(int64_t n_floats) {
    if (n_floats < 0) return nullptr;
    int64_t alloc_n = (n_floats == 0) ? 1 : n_floats;
    constexpr uint64_t MAX_FLOATS = (static_cast<uint64_t>(PTRDIFF_MAX) - 63u) / sizeof(float);
    if (static_cast<uint64_t>(alloc_n) > MAX_FLOATS) return nullptr;
    size_t bytes = static_cast<size_t>(alloc_n) * sizeof(float);
    size_t aligned = (bytes + 63u) & ~static_cast<size_t>(63u);
    void* ptr = get_pool().alloc(aligned);
    if (ptr) std::memset(ptr, 0, bytes);
    return ptr;
}

AGINN_API void agi_nn_free(void* ptr) {
    get_pool().dealloc(ptr);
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
                for (; i + 7 < imax; i += 8) {
                    float* c0 = C + (i + 0) * N;
                    float* c1 = C + (i + 1) * N;
                    float* c2 = C + (i + 2) * N;
                    float* c3 = C + (i + 3) * N;
                    float* c4 = C + (i + 4) * N;
                    float* c5 = C + (i + 5) * N;
                    float* c6 = C + (i + 6) * N;
                    float* c7 = C + (i + 7) * N;
                    int64_t j = j0;
                    for (; j + 31 < jmax; j += 32) {
                        __m512 v00 = _mm512_loadu_ps(c0 + j), v01 = _mm512_loadu_ps(c0 + j + 16);
                        __m512 v10 = _mm512_loadu_ps(c1 + j), v11 = _mm512_loadu_ps(c1 + j + 16);
                        __m512 v20 = _mm512_loadu_ps(c2 + j), v21 = _mm512_loadu_ps(c2 + j + 16);
                        __m512 v30 = _mm512_loadu_ps(c3 + j), v31 = _mm512_loadu_ps(c3 + j + 16);
                        __m512 v40 = _mm512_loadu_ps(c4 + j), v41 = _mm512_loadu_ps(c4 + j + 16);
                        __m512 v50 = _mm512_loadu_ps(c5 + j), v51 = _mm512_loadu_ps(c5 + j + 16);
                        __m512 v60 = _mm512_loadu_ps(c6 + j), v61 = _mm512_loadu_ps(c6 + j + 16);
                        __m512 v70 = _mm512_loadu_ps(c7 + j), v71 = _mm512_loadu_ps(c7 + j + 16);
                        for (int64_t k = k0; k < kmax; ++k) {
                            __m512 b0 = _mm512_loadu_ps(B + k * N + j);
                            __m512 b1 = _mm512_loadu_ps(B + k * N + j + 16);
                            __m512 a;
                            a = _mm512_set1_ps(alpha * A[(i + 0) * K + k]); v00 = _mm512_fmadd_ps(a, b0, v00); v01 = _mm512_fmadd_ps(a, b1, v01);
                            a = _mm512_set1_ps(alpha * A[(i + 1) * K + k]); v10 = _mm512_fmadd_ps(a, b0, v10); v11 = _mm512_fmadd_ps(a, b1, v11);
                            a = _mm512_set1_ps(alpha * A[(i + 2) * K + k]); v20 = _mm512_fmadd_ps(a, b0, v20); v21 = _mm512_fmadd_ps(a, b1, v21);
                            a = _mm512_set1_ps(alpha * A[(i + 3) * K + k]); v30 = _mm512_fmadd_ps(a, b0, v30); v31 = _mm512_fmadd_ps(a, b1, v31);
                            a = _mm512_set1_ps(alpha * A[(i + 4) * K + k]); v40 = _mm512_fmadd_ps(a, b0, v40); v41 = _mm512_fmadd_ps(a, b1, v41);
                            a = _mm512_set1_ps(alpha * A[(i + 5) * K + k]); v50 = _mm512_fmadd_ps(a, b0, v50); v51 = _mm512_fmadd_ps(a, b1, v51);
                            a = _mm512_set1_ps(alpha * A[(i + 6) * K + k]); v60 = _mm512_fmadd_ps(a, b0, v60); v61 = _mm512_fmadd_ps(a, b1, v61);
                            a = _mm512_set1_ps(alpha * A[(i + 7) * K + k]); v70 = _mm512_fmadd_ps(a, b0, v70); v71 = _mm512_fmadd_ps(a, b1, v71);
                        }
                        _mm512_storeu_ps(c0 + j, v00); _mm512_storeu_ps(c0 + j + 16, v01);
                        _mm512_storeu_ps(c1 + j, v10); _mm512_storeu_ps(c1 + j + 16, v11);
                        _mm512_storeu_ps(c2 + j, v20); _mm512_storeu_ps(c2 + j + 16, v21);
                        _mm512_storeu_ps(c3 + j, v30); _mm512_storeu_ps(c3 + j + 16, v31);
                        _mm512_storeu_ps(c4 + j, v40); _mm512_storeu_ps(c4 + j + 16, v41);
                        _mm512_storeu_ps(c5 + j, v50); _mm512_storeu_ps(c5 + j + 16, v51);
                        _mm512_storeu_ps(c6 + j, v60); _mm512_storeu_ps(c6 + j + 16, v61);
                        _mm512_storeu_ps(c7 + j, v70); _mm512_storeu_ps(c7 + j + 16, v71);
                    }
                    for (; j + 15 < jmax; j += 16) {
                        __m512 v0 = _mm512_loadu_ps(c0 + j), v1 = _mm512_loadu_ps(c1 + j);
                        __m512 v2 = _mm512_loadu_ps(c2 + j), v3 = _mm512_loadu_ps(c3 + j);
                        __m512 v4 = _mm512_loadu_ps(c4 + j), v5 = _mm512_loadu_ps(c5 + j);
                        __m512 v6 = _mm512_loadu_ps(c6 + j), v7 = _mm512_loadu_ps(c7 + j);
                        for (int64_t k = k0; k < kmax; ++k) {
                            __m512 vb = _mm512_loadu_ps(B + k * N + j);
                            v0 = _mm512_fmadd_ps(_mm512_set1_ps(alpha * A[(i + 0) * K + k]), vb, v0);
                            v1 = _mm512_fmadd_ps(_mm512_set1_ps(alpha * A[(i + 1) * K + k]), vb, v1);
                            v2 = _mm512_fmadd_ps(_mm512_set1_ps(alpha * A[(i + 2) * K + k]), vb, v2);
                            v3 = _mm512_fmadd_ps(_mm512_set1_ps(alpha * A[(i + 3) * K + k]), vb, v3);
                            v4 = _mm512_fmadd_ps(_mm512_set1_ps(alpha * A[(i + 4) * K + k]), vb, v4);
                            v5 = _mm512_fmadd_ps(_mm512_set1_ps(alpha * A[(i + 5) * K + k]), vb, v5);
                            v6 = _mm512_fmadd_ps(_mm512_set1_ps(alpha * A[(i + 6) * K + k]), vb, v6);
                            v7 = _mm512_fmadd_ps(_mm512_set1_ps(alpha * A[(i + 7) * K + k]), vb, v7);
                        }
                        _mm512_storeu_ps(c0 + j, v0); _mm512_storeu_ps(c1 + j, v1);
                        _mm512_storeu_ps(c2 + j, v2); _mm512_storeu_ps(c3 + j, v3);
                        _mm512_storeu_ps(c4 + j, v4); _mm512_storeu_ps(c5 + j, v5);
                        _mm512_storeu_ps(c6 + j, v6); _mm512_storeu_ps(c7 + j, v7);
                    }
                    for (; j < jmax; ++j) {
                        for (int r = 0; r < 8; ++r) {
                            float s = C[(i + r) * N + j];
                            for (int64_t k = k0; k < kmax; ++k) s += alpha * A[(i + r) * K + k] * B[k * N + j];
                            C[(i + r) * N + j] = s;
                        }
                    }
                }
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
    // AVX-512 4x4 register-blocked + L1/L2 cache-tiled SGEMM_NT
    constexpr int64_t BM = 64;
    constexpr int64_t BN = 64;
    const bool use_omp = (M * N * K >= 65536);

    #pragma omp parallel for collapse(2) schedule(static) if(use_omp)
    for (int64_t i0 = 0; i0 < M; i0 += BM) {
        for (int64_t j0 = 0; j0 < N; j0 += BN) {
            int64_t imax = std::min(i0 + BM, M);
            int64_t jmax = std::min(j0 + BN, N);
            int64_t i = i0;
#if defined(__AVX512F__)
            for (; i + 3 < imax; i += 4) {
                const float* a0 = A + (i + 0) * K;
                const float* a1 = A + (i + 1) * K;
                const float* a2 = A + (i + 2) * K;
                const float* a3 = A + (i + 3) * K;
                int64_t j = j0;
                for (; j + 3 < jmax; j += 4) {
                    const float* b0 = B + (j + 0) * K;
                    const float* b1 = B + (j + 1) * K;
                    const float* b2 = B + (j + 2) * K;
                    const float* b3 = B + (j + 3) * K;
                    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
                    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
                    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps(), c23 = _mm512_setzero_ps();
                    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps(), c33 = _mm512_setzero_ps();
                    int64_t k = 0;
                    for (; k + 15 < K; k += 16) {
                        __m512 va0 = _mm512_loadu_ps(a0 + k);
                        __m512 va1 = _mm512_loadu_ps(a1 + k);
                        __m512 va2 = _mm512_loadu_ps(a2 + k);
                        __m512 va3 = _mm512_loadu_ps(a3 + k);
                        __m512 vb0 = _mm512_loadu_ps(b0 + k);
                        __m512 vb1 = _mm512_loadu_ps(b1 + k);
                        __m512 vb2 = _mm512_loadu_ps(b2 + k);
                        __m512 vb3 = _mm512_loadu_ps(b3 + k);
                        c00 = _mm512_fmadd_ps(va0, vb0, c00); c01 = _mm512_fmadd_ps(va0, vb1, c01);
                        c02 = _mm512_fmadd_ps(va0, vb2, c02); c03 = _mm512_fmadd_ps(va0, vb3, c03);
                        c10 = _mm512_fmadd_ps(va1, vb0, c10); c11 = _mm512_fmadd_ps(va1, vb1, c11);
                        c12 = _mm512_fmadd_ps(va1, vb2, c12); c13 = _mm512_fmadd_ps(va1, vb3, c13);
                        c20 = _mm512_fmadd_ps(va2, vb0, c20); c21 = _mm512_fmadd_ps(va2, vb1, c21);
                        c22 = _mm512_fmadd_ps(va2, vb2, c22); c23 = _mm512_fmadd_ps(va2, vb3, c23);
                        c30 = _mm512_fmadd_ps(va3, vb0, c30); c31 = _mm512_fmadd_ps(va3, vb1, c31);
                        c32 = _mm512_fmadd_ps(va3, vb2, c32); c33 = _mm512_fmadd_ps(va3, vb3, c33);
                    }
                    float s[4][4] = {
                        {_mm512_reduce_add_ps(c00), _mm512_reduce_add_ps(c01), _mm512_reduce_add_ps(c02), _mm512_reduce_add_ps(c03)},
                        {_mm512_reduce_add_ps(c10), _mm512_reduce_add_ps(c11), _mm512_reduce_add_ps(c12), _mm512_reduce_add_ps(c13)},
                        {_mm512_reduce_add_ps(c20), _mm512_reduce_add_ps(c21), _mm512_reduce_add_ps(c22), _mm512_reduce_add_ps(c23)},
                        {_mm512_reduce_add_ps(c30), _mm512_reduce_add_ps(c31), _mm512_reduce_add_ps(c32), _mm512_reduce_add_ps(c33)}
                    };
                    for (; k < K; ++k) {
                        float fa0 = a0[k], fa1 = a1[k], fa2 = a2[k], fa3 = a3[k];
                        float fb0 = b0[k], fb1 = b1[k], fb2 = b2[k], fb3 = b3[k];
                        s[0][0] += fa0 * fb0; s[0][1] += fa0 * fb1; s[0][2] += fa0 * fb2; s[0][3] += fa0 * fb3;
                        s[1][0] += fa1 * fb0; s[1][1] += fa1 * fb1; s[1][2] += fa1 * fb2; s[1][3] += fa1 * fb3;
                        s[2][0] += fa2 * fb0; s[2][1] += fa2 * fb1; s[2][2] += fa2 * fb2; s[2][3] += fa2 * fb3;
                        s[3][0] += fa3 * fb0; s[3][1] += fa3 * fb1; s[3][2] += fa3 * fb2; s[3][3] += fa3 * fb3;
                    }
                    for (int r = 0; r < 4; ++r) {
                        float* crow = C + (i + r) * N + j;
                        if (beta == 0.0f) {
                            crow[0] = alpha * s[r][0]; crow[1] = alpha * s[r][1];
                            crow[2] = alpha * s[r][2]; crow[3] = alpha * s[r][3];
                        } else {
                            crow[0] = beta * crow[0] + alpha * s[r][0]; crow[1] = beta * crow[1] + alpha * s[r][1];
                            crow[2] = beta * crow[2] + alpha * s[r][2]; crow[3] = beta * crow[3] + alpha * s[r][3];
                        }
                    }
                }
                for (; j < jmax; ++j) {
                    const float* bj = B + j * K;
                    for (int r = 0; r < 4; ++r) {
                        const float* ar = A + (i + r) * K;
                        __m512 acc = _mm512_setzero_ps();
                        int64_t k = 0;
                        for (; k + 15 < K; k += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(ar + k), _mm512_loadu_ps(bj + k), acc);
                        float sum = _mm512_reduce_add_ps(acc);
                        for (; k < K; ++k) sum += ar[k] * bj[k];
                        float& dst = C[(i + r) * N + j];
                        dst = (beta == 0.0f) ? (alpha * sum) : (beta * dst + alpha * sum);
                    }
                }
            }
#endif
            for (; i < imax; ++i) {
                const float* ai = A + i * K;
                for (int64_t j = j0; j < jmax; ++j) {
                    const float* bj = B + j * K;
                    float sum = 0.0f;
                    #pragma omp simd reduction(+:sum)
                    for (int64_t k = 0; k < K; ++k) sum += ai[k] * bj[k];
                    float& dst = C[i * N + j];
                    dst = (beta == 0.0f) ? (alpha * sum) : (beta * dst + alpha * sum);
                }
            }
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
#if defined(__AVX512F__)
                int64_t i = i0;
                for (; i + 7 < imax; i += 8) {
                    float* c0 = C + (i + 0) * N;
                    float* c1 = C + (i + 1) * N;
                    float* c2 = C + (i + 2) * N;
                    float* c3 = C + (i + 3) * N;
                    float* c4 = C + (i + 4) * N;
                    float* c5 = C + (i + 5) * N;
                    float* c6 = C + (i + 6) * N;
                    float* c7 = C + (i + 7) * N;
                    int64_t j = j0;
                    for (; j + 31 < jmax; j += 32) {
                        __m512 v00 = _mm512_loadu_ps(c0 + j), v01 = _mm512_loadu_ps(c0 + j + 16);
                        __m512 v10 = _mm512_loadu_ps(c1 + j), v11 = _mm512_loadu_ps(c1 + j + 16);
                        __m512 v20 = _mm512_loadu_ps(c2 + j), v21 = _mm512_loadu_ps(c2 + j + 16);
                        __m512 v30 = _mm512_loadu_ps(c3 + j), v31 = _mm512_loadu_ps(c3 + j + 16);
                        __m512 v40 = _mm512_loadu_ps(c4 + j), v41 = _mm512_loadu_ps(c4 + j + 16);
                        __m512 v50 = _mm512_loadu_ps(c5 + j), v51 = _mm512_loadu_ps(c5 + j + 16);
                        __m512 v60 = _mm512_loadu_ps(c6 + j), v61 = _mm512_loadu_ps(c6 + j + 16);
                        __m512 v70 = _mm512_loadu_ps(c7 + j), v71 = _mm512_loadu_ps(c7 + j + 16);
                        for (int64_t k = k0; k < kmax; ++k) {
                            const float* ak = A + k * M + i;
                            __m512 b0 = _mm512_loadu_ps(B + k * N + j);
                            __m512 b1 = _mm512_loadu_ps(B + k * N + j + 16);
                            __m512 a;
                            a = _mm512_set1_ps(alpha * ak[0]); v00 = _mm512_fmadd_ps(a, b0, v00); v01 = _mm512_fmadd_ps(a, b1, v01);
                            a = _mm512_set1_ps(alpha * ak[1]); v10 = _mm512_fmadd_ps(a, b0, v10); v11 = _mm512_fmadd_ps(a, b1, v11);
                            a = _mm512_set1_ps(alpha * ak[2]); v20 = _mm512_fmadd_ps(a, b0, v20); v21 = _mm512_fmadd_ps(a, b1, v21);
                            a = _mm512_set1_ps(alpha * ak[3]); v30 = _mm512_fmadd_ps(a, b0, v30); v31 = _mm512_fmadd_ps(a, b1, v31);
                            a = _mm512_set1_ps(alpha * ak[4]); v40 = _mm512_fmadd_ps(a, b0, v40); v41 = _mm512_fmadd_ps(a, b1, v41);
                            a = _mm512_set1_ps(alpha * ak[5]); v50 = _mm512_fmadd_ps(a, b0, v50); v51 = _mm512_fmadd_ps(a, b1, v51);
                            a = _mm512_set1_ps(alpha * ak[6]); v60 = _mm512_fmadd_ps(a, b0, v60); v61 = _mm512_fmadd_ps(a, b1, v61);
                            a = _mm512_set1_ps(alpha * ak[7]); v70 = _mm512_fmadd_ps(a, b0, v70); v71 = _mm512_fmadd_ps(a, b1, v71);
                        }
                        _mm512_storeu_ps(c0 + j, v00); _mm512_storeu_ps(c0 + j + 16, v01);
                        _mm512_storeu_ps(c1 + j, v10); _mm512_storeu_ps(c1 + j + 16, v11);
                        _mm512_storeu_ps(c2 + j, v20); _mm512_storeu_ps(c2 + j + 16, v21);
                        _mm512_storeu_ps(c3 + j, v30); _mm512_storeu_ps(c3 + j + 16, v31);
                        _mm512_storeu_ps(c4 + j, v40); _mm512_storeu_ps(c4 + j + 16, v41);
                        _mm512_storeu_ps(c5 + j, v50); _mm512_storeu_ps(c5 + j + 16, v51);
                        _mm512_storeu_ps(c6 + j, v60); _mm512_storeu_ps(c6 + j + 16, v61);
                        _mm512_storeu_ps(c7 + j, v70); _mm512_storeu_ps(c7 + j + 16, v71);
                    }
                    for (; j + 15 < jmax; j += 16) {
                        __m512 v0 = _mm512_loadu_ps(c0 + j), v1 = _mm512_loadu_ps(c1 + j);
                        __m512 v2 = _mm512_loadu_ps(c2 + j), v3 = _mm512_loadu_ps(c3 + j);
                        __m512 v4 = _mm512_loadu_ps(c4 + j), v5 = _mm512_loadu_ps(c5 + j);
                        __m512 v6 = _mm512_loadu_ps(c6 + j), v7 = _mm512_loadu_ps(c7 + j);
                        for (int64_t k = k0; k < kmax; ++k) {
                            const float* ak = A + k * M + i;
                            __m512 vb = _mm512_loadu_ps(B + k * N + j);
                            v0 = _mm512_fmadd_ps(_mm512_set1_ps(alpha * ak[0]), vb, v0);
                            v1 = _mm512_fmadd_ps(_mm512_set1_ps(alpha * ak[1]), vb, v1);
                            v2 = _mm512_fmadd_ps(_mm512_set1_ps(alpha * ak[2]), vb, v2);
                            v3 = _mm512_fmadd_ps(_mm512_set1_ps(alpha * ak[3]), vb, v3);
                            v4 = _mm512_fmadd_ps(_mm512_set1_ps(alpha * ak[4]), vb, v4);
                            v5 = _mm512_fmadd_ps(_mm512_set1_ps(alpha * ak[5]), vb, v5);
                            v6 = _mm512_fmadd_ps(_mm512_set1_ps(alpha * ak[6]), vb, v6);
                            v7 = _mm512_fmadd_ps(_mm512_set1_ps(alpha * ak[7]), vb, v7);
                        }
                        _mm512_storeu_ps(c0 + j, v0); _mm512_storeu_ps(c1 + j, v1);
                        _mm512_storeu_ps(c2 + j, v2); _mm512_storeu_ps(c3 + j, v3);
                        _mm512_storeu_ps(c4 + j, v4); _mm512_storeu_ps(c5 + j, v5);
                        _mm512_storeu_ps(c6 + j, v6); _mm512_storeu_ps(c7 + j, v7);
                    }
                    for (; j < jmax; ++j) {
                        for (int r = 0; r < 8; ++r) {
                            float s = C[(i + r) * N + j];
                            for (int64_t k = k0; k < kmax; ++k) s += alpha * A[k * M + i + r] * B[k * N + j];
                            C[(i + r) * N + j] = s;
                        }
                    }
                }
                for (; i < imax; ++i) {
                    float* ci = C + i * N;
                    for (int64_t k = k0; k < kmax; ++k) {
                        float aki = alpha * A[k * M + i];
                        const float* bk = B + k * N;
                        #pragma omp simd
                        for (int64_t j = j0; j < jmax; ++j) ci[j] += aki * bk[j];
                    }
                }
#else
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
#endif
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

// ============================================================================
// 11. Graph Quantum Light-Cone Sparse Attention (O(T * (window + T/stride) * D))
//     Inspired by AGI Script 5.0 Graph Quantum local light-cone contraction
// ============================================================================

AGINN_API void agi_nn_gq_sdpa_fwd(
    const float* __restrict Q, const float* __restrict K, const float* __restrict V,
    float* __restrict Out, float* __restrict P_out,
    int64_t BH, int64_t T, int64_t D, int32_t window, int32_t global_stride, int32_t is_causal)
{
    float scale = 1.0f / std::sqrt(static_cast<float>(D));
    int32_t W = std::max(1, window);
    int32_t GS = std::max(1, global_stride);

    #pragma omp parallel for if(BH * T >= 32)
    for (int64_t bh = 0; bh < BH; ++bh) {
        const float* q_bh = Q + bh * T * D;
        const float* k_bh = K + bh * T * D;
        const float* v_bh = V + bh * T * D;
        float* o_bh = Out + bh * T * D;
        float* p_bh = P_out + bh * T * T;
        std::memset(p_bh, 0, static_cast<size_t>(T * T) * sizeof(float));

        std::vector<int64_t> active_j;
        active_j.reserve(static_cast<size_t>(2 * W + T / GS + 4));

        for (int64_t i = 0; i < T; ++i) {
            active_j.clear();
            int64_t j_end = is_causal ? (i + 1) : T;
            int64_t win_lo = std::max<int64_t>(0, i - W + 1);
            int64_t win_hi = is_causal ? (i + 1) : std::min<int64_t>(T, i + W);

            // Global quantum anchor nodes before local light-cone
            for (int64_t j = 0; j < win_lo; j += GS) active_j.push_back(j);
            // Local light-cone window
            for (int64_t j = win_lo; j < win_hi; ++j) active_j.push_back(j);
            // Global anchors after local light-cone (if non-causal)
            if (!is_causal) {
                int64_t start_after = ((win_hi + GS - 1) / GS) * GS;
                for (int64_t j = start_after; j < j_end; j += GS) active_j.push_back(j);
            }

            const float* qi = q_bh + i * D;
            float* pi = p_bh + i * T;
            float mx = -std::numeric_limits<float>::infinity();
            for (int64_t j : active_j) {
                const float* kj = k_bh + j * D;
                float dot = 0.0f;
                #pragma omp simd reduction(+:dot)
                for (int64_t d = 0; d < D; ++d) dot += qi[d] * kj[d];
                float s = dot * scale;
                pi[j] = s;
                if (s > mx) mx = s;
            }
            double sum = 0.0;
            for (int64_t j : active_j) {
                float e = std::exp(pi[j] - mx);
                pi[j] = e;
                sum += static_cast<double>(e);
            }
            float inv = static_cast<float>(1.0 / sum);
            for (int64_t j : active_j) pi[j] *= inv;

            float* oi = o_bh + i * D;
            std::memset(oi, 0, static_cast<size_t>(D) * sizeof(float));
            for (int64_t j : active_j) {
                float pij = pi[j];
                const float* vj = v_bh + j * D;
                #pragma omp simd
                for (int64_t d = 0; d < D; ++d) oi[d] += pij * vj[d];
            }
        }
    }
}

AGINN_API void agi_nn_gq_sdpa_bwd(
    const float* __restrict dOut, const float* __restrict Q, const float* __restrict K,
    const float* __restrict V, const float* __restrict P,
    float* __restrict dQ, float* __restrict dK, float* __restrict dV,
    int64_t BH, int64_t T, int64_t D, int32_t window, int32_t global_stride, int32_t is_causal)
{
    float scale = 1.0f / std::sqrt(static_cast<float>(D));
    int32_t W = std::max(1, window);
    int32_t GS = std::max(1, global_stride);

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

        std::vector<int64_t> active_j;
        std::vector<float> dp_vals;
        active_j.reserve(static_cast<size_t>(2 * W + T / GS + 4));
        dp_vals.reserve(static_cast<size_t>(2 * W + T / GS + 4));

        for (int64_t i = 0; i < T; ++i) {
            active_j.clear();
            dp_vals.clear();
            int64_t j_end = is_causal ? (i + 1) : T;
            int64_t win_lo = std::max<int64_t>(0, i - W + 1);
            int64_t win_hi = is_causal ? (i + 1) : std::min<int64_t>(T, i + W);
            for (int64_t j = 0; j < win_lo; j += GS) active_j.push_back(j);
            for (int64_t j = win_lo; j < win_hi; ++j) active_j.push_back(j);
            if (!is_causal) {
                int64_t start_after = ((win_hi + GS - 1) / GS) * GS;
                for (int64_t j = start_after; j < j_end; j += GS) active_j.push_back(j);
            }

            const float* doi = do_bh + i * D;
            const float* qi = q_bh + i * D;
            const float* pi = p_bh + i * T;
            double sum_p_dp = 0.0;
            for (int64_t j : active_j) {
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
                dp_vals.push_back(dot);
                sum_p_dp += static_cast<double>(pij * dot);
            }
            for (size_t idx = 0; idx < active_j.size(); ++idx) {
                int64_t j = active_j[idx];
                float dsij = pi[j] * (dp_vals[idx] - static_cast<float>(sum_p_dp)) * scale;
                if (dq_bh) {
                    float* dqi = dq_bh + i * D;
                    const float* kj = k_bh + j * D;
                    #pragma omp simd
                    for (int64_t d = 0; d < D; ++d) dqi[d] += dsij * kj[d];
                }
                if (dk_bh) {
                    float* dkj = dk_bh + j * D;
                    #pragma omp simd
                    for (int64_t d = 0; d < D; ++d) dkj[d] += dsij * qi[d];
                }
            }
        }
    }
}

// ============================================================================
// 12. Yin-Yang Dual-Evidence Top-K Sparse DAO Layer (C++23/AVX-512)
//     y_k = sigmoid(dot(x, W_yin[k])), n_k = sigmoid(dot(x, W_yang[k]))
//     score_k = y_k - lambda_yin * n_k
//     Top-K sparse activation: out = x + sum_{k in TopK} score_k * V[k]
// ============================================================================

AGINN_API void agi_nn_yinyang_dao_fwd(
    const float* __restrict X,       // [M x D]
    const float* __restrict W_yin,   // [E x D]
    const float* __restrict W_yang,  // [E x D]
    const float* __restrict V,       // [E x D]
    float* __restrict Out,           // [M x D]
    int32_t* __restrict topk_idx,    // [M x K]
    float* __restrict topk_y,        // [M x K]
    float* __restrict topk_n,        // [M x K]
    int64_t M, int64_t D, int64_t E, int64_t K, float lambda_yin)
{
    int64_t kk = std::min(K, E);
    #pragma omp parallel for if(M >= 8)
    for (int64_t i = 0; i < M; ++i) {
        const float* xi = X + i * D;
        float* oi = Out + i * D;
        std::memcpy(oi, xi, static_cast<size_t>(D) * sizeof(float));

        std::vector<float> y_all(static_cast<size_t>(E));
        std::vector<float> n_all(static_cast<size_t>(E));
        std::vector<float> s_all(static_cast<size_t>(E));
        std::vector<int32_t> order(static_cast<size_t>(E));

        for (int64_t e = 0; e < E; ++e) {
            const float* wy = W_yin + e * D;
            const float* wn = W_yang + e * D;
            float dy = 0.0f, dn = 0.0f;
            #pragma omp simd reduction(+:dy, dn)
            for (int64_t d = 0; d < D; ++d) {
                dy += xi[d] * wy[d];
                dn += xi[d] * wn[d];
            }
            float yv = 1.0f / (1.0f + std::exp(-dy));
            float nv = 1.0f / (1.0f + std::exp(-dn));
            y_all[e] = yv;
            n_all[e] = nv;
            s_all[e] = yv - lambda_yin * nv;
            order[e] = static_cast<int32_t>(e);
        }
        std::partial_sort(order.begin(), order.begin() + kk, order.end(),
            [&](int32_t a, int32_t b) { return std::fabs(s_all[a]) > std::fabs(s_all[b]); });

        for (int64_t t = 0; t < kk; ++t) {
            int32_t e = order[t];
            float sc = s_all[e];
            topk_idx[i * kk + t] = e;
            topk_y[i * kk + t] = y_all[e];
            topk_n[i * kk + t] = n_all[e];
            const float* ve = V + e * D;
            #pragma omp simd
            for (int64_t d = 0; d < D; ++d) oi[d] += sc * ve[d];
        }
    }
}

AGINN_API void agi_nn_yinyang_dao_bwd(
    const float* __restrict dOut,
    const float* __restrict X,
    const float* __restrict W_yin, const float* __restrict W_yang, const float* __restrict V,
    const int32_t* __restrict topk_idx, const float* __restrict topk_y, const float* __restrict topk_n,
    float* __restrict dX, float* __restrict dW_yin, float* __restrict dW_yang, float* __restrict dV,
    int64_t M, int64_t D, int64_t E, int64_t K, float lambda_yin)
{
    int64_t kk = std::min(K, E);
    if (dX) {
        #pragma omp parallel for if(M >= 8)
        for (int64_t i = 0; i < M; ++i) {
            const float* doi = dOut + i * D;
            float* dxi = dX + i * D;
            #pragma omp simd
            for (int64_t d = 0; d < D; ++d) dxi[d] += doi[d];
            for (int64_t t = 0; t < kk; ++t) {
                int32_t e = topk_idx[i * kk + t];
                float yv = topk_y[i * kk + t];
                float nv = topk_n[i * kk + t];
                const float* ve = V + e * D;
                float dscore = 0.0f;
                #pragma omp simd reduction(+:dscore)
                for (int64_t d = 0; d < D; ++d) dscore += doi[d] * ve[d];
                float gy = dscore * yv * (1.0f - yv);
                float gn = -lambda_yin * dscore * nv * (1.0f - nv);
                const float* wy = W_yin + e * D;
                const float* wn = W_yang + e * D;
                #pragma omp simd
                for (int64_t d = 0; d < D; ++d) dxi[d] += gy * wy[d] + gn * wn[d];
            }
        }
    }
    if (dW_yin || dW_yang || dV) {
        for (int64_t i = 0; i < M; ++i) {
            const float* doi = dOut + i * D;
            const float* xi = X + i * D;
            for (int64_t t = 0; t < kk; ++t) {
                int32_t e = topk_idx[i * kk + t];
                float yv = topk_y[i * kk + t];
                float nv = topk_n[i * kk + t];
                float sc = yv - lambda_yin * nv;
                const float* ve = V + e * D;
                float dscore = 0.0f;
                #pragma omp simd reduction(+:dscore)
                for (int64_t d = 0; d < D; ++d) dscore += doi[d] * ve[d];
                float gy = dscore * yv * (1.0f - yv);
                float gn = -lambda_yin * dscore * nv * (1.0f - nv);
                if (dV) {
                    float* dve = dV + e * D;
                    #pragma omp simd
                    for (int64_t d = 0; d < D; ++d) dve[d] += sc * doi[d];
                }
                if (dW_yin) {
                    float* dwy = dW_yin + e * D;
                    #pragma omp simd
                    for (int64_t d = 0; d < D; ++d) dwy[d] += gy * xi[d];
                }
                if (dW_yang) {
                    float* dwn = dW_yang + e * D;
                    #pragma omp simd
                    for (int64_t d = 0; d < D; ++d) dwn[d] += gn * xi[d];
                }
            }
        }
    }
}

// ============================================================================
// 13. Yin-Yang Self-Evolving Optimizer (Yang boost + Yin oscillation damping)
// ============================================================================

AGINN_API void agi_nn_yinyang_evo_step(
    float* __restrict param, const float* __restrict grad,
    float* __restrict m, float* __restrict v, float* __restrict evo_gain,
    int64_t n, float lr, float beta1, float beta2, float eps,
    float weight_decay, float yang_boost, float yin_damp, int64_t step)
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
        float prev_m = m[i];
        float mi = beta1 * prev_m + one_m_b1 * g;
        float vi = beta2 * v[i] + one_m_b2 * g * g;
        m[i] = mi;
        v[i] = vi;
        // Yang (aligned direction -> accelerate) vs Yin (oscillating -> damp)
        float gain = evo_gain[i];
        if (g * prev_m >= 0.0f) {
            gain = std::min(2.5f, gain * yang_boost);
        } else {
            gain = std::max(0.25f, gain * yin_damp);
        }
        evo_gain[i] = gain;
        float p = param[i] * decay_factor;
        param[i] = p - (step_size * gain) * mi / (std::sqrt(vi) * inv_sqrt_bc2 + eps);
    }
}

// ============================================================================
// 14. RoPE (Rotary Position Embedding) Forward & Backward
//     x, out: [B, H, T, D] (D must be even)
// ============================================================================

AGINN_API void agi_nn_rope_fwd(
    const float* __restrict x, float* __restrict out,
    int64_t B, int64_t H, int64_t T, int64_t D, float theta)
{
    if (!x || !out || B <= 0 || H <= 0 || T <= 0 || D <= 0 || (D & 1)) return;
    int64_t half = D / 2;
    std::vector<float> inv_freq(static_cast<size_t>(half));
    for (int64_t j = 0; j < half; ++j) {
        inv_freq[static_cast<size_t>(j)] = std::pow(theta, -2.0f * static_cast<float>(j) / static_cast<float>(D));
    }
    int64_t BH = B * H;
    #pragma omp parallel for collapse(2) if(BH * T * D >= OMP_ELEM_THRESH)
    for (int64_t bh = 0; bh < BH; ++bh) {
        for (int64_t t = 0; t < T; ++t) {
            const float* xr = x + (bh * T + t) * D;
            float* yr = out + (bh * T + t) * D;
            float pos = static_cast<float>(t);
            for (int64_t j = 0; j < half; ++j) {
                float ang = pos * inv_freq[static_cast<size_t>(j)];
                float c = std::cos(ang);
                float s = std::sin(ang);
                float x0 = xr[j];
                float x1 = xr[j + half];
                yr[j]        = x0 * c - x1 * s;
                yr[j + half] = x0 * s + x1 * c;
            }
        }
    }
}

AGINN_API void agi_nn_rope_bwd(
    const float* __restrict dy, float* __restrict dx,
    int64_t B, int64_t H, int64_t T, int64_t D, float theta)
{
    if (!dy || !dx || B <= 0 || H <= 0 || T <= 0 || D <= 0 || (D & 1)) return;
    int64_t half = D / 2;
    std::vector<float> inv_freq(static_cast<size_t>(half));
    for (int64_t j = 0; j < half; ++j) {
        inv_freq[static_cast<size_t>(j)] = std::pow(theta, -2.0f * static_cast<float>(j) / static_cast<float>(D));
    }
    int64_t BH = B * H;
    #pragma omp parallel for collapse(2) if(BH * T * D >= OMP_ELEM_THRESH)
    for (int64_t bh = 0; bh < BH; ++bh) {
        for (int64_t t = 0; t < T; ++t) {
            const float* dyr = dy + (bh * T + t) * D;
            float* dxr = dx + (bh * T + t) * D;
            float pos = static_cast<float>(t);
            for (int64_t j = 0; j < half; ++j) {
                float ang = pos * inv_freq[static_cast<size_t>(j)];
                float c = std::cos(ang);
                float s = std::sin(ang);
                float dy0 = dyr[j];
                float dy1 = dyr[j + half];
                dxr[j]        += dy0 * c + dy1 * s;
                dxr[j + half] += -dy0 * s + dy1 * c;
            }
        }
    }
}

// ============================================================================
// 15. Online-Softmax Flash-SDPA with GQA & Optional Graph-Quantum Sparse Mask
//     Q: [B, Hq, T, D], K, V: [B, Hkv, T, D], Out: [B, Hq, T, D], LSE: [B, Hq, T]
//     mask (optional, nullptr if dense): [T, T] uint8 (1=allow, 0=mask out)
//     Memory: O(T) (never materializes T x T probability matrix)
// ============================================================================

AGINN_API void agi_nn_flash_sdpa_fwd(
    const float* __restrict Q, const float* __restrict K, const float* __restrict V,
    float* __restrict Out, float* __restrict LSE,
    const uint8_t* __restrict mask,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t T, int64_t D, int32_t is_causal)
{
    if (!Q || !K || !V || !Out || !LSE || B <= 0 || Hq <= 0 || Hkv <= 0 || T <= 0 || D <= 0) return;
    if (Hq % Hkv != 0) return;
    int64_t group = Hq / Hkv;
    float scale = 1.0f / std::sqrt(static_cast<float>(D));
    int64_t BHq = B * Hq;

    #pragma omp parallel for if(BHq * T >= 32)
    for (int64_t bh = 0; bh < BHq; ++bh) {
        int64_t b = bh / Hq;
        int64_t hq = bh % Hq;
        int64_t hkv = hq / group;
        const float* q_bh = Q + bh * T * D;
        const float* k_bh = K + (b * Hkv + hkv) * T * D;
        const float* v_bh = V + (b * Hkv + hkv) * T * D;
        float* o_bh = Out + bh * T * D;
        float* lse_bh = LSE + bh * T;

        std::vector<float> acc(static_cast<size_t>(D));
        for (int64_t i = 0; i < T; ++i) {
            const float* qi = q_bh + i * D;
            const uint8_t* mi_row = mask ? (mask + i * T) : nullptr;
            int64_t j_end = is_causal ? (i + 1) : T;

            float m_i = -std::numeric_limits<float>::infinity();
            double l_i = 0.0;
            std::fill(acc.begin(), acc.end(), 0.0f);

            for (int64_t j = 0; j < j_end; ++j) {
                if (mi_row && mi_row[j] == 0) continue;
                const float* kj = k_bh + j * D;
                float dot = 0.0f;
                #pragma omp simd reduction(+:dot)
                for (int64_t d = 0; d < D; ++d) dot += qi[d] * kj[d];
                float s = dot * scale;

                float m_new = std::max(m_i, s);
                float alpha = (m_i == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m_i - m_new);
                float p = std::exp(s - m_new);
                l_i = l_i * static_cast<double>(alpha) + static_cast<double>(p);
                const float* vj = v_bh + j * D;
                #pragma omp simd
                for (int64_t d = 0; d < D; ++d) {
                    acc[static_cast<size_t>(d)] = acc[static_cast<size_t>(d)] * alpha + p * vj[d];
                }
                m_i = m_new;
            }
            float* oi = o_bh + i * D;
            if (l_i > 0.0) {
                float inv_l = static_cast<float>(1.0 / l_i);
                #pragma omp simd
                for (int64_t d = 0; d < D; ++d) oi[d] = acc[static_cast<size_t>(d)] * inv_l;
                lse_bh[i] = static_cast<float>(static_cast<double>(m_i) + std::log(l_i));
            } else {
                std::memset(oi, 0, static_cast<size_t>(D) * sizeof(float));
                lse_bh[i] = -std::numeric_limits<float>::infinity();
            }
        }
    }
}

AGINN_API void agi_nn_flash_sdpa_bwd(
    const float* __restrict dOut, const float* __restrict Q, const float* __restrict K,
    const float* __restrict V, const float* __restrict Out, const float* __restrict LSE,
    const uint8_t* __restrict mask,
    float* __restrict dQ, float* __restrict dK, float* __restrict dV,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t T, int64_t D, int32_t is_causal)
{
    if (!dOut || !Q || !K || !V || !Out || !LSE || B <= 0 || Hq <= 0 || Hkv <= 0 || T <= 0 || D <= 0) return;
    if (Hq % Hkv != 0) return;
    int64_t group = Hq / Hkv;
    float scale = 1.0f / std::sqrt(static_cast<float>(D));
    int64_t BHkv = B * Hkv;

    // Parallelize over (b, hkv) so dK/dV accumulation across GQA query heads is race-free
    #pragma omp parallel for if(BHkv >= 2)
    for (int64_t bhk = 0; bhk < BHkv; ++bhk) {
        int64_t b = bhk / Hkv;
        int64_t hkv = bhk % Hkv;
        const float* k_bh = K + bhk * T * D;
        const float* v_bh = V + bhk * T * D;
        float* dk_bh = dK ? (dK + bhk * T * D) : nullptr;
        float* dv_bh = dV ? (dV + bhk * T * D) : nullptr;

        for (int64_t g = 0; g < group; ++g) {
            int64_t hq = hkv * group + g;
            int64_t bhq = b * Hq + hq;
            const float* do_bh = dOut + bhq * T * D;
            const float* q_bh = Q + bhq * T * D;
            const float* o_bh = Out + bhq * T * D;
            const float* lse_bh = LSE + bhq * T;
            float* dq_bh = dQ ? (dQ + bhq * T * D) : nullptr;

            for (int64_t i = 0; i < T; ++i) {
                float lse_i = lse_bh[i];
                if (!std::isfinite(lse_i)) continue;
                const float* qi = q_bh + i * D;
                const float* oi = o_bh + i * D;
                const float* doi = do_bh + i * D;
                const uint8_t* mi_row = mask ? (mask + i * T) : nullptr;
                int64_t j_end = is_causal ? (i + 1) : T;

                double Di = 0.0;
                for (int64_t d = 0; d < D; ++d) Di += static_cast<double>(doi[d]) * static_cast<double>(oi[d]);

                float* dqi = dq_bh ? (dq_bh + i * D) : nullptr;
                for (int64_t j = 0; j < j_end; ++j) {
                    if (mi_row && mi_row[j] == 0) continue;
                    const float* kj = k_bh + j * D;
                    const float* vj = v_bh + j * D;
                    float dot_qk = 0.0f;
                    #pragma omp simd reduction(+:dot_qk)
                    for (int64_t d = 0; d < D; ++d) dot_qk += qi[d] * kj[d];
                    float pij = std::exp(dot_qk * scale - lse_i);

                    if (dv_bh) {
                        float* dvj = dv_bh + j * D;
                        #pragma omp simd
                        for (int64_t d = 0; d < D; ++d) dvj[d] += pij * doi[d];
                    }
                    float dpij = 0.0f;
                    #pragma omp simd reduction(+:dpij)
                    for (int64_t d = 0; d < D; ++d) dpij += doi[d] * vj[d];
                    float dsij = pij * (dpij - static_cast<float>(Di)) * scale;

                    if (dqi) {
                        #pragma omp simd
                        for (int64_t d = 0; d < D; ++d) dqi[d] += dsij * kj[d];
                    }
                    if (dk_bh) {
                        float* dkj = dk_bh + j * D;
                        #pragma omp simd
                        for (int64_t d = 0; d < D; ++d) dkj[d] += dsij * qi[d];
                    }
                }
            }
        }
    }
}

// ============================================================================
// 16. Gradient Clipping & EWC Sleep Consolidation Kernels
// ============================================================================

AGINN_API float agi_nn_l2_norm_sq(const float* __restrict x, int64_t n) {
    if (!x || n <= 0) return 0.0f;
    double s = 0.0;
    #pragma omp parallel for simd reduction(+:s) if(n >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < n; ++i) {
        double v = static_cast<double>(x[i]);
        s += v * v;
    }
    return static_cast<float>(s);
}

AGINN_API void agi_nn_scale_inplace(float* __restrict x, int64_t n, float s) {
    if (!x || n <= 0) return;
    #pragma omp parallel for simd if(n >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < n; ++i) x[i] *= s;
}

AGINN_API void agi_nn_ewc_grad_acc(
    const float* __restrict param, const float* __restrict anchor, const float* __restrict fisher,
    float* __restrict grad, int64_t n, float ewc_lambda)
{
    if (!param || !anchor || !fisher || !grad || n <= 0) return;
    #pragma omp parallel for simd if(n >= OMP_ELEM_THRESH)
    for (int64_t i = 0; i < n; ++i) {
        grad[i] += ewc_lambda * fisher[i] * (param[i] - anchor[i]);
    }
}

// ============================================================================
// 17. High-Dim Formula Operator (Implicit Formula x Formula Mixing)
//     Replaces O(D^2) dense enumeration with O(K * D) analytic formula basis:
//       z[m, d] = alpha[d] * x[m, d] + beta[d] * sin(omega[d] * x[m, d] + phi[d])
//       y[m, d] = sum_{k=0..K-1} mix_w[k, d] * z[m, (d + shift(k)) % D]
//     where shift(0) = 0, shift(k) = (1 << (k - 1)) % D for k >= 1.
// ============================================================================

static inline int64_t formula_shift(int64_t k, int64_t D) {
    if (k == 0 || D <= 1) return 0;
    int64_t sh = (k - 1 < 62) ? (1LL << (k - 1)) : (1LL << 62);
    return sh % D;
}

AGINN_API void agi_nn_formula_mix_fwd(
    const float* __restrict X,
    const float* __restrict alpha, const float* __restrict beta,
    const float* __restrict omega, const float* __restrict phi,
    const float* __restrict mix_w,
    float* __restrict Out,
    int64_t M, int64_t D, int64_t K)
{
    if (!X || !alpha || !beta || !omega || !phi || !mix_w || !Out || M <= 0 || D <= 0 || K <= 0) return;
    std::vector<int64_t> shifts(static_cast<size_t>(K));
    for (int64_t k = 0; k < K; ++k) shifts[static_cast<size_t>(k)] = formula_shift(k, D);

    #pragma omp parallel for if(M * D >= OMP_ELEM_THRESH)
    for (int64_t m = 0; m < M; ++m) {
        const float* xm = X + m * D;
        float* ym = Out + m * D;
        std::vector<float> z(static_cast<size_t>(D));
        for (int64_t d = 0; d < D; ++d) {
            float xv = xm[d];
            z[static_cast<size_t>(d)] = alpha[d] * xv + beta[d] * std::sin(omega[d] * xv + phi[d]);
        }
        for (int64_t d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                int64_t src = d + shifts[static_cast<size_t>(k)];
                if (src >= D) src -= D;
                acc += mix_w[k * D + d] * z[static_cast<size_t>(src)];
            }
            ym[d] = acc;
        }
    }
}

AGINN_API void agi_nn_formula_mix_bwd(
    const float* __restrict dOut,
    const float* __restrict X,
    const float* __restrict alpha, const float* __restrict beta,
    const float* __restrict omega, const float* __restrict phi,
    const float* __restrict mix_w,
    float* __restrict dX,
    float* __restrict d_alpha, float* __restrict d_beta,
    float* __restrict d_omega, float* __restrict d_phi,
    float* __restrict d_mix_w,
    int64_t M, int64_t D, int64_t K)
{
    if (!dOut || !X || !alpha || !beta || !omega || !phi || !mix_w || M <= 0 || D <= 0 || K <= 0) return;
    std::vector<int64_t> shifts(static_cast<size_t>(K));
    for (int64_t k = 0; k < K; ++k) shifts[static_cast<size_t>(k)] = formula_shift(k, D);

    for (int64_t m = 0; m < M; ++m) {
        const float* xm = X + m * D;
        const float* dym = dOut + m * D;
        float* dxm = dX ? (dX + m * D) : nullptr;
        std::vector<float> z(static_cast<size_t>(D));
        std::vector<float> sv(static_cast<size_t>(D));
        std::vector<float> cv(static_cast<size_t>(D));
        for (int64_t d = 0; d < D; ++d) {
            float xv = xm[d];
            float u = omega[d] * xv + phi[d];
            float s = std::sin(u);
            float c = std::cos(u);
            sv[static_cast<size_t>(d)] = s;
            cv[static_cast<size_t>(d)] = c;
            z[static_cast<size_t>(d)] = alpha[d] * xv + beta[d] * s;
        }
        std::vector<float> dz(static_cast<size_t>(D), 0.0f);
        for (int64_t k = 0; k < K; ++k) {
            int64_t sh = shifts[static_cast<size_t>(k)];
            const float* wk = mix_w + k * D;
            float* dwk = d_mix_w ? (d_mix_w + k * D) : nullptr;
            for (int64_t d = 0; d < D; ++d) {
                int64_t src = d + sh;
                if (src >= D) src -= D;
                float g = dym[d];
                if (dwk) dwk[d] += g * z[static_cast<size_t>(src)];
                dz[static_cast<size_t>(src)] += g * wk[d];
            }
        }
        for (int64_t d = 0; d < D; ++d) {
            float g = dz[static_cast<size_t>(d)];
            float xv = xm[d];
            float s = sv[static_cast<size_t>(d)];
            float c = cv[static_cast<size_t>(d)];
            if (dxm) dxm[d] += g * (alpha[d] + beta[d] * omega[d] * c);
            if (d_alpha) d_alpha[d] += g * xv;
            if (d_beta)  d_beta[d]  += g * s;
            if (d_omega) d_omega[d] += g * beta[d] * c * xv;
            if (d_phi)   d_phi[d]   += g * beta[d] * c;
        }
    }
}

}  // extern "C"
