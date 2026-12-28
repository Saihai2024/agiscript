// AGI Script 5.2 NumAGI Native Tensor Engine (src/kernels/agi_tensor.cpp)
// Zero libpython dependency: 64-byte aligned buffers, OpenMP + SIMD vectorized kernels,
// fused elementwise/activation pipelines, cache-blocked GEMM, Softmax, and LayerNorm.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_WIN32)
#define AGIT_API __declspec(dllexport)
#else
#define AGIT_API __attribute__((visibility("default")))
#endif

static constexpr int64_t OMP_THRESHOLD = 16384;

extern "C" {

AGIT_API void* agi_t_alloc(int64_t n_doubles) {
    if (n_doubles < 0) return nullptr;
    int64_t alloc_n = (n_doubles == 0) ? 1 : n_doubles;
    constexpr uint64_t MAX_DOUBLES = (static_cast<uint64_t>(PTRDIFF_MAX) - 63u) / sizeof(double);
    if (static_cast<uint64_t>(alloc_n) > MAX_DOUBLES) return nullptr;
    size_t bytes = static_cast<size_t>(alloc_n) * sizeof(double);
    size_t aligned = (bytes + 63u) & ~static_cast<size_t>(63u);
    void* ptr = std::aligned_alloc(64, aligned);
    if (ptr) std::memset(ptr, 0, bytes);
    return ptr;
}

AGIT_API void agi_t_free(void* ptr) {
    std::free(ptr);
}

AGIT_API void agi_t_fill(double* __restrict out, int64_t n, double val) {
    if (!out || n <= 0) return;
    #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
    for (int64_t i = 0; i < n; ++i) {
        out[i] = val;
    }
}

AGIT_API void agi_t_arange(double* __restrict out, int64_t n, double start, double step) {
    if (!out || n <= 0) return;
    #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
    for (int64_t i = 0; i < n; ++i) {
        out[i] = start + static_cast<double>(i) * step;
    }
}

AGIT_API void agi_t_linspace(double* __restrict out, int64_t n, double start, double stop) {
    if (!out || n <= 0) return;
    if (n == 1) { out[0] = start; return; }
    double step = (stop - start) / static_cast<double>(n - 1);
    #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
    for (int64_t i = 0; i < n; ++i) {
        out[i] = (i == n - 1) ? stop : (start + static_cast<double>(i) * step);
    }
}

AGIT_API void agi_t_add(const double* __restrict a, const double* __restrict b, double* __restrict out, int64_t n) {
    if (!a || !b || !out || n <= 0) return;
    #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] + b[i];
}

AGIT_API void agi_t_sub(const double* __restrict a, const double* __restrict b, double* __restrict out, int64_t n) {
    if (!a || !b || !out || n <= 0) return;
    #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] - b[i];
}

AGIT_API void agi_t_mul(const double* __restrict a, const double* __restrict b, double* __restrict out, int64_t n) {
    if (!a || !b || !out || n <= 0) return;
    #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] * b[i];
}

AGIT_API void agi_t_div(const double* __restrict a, const double* __restrict b, double* __restrict out, int64_t n) {
    if (!a || !b || !out || n <= 0) return;
    #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] / b[i];
}

AGIT_API void agi_t_add_scalar(const double* __restrict a, double s, double* __restrict out, int64_t n) {
    if (!a || !out || n <= 0) return;
    #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] + s;
}

AGIT_API void agi_t_mul_scalar(const double* __restrict a, double s, double* __restrict out, int64_t n) {
    if (!a || !out || n <= 0) return;
    #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] * s;
}

AGIT_API void agi_t_div_scalar(const double* __restrict a, double s, double* __restrict out, int64_t n) {
    if (!a || !out || n <= 0) return;
    #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] / s;
}

AGIT_API void agi_t_fma(const double* __restrict a, const double* __restrict b, const double* __restrict c, double* __restrict out, int64_t n) {
    if (!a || !b || !c || !out || n <= 0) return;
    #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
    for (int64_t i = 0; i < n; ++i) out[i] = a[i] * b[i] + c[i];
}

AGIT_API void agi_t_axpy(const double* __restrict x, const double* __restrict y, double* __restrict out, int64_t n, double a, double b) {
    if (!x || !y || !out || n <= 0) return;
    #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
    for (int64_t i = 0; i < n; ++i) out[i] = a * x[i] + b * y[i];
}

// Fused pipeline: out[i] = act(scale * x[i] + bias)
// act_id: 0=identity, 1=relu, 2=sigmoid, 3=tanh, 4=sin, 5=exp, 6=sqrt
AGIT_API void agi_t_fused_affine_act(const double* __restrict x, double* __restrict out, int64_t n, double scale, double bias, int32_t act_id) {
    if (!x || !out || n <= 0) return;
    if (act_id == 0) {
        #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
        for (int64_t i = 0; i < n; ++i) out[i] = scale * x[i] + bias;
    } else if (act_id == 1) {
        #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
        for (int64_t i = 0; i < n; ++i) { double v = scale * x[i] + bias; out[i] = v > 0.0 ? v : 0.0; }
    } else if (act_id == 2) {
        #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
        for (int64_t i = 0; i < n; ++i) { double v = scale * x[i] + bias; out[i] = 1.0 / (1.0 + std::exp(-v)); }
    } else if (act_id == 3) {
        #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
        for (int64_t i = 0; i < n; ++i) out[i] = std::tanh(scale * x[i] + bias);
    } else if (act_id == 4) {
        #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
        for (int64_t i = 0; i < n; ++i) out[i] = std::sin(scale * x[i] + bias);
    } else if (act_id == 5) {
        #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
        for (int64_t i = 0; i < n; ++i) out[i] = std::exp(scale * x[i] + bias);
    } else if (act_id == 6) {
        #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
        for (int64_t i = 0; i < n; ++i) out[i] = std::sqrt(scale * x[i] + bias);
    }
}

AGIT_API void agi_t_unary(const double* __restrict x, double* __restrict out, int64_t n, int32_t op_id) {
    if (!x || !out || n <= 0) return;
    // op_id: 0=sqrt, 1=exp, 2=log, 3=sin, 4=cos, 5=abs, 6=neg, 7=relu, 8=sigmoid, 9=tanh
    switch (op_id) {
        case 0:
            #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
            for (int64_t i = 0; i < n; ++i) out[i] = std::sqrt(x[i]);
            break;
        case 1:
            #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
            for (int64_t i = 0; i < n; ++i) out[i] = std::exp(x[i]);
            break;
        case 2:
            #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
            for (int64_t i = 0; i < n; ++i) out[i] = std::log(x[i]);
            break;
        case 3:
            #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
            for (int64_t i = 0; i < n; ++i) out[i] = std::sin(x[i]);
            break;
        case 4:
            #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
            for (int64_t i = 0; i < n; ++i) out[i] = std::cos(x[i]);
            break;
        case 5:
            #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
            for (int64_t i = 0; i < n; ++i) out[i] = std::fabs(x[i]);
            break;
        case 6:
            #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
            for (int64_t i = 0; i < n; ++i) out[i] = -x[i];
            break;
        case 7:
            #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
            for (int64_t i = 0; i < n; ++i) out[i] = x[i] > 0.0 ? x[i] : 0.0;
            break;
        case 8:
            #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
            for (int64_t i = 0; i < n; ++i) out[i] = 1.0 / (1.0 + std::exp(-x[i]));
            break;
        case 9:
            #pragma omp parallel for simd if(n >= OMP_THRESHOLD)
            for (int64_t i = 0; i < n; ++i) out[i] = std::tanh(x[i]);
            break;
        default:
            break;
    }
}

AGIT_API double agi_t_sum(const double* __restrict a, int64_t n) {
    if (!a || n <= 0) return 0.0;
    double s = 0.0;
    #pragma omp parallel for simd reduction(+:s) if(n >= OMP_THRESHOLD)
    for (int64_t i = 0; i < n; ++i) s += a[i];
    return s;
}

AGIT_API double agi_t_mean(const double* __restrict a, int64_t n) {
    if (!a || n <= 0) return 0.0;
    return agi_t_sum(a, n) / static_cast<double>(n);
}

AGIT_API double agi_t_min(const double* __restrict a, int64_t n) {
    if (!a || n <= 0) return 0.0;
    double m = a[0];
    #pragma omp parallel for simd reduction(min:m) if(n >= OMP_THRESHOLD)
    for (int64_t i = 0; i < n; ++i) {
        if (a[i] < m) m = a[i];
    }
    return m;
}

AGIT_API double agi_t_max(const double* __restrict a, int64_t n) {
    if (!a || n <= 0) return 0.0;
    double m = a[0];
    #pragma omp parallel for simd reduction(max:m) if(n >= OMP_THRESHOLD)
    for (int64_t i = 0; i < n; ++i) {
        if (a[i] > m) m = a[i];
    }
    return m;
}

AGIT_API double agi_t_var(const double* __restrict a, int64_t n) {
    if (!a || n <= 0) return 0.0;
    double mu = agi_t_mean(a, n);
    double acc = 0.0;
    #pragma omp parallel for simd reduction(+:acc) if(n >= OMP_THRESHOLD)
    for (int64_t i = 0; i < n; ++i) {
        double d = a[i] - mu;
        acc += d * d;
    }
    return acc / static_cast<double>(n);
}

AGIT_API double agi_t_dot(const double* __restrict a, const double* __restrict b, int64_t n) {
    if (!a || !b || n <= 0) return 0.0;
    double s = 0.0;
    #pragma omp parallel for simd reduction(+:s) if(n >= OMP_THRESHOLD)
    for (int64_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

AGIT_API double agi_t_l2_norm(const double* __restrict a, int64_t n) {
    if (!a || n <= 0) return 0.0;
    return std::sqrt(agi_t_dot(a, a, n));
}

AGIT_API void agi_t_transpose_2d(const double* __restrict src, double* __restrict dst, int64_t rows, int64_t cols) {
    if (!src || !dst || rows <= 0 || cols <= 0) return;
    constexpr int64_t B = 32;
    #pragma omp parallel for collapse(2) if(rows * cols >= OMP_THRESHOLD)
    for (int64_t i0 = 0; i0 < rows; i0 += B) {
        for (int64_t j0 = 0; j0 < cols; j0 += B) {
            int64_t imax = std::min(i0 + B, rows);
            int64_t jmax = std::min(j0 + B, cols);
            for (int64_t i = i0; i < imax; ++i) {
                for (int64_t j = j0; j < jmax; ++j) {
                    dst[j * rows + i] = src[i * cols + j];
                }
            }
        }
    }
}

// Cache-blocked + OpenMP + SIMD GEMM: C[M x N] = A[M x K] @ B[K x N]
AGIT_API void agi_t_matmul(const double* __restrict A, const double* __restrict B, double* __restrict C, int64_t M, int64_t K, int64_t N) {
    if (!A || !B || !C || M <= 0 || N <= 0) return;
    std::memset(C, 0, static_cast<size_t>(M * N) * sizeof(double));
    if (K <= 0) return;
    constexpr int64_t BM = 64, BK = 64, BN = 64;
    #pragma omp parallel for collapse(2) schedule(static) if(M * N * K >= 65536)
    for (int64_t i0 = 0; i0 < M; i0 += BM) {
        for (int64_t j0 = 0; j0 < N; j0 += BN) {
            int64_t imax = std::min(i0 + BM, M);
            int64_t jmax = std::min(j0 + BN, N);
            for (int64_t k0 = 0; k0 < K; k0 += BK) {
                int64_t kmax = std::min(k0 + BK, K);
                for (int64_t i = i0; i < imax; ++i) {
                    double* c_row = C + i * N;
                    for (int64_t k = k0; k < kmax; ++k) {
                        double aik = A[i * K + k];
                        const double* b_row = B + k * N;
                        #pragma omp simd
                        for (int64_t j = j0; j < jmax; ++j) {
                            c_row[j] += aik * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

AGIT_API void agi_t_softmax(const double* __restrict x, double* __restrict out, int64_t rows, int64_t cols) {
    if (!x || !out || rows <= 0 || cols <= 0) return;
    #pragma omp parallel for if(rows * cols >= OMP_THRESHOLD)
    for (int64_t r = 0; r < rows; ++r) {
        const double* xr = x + r * cols;
        double* orow = out + r * cols;
        double mx = xr[0];
        for (int64_t c = 1; c < cols; ++c) if (xr[c] > mx) mx = xr[c];
        double sum = 0.0;
        for (int64_t c = 0; c < cols; ++c) {
            double e = std::exp(xr[c] - mx);
            orow[c] = e;
            sum += e;
        }
        double inv = 1.0 / sum;
        #pragma omp simd
        for (int64_t c = 0; c < cols; ++c) orow[c] *= inv;
    }
}

AGIT_API void agi_t_layernorm(const double* __restrict x, double* __restrict out, int64_t rows, int64_t cols, double eps) {
    if (!x || !out || rows <= 0 || cols <= 0) return;
    #pragma omp parallel for if(rows * cols >= OMP_THRESHOLD)
    for (int64_t r = 0; r < rows; ++r) {
        const double* xr = x + r * cols;
        double* orow = out + r * cols;
        double mean = 0.0;
        for (int64_t c = 0; c < cols; ++c) mean += xr[c];
        mean /= static_cast<double>(cols);
        double var = 0.0;
        for (int64_t c = 0; c < cols; ++c) { double d = xr[c] - mean; var += d * d; }
        var /= static_cast<double>(cols);
        double inv_std = 1.0 / std::sqrt(var + eps);
        #pragma omp simd
        for (int64_t c = 0; c < cols; ++c) orow[c] = (xr[c] - mean) * inv_std;
    }
}

}  // extern "C"
