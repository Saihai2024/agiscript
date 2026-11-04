// Brain 1.0 decision-core fused inference kernel (C ABI, called through ctypes).
//
// One call runs the whole forward pass of daxy_dao.brain1.real_core.policy_forward
// (arch "mlp") or dao_core.dao_forward (arch "dao") for a batch: feature assembly,
// token bags, hidden layers, prototype routing, action softmax and the per-action
// fail head. Nothing larger than one sample's activations is materialised, and the
// batch is split across OpenMP threads. ctypes drops the GIL for the duration.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <vector>

extern "C" {

struct Brain1Spec {
    int32_t arch;        // 0 = mlp, 1 = dao
    int32_t n_actions;   // A
    int32_t hist_k;      // K
    int32_t buckets;     // token hash buckets
    int32_t d_text;
    int32_t d_hist;
    int32_t d_hidden;    // H
    int32_t d_fail;      // H2 (columns of Wf_z)
    int32_t d_fail_act;  // columns of fail_act_emb
    int32_t n_proto;
    int32_t top_k;
    int32_t ablate;      // bit flags, see ABL_*
};

// Every pointer is a C-contiguous float32 array in the exported weights layout.
struct Brain1Weights {
    const float* hist_emb;      // (A, d_hist)
    const float* tok_emb;       // (buckets+1, d_text), row 0 = pad
    const float* W1;            // mlp: (d_in, H)   | dao: Wx (d_in, H)
    const float* b1;            // mlp: (H)         | dao: bx (H)
    const float* W2;            // mlp: (H, H)
    const float* b2;            // mlp: (H)
    const float* Wa;            // (H, A)
    const float* ba;            // (A)
    const float* fail_act_emb;  // (A, d_fail_act)
    const float* Wf_z;          // (H, H2)
    const float* Wf_a;          // (d_fail_act, H2)
    const float* bf1;           // (H2)
    const float* wf2;           // (H2)
    float bf2;
    // dao only
    const float* protos;        // (P, H)
    const float* Ay;            // (P, H) -- transposed from the exported (H, P) when packing
    const float* by;            // (P)
    const float* An;            // (P, H) -- transposed likewise
    const float* bn;            // (P)
    const float* V;             // (P, H)
    const float* G1;            // (A, A)
    const float* G2;            // (A, A)
    float log_tau;
    float lam_raw;
};

}  // extern "C"

namespace {

constexpr int ABL_HIST = 1, ABL_TEXT = 2, ABL_PROTO = 4, ABL_YIN = 8, ABL_YANG = 16, ABL_GRAPH = 32;
constexpr int N_SCALAR = 30;
constexpr int SCALAR_WIDTH[6] = {3, 7, 8, 7, 3, 2};
constexpr int DEPTH_EDGES[7] = {0, 1, 2, 5, 10, 20, 40};

inline float sigmoidf(float v) { return 1.0f / (1.0f + std::exp(-v)); }

inline float dot(const float* __restrict a, const float* __restrict b, int m) {
    float acc = 0.0f;
#pragma omp simd reduction(+ : acc)
    for (int j = 0; j < m; ++j) acc += a[j] * b[j];
    return acc;
}

// out[0:m] += x * W[row, 0:m]
inline void axpy(float* __restrict out, const float* __restrict row, float x, int m) {
    for (int j = 0; j < m; ++j) out[j] += x * row[j];
}

// out = x @ W + b with W (k, m) row-major; zero inputs are skipped (one-hot blocks are mostly zero).
inline void affine(float* __restrict out, const float* __restrict x, const float* __restrict W,
                   const float* __restrict b, int k, int m) {
    std::memcpy(out, b, sizeof(float) * m);
    for (int i = 0; i < k; ++i)
        if (x[i] != 0.0f) axpy(out, W + static_cast<size_t>(i) * m, x[i], m);
}

int bucket_of(int32_t stored, int buckets) {
    return stored > 0 ? (stored - 1) % buckets + 1 : 0;
}

// Mean of the non-pad token embeddings (numpy: emb[ids].sum(1) / max(count, 1)).
void token_bag(float* __restrict out, const float* tok_emb, const int32_t* ids, int L, int buckets, int d) {
    std::fill(out, out + d, 0.0f);
    int cnt = 0;
    for (int t = 0; t < L; ++t) {
        const int r = bucket_of(ids[t], buckets);
        if (r == 0) continue;
        ++cnt;
        const float* row = tok_emb + static_cast<size_t>(r) * d;
        for (int j = 0; j < d; ++j) out[j] += row[j];
    }
    const double inv = 1.0 / std::max(cnt, 1);
    for (int j = 0; j < d; ++j) out[j] = static_cast<float>(out[j] * inv);
}

struct Scratch {
    std::vector<float> x, h1, h2, logits, fz, dist, gate;
    std::vector<int> idx;
};

}  // namespace

extern "C" {

int brain1_d_in(const Brain1Spec* s) {
    int d = N_SCALAR;
    if (!(s->ablate & ABL_HIST)) d += s->hist_k * s->d_hist;
    if (!(s->ablate & ABL_TEXT)) d += 2 * s->d_text;
    return d;
}

// hist (n, K) action ids; scal (n, 6) = prev_err+1, prev_len_b, depth, user_len_b, user_kind, is_sub;
// user_tok (n, Lu) / res_tok (n, Lr) stored token ids (0 = pad, else id+1).
// Outputs: probs (n, A), fail (n, A). Returns 0 on success.
int brain1_forward(const Brain1Weights* w, const Brain1Spec* s, int n, const int32_t* hist, const int32_t* scal,
                   const int32_t* user_tok, int Lu, const int32_t* res_tok, int Lr, float temperature,
                   float* probs, float* fail, int n_threads) {
    const int A = s->n_actions, K = s->hist_k, H = s->d_hidden, H2 = s->d_fail, FA = s->d_fail_act;
    const int d_in = brain1_d_in(s);
    const bool dao = s->arch == 1;
    if (A < 1 || H < 1 || (dao && !(s->ablate & ABL_GRAPH) && K < 2)) return 1;

    // Fail head action half (independent of the sample): fa[a] = fail_act_emb[a] @ Wf_a + bf1
    std::vector<float> fa(static_cast<size_t>(A) * H2);
    for (int a = 0; a < A; ++a) affine(&fa[static_cast<size_t>(a) * H2], w->fail_act_emb + static_cast<size_t>(a) * FA,
                                       w->Wf_a, w->bf1, FA, H2);
    const int P = s->n_proto;
    const int k_top = std::min(s->top_k, P);
    const float tau = std::exp(w->log_tau);
    const float lam = std::log1p(std::exp(w->lam_raw));
    std::vector<float> pnorm;
    if (dao && !(s->ablate & ABL_PROTO)) {
        pnorm.resize(P);
        for (int p = 0; p < P; ++p) {
            const float* row = w->protos + static_cast<size_t>(p) * H;
            pnorm[p] = dot(row, row, H);
        }
    }

    // Thread fan-out only pays off with enough rows per thread; on a busy host oversubscribed
    // OpenMP teams are far slower than one thread, so the default is ~256 rows per thread.
    int threads = n_threads > 0 ? n_threads : std::clamp(n / 256, 1, omp_get_max_threads());
    int status = 0;

#pragma omp parallel num_threads(threads)
    {
        Scratch sc;
        sc.x.resize(d_in);
        sc.h1.resize(H);
        sc.h2.resize(H);
        sc.logits.resize(A);
        sc.fz.resize(H2);
        if (dao) { sc.dist.resize(P); sc.idx.resize(P); sc.gate.resize(std::max(k_top, 1)); }

#pragma omp for schedule(static)
        for (int i = 0; i < n; ++i) {
            const int32_t* h = hist + static_cast<size_t>(i) * K;
            float* x = sc.x.data();
            int off = 0;
            if (!(s->ablate & ABL_HIST)) {
                for (int k = 0; k < K; ++k) {
                    const int a = std::clamp<int>(h[k], 0, A - 1);
                    std::memcpy(x + off, w->hist_emb + static_cast<size_t>(a) * s->d_hist, sizeof(float) * s->d_hist);
                    off += s->d_hist;
                }
            }
            std::fill(x + off, x + off + N_SCALAR, 0.0f);
            const int32_t* sv = scal + static_cast<size_t>(i) * 6;
            int base = off;
            for (int f = 0; f < 6; ++f) {
                int v = sv[f];
                if (f == 2) {  // depth -> bucket: searchsorted(edges, d, 'left')
                    int b = 0;
                    while (b < 7 && DEPTH_EDGES[b] < v) ++b;
                    v = b;
                }
                x[base + std::clamp(v, 0, SCALAR_WIDTH[f] - 1)] = 1.0f;
                base += SCALAR_WIDTH[f];
            }
            off += N_SCALAR;
            if (!(s->ablate & ABL_TEXT)) {
                token_bag(x + off, w->tok_emb, user_tok + static_cast<size_t>(i) * Lu, Lu, s->buckets, s->d_text);
                off += s->d_text;
                token_bag(x + off, w->tok_emb, res_tok + static_cast<size_t>(i) * Lr, Lr, s->buckets, s->d_text);
            }

            float* z = sc.h2.data();
            if (!dao) {
                affine(sc.h1.data(), x, w->W1, w->b1, d_in, H);
                for (int j = 0; j < H; ++j) sc.h1[j] = std::max(sc.h1[j], 0.0f);
                affine(z, sc.h1.data(), w->W2, w->b2, H, H);
                for (int j = 0; j < H; ++j) z[j] = std::max(z[j], 0.0f);
            } else {
                float* u = sc.h1.data();
                affine(u, x, w->W1, w->b1, d_in, H);
                for (int j = 0; j < H; ++j) u[j] = std::tanh(u[j]);
                std::memcpy(z, u, sizeof(float) * H);
                if (!(s->ablate & ABL_PROTO) && k_top > 0) {
                    const float uu = dot(u, u, H);
                    for (int p = 0; p < P; ++p) {
                        sc.dist[p] = uu - 2.0f * dot(u, w->protos + static_cast<size_t>(p) * H, H) + pnorm[p];
                        sc.idx[p] = p;
                    }
                    int* ix = sc.idx.data();
                    std::nth_element(ix, ix + (k_top - 1), ix + P,
                                     [&](int a, int b) { return sc.dist[a] < sc.dist[b]; });
                    float mx = -INFINITY;
                    for (int t = 0; t < k_top; ++t) mx = std::max(mx, -sc.dist[ix[t]] / tau);
                    float qs = 0.0f;
                    for (int t = 0; t < k_top; ++t) { sc.gate[t] = std::exp(-sc.dist[ix[t]] / tau - mx); qs += sc.gate[t]; }
                    for (int t = 0; t < k_top; ++t) {
                        const int p = ix[t];
                        float yin = 1.0f, yang = 0.0f;
                        if (!(s->ablate & ABL_YIN)) {
                            yin = sigmoidf(w->by[p] + dot(u, w->Ay + static_cast<size_t>(p) * H, H));
                        }
                        if (!(s->ablate & ABL_YANG)) {
                            yang = sigmoidf(w->bn[p] + dot(u, w->An + static_cast<size_t>(p) * H, H));
                        }
                        axpy(z, w->V + static_cast<size_t>(p) * H, sc.gate[t] / qs * (yin - lam * yang), H);
                    }
                }
                for (int j = 0; j < H; ++j) z[j] = std::max(z[j], 0.0f);
            }

            float* lg = sc.logits.data();
            affine(lg, z, w->Wa, w->ba, H, A);
            if (dao && !(s->ablate & ABL_GRAPH)) {
                const int a1 = std::clamp<int>(h[K - 1], 0, A - 1), a2 = std::clamp<int>(h[K - 2], 0, A - 1);
                for (int a = 0; a < A; ++a)
                    lg[a] += w->G1[static_cast<size_t>(a1) * A + a] + w->G2[static_cast<size_t>(a2) * A + a];
            }
            for (int a = 0; a < A; ++a) lg[a] /= temperature;
            lg[0] = -1e9f;  // <S> is never a label
            float mx = lg[0];
            for (int a = 1; a < A; ++a) mx = std::max(mx, lg[a]);
            float sum = 0.0f;
            float* pr = probs + static_cast<size_t>(i) * A;
            for (int a = 0; a < A; ++a) { pr[a] = std::exp(lg[a] - mx); sum += pr[a]; }
            for (int a = 0; a < A; ++a) pr[a] /= sum;

            // fail head: sigmoid(relu(z @ Wf_z + fa[a]) @ wf2 + bf2) for every action a
            std::fill(sc.fz.begin(), sc.fz.end(), 0.0f);
            for (int j = 0; j < H; ++j)
                if (z[j] != 0.0f) axpy(sc.fz.data(), w->Wf_z + static_cast<size_t>(j) * H2, z[j], H2);
            float* fr = fail + static_cast<size_t>(i) * A;
            for (int a = 0; a < A; ++a) {
                const float* fav = &fa[static_cast<size_t>(a) * H2];
                const float* fz = sc.fz.data();
                float acc = 0.0f;
#pragma omp simd reduction(+ : acc)
                for (int j = 0; j < H2; ++j) acc += std::max(fz[j] + fav[j], 0.0f) * w->wf2[j];
                fr[a] = sigmoidf(w->bf2 + acc);
            }
        }
    }
    return status;
}

int brain1_abi_version() { return 2; }

// In-place L2 normalization of (n, d) row-major float32 matrix.
int agi_l2_normalize_f32(float* x, int n, int d, float eps, int n_threads) {
    if (!x || n <= 0 || d <= 0) return 1;
    int threads = n_threads > 0 ? n_threads : std::clamp(n / 128, 1, omp_get_max_threads());
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int i = 0; i < n; ++i) {
        float* row = x + static_cast<size_t>(i) * d;
        float sq = dot(row, row, d);
        float inv = 1.0f / std::max(std::sqrt(sq), eps);
#pragma omp simd
        for (int j = 0; j < d; ++j) row[j] *= inv;
    }
    return 0;
}

// High-speed C = A @ B^T for A(M, K) and B(N, K) row-major float32 matrices.
int agi_sgemm_nt_f32(const float* A, const float* B, float* C, int M, int N, int K, int n_threads) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) return 1;
    int threads = n_threads > 0 ? n_threads : std::clamp((M * N) / 4096, 1, omp_get_max_threads());
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int i = 0; i < M; ++i) {
        const float* a_row = A + static_cast<size_t>(i) * K;
        float* c_row = C + static_cast<size_t>(i) * N;
        int j = 0;
        for (; j + 3 < N; j += 4) {
            const float* b0 = B + static_cast<size_t>(j) * K;
            const float* b1 = B + static_cast<size_t>(j + 1) * K;
            const float* b2 = B + static_cast<size_t>(j + 2) * K;
            const float* b3 = B + static_cast<size_t>(j + 3) * K;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma omp simd reduction(+ : s0, s1, s2, s3)
            for (int k = 0; k < K; ++k) {
                float av = a_row[k];
                s0 += av * b0[k];
                s1 += av * b1[k];
                s2 += av * b2[k];
                s3 += av * b3[k];
            }
            c_row[j] = s0;
            c_row[j + 1] = s1;
            c_row[j + 2] = s2;
            c_row[j + 3] = s3;
        }
        for (; j < N; ++j) {
            c_row[j] = dot(a_row, B + static_cast<size_t>(j) * K, K);
        }
    }
    return 0;
}

// Exact batch cosine similarity Top-K search over (n_q, d) queries vs (n_c, d) corpus.
// Outputs out_scores (n_q, k_eff) descending and out_indices (n_q, k_eff).
int agi_cosine_topk_f32(const float* queries, int n_q, const float* corpus, int n_c, int d, int k,
                        float* out_scores, int32_t* out_indices, int normalized, int n_threads) {
    if (!queries || !corpus || !out_scores || !out_indices || n_q <= 0 || n_c <= 0 || d <= 0 || k <= 0) return 1;
    const int k_eff = std::min(k, n_c);
    std::vector<float> q_inv, c_inv;
    if (!normalized) {
        q_inv.resize(n_q);
        c_inv.resize(n_c);
        for (int i = 0; i < n_q; ++i) {
            const float* r = queries + static_cast<size_t>(i) * d;
            q_inv[i] = 1.0f / std::max(std::sqrt(dot(r, r, d)), 1e-12f);
        }
        int c_threads = n_threads > 0 ? n_threads : std::clamp(n_c / 512, 1, omp_get_max_threads());
#pragma omp parallel for schedule(static) num_threads(c_threads)
        for (int j = 0; j < n_c; ++j) {
            const float* r = corpus + static_cast<size_t>(j) * d;
            c_inv[j] = 1.0f / std::max(std::sqrt(dot(r, r, d)), 1e-12f);
        }
    }

    if (n_q == 1 && n_c >= 512) {
        std::vector<float> sims(n_c);
        int threads = n_threads > 0 ? n_threads : std::clamp(n_c / 512, 1, omp_get_max_threads());
        const float qn = normalized ? 1.0f : q_inv[0];
#pragma omp parallel for schedule(static) num_threads(threads)
        for (int j = 0; j < n_c; ++j) {
            float s = dot(queries, corpus + static_cast<size_t>(j) * d, d);
            sims[j] = normalized ? s : (s * qn * c_inv[j]);
        }
        std::vector<int32_t> order(n_c);
        for (int j = 0; j < n_c; ++j) order[j] = j;
        std::partial_sort(order.begin(), order.begin() + k_eff, order.end(),
                          [&](int32_t a, int32_t b) { return sims[a] > sims[b]; });
        for (int t = 0; t < k_eff; ++t) {
            out_indices[t] = order[t];
            out_scores[t] = sims[order[t]];
        }
        return 0;
    }

    int threads = n_threads > 0 ? n_threads : std::clamp(n_q, 1, omp_get_max_threads());
#pragma omp parallel num_threads(threads)
    {
        std::vector<float> sims(n_c);
        std::vector<int32_t> order(n_c);
#pragma omp for schedule(static)
        for (int i = 0; i < n_q; ++i) {
            const float* q = queries + static_cast<size_t>(i) * d;
            const float qn = normalized ? 1.0f : q_inv[i];
            for (int j = 0; j < n_c; ++j) {
                float s = dot(q, corpus + static_cast<size_t>(j) * d, d);
                sims[j] = normalized ? s : (s * qn * c_inv[j]);
                order[j] = j;
            }
            std::partial_sort(order.begin(), order.begin() + k_eff, order.end(),
                              [&](int32_t a, int32_t b) { return sims[a] > sims[b]; });
            float* os = out_scores + static_cast<size_t>(i) * k_eff;
            int32_t* oi = out_indices + static_cast<size_t>(i) * k_eff;
            for (int t = 0; t < k_eff; ++t) {
                oi[t] = order[t];
                os[t] = sims[order[t]];
            }
        }
    }
    return 0;
}

}  // extern "C"
