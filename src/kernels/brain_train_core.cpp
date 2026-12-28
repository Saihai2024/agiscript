// AGI Script 5.0 Native C++23 / OpenMP Brain Training & Feature Packing Kernel (_brain_train_core.so/.dll)
//
// Eliminates PyTorch CPU small-tensor dispatch overhead for Brain 1.1 / Brain 2.0:
//   1. pack_choice_features_batch_f32 : Batch choice-feature packing (z, signed_log, margin, rank, ctx)
//   2. compact_dao_forward_batch_f32  : Fused CompactDaoNet forward pass
//   3. compact_dao_train_step_f32     : Fused Forward + CrossEntropy + Backward + AdamW step
//   4. compact_dao_compute_fisher_f32 : Diagonal EWC Fisher information accumulation
//   5. compact_dao_train_epochs_f32   : Full multi-epoch fused training loop (zero Python overhead)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <omp.h>
#include <vector>

#ifdef _WIN32
#define BTRAIN_API __declspec(dllexport)
#else
#define BTRAIN_API
#endif

namespace {

constexpr float INV_SQRT2 = 0.7071067811865475244f;
constexpr float SQRT_2_OVER_PI = 0.79788456080286535588f;

inline float gelu_exact(float x) {
    return 0.5f * x * (1.0f + std::erff(x * INV_SQRT2));
}

inline float gelu_exact_grad(float x) {
    const float cdf = 0.5f * (1.0f + std::erff(x * INV_SQRT2));
    const float pdf = 0.39894228040143267794f * std::exp(-0.5f * x * x);
    return cdf + x * pdf;
}

inline float sigmoid_f(float x) {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline float clamp_f(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline int pick_threads(int64_t work, int64_t min_per_thread) {
    int max_t = omp_get_max_threads();
    if (max_t <= 1 || work < min_per_thread * 2) return 1;
    int want = static_cast<int>(work / min_per_thread);
    return std::max(1, std::min(max_t, std::min(want, 16)));
}

// Fast stateless splitmix64-based uniform float in [0, 1) for thread-safe inverted dropout
inline float dropout_rand_u01(uint64_t seed, uint64_t idx) {
    uint64_t z = seed + idx * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return static_cast<float>((z >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
}

inline void adamw_update_vec(
    float* __restrict w,
    const float* __restrict g,
    float* __restrict m,
    float* __restrict v,
    int64_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float bc1,
    float bc2
) {
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;
    const float wd_scale = 1.0f - lr * weight_decay;
    #pragma omp simd
    for (int64_t i = 0; i < n; ++i) {
        const float gi = g[i];
        const float mi = beta1 * m[i] + one_m_b1 * gi;
        const float vi = beta2 * v[i] + one_m_b2 * gi * gi;
        m[i] = mi;
        v[i] = vi;
        const float m_hat = mi / bc1;
        const float v_hat = vi / bc2;
        w[i] = w[i] * wd_scale - lr * m_hat / (std::sqrt(v_hat) + eps);
    }
}

}  // namespace

extern "C" {

// Batch pack_choice_features for N questions, each with K choices and F raw features.
// mode == 0 ("full"):        out shape (N, K, 4*F + 2)
// mode == 1 ("compact_neg"): out shape (N, K, 3*F + 2)
BTRAIN_API int pack_choice_features_batch_f32(
    int64_t n_questions,
    int32_t k_choices,
    int32_t f_dim,
    const float* __restrict raw_in,       // (N, K, F)
    const uint8_t* __restrict is_negated, // (N,) or nullptr
    int32_t mode,                         // 0 = full, 1 = compact_neg
    float* __restrict out                 // (N, K, out_dim)
) {
    if (n_questions < 0 || k_choices <= 0 || f_dim <= 0 || !raw_in || !out) return -1;
    const int32_t out_dim = (mode == 1) ? (3 * f_dim + 2) : (4 * f_dim + 2);
    const float inv_k = 1.0f / static_cast<float>(k_choices);
    const float log_k = std::log(static_cast<float>(std::max(k_choices, 2)));
    const float k_div_8 = static_cast<float>(k_choices) / 8.0f;

    const int t_pack = pick_threads(n_questions, 64);
    #pragma omp parallel for schedule(static) num_threads(t_pack) if(t_pack > 1)
    for (int64_t q = 0; q < n_questions; ++q) {
        const float* a = raw_in + q * k_choices * f_dim;
        float* dst = out + q * k_choices * out_dim;
        const float neg = (is_negated && is_negated[q]) ? 1.0f : 0.0f;

        std::vector<float> col_vals(static_cast<size_t>(k_choices));
        std::vector<int32_t> order(static_cast<size_t>(k_choices));
        std::vector<float> z_mat(static_cast<size_t>(k_choices * f_dim));

        for (int32_t f = 0; f < f_dim; ++f) {
            float sum = 0.0f;
            for (int32_t c = 0; c < k_choices; ++c) {
                const float v = a[c * f_dim + f];
                col_vals[static_cast<size_t>(c)] = v;
                sum += v;
            }
            const float mu = sum * inv_k;
            float var = 0.0f;
            for (int32_t c = 0; c < k_choices; ++c) {
                const float d = col_vals[static_cast<size_t>(c)] - mu;
                var += d * d;
            }
            const float std_raw = std::sqrt(var * inv_k);

            if (mode == 1) {
                const float sd = std_raw + 1e-3f;
                const float inv_sd = 1.0f / sd;
                for (int32_t c = 0; c < k_choices; ++c) {
                    const float v = col_vals[static_cast<size_t>(c)];
                    const float zv = (v - mu) * inv_sd;
                    float* row = dst + c * out_dim;
                    row[f] = zv;
                    row[f_dim + f] = zv * neg;
                    row[2 * f_dim + f] = std::log1p(std::abs(v));
                }
            } else {
                const float sd = std::max(std_raw, 1e-5f);
                const float inv_sd = 1.0f / sd;
                float best = col_vals[0];
                float second = -1e30f;
                if (k_choices >= 2) {
                    best = -1e30f;
                    for (int32_t c = 0; c < k_choices; ++c) {
                        const float v = col_vals[static_cast<size_t>(c)];
                        if (v >= best) {
                            second = best;
                            best = v;
                        } else if (v > second) {
                            second = v;
                        }
                    }
                }
                // argsort for ranks
                std::iota(order.begin(), order.end(), 0);
                std::stable_sort(order.begin(), order.end(), [&](int32_t i, int32_t j) {
                    return col_vals[static_cast<size_t>(i)] < col_vals[static_cast<size_t>(j)];
                });
                const float inv_km1 = (k_choices >= 2) ? (1.0f / static_cast<float>(k_choices - 1)) : 0.0f;
                for (int32_t r = 0; r < k_choices; ++r) {
                    const int32_t c = order[static_cast<size_t>(r)];
                    const float v = col_vals[static_cast<size_t>(c)];
                    const float zv = clamp_f((v - mu) * inv_sd, -4.0f, 4.0f);
                    z_mat[static_cast<size_t>(c * f_dim + f)] = zv;
                    const float slog = (v > 0.0f ? 1.0f : (v < 0.0f ? -1.0f : 0.0f)) * std::log1p(std::abs(v));
                    float marg = 0.0f;
                    if (k_choices >= 2) {
                        const float gap_max = clamp_f((v - best) * inv_sd, -6.0f, 0.0f);
                        const bool is_top = (v >= best - 1e-7f);
                        marg = clamp_f(is_top ? ((v - second) * inv_sd) : gap_max, -6.0f, 6.0f);
                    }
                    float* row = dst + c * out_dim;
                    row[f] = zv;
                    row[f_dim + f] = slog;
                    row[2 * f_dim + f] = marg;
                    row[3 * f_dim + f] = static_cast<float>(r) * inv_km1;
                }
            }
        }

        if (mode == 1) {
            for (int32_t c = 0; c < k_choices; ++c) {
                float* row = dst + c * out_dim;
                row[3 * f_dim] = neg;
                row[3 * f_dim + 1] = k_div_8;
            }
        } else {
            float top_gap = 0.0f;
            if (k_choices >= 2) {
                float gap_sum = 0.0f;
                for (int32_t f = 0; f < f_dim; ++f) {
                    float z1 = -1e30f, z2 = -1e30f;
                    for (int32_t c = 0; c < k_choices; ++c) {
                        const float zv = z_mat[static_cast<size_t>(c * f_dim + f)];
                        if (zv >= z1) {
                            z2 = z1;
                            z1 = zv;
                        } else if (zv > z2) {
                            z2 = zv;
                        }
                    }
                    gap_sum += (z1 - z2);
                }
                top_gap = gap_sum / static_cast<float>(f_dim);
            }
            for (int32_t c = 0; c < k_choices; ++c) {
                float* row = dst + c * out_dim;
                row[4 * f_dim] = log_k;
                row[4 * f_dim + 1] = top_gap;
            }
        }
    }
    return 0;
}

// CompactDaoNet layout (matches daxy_dao.brain2.cortex_dao.CompactDaoNet):
//   fc1:  W1 (H, D), b1 (H)
//   head: w_head (H), b_head (1)
//   yin:  w_yin (H),  b_yin (1)
//   yang: w_yang (H), b_yang (1)
// Forward per row x (D):
//   pre = x @ W1^T + b1  (H)
//   u = gelu(pre)
//   score = dot(u, w_head) + b_head + 0.1 * (sigmoid(dot(u, w_yin) + b_yin) - sigmoid(dot(u, w_yang) + b_yang))

struct CompactDaoParams {
    int32_t in_dim;
    int32_t hidden;
    int32_t ablate_yin;
    int32_t ablate_yang;
    int32_t ablate_proto;
    float* W1;      // (H, D)
    float* b1;      // (H,)
    float* w_head;  // (H,)
    float* b_head;  // (1,)
    float* w_yin;   // (H,)
    float* b_yin;   // (1,)
    float* w_yang;  // (H,)
    float* b_yang;  // (1,)
};

BTRAIN_API int compact_dao_forward_batch_f32(
    const CompactDaoParams* p,
    int64_t n_rows,
    const float* __restrict x,  // (n_rows, D)
    float* __restrict out       // (n_rows,)
) {
    if (!p || !x || !out || n_rows < 0) return -1;
    const int32_t D = p->in_dim;
    const int32_t H = p->hidden;
    const bool use_yin = !(p->ablate_yin || p->ablate_proto);
    const bool use_yang = !(p->ablate_yang || p->ablate_proto);
    const float b_head = p->b_head[0];
    const float b_yin = p->b_yin[0];
    const float b_yang = p->b_yang[0];

    const int t_inf = pick_threads(n_rows * H, 4096);
    #pragma omp parallel for schedule(static) num_threads(t_inf) if(t_inf > 1)
    for (int64_t r = 0; r < n_rows; ++r) {
        const float* xr = x + r * D;
        float s_head = b_head;
        float s_yin = b_yin;
        float s_yang = b_yang;
        for (int32_t h = 0; h < H; ++h) {
            const float* w1_row = p->W1 + static_cast<size_t>(h) * D;
            float acc = p->b1[h];
            #pragma omp simd reduction(+:acc)
            for (int32_t d = 0; d < D; ++d) {
                acc += xr[d] * w1_row[d];
            }
            const float u = gelu_exact(acc);
            s_head += u * p->w_head[h];
            if (use_yin) s_yin += u * p->w_yin[h];
            if (use_yang) s_yang += u * p->w_yang[h];
        }
        const float yin_v = use_yin ? sigmoid_f(s_yin) : 0.0f;
        const float yang_v = use_yang ? sigmoid_f(s_yang) : 0.0f;
        out[r] = s_head + 0.1f * (yin_v - yang_v);
    }
    return 0;
}

// Fused Forward + CrossEntropy (optional sample_weights & inverted dropout) + Backward + GradClip + AdamW.
// Returns weighted mean cross-entropy loss.
BTRAIN_API float compact_dao_train_step_f32(
    CompactDaoParams* p,
    CompactDaoParams* m_state,
    CompactDaoParams* v_state,
    int64_t batch_size,
    int32_t k_choices,
    const float* __restrict x,             // (B * K, D)
    const int64_t* __restrict y,           // (B,) in [0, K-1]
    const float* __restrict sample_weights,// (B,) or nullptr
    int32_t step_idx,                      // 1-based AdamW step
    float lr,
    float weight_decay,
    float max_grad_norm,
    float dropout,
    uint64_t rng_seed,
    float beta1,
    float beta2,
    float eps
) {
    if (!p || !m_state || !v_state || !x || !y || batch_size <= 0 || k_choices <= 0) return 0.0f;
    const int32_t D = p->in_dim;
    const int32_t H = p->hidden;
    const bool use_yin = !(p->ablate_yin || p->ablate_proto);
    const bool use_yang = !(p->ablate_yang || p->ablate_proto);
    const bool use_drop = (dropout > 0.0f && dropout < 1.0f);
    const float drop_scale = use_drop ? (1.0f / (1.0f - dropout)) : 1.0f;
    const int64_t n_rows = batch_size * k_choices;

    std::vector<float> pre_buf(static_cast<size_t>(n_rows * H));
    std::vector<float> u_buf(static_cast<size_t>(n_rows * H));
    std::vector<uint8_t> drop_mask(use_drop ? static_cast<size_t>(n_rows * H) : 0, 1);
    std::vector<float> yin_buf(static_cast<size_t>(n_rows), 0.0f);
    std::vector<float> yang_buf(static_cast<size_t>(n_rows), 0.0f);
    std::vector<float> logits(static_cast<size_t>(n_rows));
    std::vector<float> dlogits(static_cast<size_t>(n_rows));

    const float b_head = p->b_head[0];
    const float b_yin = p->b_yin[0];
    const float b_yang = p->b_yang[0];

    // 1. Forward
    const int t_fwd = pick_threads(n_rows * H, 4096);
    #pragma omp parallel for schedule(static) num_threads(t_fwd) if(t_fwd > 1)
    for (int64_t r = 0; r < n_rows; ++r) {
        const float* xr = x + r * D;
        float* pre_r = pre_buf.data() + r * H;
        float* u_r = u_buf.data() + r * H;
        uint8_t* dm_r = use_drop ? (drop_mask.data() + r * H) : nullptr;
        float s_head = b_head;
        float s_yin = b_yin;
        float s_yang = b_yang;
        for (int32_t h = 0; h < H; ++h) {
            const float* w1_row = p->W1 + static_cast<size_t>(h) * D;
            float acc = p->b1[h];
            #pragma omp simd reduction(+:acc)
            for (int32_t d = 0; d < D; ++d) {
                acc += xr[d] * w1_row[d];
            }
            float u = gelu_exact(acc);
            if (use_drop) {
                const uint8_t keep = (dropout_rand_u01(rng_seed, static_cast<uint64_t>(r * H + h)) >= dropout) ? 1 : 0;
                dm_r[h] = keep;
                u = keep ? (u * drop_scale) : 0.0f;
            }
            pre_r[h] = acc;
            u_r[h] = u;
            s_head += u * p->w_head[h];
            if (use_yin) s_yin += u * p->w_yin[h];
            if (use_yang) s_yang += u * p->w_yang[h];
        }
        const float yin_v = use_yin ? sigmoid_f(s_yin) : 0.0f;
        const float yang_v = use_yang ? sigmoid_f(s_yang) : 0.0f;
        yin_buf[static_cast<size_t>(r)] = yin_v;
        yang_buf[static_cast<size_t>(r)] = yang_v;
        logits[static_cast<size_t>(r)] = s_head + 0.1f * (yin_v - yang_v);
    }

    // 2. Softmax + weighted CrossEntropy loss & dlogits
    double w_sum = 0.0;
    if (sample_weights) {
        for (int64_t b = 0; b < batch_size; ++b) w_sum += static_cast<double>(sample_weights[b]);
        if (w_sum < 1e-6) w_sum = 1e-6;
    } else {
        w_sum = static_cast<double>(batch_size);
    }
    const float inv_wsum = static_cast<float>(1.0 / w_sum);
    double total_loss = 0.0;
    const int t_ce = pick_threads(batch_size, 256);
    #pragma omp parallel for schedule(static) reduction(+:total_loss) num_threads(t_ce) if(t_ce > 1)
    for (int64_t b = 0; b < batch_size; ++b) {
        const int64_t off = b * k_choices;
        const float wb = sample_weights ? sample_weights[b] : 1.0f;
        const float scale_b = wb * inv_wsum;
        float mx = logits[static_cast<size_t>(off)];
        for (int32_t c = 1; c < k_choices; ++c) {
            mx = std::max(mx, logits[static_cast<size_t>(off + c)]);
        }
        float sum_exp = 0.0f;
        for (int32_t c = 0; c < k_choices; ++c) {
            const float e = std::exp(logits[static_cast<size_t>(off + c)] - mx);
            dlogits[static_cast<size_t>(off + c)] = e;
            sum_exp += e;
        }
        const float inv_s = 1.0f / sum_exp;
        const int64_t target = y[b];
        for (int32_t c = 0; c < k_choices; ++c) {
            const float prob = dlogits[static_cast<size_t>(off + c)] * inv_s;
            dlogits[static_cast<size_t>(off + c)] = (prob - (c == target ? 1.0f : 0.0f)) * scale_b;
        }
        total_loss += static_cast<double>(wb) * static_cast<double>(std::log(sum_exp) - (logits[static_cast<size_t>(off + target)] - mx));
    }

    // 3. Backward pass (parallel over hidden units H, zero atomics / zero thread-local reductions)
    std::vector<float> gW1(static_cast<size_t>(H * D), 0.0f);
    std::vector<float> gb1(static_cast<size_t>(H), 0.0f);
    std::vector<float> gw_head(static_cast<size_t>(H), 0.0f);
    std::vector<float> gw_yin(static_cast<size_t>(H), 0.0f);
    std::vector<float> gw_yang(static_cast<size_t>(H), 0.0f);
    std::vector<float> d_yin_buf(static_cast<size_t>(n_rows), 0.0f);
    std::vector<float> d_yang_buf(static_cast<size_t>(n_rows), 0.0f);

    float gb_head = 0.0f;
    float gb_yin = 0.0f;
    float gb_yang = 0.0f;
    for (int64_t r = 0; r < n_rows; ++r) {
        const float dl = dlogits[static_cast<size_t>(r)];
        gb_head += dl;
        if (use_yin) {
            const float yv = yin_buf[static_cast<size_t>(r)];
            const float dy = dl * 0.1f * yv * (1.0f - yv);
            d_yin_buf[static_cast<size_t>(r)] = dy;
            gb_yin += dy;
        }
        if (use_yang) {
            const float nv = yang_buf[static_cast<size_t>(r)];
            const float dn = -dl * 0.1f * nv * (1.0f - nv);
            d_yang_buf[static_cast<size_t>(r)] = dn;
            gb_yang += dn;
        }
    }

    const int t_bwd = pick_threads(static_cast<int64_t>(H) * n_rows, 8192);
    #pragma omp parallel for schedule(static) num_threads(t_bwd) if(t_bwd > 1)
    for (int32_t h = 0; h < H; ++h) {
        float gwh = 0.0f;
        float gwy = 0.0f;
        float gwn = 0.0f;
        float gbh = 0.0f;
        const float wh = p->w_head[h];
        const float wy = p->w_yin[h];
        const float wn = p->w_yang[h];
        float* gw1_row = gW1.data() + static_cast<size_t>(h) * D;

        for (int64_t r = 0; r < n_rows; ++r) {
            const float dl = dlogits[static_cast<size_t>(r)];
            const float uh = u_buf[static_cast<size_t>(r * H + h)];
            const float dy = d_yin_buf[static_cast<size_t>(r)];
            const float dn = d_yang_buf[static_cast<size_t>(r)];
            gwh += dl * uh;
            if (use_yin) gwy += dy * uh;
            if (use_yang) gwn += dn * uh;

            float du = dl * wh;
            if (use_yin) du += dy * wy;
            if (use_yang) du += dn * wn;
            if (use_drop) {
                du = drop_mask[static_cast<size_t>(r * H + h)] ? (du * drop_scale) : 0.0f;
            }
            const float dpre = du * gelu_exact_grad(pre_buf[static_cast<size_t>(r * H + h)]);
            gbh += dpre;

            const float* xr = x + r * D;
            #pragma omp simd
            for (int32_t d = 0; d < D; ++d) {
                gw1_row[d] += dpre * xr[d];
            }
        }
        gw_head[static_cast<size_t>(h)] = gwh;
        gw_yin[static_cast<size_t>(h)] = gwy;
        gw_yang[static_cast<size_t>(h)] = gwn;
        gb1[static_cast<size_t>(h)] = gbh;
    }

    // 4. Global gradient norm clipping
    if (max_grad_norm > 0.0f) {
        double norm_sq = static_cast<double>(gb_head * gb_head + gb_yin * gb_yin + gb_yang * gb_yang);
        for (float v : gW1) norm_sq += static_cast<double>(v * v);
        for (float v : gb1) norm_sq += static_cast<double>(v * v);
        for (float v : gw_head) norm_sq += static_cast<double>(v * v);
        for (float v : gw_yin) norm_sq += static_cast<double>(v * v);
        for (float v : gw_yang) norm_sq += static_cast<double>(v * v);
        const float norm = static_cast<float>(std::sqrt(norm_sq));
        if (norm > max_grad_norm) {
            const float scale = max_grad_norm / (norm + 1e-6f);
            for (float& v : gW1) v *= scale;
            for (float& v : gb1) v *= scale;
            for (float& v : gw_head) v *= scale;
            for (float& v : gw_yin) v *= scale;
            for (float& v : gw_yang) v *= scale;
            gb_head *= scale;
            gb_yin *= scale;
            gb_yang *= scale;
        }
    }

    // 5. AdamW update
    const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step_idx));
    const float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step_idx));
    adamw_update_vec(p->W1, gW1.data(), m_state->W1, v_state->W1, static_cast<int64_t>(H) * D, lr, beta1, beta2, eps, weight_decay, bc1, bc2);
    adamw_update_vec(p->b1, gb1.data(), m_state->b1, v_state->b1, H, lr, beta1, beta2, eps, weight_decay, bc1, bc2);
    adamw_update_vec(p->w_head, gw_head.data(), m_state->w_head, v_state->w_head, H, lr, beta1, beta2, eps, weight_decay, bc1, bc2);
    adamw_update_vec(p->b_head, &gb_head, m_state->b_head, v_state->b_head, 1, lr, beta1, beta2, eps, weight_decay, bc1, bc2);
    if (use_yin) {
        adamw_update_vec(p->w_yin, gw_yin.data(), m_state->w_yin, v_state->w_yin, H, lr, beta1, beta2, eps, weight_decay, bc1, bc2);
        adamw_update_vec(p->b_yin, &gb_yin, m_state->b_yin, v_state->b_yin, 1, lr, beta1, beta2, eps, weight_decay, bc1, bc2);
    }
    if (use_yang) {
        adamw_update_vec(p->w_yang, gw_yang.data(), m_state->w_yang, v_state->w_yang, H, lr, beta1, beta2, eps, weight_decay, bc1, bc2);
        adamw_update_vec(p->b_yang, &gb_yang, m_state->b_yang, v_state->b_yang, 1, lr, beta1, beta2, eps, weight_decay, bc1, bc2);
    }

    return static_cast<float>(total_loss * inv_wsum);
}

// Accumulate diagonal EWC Fisher information (squared gradients of CrossEntropy) over one mini-batch.
BTRAIN_API int compact_dao_accum_fisher_f32(
    const CompactDaoParams* p,
    CompactDaoParams* fisher_acc,
    int64_t batch_size,
    int32_t k_choices,
    const float* __restrict x,   // (B * K, D)
    const int64_t* __restrict y  // (B,)
) {
    if (!p || !fisher_acc || !x || !y || batch_size <= 0 || k_choices <= 0) return -1;
    const int32_t D = p->in_dim;
    const int32_t H = p->hidden;
    const bool use_yin = !(p->ablate_yin || p->ablate_proto);
    const bool use_yang = !(p->ablate_yang || p->ablate_proto);
    const int64_t n_rows = batch_size * k_choices;

    std::vector<float> pre_buf(static_cast<size_t>(n_rows * H));
    std::vector<float> u_buf(static_cast<size_t>(n_rows * H));
    std::vector<float> yin_buf(static_cast<size_t>(n_rows), 0.0f);
    std::vector<float> yang_buf(static_cast<size_t>(n_rows), 0.0f);
    std::vector<float> logits(static_cast<size_t>(n_rows));
    std::vector<float> dlogits(static_cast<size_t>(n_rows));

    const float b_head = p->b_head[0];
    const float b_yin = p->b_yin[0];
    const float b_yang = p->b_yang[0];

    const int t_fwd = pick_threads(n_rows * H, 4096);
    #pragma omp parallel for schedule(static) num_threads(t_fwd) if(t_fwd > 1)
    for (int64_t r = 0; r < n_rows; ++r) {
        const float* xr = x + r * D;
        float* pre_r = pre_buf.data() + r * H;
        float* u_r = u_buf.data() + r * H;
        float s_head = b_head;
        float s_yin = b_yin;
        float s_yang = b_yang;
        for (int32_t h = 0; h < H; ++h) {
            const float* w1_row = p->W1 + static_cast<size_t>(h) * D;
            float acc = p->b1[h];
            #pragma omp simd reduction(+:acc)
            for (int32_t d = 0; d < D; ++d) acc += xr[d] * w1_row[d];
            const float u = gelu_exact(acc);
            pre_r[h] = acc;
            u_r[h] = u;
            s_head += u * p->w_head[h];
            if (use_yin) s_yin += u * p->w_yin[h];
            if (use_yang) s_yang += u * p->w_yang[h];
        }
        const float yin_v = use_yin ? sigmoid_f(s_yin) : 0.0f;
        const float yang_v = use_yang ? sigmoid_f(s_yang) : 0.0f;
        yin_buf[static_cast<size_t>(r)] = yin_v;
        yang_buf[static_cast<size_t>(r)] = yang_v;
        logits[static_cast<size_t>(r)] = s_head + 0.1f * (yin_v - yang_v);
    }

    const float inv_b = 1.0f / static_cast<float>(batch_size);
    #pragma omp parallel for schedule(static) if(batch_size >= 64)
    for (int64_t b = 0; b < batch_size; ++b) {
        const int64_t off = b * k_choices;
        float mx = logits[static_cast<size_t>(off)];
        for (int32_t c = 1; c < k_choices; ++c) mx = std::max(mx, logits[static_cast<size_t>(off + c)]);
        float sum_exp = 0.0f;
        for (int32_t c = 0; c < k_choices; ++c) {
            const float e = std::exp(logits[static_cast<size_t>(off + c)] - mx);
            dlogits[static_cast<size_t>(off + c)] = e;
            sum_exp += e;
        }
        const float inv_s = 1.0f / sum_exp;
        const int64_t target = y[b];
        for (int32_t c = 0; c < k_choices; ++c) {
            const float prob = dlogits[static_cast<size_t>(off + c)] * inv_s;
            dlogits[static_cast<size_t>(off + c)] = (prob - (c == target ? 1.0f : 0.0f)) * inv_b;
        }
    }

    std::vector<float> d_yin_buf(static_cast<size_t>(n_rows), 0.0f);
    std::vector<float> d_yang_buf(static_cast<size_t>(n_rows), 0.0f);
    float gb_head = 0.0f, gb_yin = 0.0f, gb_yang = 0.0f;
    for (int64_t r = 0; r < n_rows; ++r) {
        const float dl = dlogits[static_cast<size_t>(r)];
        gb_head += dl;
        if (use_yin) {
            const float yv = yin_buf[static_cast<size_t>(r)];
            const float dy = dl * 0.1f * yv * (1.0f - yv);
            d_yin_buf[static_cast<size_t>(r)] = dy;
            gb_yin += dy;
        }
        if (use_yang) {
            const float nv = yang_buf[static_cast<size_t>(r)];
            const float dn = -dl * 0.1f * nv * (1.0f - nv);
            d_yang_buf[static_cast<size_t>(r)] = dn;
            gb_yang += dn;
        }
    }
    fisher_acc->b_head[0] += gb_head * gb_head;
    if (use_yin) fisher_acc->b_yin[0] += gb_yin * gb_yin;
    if (use_yang) fisher_acc->b_yang[0] += gb_yang * gb_yang;

    #pragma omp parallel for schedule(static) if(H >= 16 && n_rows >= 64)
    for (int32_t h = 0; h < H; ++h) {
        float gwh = 0.0f, gwy = 0.0f, gwn = 0.0f, gbh = 0.0f;
        const float wh = p->w_head[h], wy = p->w_yin[h], wn = p->w_yang[h];
        std::vector<float> gw1_row(static_cast<size_t>(D), 0.0f);
        for (int64_t r = 0; r < n_rows; ++r) {
            const float dl = dlogits[static_cast<size_t>(r)];
            const float uh = u_buf[static_cast<size_t>(r * H + h)];
            const float dy = d_yin_buf[static_cast<size_t>(r)];
            const float dn = d_yang_buf[static_cast<size_t>(r)];
            gwh += dl * uh;
            if (use_yin) gwy += dy * uh;
            if (use_yang) gwn += dn * uh;
            float du = dl * wh;
            if (use_yin) du += dy * wy;
            if (use_yang) du += dn * wn;
            const float dpre = du * gelu_exact_grad(pre_buf[static_cast<size_t>(r * H + h)]);
            gbh += dpre;
            const float* xr = x + r * D;
            #pragma omp simd
            for (int32_t d = 0; d < D; ++d) gw1_row[static_cast<size_t>(d)] += dpre * xr[d];
        }
        fisher_acc->w_head[h] += gwh * gwh;
        if (use_yin) fisher_acc->w_yin[h] += gwy * gwy;
        if (use_yang) fisher_acc->w_yang[h] += gwn * gwn;
        fisher_acc->b1[h] += gbh * gbh;
        float* fw1_row = fisher_acc->W1 + static_cast<size_t>(h) * D;
        #pragma omp simd
        for (int32_t d = 0; d < D; ++d) fw1_row[d] += gw1_row[static_cast<size_t>(d)] * gw1_row[static_cast<size_t>(d)];
    }
    return 0;
}

}  // extern "C"
