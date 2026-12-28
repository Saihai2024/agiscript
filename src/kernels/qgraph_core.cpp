// AGI Script 5.0 Native C++23 / OpenMP Graph Quantum Kernel (_qgraph_core.so)
// Provides multi-core No-GIL CSR light-cone contraction for QAOA Max-Cut.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>
#include <vector>

#ifdef _MSC_VER
#include <intrin.h>
#endif

#ifdef _WIN32
#define QGRAPH_API __declspec(dllexport)
#else
#define QGRAPH_API
#endif

namespace {
inline int qg_pick_threads(int64_t work, int64_t min_per_thread) {
    int max_t = omp_get_max_threads();
    if (max_t <= 1 || work < min_per_thread * 2) return 1;
    int want = static_cast<int>(work / min_per_thread);
    return std::max(1, std::min(max_t, std::min(want, 16)));
}
}  // namespace

extern "C" QGRAPH_API double qaoa_maxcut_csr_f64(
    int64_t n,
    int64_t num_edges,
    const int32_t* __restrict edge_u,
    const int32_t* __restrict edge_v,
    const double* __restrict edge_w,
    const int32_t* __restrict row_ptr,
    const int32_t* __restrict col_idx,
    const double* __restrict col_w,
    double gamma,
    double beta
) {
    (void)n;
    const double s2b = std::sin(2.0 * beta);
    const double s2b_sq = s2b * s2b;
    const double s4b = std::sin(4.0 * beta);
    double total = 0.0;

    const int t_edges = qg_pick_threads(num_edges, 256);
    #pragma omp parallel for schedule(static) reduction(+:total) num_threads(t_edges) if(t_edges > 1)
    for (int64_t e = 0; e < num_edges; ++e) {
        const int32_t u = edge_u[e];
        const int32_t v = edge_v[e];
        const double w = edge_w[e];

        const int32_t u_beg = row_ptr[u];
        const int32_t u_end = row_ptr[u + 1];
        const int32_t v_beg = row_ptr[v];
        const int32_t v_end = row_ptr[v + 1];

        double prod_u = 1.0;
        for (int32_t p = u_beg; p < u_end; ++p) {
            if (col_idx[p] != v) {
                prod_u *= std::cos(gamma * col_w[p]);
            }
        }

        double prod_v = 1.0;
        for (int32_t p = v_beg; p < v_end; ++p) {
            if (col_idx[p] != u) {
                prod_v *= std::cos(gamma * col_w[p]);
            }
        }

        const double term1 = -0.5 * s4b * std::sin(gamma * w) * (prod_u + prod_v);

        // Two-pointer merge over sorted neighbor lists of u and v
        double prod_minus = 1.0;
        double prod_plus = 1.0;
        int32_t pu = u_beg;
        int32_t pv = v_beg;
        while (pu < u_end && pv < v_end) {
            const int32_t ku = col_idx[pu];
            const int32_t kv = col_idx[pv];
            if (ku == v) {
                ++pu;
                continue;
            }
            if (kv == u) {
                ++pv;
                continue;
            }
            if (ku == kv) {
                const double wu = col_w[pu];
                const double wv = col_w[pv];
                prod_minus *= std::cos(gamma * (wu - wv));
                prod_plus *= std::cos(gamma * (wu + wv));
                ++pu;
                ++pv;
            } else if (ku < kv) {
                const double c = std::cos(gamma * col_w[pu]);
                prod_minus *= c;
                prod_plus *= c;
                ++pu;
            } else {
                const double c = std::cos(gamma * col_w[pv]);
                prod_minus *= c;
                prod_plus *= c;
                ++pv;
            }
        }
        while (pu < u_end) {
            if (col_idx[pu] != v) {
                const double c = std::cos(gamma * col_w[pu]);
                prod_minus *= c;
                prod_plus *= c;
            }
            ++pu;
        }
        while (pv < v_end) {
            if (col_idx[pv] != u) {
                const double c = std::cos(gamma * col_w[pv]);
                prod_minus *= c;
                prod_plus *= c;
            }
            ++pv;
        }

        const double term2 = 0.5 * s2b_sq * (prod_minus - prod_plus);
        const double zz_uv = term1 + term2;
        total += 0.5 * w * (1.0 - zz_uv);
    }
    return total;
}

// Direct edge-list entrypoint: builds deduplicated sorted CSR in C++ to eliminate Python loop overhead.
extern "C" QGRAPH_API double qaoa_maxcut_edges_f64(
    int64_t n,
    int64_t raw_m,
    const int32_t* __restrict raw_u,
    const int32_t* __restrict raw_v,
    const double* __restrict raw_w,
    double gamma,
    double beta
) {
    if (n <= 0 || raw_m <= 0) return 0.0;
    std::vector<int32_t> deg(static_cast<size_t>(n), 0);
    for (int64_t i = 0; i < raw_m; ++i) {
        int32_t u = raw_u[i], v = raw_v[i];
        if (u != v) {
            deg[u]++;
            deg[v]++;
        }
    }
    std::vector<int32_t> row_ptr(static_cast<size_t>(n) + 1, 0);
    for (int64_t i = 0; i < n; ++i) row_ptr[i + 1] = row_ptr[i] + deg[i];
    const int32_t nnz_raw = row_ptr[n];
    if (nnz_raw == 0) return 0.0;

    struct Adj { int32_t v; double w; };
    std::vector<Adj> buf(static_cast<size_t>(nnz_raw));
    std::vector<int32_t> cur(row_ptr.begin(), row_ptr.begin() + n);
    for (int64_t i = 0; i < raw_m; ++i) {
        int32_t u = raw_u[i], v = raw_v[i];
        if (u == v) continue;
        double w = raw_w[i];
        buf[cur[u]++] = {v, w};
        buf[cur[v]++] = {u, w};
    }

    // Sort & merge parallel edges per vertex
    std::vector<int32_t> new_deg(static_cast<size_t>(n), 0);
    #pragma omp parallel for schedule(static) if(n >= 1024)
    for (int64_t u = 0; u < n; ++u) {
        int32_t beg = row_ptr[u], end = row_ptr[u + 1];
        if (beg == end) continue;
        std::sort(buf.begin() + beg, buf.begin() + end, [](const Adj& a, const Adj& b) { return a.v < b.v; });
        int32_t write = beg;
        for (int32_t p = beg + 1; p < end; ++p) {
            if (buf[p].v == buf[write].v) {
                buf[write].w += buf[p].w;
            } else {
                buf[++write] = buf[p];
            }
        }
        new_deg[u] = (write - beg) + 1;
    }

    std::vector<int32_t> csr_ptr(static_cast<size_t>(n) + 1, 0);
    for (int64_t i = 0; i < n; ++i) csr_ptr[i + 1] = csr_ptr[i] + new_deg[i];
    const int32_t nnz = csr_ptr[n];
    std::vector<int32_t> col_idx(static_cast<size_t>(nnz));
    std::vector<double> col_w(static_cast<size_t>(nnz));
    std::vector<int32_t> edge_u;
    std::vector<int32_t> edge_v;
    std::vector<double> edge_w;
    edge_u.reserve(static_cast<size_t>(nnz / 2));
    edge_v.reserve(static_cast<size_t>(nnz / 2));
    edge_w.reserve(static_cast<size_t>(nnz / 2));

    for (int64_t u = 0; u < n; ++u) {
        int32_t src_beg = row_ptr[u];
        int32_t dst_beg = csr_ptr[u];
        int32_t cnt = new_deg[u];
        for (int32_t k = 0; k < cnt; ++k) {
            int32_t v = buf[src_beg + k].v;
            double w = buf[src_beg + k].w;
            col_idx[dst_beg + k] = v;
            col_w[dst_beg + k] = w;
            if (u < v) {
                edge_u.push_back(static_cast<int32_t>(u));
                edge_v.push_back(v);
                edge_w.push_back(w);
            }
        }
    }

    return qaoa_maxcut_csr_f64(
        n,
        static_cast<int64_t>(edge_u.size()),
        edge_u.data(),
        edge_v.data(),
        edge_w.data(),
        csr_ptr.data(),
        col_idx.data(),
        col_w.data(),
        gamma,
        beta
    );
}

// Exact Ising graph tensor-network contraction using Min-Fill elimination order + log-scaling.
// Returns 0 on success, -1 on invalid args, -2 if induced treewidth > 22.
extern "C" QGRAPH_API int contract_ising_f64(
    int64_t n,
    int64_t m,
    const int32_t* __restrict edge_u,
    const int32_t* __restrict edge_v,
    const double* __restrict edge_j,
    const double* __restrict fields,
    double beta,
    double* out_log_val,
    int32_t* out_tw
) {
    if (n <= 0 || m < 0 || !out_log_val || !out_tw) return -1;

    struct Factor {
        std::vector<int32_t> vars;
        std::vector<double> data;
    };

    double max_abs_x = 0.0;
    for (int64_t v = 0; v < n; ++v) {
        const double ax = std::abs(beta * (fields ? fields[v] : 0.0));
        if (ax > max_abs_x) max_abs_x = ax;
    }
    for (int64_t i = 0; i < m; ++i) {
        const int32_t u = edge_u[i];
        const int32_t v = edge_v[i];
        if (u < 0 || u >= n || v < 0 || v >= n) return -1;
        if (u != v) {
            const double ax = std::abs(beta * edge_j[i]);
            if (ax > max_abs_x) max_abs_x = ax;
        }
    }
    const bool log_mode = (max_abs_x > 100.0);

    double log_scale = 0.0;
    std::vector<Factor> factors;
    factors.reserve(static_cast<size_t>(n + m));

    for (int64_t v = 0; v < n; ++v) {
        const double x = beta * (fields ? fields[v] : 0.0);
        if (log_mode) {
            factors.push_back({{static_cast<int32_t>(v)}, {x, -x}});
        } else {
            const double ax = std::abs(x);
            log_scale += ax;
            const double small = std::exp(-2.0 * ax);
            const double a = (x >= 0.0) ? 1.0 : small;
            const double b = (x >= 0.0) ? small : 1.0;
            factors.push_back({{static_cast<int32_t>(v)}, {a, b}});
        }
    }

    std::vector<std::vector<int32_t>> adj(static_cast<size_t>(n));
    for (int64_t i = 0; i < m; ++i) {
        const int32_t u = edge_u[i];
        const int32_t v = edge_v[i];
        const double j = edge_j[i];
        if (u == v) {
            log_scale += beta * j;
            continue;
        }
        adj[u].push_back(v);
        adj[v].push_back(u);
        const double x = beta * j;
        if (log_mode) {
            factors.push_back({{u, v}, {x, -x, -x, x}});
        } else {
            const double ax = std::abs(x);
            log_scale += ax;
            const double small = std::exp(-2.0 * ax);
            const double diag = (x >= 0.0) ? 1.0 : small;
            const double off = (x >= 0.0) ? small : 1.0;
            factors.push_back({{u, v}, {diag, off, off, diag}});
        }
    }

    for (int64_t u = 0; u < n; ++u) {
        auto& nb = adj[u];
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    }

    // Min-Fill elimination order
    std::vector<uint8_t> alive(static_cast<size_t>(n), 1);
    std::vector<int32_t> order;
    order.reserve(static_cast<size_t>(n));
    int32_t tw = 0;

    for (int64_t step = 0; step < n; ++step) {
        int32_t best_v = -1;
        int64_t best_fill = INT64_MAX;
        int32_t best_deg = INT32_MAX;
        for (int32_t v = 0; v < n; ++v) {
            if (!alive[v]) continue;
            const auto& nb = adj[v];
            const int32_t deg = static_cast<int32_t>(nb.size());
            int64_t fill = 0;
            for (int32_t i = 0; i < deg; ++i) {
                const auto& nbi = adj[nb[i]];
                for (int32_t j = i + 1; j < deg; ++j) {
                    if (!std::binary_search(nbi.begin(), nbi.end(), nb[j])) {
                        ++fill;
                    }
                }
            }
            if (fill < best_fill || (fill == best_fill && deg < best_deg)) {
                best_fill = fill;
                best_deg = deg;
                best_v = v;
            }
        }
        auto nb = adj[best_v];
        const int32_t deg = static_cast<int32_t>(nb.size());
        if (deg > tw) tw = deg;
        if (tw > 22) return -2;
        // Connect neighbors into a clique
        for (int32_t i = 0; i < deg; ++i) {
            const int32_t u = nb[i];
            auto& nbu = adj[u];
            nbu.erase(std::lower_bound(nbu.begin(), nbu.end(), best_v));
            for (int32_t j = 0; j < deg; ++j) {
                if (i == j) continue;
                const int32_t w = nb[j];
                auto it = std::lower_bound(nbu.begin(), nbu.end(), w);
                if (it == nbu.end() || *it != w) nbu.insert(it, w);
            }
        }
        adj[best_v].clear();
        alive[best_v] = 0;
        order.push_back(best_v);
    }

    // Variable elimination contraction
    for (int32_t v : order) {
        std::vector<Factor> involved;
        std::vector<Factor> rest;
        rest.reserve(factors.size());
        for (auto& f : factors) {
            if (std::find(f.vars.begin(), f.vars.end(), v) != f.vars.end()) {
                involved.push_back(std::move(f));
            } else {
                rest.push_back(std::move(f));
            }
        }
        factors = std::move(rest);
        if (involved.empty()) continue;

        std::vector<int32_t> out_vars;
        for (const auto& f : involved) {
            for (int32_t u : f.vars) {
                if (u != v) out_vars.push_back(u);
            }
        }
        std::sort(out_vars.begin(), out_vars.end());
        out_vars.erase(std::unique(out_vars.begin(), out_vars.end()), out_vars.end());
        const int32_t k_out = static_cast<int32_t>(out_vars.size());
        if (k_out > 22) return -2;

        // Precompute bit positions in out_vars for each involved factor
        // A variable equal to v gets position -1.
        std::vector<std::vector<int32_t>> f_pos(involved.size());
        for (size_t fi = 0; fi < involved.size(); ++fi) {
            const auto& fv = involved[fi].vars;
            f_pos[fi].resize(fv.size());
            for (size_t d = 0; d < fv.size(); ++d) {
                if (fv[d] == v) {
                    f_pos[fi][d] = -1;
                } else {
                    auto it = std::lower_bound(out_vars.begin(), out_vars.end(), fv[d]);
                    f_pos[fi][d] = static_cast<int32_t>(it - out_vars.begin());
                }
            }
        }

        const size_t out_size = static_cast<size_t>(1) << k_out;
        std::vector<double> out_data(out_size, 0.0);

        if (log_mode) {
            #pragma omp parallel for schedule(static) if(out_size >= 1024)
            for (int64_t mask = 0; mask < static_cast<int64_t>(out_size); ++mask) {
                double s0 = 0.0;
                double s1 = 0.0;
                for (size_t fi = 0; fi < involved.size(); ++fi) {
                    const auto& pos = f_pos[fi];
                    const auto& dat = involved[fi].data;
                    size_t idx0 = 0;
                    size_t idx1 = 0;
                    for (size_t d = 0; d < pos.size(); ++d) {
                        const int32_t p = pos[d];
                        if (p < 0) {
                            idx0 = (idx0 << 1);
                            idx1 = (idx1 << 1) | 1;
                        } else {
                            const size_t bit = static_cast<size_t>((mask >> (k_out - 1 - p)) & 1);
                            idx0 = (idx0 << 1) | bit;
                            idx1 = (idx1 << 1) | bit;
                        }
                    }
                    s0 += dat[idx0];
                    s1 += dat[idx1];
                }
                const double hi = std::max(s0, s1);
                out_data[static_cast<size_t>(mask)] = hi + std::log1p(std::exp(-std::abs(s0 - s1)));
            }
        } else {
            #pragma omp parallel for schedule(static) if(out_size >= 1024)
            for (int64_t mask = 0; mask < static_cast<int64_t>(out_size); ++mask) {
                double prod0 = 1.0;
                double prod1 = 1.0;
                for (size_t fi = 0; fi < involved.size(); ++fi) {
                    const auto& pos = f_pos[fi];
                    const auto& dat = involved[fi].data;
                    size_t idx0 = 0;
                    size_t idx1 = 0;
                    for (size_t d = 0; d < pos.size(); ++d) {
                        const int32_t p = pos[d];
                        if (p < 0) {
                            idx0 = (idx0 << 1);
                            idx1 = (idx1 << 1) | 1;
                        } else {
                            const size_t bit = static_cast<size_t>((mask >> (k_out - 1 - p)) & 1);
                            idx0 = (idx0 << 1) | bit;
                            idx1 = (idx1 << 1) | bit;
                        }
                    }
                    prod0 *= dat[idx0];
                    prod1 *= dat[idx1];
                }
                out_data[static_cast<size_t>(mask)] = prod0 + prod1;
            }
            double mx = 0.0;
            for (size_t i = 0; i < out_size; ++i) {
                const double av = std::abs(out_data[i]);
                if (av > mx) mx = av;
            }
            if (mx > 0.0) {
                log_scale += std::log(mx);
                const double inv_mx = 1.0 / mx;
                for (size_t i = 0; i < out_size; ++i) out_data[i] *= inv_mx;
            }
        }
        factors.push_back({std::move(out_vars), std::move(out_data)});
    }

    if (log_mode) {
        double total_log = log_scale;
        for (const auto& f : factors) total_log += f.data[0];
        *out_log_val = total_log;
    } else {
        double mantissa = 1.0;
        for (const auto& f : factors) {
            mantissa *= f.data[0];
        }
        *out_log_val = (mantissa > 0.0) ? (log_scale + std::log(mantissa)) : -INFINITY;
    }
    *out_tw = tw;
    return 0;
}

// ============================================================================
// GraphState Native 64-bit Bitset Kernels (OpenMP + Hardware Popcount)
// ============================================================================

static inline int popcnt64(uint64_t x) {
#ifdef _MSC_VER
    return static_cast<int>(__popcnt64(x));
#else
    return __builtin_popcountll(x);
#endif
}

static inline int ctz64(uint64_t x) {
#ifdef _MSC_VER
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<int>(idx);
#else
    return __builtin_ctzll(x);
#endif
}

extern "C" QGRAPH_API int graph_state_cz_batch(
    int64_t n,
    int64_t words,
    uint64_t* __restrict adj,
    int64_t m,
    const int32_t* __restrict eu,
    const int32_t* __restrict ev
) {
    if (n <= 0 || words <= 0 || !adj) return -1;
    for (int64_t i = 0; i < m; ++i) {
        const int32_t u = eu[i];
        const int32_t v = ev[i];
        if (u < 0 || u >= n || v < 0 || v >= n || u == v) return -1;
        adj[static_cast<size_t>(u) * words + (v >> 6)] ^= (uint64_t(1) << (v & 63));
        adj[static_cast<size_t>(v) * words + (u >> 6)] ^= (uint64_t(1) << (u & 63));
    }
    return 0;
}

extern "C" QGRAPH_API void graph_state_local_complement(
    int64_t n,
    int64_t words,
    uint64_t* __restrict adj,
    int32_t v
) {
    if (v < 0 || v >= n) return;
    const uint64_t* __restrict row_v = adj + static_cast<size_t>(v) * words;
    std::vector<int32_t> nbs;
    for (int64_t w = 0; w < words; ++w) {
        uint64_t bits = row_v[w];
        while (bits) {
            const int b = ctz64(bits);
            nbs.push_back(static_cast<int32_t>((w << 6) + b));
            bits &= bits - 1;
        }
    }
    const int64_t deg = static_cast<int64_t>(nbs.size());
    #pragma omp parallel for schedule(static) if(deg * words >= 2048)
    for (int64_t i = 0; i < deg; ++i) {
        const int32_t u = nbs[static_cast<size_t>(i)];
        uint64_t* __restrict row_u = adj + static_cast<size_t>(u) * words;
        for (int64_t w = 0; w < words; ++w) {
            row_u[w] ^= row_v[w];
        }
        row_u[u >> 6] ^= (uint64_t(1) << (u & 63));
    }
}

extern "C" QGRAPH_API void graph_state_measure_z(
    int64_t n,
    int64_t words,
    uint64_t* __restrict adj,
    uint64_t* __restrict signs,
    int32_t v,
    int32_t outcome
) {
    if (v < 0 || v >= n) return;
    uint64_t* __restrict row_v = adj + static_cast<size_t>(v) * words;
    const int64_t vw = v >> 6;
    const uint64_t vmask = ~(uint64_t(1) << (v & 63));
    for (int64_t w = 0; w < words; ++w) {
        uint64_t bits = row_v[w];
        if (outcome == 1 && signs) {
            signs[w] ^= bits;
        }
        while (bits) {
            const int b = ctz64(bits);
            const int32_t u = static_cast<int32_t>((w << 6) + b);
            adj[static_cast<size_t>(u) * words + vw] &= vmask;
            bits &= bits - 1;
        }
        row_v[w] = 0;
    }
    if (signs) {
        signs[vw] &= vmask;
    }
}

extern "C" QGRAPH_API int64_t graph_state_edge_count(
    int64_t n,
    int64_t words,
    const uint64_t* __restrict adj
) {
    int64_t total = 0;
    const int64_t total_words = n * words;
    #pragma omp parallel for schedule(static) reduction(+:total) if(total_words >= 4096)
    for (int64_t i = 0; i < total_words; ++i) {
        total += popcnt64(adj[i]);
    }
    return total >> 1;
}

// ============================================================================
// Batch Graph Quantum Kernels (Shared-Topology Ising + Batch QAOA)
// ============================================================================

// Batch Ising contraction sharing a single graph topology (couplings) across
// `n_queries` different (fields, beta) configurations.
// Computes Min-Fill elimination order ONCE and reuses it across all queries.
extern "C" QGRAPH_API int contract_ising_batch_fields_f64(
    int64_t n,
    int64_t m,
    const int32_t* __restrict edge_u,
    const int32_t* __restrict edge_v,
    const double* __restrict edge_j,
    int64_t n_queries,
    const double* __restrict fields_batch,  // (n_queries, n) row-major, or nullptr
    const double* __restrict betas_batch,   // (n_queries,)
    double* __restrict out_log_vals,        // (n_queries,)
    int32_t* __restrict out_tw
) {
    if (n <= 0 || m < 0 || n_queries < 0 || !betas_batch || !out_log_vals || !out_tw) return -1;
    if (n_queries == 0) {
        *out_tw = 0;
        return 0;
    }

    // 1. Validate edges & build adjacency once
    std::vector<std::vector<int32_t>> adj(static_cast<size_t>(n));
    double max_abs_j = 0.0;
    for (int64_t i = 0; i < m; ++i) {
        const int32_t u = edge_u[i];
        const int32_t v = edge_v[i];
        if (u < 0 || u >= n || v < 0 || v >= n) return -1;
        if (u != v) {
            adj[u].push_back(v);
            adj[v].push_back(u);
            const double aj = std::abs(edge_j[i]);
            if (aj > max_abs_j) max_abs_j = aj;
        }
    }
    for (int64_t u = 0; u < n; ++u) {
        auto& nb = adj[u];
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    }

    // 2. Compute Min-Fill elimination order ONCE
    std::vector<uint8_t> alive(static_cast<size_t>(n), 1);
    std::vector<int32_t> order;
    order.reserve(static_cast<size_t>(n));
    int32_t tw = 0;

    for (int64_t step = 0; step < n; ++step) {
        int32_t best_v = -1;
        int64_t best_fill = INT64_MAX;
        int32_t best_deg = INT32_MAX;
        for (int32_t v = 0; v < n; ++v) {
            if (!alive[v]) continue;
            const auto& nb = adj[v];
            const int32_t deg = static_cast<int32_t>(nb.size());
            int64_t fill = 0;
            for (int32_t i = 0; i < deg; ++i) {
                const auto& nbi = adj[nb[i]];
                for (int32_t j = i + 1; j < deg; ++j) {
                    if (!std::binary_search(nbi.begin(), nbi.end(), nb[j])) {
                        ++fill;
                    }
                }
            }
            if (fill < best_fill || (fill == best_fill && deg < best_deg)) {
                best_fill = fill;
                best_deg = deg;
                best_v = v;
            }
        }
        auto nb = adj[best_v];
        const int32_t deg = static_cast<int32_t>(nb.size());
        if (deg > tw) tw = deg;
        if (tw > 22) return -2;
        for (int32_t i = 0; i < deg; ++i) {
            const int32_t u = nb[i];
            auto& nbu = adj[u];
            nbu.erase(std::lower_bound(nbu.begin(), nbu.end(), best_v));
            for (int32_t j = 0; j < deg; ++j) {
                if (i == j) continue;
                const int32_t w = nb[j];
                auto it = std::lower_bound(nbu.begin(), nbu.end(), w);
                if (it == nbu.end() || *it != w) nbu.insert(it, w);
            }
        }
        adj[best_v].clear();
        alive[best_v] = 0;
        order.push_back(best_v);
    }
    *out_tw = tw;

    // 3. Contract each query reusing the precomputed elimination order
    struct Factor {
        std::vector<int32_t> vars;
        std::vector<double> data;
    };

    int err_flag = 0;
    const int t_q = qg_pick_threads(n_queries, 4);
    #pragma omp parallel for schedule(static) num_threads(t_q) if(t_q > 1)
    for (int64_t q = 0; q < n_queries; ++q) {
        const double beta = betas_batch[q];
        const double* fields = fields_batch ? (fields_batch + q * n) : nullptr;
        double max_abs_x = std::abs(beta) * max_abs_j;
        if (fields) {
            for (int64_t v = 0; v < n; ++v) {
                const double ax = std::abs(beta * fields[v]);
                if (ax > max_abs_x) max_abs_x = ax;
            }
        }
        const bool log_mode = (max_abs_x > 100.0);

        double log_scale = 0.0;
        std::vector<Factor> factors;
        factors.reserve(static_cast<size_t>(n + m));

        for (int64_t v = 0; v < n; ++v) {
            const double x = beta * (fields ? fields[v] : 0.0);
            if (log_mode) {
                factors.push_back({{static_cast<int32_t>(v)}, {x, -x}});
            } else {
                const double ax = std::abs(x);
                log_scale += ax;
                const double small = std::exp(-2.0 * ax);
                const double a = (x >= 0.0) ? 1.0 : small;
                const double b = (x >= 0.0) ? small : 1.0;
                factors.push_back({{static_cast<int32_t>(v)}, {a, b}});
            }
        }
        for (int64_t i = 0; i < m; ++i) {
            const int32_t u = edge_u[i];
            const int32_t v = edge_v[i];
            const double j = edge_j[i];
            if (u == v) {
                log_scale += beta * j;
                continue;
            }
            const double x = beta * j;
            if (log_mode) {
                factors.push_back({{u, v}, {x, -x, -x, x}});
            } else {
                const double ax = std::abs(x);
                log_scale += ax;
                const double small = std::exp(-2.0 * ax);
                const double diag = (x >= 0.0) ? 1.0 : small;
                const double off = (x >= 0.0) ? small : 1.0;
                factors.push_back({{u, v}, {diag, off, off, diag}});
            }
        }

        bool local_err = false;
        for (int32_t v : order) {
            std::vector<Factor> involved;
            std::vector<Factor> rest;
            rest.reserve(factors.size());
            for (auto& f : factors) {
                if (std::find(f.vars.begin(), f.vars.end(), v) != f.vars.end()) {
                    involved.push_back(std::move(f));
                } else {
                    rest.push_back(std::move(f));
                }
            }
            factors = std::move(rest);
            if (involved.empty()) continue;

            std::vector<int32_t> out_vars;
            for (const auto& f : involved) {
                for (int32_t u : f.vars) {
                    if (u != v) out_vars.push_back(u);
                }
            }
            std::sort(out_vars.begin(), out_vars.end());
            out_vars.erase(std::unique(out_vars.begin(), out_vars.end()), out_vars.end());
            const int32_t k_out = static_cast<int32_t>(out_vars.size());
            if (k_out > 22) {
                local_err = true;
                break;
            }

            std::vector<std::vector<int32_t>> f_pos(involved.size());
            for (size_t fi = 0; fi < involved.size(); ++fi) {
                const auto& fv = involved[fi].vars;
                f_pos[fi].resize(fv.size());
                for (size_t d = 0; d < fv.size(); ++d) {
                    if (fv[d] == v) {
                        f_pos[fi][d] = -1;
                    } else {
                        auto it = std::lower_bound(out_vars.begin(), out_vars.end(), fv[d]);
                        f_pos[fi][d] = static_cast<int32_t>(it - out_vars.begin());
                    }
                }
            }

            const size_t out_size = static_cast<size_t>(1) << k_out;
            std::vector<double> out_data(out_size, 0.0);

            if (log_mode) {
                for (int64_t mask = 0; mask < static_cast<int64_t>(out_size); ++mask) {
                    double s0 = 0.0;
                    double s1 = 0.0;
                    for (size_t fi = 0; fi < involved.size(); ++fi) {
                        const auto& pos = f_pos[fi];
                        const auto& dat = involved[fi].data;
                        size_t idx0 = 0;
                        size_t idx1 = 0;
                        for (size_t d = 0; d < pos.size(); ++d) {
                            const int32_t p = pos[d];
                            if (p < 0) {
                                idx0 = (idx0 << 1);
                                idx1 = (idx1 << 1) | 1;
                            } else {
                                const size_t bit = static_cast<size_t>((mask >> (k_out - 1 - p)) & 1);
                                idx0 = (idx0 << 1) | bit;
                                idx1 = (idx1 << 1) | bit;
                            }
                        }
                        s0 += dat[idx0];
                        s1 += dat[idx1];
                    }
                    const double hi = std::max(s0, s1);
                    out_data[static_cast<size_t>(mask)] = hi + std::log1p(std::exp(-std::abs(s0 - s1)));
                }
            } else {
                for (int64_t mask = 0; mask < static_cast<int64_t>(out_size); ++mask) {
                    double prod0 = 1.0;
                    double prod1 = 1.0;
                    for (size_t fi = 0; fi < involved.size(); ++fi) {
                        const auto& pos = f_pos[fi];
                        const auto& dat = involved[fi].data;
                        size_t idx0 = 0;
                        size_t idx1 = 0;
                        for (size_t d = 0; d < pos.size(); ++d) {
                            const int32_t p = pos[d];
                            if (p < 0) {
                                idx0 = (idx0 << 1);
                                idx1 = (idx1 << 1) | 1;
                            } else {
                                const size_t bit = static_cast<size_t>((mask >> (k_out - 1 - p)) & 1);
                                idx0 = (idx0 << 1) | bit;
                                idx1 = (idx1 << 1) | bit;
                            }
                        }
                        prod0 *= dat[idx0];
                        prod1 *= dat[idx1];
                    }
                    out_data[static_cast<size_t>(mask)] = prod0 + prod1;
                }
                double mx = 0.0;
                for (size_t i = 0; i < out_size; ++i) {
                    const double av = std::abs(out_data[i]);
                    if (av > mx) mx = av;
                }
                if (mx > 0.0) {
                    log_scale += std::log(mx);
                    const double inv_mx = 1.0 / mx;
                    for (size_t i = 0; i < out_size; ++i) out_data[i] *= inv_mx;
                }
            }
            factors.push_back({std::move(out_vars), std::move(out_data)});
        }

        if (local_err) {
            #pragma omp critical
            { err_flag = -2; }
            out_log_vals[q] = -INFINITY;
            continue;
        }
        if (log_mode) {
            double total_log = log_scale;
            for (const auto& f : factors) total_log += f.data[0];
            out_log_vals[q] = total_log;
        } else {
            double mantissa = 1.0;
            for (const auto& f : factors) mantissa *= f.data[0];
            out_log_vals[q] = (mantissa > 0.0) ? (log_scale + std::log(mantissa)) : -INFINITY;
        }
    }
    return err_flag;
}

// Batch QAOA Max-Cut expectation over multiple packed edge-lists.
extern "C" QGRAPH_API int qaoa_maxcut_batch_edges_f64(
    int64_t n_graphs,
    const int32_t* __restrict n_nodes_arr,
    const int64_t* __restrict edge_offsets,
    const int32_t* __restrict raw_u,
    const int32_t* __restrict raw_v,
    const double* __restrict raw_w,
    const double* __restrict gammas,
    const double* __restrict betas,
    double* __restrict out_expect
) {
    if (n_graphs < 0 || !n_nodes_arr || !edge_offsets || !gammas || !betas || !out_expect) return -1;
    const int t_g = qg_pick_threads(n_graphs, 4);
    #pragma omp parallel for schedule(static) num_threads(t_g) if(t_g > 1)
    for (int64_t g = 0; g < n_graphs; ++g) {
        const int64_t beg = edge_offsets[g];
        const int64_t end = edge_offsets[g + 1];
        const int64_t m = end - beg;
        const int32_t n = n_nodes_arr[g];
        if (n <= 0 || m <= 0) {
            out_expect[g] = 0.0;
            continue;
        }
        out_expect[g] = qaoa_maxcut_edges_f64(
            n,
            m,
            raw_u + beg,
            raw_v + beg,
            raw_w + beg,
            gammas[g],
            betas[g]
        );
    }
    return 0;
}
