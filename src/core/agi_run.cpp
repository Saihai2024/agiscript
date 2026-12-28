// AGI Script 5.1 Standalone Pure-Native Machine-Code Runner (bin/agi-run)
// Zero libpython dependency: loads .agib v2/v1 bytecode, verifies SHA-256 and bytecode safety,
// compiles directly to in-process x86_64 machine code (or runs on register VM / sandbox).

#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

// Include the self-developed VM + x86_64 machine-code compiler directly for a single-binary ELF.
#include "../kernels/agi_vm.cpp"

static_assert(sizeof(Instr) == 8, "Instr layout must be 8 bytes");
static_assert(std::is_trivially_copyable_v<Instr>, "Instr must be trivially copyable");

namespace agi_run {

constexpr uintmax_t MAX_AGIB_FILE_BYTES = 64ULL * 1024ULL * 1024ULL;

static bool parse_i64_strict(const std::string& s, int64_t& out) {
    if (s.empty()) return false;
    const char* begin = s.data();
    const char* end = s.data() + s.size();
    int64_t val = 0;
    auto [ptr, ec] = std::from_chars(begin, end, val);
    if (ec != std::errc{} || ptr != end) return false;
    out = val;
    return true;
}

// Self-contained SHA-256 (FIPS 180-4) so bin/agi-run has zero OpenSSL/libpython dependencies.
struct Sha256 {
    uint32_t h[8];
    uint64_t total_len = 0;
    uint8_t buf[64];
    size_t buf_len = 0;

    Sha256() {
        h[0] = 0x6a09e667u; h[1] = 0xbb67ae85u; h[2] = 0x3c6ef372u; h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu; h[5] = 0x9b05688cu; h[6] = 0x1f83d9abu; h[7] = 0x5be0cd19u;
    }

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void transform(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   (static_cast<uint32_t>(block[i * 4 + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* data, size_t len) {
        total_len += len;
        size_t i = 0;
        if (buf_len > 0) {
            while (i < len && buf_len < 64) buf[buf_len++] = data[i++];
            if (buf_len == 64) { transform(buf); buf_len = 0; }
        }
        while (i + 64 <= len) { transform(data + i); i += 64; }
        while (i < len) buf[buf_len++] = data[i++];
    }

    std::array<uint8_t, 32> finalize() {
        uint64_t bits = total_len * 8;
        buf[buf_len++] = 0x80;
        if (buf_len > 56) {
            while (buf_len < 64) buf[buf_len++] = 0;
            transform(buf);
            buf_len = 0;
        }
        while (buf_len < 56) buf[buf_len++] = 0;
        for (int i = 7; i >= 0; --i) buf[buf_len++] = static_cast<uint8_t>((bits >> (i * 8)) & 0xff);
        transform(buf);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = static_cast<uint8_t>((h[i] >> 24) & 0xff);
            out[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xff);
            out[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xff);
            out[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xff);
        }
        return out;
    }
};

static std::string to_hex(const std::array<uint8_t, 32>& d) {
    std::ostringstream oss;
    for (uint8_t b : d) oss << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(b);
    return oss.str();
}

struct AgibProgram {
    std::string name;
    uint32_t n_args = 0;
    bool ret_is_float = false;
    std::vector<Instr> code;
    std::vector<int64_t> const_i;
    std::vector<double> const_f;
    std::string sha256_hex;
    int version = 2;
};

static uint32_t read_u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static bool load_agib_file(const std::string& path, AgibProgram& out, std::string& err) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || ec) {
        err = "目标不是普通文件或不存在: " + path;
        return false;
    }
    uintmax_t file_sz = std::filesystem::file_size(path, ec);
    if (ec || file_sz < 32 || file_sz > MAX_AGIB_FILE_BYTES) {
        err = ".agib 文件大小非法（需在 32B ~ 64MB 之间）";
        return false;
    }

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "无法打开文件: " + path;
        return false;
    }
    std::vector<uint8_t> data(static_cast<size_t>(file_sz));
    if (!ifs.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(file_sz))) {
        err = "读取 .agib 文件失败";
        return false;
    }

    const uint8_t* payload = nullptr;
    size_t payload_len = 0;
    if (std::memcmp(data.data(), "AGIB0002", 8) == 0) {
        if (data.size() < 8 + 32 + 24) {
            err = ".agib v2 文件截断";
            return false;
        }
        payload = data.data() + 40;
        payload_len = data.size() - 40;
        Sha256 sha;
        sha.update(payload, payload_len);
        auto actual = sha.finalize();
        if (std::memcmp(actual.data(), data.data() + 8, 32) != 0) {
            err = ".agib v2 SHA-256 完整性校验失败（文件可能被篡改）";
            return false;
        }
        out.sha256_hex = to_hex(actual);
        out.version = 2;
    } else if (std::memcmp(data.data(), "AGIB0001", 8) == 0) {
        payload = data.data() + 8;
        payload_len = data.size() - 8;
        out.version = 1;
    } else {
        err = "无效的 .agib 文件魔数（需 AGIB0002 或 AGIB0001）";
        return false;
    }

    if (payload_len < 24) {
        err = ".agib 负载头截断";
        return false;
    }
    uint32_t name_len = read_u32(payload + 0);
    uint32_t n_args = read_u32(payload + 4);
    uint32_t ret_f = read_u32(payload + 8);
    uint32_t n_code = read_u32(payload + 12);
    uint32_t n_ci = read_u32(payload + 16);
    uint32_t n_cf = read_u32(payload + 20);

    if (n_args > static_cast<uint32_t>(MAX_REGS)) {
        err = ".agib 参数数量超出寄存器上限 (MAX_REGS=" + std::to_string(MAX_REGS) + ")";
        return false;
    }

    size_t expected = 24ULL + name_len + 8ULL * n_code + 8ULL * n_ci + 8ULL * n_cf;
    if (payload_len != expected) {
        err = ".agib 负载长度不匹配";
        return false;
    }

    size_t off = 24;
    out.name.assign(reinterpret_cast<const char*>(payload + off), name_len);
    off += name_len;
    out.n_args = n_args;
    out.ret_is_float = (ret_f != 0);
    out.code.resize(n_code);
    if (n_code > 0) {
        std::memcpy(out.code.data(), payload + off, 8ULL * n_code);
        off += 8ULL * n_code;
    }
    out.const_i.resize(n_ci);
    if (n_ci > 0) {
        std::memcpy(out.const_i.data(), payload + off, 8ULL * n_ci);
        off += 8ULL * n_ci;
    }
    out.const_f.resize(n_cf);
    if (n_cf > 0) {
        std::memcpy(out.const_f.data(), payload + off, 8ULL * n_cf);
    }

    int32_t rc = agi_vm_validate_bytecode(
        out.code.data(),
        static_cast<int32_t>(out.code.size()),
        static_cast<int32_t>(out.const_i.size()),
        static_cast<int32_t>(out.const_f.size())
    );
    if (rc != 0) {
        err = "字节码安全校验未通过 (code=" + std::to_string(rc) + ")";
        return false;
    }
    return true;
}

static void print_usage() {
    std::fprintf(stderr,
        "AGI Script 5.1 Pure-Native Machine-Code Runner (zero libpython)\n"
        "Usage: agi-run [options] <program.agib> [arg1 arg2 ...]\n"
        "Options:\n"
        "  --x64              Compile to x86_64 machine code and run (default)\n"
        "  --vm               Run on register VM interpreter\n"
        "  --sandbox <steps>  Run in fuel-budgeted VM sandbox (steps > 0)\n"
        "  --bench <N>        Run N iterations and print timing stats (N > 0)\n"
        "  --info             Print .agib metadata and exit\n"
    );
}

}  // namespace agi_run

int main(int argc, char** argv) {
    bool use_vm = false;
    bool use_sandbox = false;
    bool show_info = false;
    int64_t sandbox_steps = 0;
    int64_t bench_iters = 0;
    std::string agib_path;
    std::vector<int64_t> call_args;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (agib_path.empty()) {
            if (a == "-h" || a == "--help") {
                agi_run::print_usage();
                return 0;
            } else if (a == "--version" || a == "-V") {
                std::printf("agi-run 5.1.0 (pure-native x86_64, zero libpython)\n");
                return 0;
            } else if (a == "--x64") {
                use_vm = false;
            } else if (a == "--vm") {
                use_vm = true;
            } else if (a == "--info") {
                show_info = true;
            } else if (a == "--sandbox") {
                if (i + 1 >= argc) {
                    std::fprintf(stderr, "agi-run: --sandbox requires a positive integer\n");
                    return 2;
                }
                int64_t steps = 0;
                if (!agi_run::parse_i64_strict(argv[++i], steps) || steps <= 0) {
                    std::fprintf(stderr, "agi-run: --sandbox steps must be a positive integer (> 0)\n");
                    return 2;
                }
                sandbox_steps = steps;
                use_sandbox = true;
                use_vm = true;
            } else if (a == "--bench") {
                if (i + 1 >= argc) {
                    std::fprintf(stderr, "agi-run: --bench requires a positive integer\n");
                    return 2;
                }
                int64_t iters = 0;
                if (!agi_run::parse_i64_strict(argv[++i], iters) || iters <= 0) {
                    std::fprintf(stderr, "agi-run: --bench iterations must be a positive integer (> 0)\n");
                    return 2;
                }
                bench_iters = iters;
            } else if (!a.empty() && a[0] == '-') {
                std::fprintf(stderr, "agi-run: unknown option: %s\n", a.c_str());
                return 2;
            } else {
                agib_path = a;
            }
        } else {
            int64_t v = 0;
            if (!agi_run::parse_i64_strict(a, v)) {
                std::fprintf(stderr, "agi-run: invalid integer argument: %s\n", a.c_str());
                return 2;
            }
            call_args.push_back(v);
        }
    }

    if (agib_path.empty()) {
        agi_run::print_usage();
        return 2;
    }

    agi_run::AgibProgram prog;
    std::string err;
    if (!agi_run::load_agib_file(agib_path, prog, err)) {
        std::fprintf(stderr, "agi-run error: %s\n", err.c_str());
        return 1;
    }

    if (show_info) {
        std::printf("name=%s version=v%d n_args=%u ret=%s instrs=%zu const_i=%zu const_f=%zu sha256=%s\n",
            prog.name.c_str(), prog.version, prog.n_args,
            prog.ret_is_float ? "float64" : "int64",
            prog.code.size(), prog.const_i.size(), prog.const_f.size(),
            prog.sha256_hex.empty() ? "none" : prog.sha256_hex.c_str());
        return 0;
    }

    if (call_args.size() != prog.n_args) {
        std::fprintf(stderr, "agi-run error: expected %u integer argument(s), got %zu\n",
            prog.n_args, call_args.size());
        return 2;
    }

    const int64_t* ci_ptr = prog.const_i.empty() ? nullptr : prog.const_i.data();
    const double* cf_ptr = prog.const_f.empty() ? nullptr : prog.const_f.data();
    const int64_t* args_ptr = call_args.empty() ? nullptr : call_args.data();
    int32_t n_args = static_cast<int32_t>(call_args.size());

    void* jit_handle = nullptr;
    int32_t fusion_count = 0;
    if (!use_vm && !use_sandbox) {
        jit_handle = agi_jit_compile_x64_checked(
            prog.code.data(), static_cast<int32_t>(prog.code.size()),
            ci_ptr, static_cast<int32_t>(prog.const_i.size()),
            cf_ptr, static_cast<int32_t>(prog.const_f.size()),
            &fusion_count
        );
        if (!jit_handle) {
            use_vm = true;
        }
    }

    auto run_once = [&]() -> int64_t {
        if (use_sandbox) {
            int32_t timed_out = 0;
            int64_t res = agi_vm_exec_sandbox_i64(
                prog.code.data(), static_cast<int32_t>(prog.code.size()),
                ci_ptr, cf_ptr, args_ptr, n_args, sandbox_steps, &timed_out
            );
            if (timed_out) {
                std::fprintf(stderr, "agi-run error: sandbox max_steps (%lld) exceeded\n", static_cast<long long>(sandbox_steps));
                std::exit(124);
            }
            return res;
        }
        if (jit_handle) {
            return agi_jit_exec_x64(jit_handle, args_ptr, n_args);
        }
        return agi_vm_exec_i64(
            prog.code.data(), static_cast<int32_t>(prog.code.size()),
            ci_ptr, cf_ptr, args_ptr, n_args
        );
    };

    int64_t raw_result = 0;
    if (bench_iters > 0) {
        auto t0 = std::chrono::steady_clock::now();
        for (int64_t i = 0; i < bench_iters; ++i) {
            raw_result = run_once();
        }
        auto t1 = std::chrono::steady_clock::now();
        double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        double per_us = total_us / static_cast<double>(bench_iters);
        std::fprintf(stderr, "[agi-run %s] iters=%lld total=%.3f ms avg=%.4f us (fusions=%d)\n",
            jit_handle ? "x86_64" : "vm", static_cast<long long>(bench_iters),
            total_us / 1000.0, per_us, fusion_count);
    } else {
        raw_result = run_once();
    }

    if (prog.ret_is_float) {
        double d = 0.0;
        std::memcpy(&d, &raw_result, sizeof(d));
        std::printf("%.17g\n", d);
    } else {
        std::printf("%lld\n", static_cast<long long>(raw_result));
    }

    if (jit_handle) agi_jit_free_x64(jit_handle);
    return 0;
}
