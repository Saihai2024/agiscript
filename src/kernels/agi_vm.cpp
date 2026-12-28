// AGI Script 5.1 Self-Developed Binary VM, Optimizing In-Process x86_64 Machine-Code Compiler,
// Sandbox Execution Engine, and Lock-Free No-GIL High-Concurrency Runtime (_agi_vm.so / _agi_vm.dll)
//
// Upgrades (Rattle-inspired):
//   1. Register-Allocated x86_64 Backend: pins top-11 hot virtual integer registers directly
//      into hardware registers (rbx, rsi, rdi, r8..r15) to eliminate stack traffic in loops.
//   2. Compare-Branch Fusion: fuses OP_CMP* + OP_JZ/JNZ into single cmp + jcc when safe.
//   3. Zero-Division Guard: matches AGI-VM semantics safely without SIGFPE.
//   4. Sandbox Fuel Budget (max_steps): prevents infinite loops in agent-generated code.
//   5. No-GIL High-Concurrency Work-Stealing Pool across VM and x86_64 machine code.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#define AGIVM_API __declspec(dllexport)
#else
#include <sys/mman.h>
#include <unistd.h>
#define AGIVM_API
#endif

namespace {

enum OpCode : uint8_t {
    OP_NOP      = 0,
    OP_LOADI    = 1,   // r[a] = const_i[imm]
    OP_LOADF    = 2,   // f[a] = const_f[imm]
    OP_MOV      = 3,   // r[a] = r[b]
    OP_MOVF     = 4,   // f[a] = f[b]
    OP_ADDI     = 5,   // r[a] = r[b] + r[c]
    OP_SUBI     = 6,   // r[a] = r[b] - r[c]
    OP_MULI     = 7,   // r[a] = r[b] * r[c]
    OP_DIVI     = 8,   // r[a] = r[b] / r[c]  (0 if r[c]==0)
    OP_MODI     = 9,   // r[a] = r[b] % r[c]  (0 if r[c]==0)
    OP_ADD_IMM  = 10,  // r[a] = r[b] + imm
    OP_ADDF     = 11,  // f[a] = f[b] + f[c]
    OP_SUBF     = 12,  // f[a] = f[b] - f[c]
    OP_MULF     = 13,  // f[a] = f[b] * f[c]
    OP_DIVF     = 14,  // f[a] = f[b] / f[c]
    OP_CMPLT    = 15,  // r[a] = (r[b] < r[c])
    OP_CMPLE    = 16,  // r[a] = (r[b] <= r[c])
    OP_CMPEQ    = 17,  // r[a] = (r[b] == r[c])
    OP_CMPNE    = 18,  // r[a] = (r[b] != r[c])
    OP_CMPLTF   = 19,  // r[a] = (f[b] < f[c])
    OP_CMPLEF   = 20,  // r[a] = (f[b] <= f[c])
    OP_JMP      = 21,  // pc = imm
    OP_JZ       = 22,  // if (r[a] == 0) pc = imm
    OP_JNZ      = 23,  // if (r[a] != 0) pc = imm
    OP_FOR_STEP = 24,  // r[a] += r[b]; if (r[a] < r[c]) pc = imm
    OP_I2F      = 25,  // f[a] = (double)r[b]
    OP_F2I      = 26,  // r[a] = (int64_t)f[b]
    OP_RET_I    = 27,  // return r[a]
    OP_RET_F    = 28,  // return bit_cast<int64_t>(f[a])
    OP_COUNT    = 29
};

struct Instr {
    uint8_t op;
    uint8_t a;
    uint8_t b;
    uint8_t c;
    int32_t imm;
};

constexpr int MAX_REGS = 64;
constexpr int32_t MAX_CODE_LEN = 1000000;

inline int64_t wrap_add_i64(int64_t a, int64_t b) { return static_cast<int64_t>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b)); }
inline int64_t wrap_sub_i64(int64_t a, int64_t b) { return static_cast<int64_t>(static_cast<uint64_t>(a) - static_cast<uint64_t>(b)); }
inline int64_t wrap_mul_i64(int64_t a, int64_t b) { return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b)); }

// Python-compatible floor division & modulo (0 on div-by-zero or INT64_MIN / -1)
inline int64_t floor_div_i64(int64_t a, int64_t b) {
    if (b == 0 || (a == INT64_MIN && b == -1)) return 0;
    int64_t q = a / b;
    int64_t r = a % b;
    if (r != 0 && ((r ^ b) < 0)) q -= 1;
    return q;
}

inline int64_t floor_mod_i64(int64_t a, int64_t b) {
    if (b == 0 || (a == INT64_MIN && b == -1)) return 0;
    int64_t r = a % b;
    if (r != 0 && ((r ^ b) < 0)) r += b;
    return r;
}

// Unified bytecode validator: returns 0 on valid, non-zero error code otherwise.
// Error codes: -1=null/len, -2=bad op, -3=reg out of bounds, -4=const out of bounds, -5=jump out of bounds
inline int32_t validate_bytecode_impl(
    const Instr* code,
    int32_t code_len,
    int32_t n_const_i,
    int32_t n_const_f,
    bool check_const_bounds
) {
    if (!code || code_len <= 0 || code_len > MAX_CODE_LEN) return -1;
    if (check_const_bounds && (n_const_i < 0 || n_const_f < 0)) return -4;
    for (int32_t i = 0; i < code_len; ++i) {
        const Instr& ins = code[i];
        if (ins.op >= OP_COUNT) return -2;
        switch (ins.op) {
            case OP_NOP:
                break;
            case OP_LOADI:
                if (ins.a >= MAX_REGS) return -3;
                if (ins.imm < 0 || (check_const_bounds && ins.imm >= n_const_i)) return -4;
                break;
            case OP_LOADF:
                if (ins.a >= MAX_REGS) return -3;
                if (ins.imm < 0 || (check_const_bounds && ins.imm >= n_const_f)) return -4;
                break;
            case OP_MOV:
            case OP_MOVF:
            case OP_ADD_IMM:
            case OP_I2F:
            case OP_F2I:
                if (ins.a >= MAX_REGS || ins.b >= MAX_REGS) return -3;
                break;
            case OP_ADDI: case OP_SUBI: case OP_MULI: case OP_DIVI: case OP_MODI:
            case OP_ADDF: case OP_SUBF: case OP_MULF: case OP_DIVF:
            case OP_CMPLT: case OP_CMPLE: case OP_CMPEQ: case OP_CMPNE:
            case OP_CMPLTF: case OP_CMPLEF:
                if (ins.a >= MAX_REGS || ins.b >= MAX_REGS || ins.c >= MAX_REGS) return -3;
                break;
            case OP_JMP:
                if (ins.imm < 0 || ins.imm > code_len) return -5;
                break;
            case OP_JZ:
            case OP_JNZ:
                if (ins.a >= MAX_REGS) return -3;
                if (ins.imm < 0 || ins.imm > code_len) return -5;
                break;
            case OP_FOR_STEP:
                if (ins.a >= MAX_REGS || ins.b >= MAX_REGS || ins.c >= MAX_REGS) return -3;
                if (ins.imm < 0 || ins.imm > code_len) return -5;
                break;
            case OP_RET_I:
            case OP_RET_F:
                if (ins.a >= MAX_REGS) return -3;
                break;
            default:
                return -2;
        }
    }
    return 0;
}

inline int64_t safe_f2i(double v) {
    // Match x86_64 cvttsd2si indefinite integer (INT64_MIN) on NaN or out-of-range without C++ UB
    if (!(v >= -9223372036854775808.0 && v < 9223372036854775808.0)) return INT64_MIN;
    return static_cast<int64_t>(v);
}

inline int64_t run_vm_i64_impl(
    const Instr* __restrict code,
    int32_t code_len,
    const int64_t* __restrict const_i,
    const double* __restrict const_f,
    const int64_t* __restrict args,
    int32_t n_args,
    int64_t max_steps,
    int32_t* out_status,
    bool skip_validate = false
) {
    if (out_status) *out_status = 0;
    if (!skip_validate && validate_bytecode_impl(code, code_len, 0, 0, false) != 0) {
        if (out_status) *out_status = -2;
        return 0;
    }
    int64_t r[MAX_REGS] = {0};
    double f[MAX_REGS] = {0.0};
    const int32_t copy_n = std::max(0, std::min(n_args, MAX_REGS));
    if (args) {
        for (int32_t i = 0; i < copy_n; ++i) r[i] = args[i];
    }

    const bool check_steps = (max_steps > 0);
    int64_t steps_left = max_steps;
    int32_t pc = 0;

#if defined(__GNUC__) || defined(__clang__)
    static const void* dispatch_table[OP_COUNT] = {
        &&L_NOP, &&L_LOADI, &&L_LOADF, &&L_MOV, &&L_MOVF,
        &&L_ADDI, &&L_SUBI, &&L_MULI, &&L_DIVI, &&L_MODI, &&L_ADD_IMM,
        &&L_ADDF, &&L_SUBF, &&L_MULF, &&L_DIVF,
        &&L_CMPLT, &&L_CMPLE, &&L_CMPEQ, &&L_CMPNE, &&L_CMPLTF, &&L_CMPLEF,
        &&L_JMP, &&L_JZ, &&L_JNZ, &&L_FOR_STEP, &&L_I2F, &&L_F2I, &&L_RET_I, &&L_RET_F
    };
    #define DISPATCH() do { \
        if (pc >= code_len) return r[0]; \
        if (check_steps && --steps_left < 0) { if (out_status) *out_status = 1; return 0; } \
        ins = code[pc++]; \
        goto *dispatch_table[ins.op]; \
    } while (0)
    Instr ins;
    DISPATCH();

    L_NOP:      DISPATCH();
    L_LOADI:    r[ins.a] = const_i[ins.imm]; DISPATCH();
    L_LOADF:    f[ins.a] = const_f[ins.imm]; DISPATCH();
    L_MOV:      r[ins.a] = r[ins.b]; DISPATCH();
    L_MOVF:     f[ins.a] = f[ins.b]; DISPATCH();
    L_ADDI:     r[ins.a] = wrap_add_i64(r[ins.b], r[ins.c]); DISPATCH();
    L_SUBI:     r[ins.a] = wrap_sub_i64(r[ins.b], r[ins.c]); DISPATCH();
    L_MULI:     r[ins.a] = wrap_mul_i64(r[ins.b], r[ins.c]); DISPATCH();
    L_DIVI:     r[ins.a] = floor_div_i64(r[ins.b], r[ins.c]); DISPATCH();
    L_MODI:     r[ins.a] = floor_mod_i64(r[ins.b], r[ins.c]); DISPATCH();
    L_ADD_IMM:  r[ins.a] = wrap_add_i64(r[ins.b], static_cast<int64_t>(ins.imm)); DISPATCH();
    L_ADDF:     f[ins.a] = f[ins.b] + f[ins.c]; DISPATCH();
    L_SUBF:     f[ins.a] = f[ins.b] - f[ins.c]; DISPATCH();
    L_MULF:     f[ins.a] = f[ins.b] * f[ins.c]; DISPATCH();
    L_DIVF:     f[ins.a] = f[ins.b] / f[ins.c]; DISPATCH();
    L_CMPLT:    r[ins.a] = (r[ins.b] < r[ins.c]) ? 1 : 0; DISPATCH();
    L_CMPLE:    r[ins.a] = (r[ins.b] <= r[ins.c]) ? 1 : 0; DISPATCH();
    L_CMPEQ:    r[ins.a] = (r[ins.b] == r[ins.c]) ? 1 : 0; DISPATCH();
    L_CMPNE:    r[ins.a] = (r[ins.b] != r[ins.c]) ? 1 : 0; DISPATCH();
    L_CMPLTF:   r[ins.a] = (f[ins.b] < f[ins.c]) ? 1 : 0; DISPATCH();
    L_CMPLEF:   r[ins.a] = (f[ins.b] <= f[ins.c]) ? 1 : 0; DISPATCH();
    L_JMP:      pc = ins.imm; DISPATCH();
    L_JZ:       if (r[ins.a] == 0) pc = ins.imm; DISPATCH();
    L_JNZ:      if (r[ins.a] != 0) pc = ins.imm; DISPATCH();
    L_FOR_STEP: r[ins.a] = wrap_add_i64(r[ins.a], r[ins.b]); if (r[ins.a] < r[ins.c]) pc = ins.imm; DISPATCH();
    L_I2F:      f[ins.a] = static_cast<double>(r[ins.b]); DISPATCH();
    L_F2I:      r[ins.a] = safe_f2i(f[ins.b]); DISPATCH();
    L_RET_I:    return r[ins.a];
    L_RET_F:    { int64_t bits; std::memcpy(&bits, &f[ins.a], sizeof(bits)); return bits; }
    #undef DISPATCH
#else
    while (pc < code_len) {
        if (check_steps && --steps_left < 0) {
            if (out_status) *out_status = 1;
            return 0;
        }
        const Instr& ins = code[pc++];
        switch (ins.op) {
            case OP_NOP: break;
            case OP_LOADI: r[ins.a] = const_i[ins.imm]; break;
            case OP_LOADF: f[ins.a] = const_f[ins.imm]; break;
            case OP_MOV: r[ins.a] = r[ins.b]; break;
            case OP_MOVF: f[ins.a] = f[ins.b]; break;
            case OP_ADDI: r[ins.a] = wrap_add_i64(r[ins.b], r[ins.c]); break;
            case OP_SUBI: r[ins.a] = wrap_sub_i64(r[ins.b], r[ins.c]); break;
            case OP_MULI: r[ins.a] = wrap_mul_i64(r[ins.b], r[ins.c]); break;
            case OP_DIVI: r[ins.a] = floor_div_i64(r[ins.b], r[ins.c]); break;
            case OP_MODI: r[ins.a] = floor_mod_i64(r[ins.b], r[ins.c]); break;
            case OP_ADD_IMM: r[ins.a] = wrap_add_i64(r[ins.b], static_cast<int64_t>(ins.imm)); break;
            case OP_ADDF: f[ins.a] = f[ins.b] + f[ins.c]; break;
            case OP_SUBF: f[ins.a] = f[ins.b] - f[ins.c]; break;
            case OP_MULF: f[ins.a] = f[ins.b] * f[ins.c]; break;
            case OP_DIVF: f[ins.a] = f[ins.b] / f[ins.c]; break;
            case OP_CMPLT: r[ins.a] = (r[ins.b] < r[ins.c]) ? 1 : 0; break;
            case OP_CMPLE: r[ins.a] = (r[ins.b] <= r[ins.c]) ? 1 : 0; break;
            case OP_CMPEQ: r[ins.a] = (r[ins.b] == r[ins.c]) ? 1 : 0; break;
            case OP_CMPNE: r[ins.a] = (r[ins.b] != r[ins.c]) ? 1 : 0; break;
            case OP_CMPLTF: r[ins.a] = (f[ins.b] < f[ins.c]) ? 1 : 0; break;
            case OP_CMPLEF: r[ins.a] = (f[ins.b] <= f[ins.c]) ? 1 : 0; break;
            case OP_JMP: pc = ins.imm; break;
            case OP_JZ: if (r[ins.a] == 0) pc = ins.imm; break;
            case OP_JNZ: if (r[ins.a] != 0) pc = ins.imm; break;
            case OP_FOR_STEP: r[ins.a] = wrap_add_i64(r[ins.a], r[ins.b]); if (r[ins.a] < r[ins.c]) pc = ins.imm; break;
            case OP_I2F: f[ins.a] = static_cast<double>(r[ins.b]); break;
            case OP_F2I: r[ins.a] = safe_f2i(f[ins.b]); break;
            case OP_RET_I: return r[ins.a];
            case OP_RET_F: { int64_t bits; std::memcpy(&bits, &f[ins.a], sizeof(bits)); return bits; }
            default: break;
        }
    }
    return r[0];
#endif
}

// ==========================================================================
// Optimizing In-Process x86_64 Machine-Code Compiler (SysV AMD64 & Win64 ABI)
// - Pins top-11 hot integer virtual regs into hardware regs: rbx, rsi, rdi, r8..r15
// - Scratch regs: rax (0), rcx (1), rdx (2)
// - Fuses OP_CMP* + OP_JZ/JNZ into direct cmp + jcc
// ==========================================================================
#if defined(__x86_64__) || defined(_M_X64)

struct JitModule {
    void* mem = nullptr;
    size_t size = 0;
};

using JitFnI64 = int64_t (*)(const int64_t*, int32_t);

constexpr int REG_RAX = 0;
constexpr int REG_RCX = 1;
constexpr int REG_RDX = 2;
constexpr int REG_RBX = 3;
constexpr int REG_RBP = 5;
constexpr int REG_RSI = 6;
constexpr int REG_RDI = 7;
constexpr int REG_R8  = 8;
constexpr int REG_R9  = 9;
constexpr int REG_R10 = 10;
constexpr int REG_R11 = 11;
constexpr int REG_R12 = 12;
constexpr int REG_R13 = 13;
constexpr int REG_R14 = 14;
constexpr int REG_R15 = 15;

constexpr int PHYS_POOL[11] = {
    REG_RBX, REG_R12, REG_R13, REG_R14, REG_R15,
    REG_RSI, REG_RDI, REG_R8,  REG_R9,  REG_R10, REG_R11
};

struct X64Emitter {
    std::vector<uint8_t> buf;
    struct Patch {
        size_t disp_offset;
        int32_t target_pc; // -1 means epilogue
    };
    std::vector<Patch> patches;

    void b(uint8_t v) { buf.push_back(v); }
    void b2(uint8_t v1, uint8_t v2) { buf.push_back(v1); buf.push_back(v2); }
    void b3(uint8_t v1, uint8_t v2, uint8_t v3) { buf.push_back(v1); buf.push_back(v2); buf.push_back(v3); }
    void b4(uint8_t v1, uint8_t v2, uint8_t v3, uint8_t v4) {
        buf.push_back(v1); buf.push_back(v2); buf.push_back(v3); buf.push_back(v4);
    }
    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
    }
    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
    }

    static uint8_t rex(bool w, int reg, int rm) {
        return static_cast<uint8_t>(0x40 | (w ? 8 : 0) | ((reg >> 3) << 2) | (rm >> 3));
    }
    static uint8_t modrm(int mod, int reg, int rm) {
        return static_cast<uint8_t>((mod << 6) | ((reg & 7) << 3) | (rm & 7));
    }

    // Stack slots sit below the 7 saved callee-saved regs (56 bytes at [rbp-8..rbp-56])
    static int32_t ioff(uint8_t idx) { return -64 - 8 * (static_cast<int32_t>(idx) + 1); }
    static int32_t foff(uint8_t idx) { return -576 - 8 * (static_cast<int32_t>(idx) + 1); }

    void mov_rr(int dst, int src) {
        if (dst == src) return;
        b3(rex(true, src, dst), 0x89, modrm(3, src, dst));
    }
    void mov_r_mem(int dst, int32_t disp) {
        b3(rex(true, dst, REG_RBP), 0x8B, modrm(2, dst, REG_RBP));
        u32(static_cast<uint32_t>(disp));
    }
    void mov_mem_r(int32_t disp, int src) {
        b3(rex(true, src, REG_RBP), 0x89, modrm(2, src, REG_RBP));
        u32(static_cast<uint32_t>(disp));
    }
    void mov_r_imm64(int dst, int64_t imm) {
        if (imm == 0) {
            if (dst >= 8) b(rex(false, dst, dst));
            b2(0x31, modrm(3, dst, dst));
            return;
        }
        if (imm >= INT32_MIN && imm <= INT32_MAX) {
            b3(rex(true, 0, dst), 0xC7, modrm(3, 0, dst));
            u32(static_cast<uint32_t>(static_cast<int32_t>(imm)));
            return;
        }
        b2(rex(true, 0, dst), static_cast<uint8_t>(0xB8 + (dst & 7)));
        u64(static_cast<uint64_t>(imm));
    }
    void add_rr(int dst, int src) { b3(rex(true, src, dst), 0x01, modrm(3, src, dst)); }
    void sub_rr(int dst, int src) { b3(rex(true, src, dst), 0x29, modrm(3, src, dst)); }
    void imul_rr(int dst, int src) { b4(rex(true, dst, src), 0x0F, 0xAF, modrm(3, dst, src)); }
    void cmp_rr(int lhs, int rhs) { b3(rex(true, rhs, lhs), 0x39, modrm(3, rhs, lhs)); }
    void test_rr(int a, int b_r) { b3(rex(true, b_r, a), 0x85, modrm(3, b_r, a)); }
    void add_r_imm32(int dst, int32_t imm) {
        b3(rex(true, 0, dst), 0x81, modrm(3, 0, dst));
        u32(static_cast<uint32_t>(imm));
    }

    // Float helpers (xmm0 / xmm1)
    void load_xmm0(int32_t disp) { b4(0xF2, 0x0F, 0x10, 0x85); u32(static_cast<uint32_t>(disp)); }
    void load_xmm1(int32_t disp) { b4(0xF2, 0x0F, 0x10, 0x8D); u32(static_cast<uint32_t>(disp)); }
    void store_xmm0(int32_t disp) { b4(0xF2, 0x0F, 0x11, 0x85); u32(static_cast<uint32_t>(disp)); }

    void jmp_rel32(int32_t target_pc) {
        b(0xE9);
        patches.push_back({buf.size(), target_pc});
        u32(0);
    }
    void jcc_rel32(uint8_t cc_byte2, int32_t target_pc) {
        b2(0x0F, cc_byte2);
        patches.push_back({buf.size(), target_pc});
        u32(0);
    }
};

JitModule* compile_x64_module(
    const Instr* code,
    int32_t code_len,
    const int64_t* const_i,
    int32_t n_const_i,
    const double* const_f,
    int32_t n_const_f,
    bool check_const_bounds,
    int32_t* out_fusion_count
) {
    if (out_fusion_count) *out_fusion_count = 0;
    if (validate_bytecode_impl(code, code_len, n_const_i, n_const_f, check_const_bounds) != 0) {
        return nullptr;
    }
    // 1. Analyze virtual integer register usage & jump targets
    std::array<int32_t, MAX_REGS> use_score{};
    std::array<int32_t, MAX_REGS> def_count{};
    std::array<int32_t, MAX_REGS> read_count{};
    std::vector<uint8_t> is_jump_target(static_cast<size_t>(code_len) + 1, 0);

    auto mark_target = [&](int32_t t) {
        if (t >= 0 && t <= code_len) is_jump_target[static_cast<size_t>(t)] = 1;
    };

    for (int32_t i = 0; i < code_len; ++i) {
        const Instr& ins = code[i];
        switch (ins.op) {
            case OP_LOADI:
                use_score[ins.a] += 1; def_count[ins.a]++; break;
            case OP_MOV: case OP_ADD_IMM:
                use_score[ins.a] += 2; use_score[ins.b] += 2;
                def_count[ins.a]++; read_count[ins.b]++; break;
            case OP_ADDI: case OP_SUBI: case OP_MULI: case OP_DIVI: case OP_MODI:
            case OP_CMPLT: case OP_CMPLE: case OP_CMPEQ: case OP_CMPNE:
                use_score[ins.a] += 2; use_score[ins.b] += 3; use_score[ins.c] += 3;
                def_count[ins.a]++; read_count[ins.b]++; read_count[ins.c]++; break;
            case OP_CMPLTF: case OP_CMPLEF:
                use_score[ins.a] += 2; def_count[ins.a]++; break;
            case OP_JMP:
                mark_target(ins.imm); break;
            case OP_JZ: case OP_JNZ:
                use_score[ins.a] += 3; read_count[ins.a]++; mark_target(ins.imm); break;
            case OP_FOR_STEP:
                use_score[ins.a] += 10; use_score[ins.b] += 8; use_score[ins.c] += 10;
                def_count[ins.a]++; read_count[ins.a]++; read_count[ins.b]++; read_count[ins.c]++;
                mark_target(ins.imm); break;
            case OP_I2F:
                use_score[ins.b] += 2; read_count[ins.b]++; break;
            case OP_F2I:
                use_score[ins.a] += 2; def_count[ins.a]++; break;
            case OP_RET_I:
                use_score[ins.a] += 2; read_count[ins.a]++; break;
            default: break;
        }
    }

    // Implicit fallthrough reads r[0]
    read_count[0]++;

    // Select top-11 hot virtual integer registers for hardware register pinning
    std::array<int, MAX_REGS> vreg_to_phys;
    vreg_to_phys.fill(-1);
    std::vector<int> order(MAX_REGS);
    for (int v = 0; v < MAX_REGS; ++v) order[static_cast<size_t>(v)] = v;
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) {
        return use_score[static_cast<size_t>(x)] > use_score[static_cast<size_t>(y)];
    });
    int n_pinned = 0;
    for (int v : order) {
        if (n_pinned >= 11 || use_score[static_cast<size_t>(v)] == 0) break;
        vreg_to_phys[static_cast<size_t>(v)] = PHYS_POOL[n_pinned++];
    }

    X64Emitter e;
    e.buf.reserve(static_cast<size_t>(code_len) * 20 + 256);

    auto get_src = [&](uint8_t vreg, int scratch) -> int {
        int p = vreg_to_phys[vreg];
        if (p >= 0) return p;
        e.mov_r_mem(scratch, X64Emitter::ioff(vreg));
        return scratch;
    };
    auto get_dst = [&](uint8_t vreg, int scratch) -> int {
        int p = vreg_to_phys[vreg];
        return (p >= 0) ? p : scratch;
    };
    auto commit_dst = [&](uint8_t vreg, int reg) {
        int p = vreg_to_phys[vreg];
        if (p >= 0) {
            e.mov_rr(p, reg);
        } else {
            e.mov_mem_r(X64Emitter::ioff(vreg), reg);
        }
    };

    // Prologue: save rbp + 7 regs (rbx, r12..r15, rsi, rdi) = 64 bytes total on stack
    e.b(0x55);                    // push rbp
    e.b3(0x48, 0x89, 0xE5);       // mov rbp, rsp
    e.b(0x53);                    // push rbx
    e.b2(0x41, 0x54);             // push r12
    e.b2(0x41, 0x55);             // push r13
    e.b2(0x41, 0x56);             // push r14
    e.b2(0x41, 0x57);             // push r15
    e.b(0x56);                    // push rsi
    e.b(0x57);                    // push rdi
    e.b3(0x48, 0x81, 0xEC); e.u32(1088); // sub rsp, 1088 (16-byte aligned)

    // Save incoming args into r8 (args ptr) and r9d (n_args) before zeroing/pinning
#ifdef _WIN32
    e.b3(0x49, 0x89, 0xC8);       // mov r8, rcx
    e.b3(0x41, 0x89, 0xD1);       // mov r9d, edx
#else
    e.b3(0x49, 0x89, 0xF8);       // mov r8, rdi
    e.b3(0x41, 0x89, 0xF1);       // mov r9d, esi
#endif
    // Zero all 128 stack slots [rbp-1088 .. rbp-65] (64 int64 + 64 double) so uninitialized reads match VM
    e.b3(0x48, 0x8D, 0xBD); e.u32(static_cast<uint32_t>(-1088)); // lea rdi, [rbp - 1088]
    e.b2(0x31, 0xC0);             // xor eax, eax
    e.b(0xB9); e.u32(128);        // mov ecx, 128
    e.b(0xFC);                    // cld
    e.b3(0xF3, 0x48, 0xAB);       // rep stosq

    // Clamp n_args (r9d) to [0, MAX_REGS] and guard null args pointer
    e.b3(0x4D, 0x85, 0xC0);       // test r8, r8
    e.b2(0x75, 0x03);             // jnz +3
    e.b3(0x45, 0x31, 0xC9);       // xor r9d, r9d
    e.b3(0x45, 0x85, 0xC9);       // test r9d, r9d
    e.b2(0x79, 0x03);             // jns +3
    e.b3(0x45, 0x31, 0xC9);       // xor r9d, r9d
    e.b4(0x41, 0x83, 0xF9, MAX_REGS); // cmp r9d, 64
    e.b2(0x7E, 0x06);             // jle +6
    e.b2(0x41, 0xB9); e.u32(MAX_REGS); // mov r9d, 64

    // Copy args[0..n_args-1] into stack slots [rbp - 72 - i*8]
    e.b3(0x45, 0x31, 0xD2);       // xor r10d, r10d (i = 0)
    size_t copy_loop = e.buf.size();
    e.b3(0x45, 0x39, 0xCA);       // cmp r10d, r9d
    e.b2(0x0F, 0x8D); size_t copy_jge = e.buf.size(); e.u32(0);
    e.b4(0x4B, 0x8B, 0x04, 0xD0); // mov rax, [r8 + r10*8]
    e.b3(0x48, 0x89, 0xE9);       // mov rcx, rbp
    e.b4(0x48, 0x83, 0xE9, 0x48); // sub rcx, 72
    e.b3(0x4C, 0x89, 0xD2);       // mov rdx, r10
    e.b4(0x48, 0xC1, 0xE2, 0x03); // shl rdx, 3
    e.b3(0x48, 0x29, 0xD1);       // sub rcx, rdx
    e.b3(0x48, 0x89, 0x01);       // mov [rcx], rax
    e.b3(0x41, 0xFF, 0xC2);       // inc r10d
    e.b(0xE9);
    int32_t back_rel = static_cast<int32_t>(copy_loop) - static_cast<int32_t>(e.buf.size() + 4);
    e.u32(static_cast<uint32_t>(back_rel));
    int32_t done_rel = static_cast<int32_t>(e.buf.size()) - static_cast<int32_t>(copy_jge + 4);
    std::memcpy(e.buf.data() + copy_jge, &done_rel, 4);

    // Materialize pinned regs: copy n_args into eax (scratch, never pinned)
    e.b3(0x44, 0x89, 0xC8); // mov eax, r9d
    for (int v = 0; v < MAX_REGS; ++v) {
        int p = vreg_to_phys[static_cast<size_t>(v)];
        if (p < 0) continue;
        e.b(0x3D); e.u32(static_cast<uint32_t>(v)); // cmp eax, v
        e.b2(0x0F, 0x8E); size_t jle_pos = e.buf.size(); e.u32(0);
        e.mov_r_mem(p, X64Emitter::ioff(static_cast<uint8_t>(v)));
        e.b(0xE9); size_t jmp_pos = e.buf.size(); e.u32(0);
        int32_t to_zero = static_cast<int32_t>(e.buf.size()) - static_cast<int32_t>(jle_pos + 4);
        std::memcpy(e.buf.data() + jle_pos, &to_zero, 4);
        e.mov_r_imm64(p, 0);
        int32_t to_end = static_cast<int32_t>(e.buf.size()) - static_cast<int32_t>(jmp_pos + 4);
        std::memcpy(e.buf.data() + jmp_pos, &to_end, 4);
    }

    std::vector<size_t> pc_offsets(static_cast<size_t>(code_len) + 1, 0);

    for (int32_t i = 0; i < code_len; ++i) {
        pc_offsets[static_cast<size_t>(i)] = e.buf.size();
        const Instr& ins = code[i];

        // Compare-Branch Fusion: OP_CMP* followed immediately by OP_JZ/JNZ consuming ins.a
        if ((ins.op == OP_CMPLT || ins.op == OP_CMPLE || ins.op == OP_CMPEQ || ins.op == OP_CMPNE) &&
            i + 1 < code_len && !is_jump_target[static_cast<size_t>(i + 1)] &&
            (code[i + 1].op == OP_JZ || code[i + 1].op == OP_JNZ) &&
            code[i + 1].a == ins.a && def_count[ins.a] == 1 && read_count[ins.a] == 1) {
            int pb = get_src(ins.b, REG_RAX);
            int pc_r = get_src(ins.c, REG_RCX);
            e.cmp_rr(pb, pc_r);
            bool is_jz = (code[i + 1].op == OP_JZ);
            uint8_t cc = 0x8C;
            if (ins.op == OP_CMPLT)      cc = is_jz ? 0x8D : 0x8C; // jge / jl
            else if (ins.op == OP_CMPLE) cc = is_jz ? 0x8F : 0x8E; // jg  / jle
            else if (ins.op == OP_CMPEQ) cc = is_jz ? 0x85 : 0x84; // jne / je
            else if (ins.op == OP_CMPNE) cc = is_jz ? 0x84 : 0x85; // je  / jne
            e.jcc_rel32(cc, code[i + 1].imm);
            if (out_fusion_count) (*out_fusion_count)++;
            pc_offsets[static_cast<size_t>(i + 1)] = e.buf.size();
            ++i;
            continue;
        }

        switch (ins.op) {
            case OP_NOP: break;
            case OP_LOADI: {
                int dst = get_dst(ins.a, REG_RAX);
                e.mov_r_imm64(dst, const_i[ins.imm]);
                if (vreg_to_phys[ins.a] < 0) e.mov_mem_r(X64Emitter::ioff(ins.a), dst);
                break;
            }
            case OP_LOADF: {
                int64_t bits;
                std::memcpy(&bits, &const_f[ins.imm], sizeof(bits));
                e.mov_r_imm64(REG_RAX, bits);
                e.mov_mem_r(X64Emitter::foff(ins.a), REG_RAX);
                break;
            }
            case OP_MOV: {
                int src = get_src(ins.b, REG_RAX);
                commit_dst(ins.a, src);
                break;
            }
            case OP_MOVF:
                e.load_xmm0(X64Emitter::foff(ins.b));
                e.store_xmm0(X64Emitter::foff(ins.a));
                break;
            case OP_ADDI: {
                int dst = get_dst(ins.a, REG_RAX);
                int pb = get_src(ins.b, REG_RAX);
                int pc_r = get_src(ins.c, REG_RCX);
                if (dst == pb) {
                    e.add_rr(dst, pc_r);
                } else if (dst == pc_r) {
                    e.add_rr(dst, pb);
                } else {
                    e.mov_rr(dst, pb);
                    e.add_rr(dst, pc_r);
                }
                if (vreg_to_phys[ins.a] < 0) e.mov_mem_r(X64Emitter::ioff(ins.a), dst);
                break;
            }
            case OP_SUBI: {
                int dst = get_dst(ins.a, REG_RAX);
                int pb = get_src(ins.b, REG_RAX);
                int pc_r = get_src(ins.c, REG_RCX);
                if (dst == pc_r && dst != pb) {
                    e.mov_rr(REG_RDX, pc_r);
                    e.mov_rr(dst, pb);
                    e.sub_rr(dst, REG_RDX);
                } else {
                    e.mov_rr(dst, pb);
                    e.sub_rr(dst, pc_r);
                }
                if (vreg_to_phys[ins.a] < 0) e.mov_mem_r(X64Emitter::ioff(ins.a), dst);
                break;
            }
            case OP_MULI: {
                int dst = get_dst(ins.a, REG_RAX);
                int pb = get_src(ins.b, REG_RAX);
                int pc_r = get_src(ins.c, REG_RCX);
                if (dst == pb) {
                    e.imul_rr(dst, pc_r);
                } else if (dst == pc_r) {
                    e.imul_rr(dst, pb);
                } else {
                    e.mov_rr(dst, pb);
                    e.imul_rr(dst, pc_r);
                }
                if (vreg_to_phys[ins.a] < 0) e.mov_mem_r(X64Emitter::ioff(ins.a), dst);
                break;
            }
            case OP_DIVI:
            case OP_MODI: {
                int pb = get_src(ins.b, REG_RAX);
                int pc_r = get_src(ins.c, REG_RCX);
                e.mov_rr(REG_RAX, pb);
                e.mov_rr(REG_RCX, pc_r);
                // Guard 1: rcx == 0 -> 0
                e.test_rr(REG_RCX, REG_RCX);
                e.b2(0x0F, 0x84); size_t jz_zero1 = e.buf.size(); e.u32(0);
                // Guard 2: rax == INT64_MIN && rcx == -1 -> 0
                e.b4(0x48, 0x83, 0xF9, 0xFF); // cmp rcx, -1
                e.b2(0x0F, 0x85); size_t jne_div = e.buf.size(); e.u32(0);
                e.mov_r_imm64(REG_RDX, INT64_MIN);
                e.cmp_rr(REG_RAX, REG_RDX);
                e.b2(0x0F, 0x84); size_t jz_zero2 = e.buf.size(); e.u32(0);
                int32_t to_div = static_cast<int32_t>(e.buf.size()) - static_cast<int32_t>(jne_div + 4);
                std::memcpy(e.buf.data() + jne_div, &to_div, 4);
                e.b2(0x48, 0x99);       // cqo
                e.b3(0x48, 0xF7, 0xF9); // idiv rcx (rax=q, rdx=r)
                // Python floor semantics: if r != 0 && (r ^ b) < 0 -> q -= 1 / r += b
                if (ins.op == OP_DIVI) {
                    e.test_rr(REG_RDX, REG_RDX);
                    e.b2(0x74, 0x09);             // jz +9 (skip xor+jns+sub)
                    e.b3(0x48, 0x31, 0xCA);       // xor rdx, rcx
                    e.b2(0x79, 0x04);             // jns +4 (skip sub)
                    e.b4(0x48, 0x83, 0xE8, 0x01); // sub rax, 1
                } else {
                    e.mov_rr(REG_RAX, REG_RDX);
                    e.test_rr(REG_RAX, REG_RAX);
                    e.b2(0x74, 0x08);             // jz +8 (skip xor+jns+add)
                    e.b3(0x48, 0x31, 0xCA);       // xor rdx, rcx
                    e.b2(0x79, 0x03);             // jns +3 (skip add)
                    e.add_rr(REG_RAX, REG_RCX);   // add rax, rcx (3 bytes)
                }
                e.b(0xE9); size_t jmp_done = e.buf.size(); e.u32(0);
                size_t zero_lbl = e.buf.size();
                int32_t to_z1 = static_cast<int32_t>(zero_lbl) - static_cast<int32_t>(jz_zero1 + 4);
                int32_t to_z2 = static_cast<int32_t>(zero_lbl) - static_cast<int32_t>(jz_zero2 + 4);
                std::memcpy(e.buf.data() + jz_zero1, &to_z1, 4);
                std::memcpy(e.buf.data() + jz_zero2, &to_z2, 4);
                e.mov_r_imm64(REG_RAX, 0);
                int32_t to_done = static_cast<int32_t>(e.buf.size()) - static_cast<int32_t>(jmp_done + 4);
                std::memcpy(e.buf.data() + jmp_done, &to_done, 4);
                commit_dst(ins.a, REG_RAX);
                break;
            }
            case OP_ADD_IMM: {
                int dst = get_dst(ins.a, REG_RAX);
                int pb = get_src(ins.b, REG_RAX);
                e.mov_rr(dst, pb);
                e.add_r_imm32(dst, ins.imm);
                if (vreg_to_phys[ins.a] < 0) e.mov_mem_r(X64Emitter::ioff(ins.a), dst);
                break;
            }
            case OP_ADDF:
                e.load_xmm0(X64Emitter::foff(ins.b));
                e.load_xmm1(X64Emitter::foff(ins.c));
                e.b4(0xF2, 0x0F, 0x58, 0xC1);
                e.store_xmm0(X64Emitter::foff(ins.a));
                break;
            case OP_SUBF:
                e.load_xmm0(X64Emitter::foff(ins.b));
                e.load_xmm1(X64Emitter::foff(ins.c));
                e.b4(0xF2, 0x0F, 0x5C, 0xC1);
                e.store_xmm0(X64Emitter::foff(ins.a));
                break;
            case OP_MULF:
                e.load_xmm0(X64Emitter::foff(ins.b));
                e.load_xmm1(X64Emitter::foff(ins.c));
                e.b4(0xF2, 0x0F, 0x59, 0xC1);
                e.store_xmm0(X64Emitter::foff(ins.a));
                break;
            case OP_DIVF:
                e.load_xmm0(X64Emitter::foff(ins.b));
                e.load_xmm1(X64Emitter::foff(ins.c));
                e.b4(0xF2, 0x0F, 0x5E, 0xC1);
                e.store_xmm0(X64Emitter::foff(ins.a));
                break;
            case OP_CMPLT:
            case OP_CMPLE:
            case OP_CMPEQ:
            case OP_CMPNE: {
                int pb = get_src(ins.b, REG_RAX);
                int pc_r = get_src(ins.c, REG_RCX);
                e.cmp_rr(pb, pc_r);
                uint8_t setcc = 0x9C;
                if (ins.op == OP_CMPLE) setcc = 0x9E;
                else if (ins.op == OP_CMPEQ) setcc = 0x94;
                else if (ins.op == OP_CMPNE) setcc = 0x95;
                e.b3(0x0F, setcc, 0xC0);       // setcc al
                e.b4(0x48, 0x0F, 0xB6, 0xC0);  // movzx rax, al
                commit_dst(ins.a, REG_RAX);
                break;
            }
            case OP_CMPLTF:
            case OP_CMPLEF: {
                e.load_xmm0(X64Emitter::foff(ins.b));
                e.load_xmm1(X64Emitter::foff(ins.c));
                e.b4(0x66, 0x0F, 0x2E, 0xC1);
                uint8_t setcc = (ins.op == OP_CMPLTF) ? 0x92 : 0x96;
                e.b3(0x0F, setcc, 0xC0);
                e.b4(0x48, 0x0F, 0xB6, 0xC0);
                commit_dst(ins.a, REG_RAX);
                break;
            }
            case OP_JMP:
                e.jmp_rel32(ins.imm);
                break;
            case OP_JZ: {
                int pa = get_src(ins.a, REG_RAX);
                e.test_rr(pa, pa);
                e.jcc_rel32(0x84, ins.imm);
                break;
            }
            case OP_JNZ: {
                int pa = get_src(ins.a, REG_RAX);
                e.test_rr(pa, pa);
                e.jcc_rel32(0x85, ins.imm);
                break;
            }
            case OP_FOR_STEP: {
                int pa = get_src(ins.a, REG_RAX);
                int pb = get_src(ins.b, REG_RCX);
                e.add_rr(pa, pb);
                if (vreg_to_phys[ins.a] < 0) e.mov_mem_r(X64Emitter::ioff(ins.a), pa);
                int pc_r = get_src(ins.c, REG_RCX);
                e.cmp_rr(pa, pc_r);
                e.jcc_rel32(0x8C, ins.imm);
                break;
            }
            case OP_I2F: {
                int pb = get_src(ins.b, REG_RAX);
                e.mov_rr(REG_RAX, pb);
                e.b4(0xF2, 0x48, 0x0F, 0x2A); e.b(0xC0);
                e.store_xmm0(X64Emitter::foff(ins.a));
                break;
            }
            case OP_F2I:
                e.load_xmm0(X64Emitter::foff(ins.b));
                e.b4(0xF2, 0x48, 0x0F, 0x2C); e.b(0xC0);
                commit_dst(ins.a, REG_RAX);
                break;
            case OP_RET_I: {
                int pa = get_src(ins.a, REG_RAX);
                e.mov_rr(REG_RAX, pa);
                e.jmp_rel32(-1);
                break;
            }
            case OP_RET_F:
                e.mov_r_mem(REG_RAX, X64Emitter::foff(ins.a));
                e.jmp_rel32(-1);
                break;
            default:
                break;
        }
    }
    pc_offsets[static_cast<size_t>(code_len)] = e.buf.size();
    int r0 = get_src(0, REG_RAX);
    e.mov_rr(REG_RAX, r0);

    // Unified epilogue
    size_t epilogue_off = e.buf.size();
    e.b3(0x48, 0x81, 0xC4); e.u32(1088); // add rsp, 1088
    e.b(0x5F);                    // pop rdi
    e.b(0x5E);                    // pop rsi
    e.b2(0x41, 0x5F);             // pop r15
    e.b2(0x41, 0x5E);             // pop r14
    e.b2(0x41, 0x5D);             // pop r13
    e.b2(0x41, 0x5C);             // pop r12
    e.b(0x5B);                    // pop rbx
    e.b(0x5D);                    // pop rbp
    e.b(0xC3);                    // ret

    for (const auto& p : e.patches) {
        size_t target_off = epilogue_off;
        if (p.target_pc >= 0) {
            const int32_t tpc = std::max(0, std::min(code_len, p.target_pc));
            target_off = pc_offsets[static_cast<size_t>(tpc)];
        }
        const int32_t rel = static_cast<int32_t>(target_off) - static_cast<int32_t>(p.disp_offset + 4);
        std::memcpy(e.buf.data() + p.disp_offset, &rel, 4);
    }

    const size_t sz = (e.buf.size() + 4095) & ~static_cast<size_t>(4095);
#ifdef _WIN32
    void* mem = VirtualAlloc(nullptr, sz, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!mem) return nullptr;
    std::memcpy(mem, e.buf.data(), e.buf.size());
    DWORD old_prot = 0;
    if (!VirtualProtect(mem, sz, PAGE_EXECUTE_READ, &old_prot)) {
        VirtualFree(mem, 0, MEM_RELEASE);
        return nullptr;
    }
#else
    void* mem = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return nullptr;
    std::memcpy(mem, e.buf.data(), e.buf.size());
    if (mprotect(mem, sz, PROT_READ | PROT_EXEC) != 0) {
        munmap(mem, sz);
        return nullptr;
    }
#endif
    return new JitModule{mem, sz};
}

#endif  // x86_64

}  // namespace

extern "C" {

AGIVM_API int64_t agi_vm_exec_i64(
    const Instr* code,
    int32_t code_len,
    const int64_t* const_i,
    const double* const_f,
    const int64_t* args,
    int32_t n_args
) {
    if (!code || code_len <= 0) return 0;
    return run_vm_i64_impl(code, code_len, const_i, const_f, args, n_args, 0, nullptr);
}

AGIVM_API int64_t agi_vm_exec_sandbox_i64(
    const Instr* code,
    int32_t code_len,
    const int64_t* const_i,
    const double* const_f,
    const int64_t* args,
    int32_t n_args,
    int64_t max_steps,
    int32_t* out_status
) {
    if (!code || code_len <= 0) {
        if (out_status) *out_status = -1;
        return 0;
    }
    return run_vm_i64_impl(code, code_len, const_i, const_f, args, n_args, max_steps, out_status);
}

AGIVM_API int agi_vm_parallel_map_i64(
    const Instr* code,
    int32_t code_len,
    const int64_t* const_i,
    const double* const_f,
    const int64_t* tasks_args,
    int64_t n_tasks,
    int32_t stride,
    int32_t n_threads,
    int64_t* out_results
) {
    if (!code || code_len <= 0 || !tasks_args || !out_results || n_tasks < 0) return -1;
    if (validate_bytecode_impl(code, code_len, 0, 0, false) != 0) return -2;
    if (n_tasks == 0) return 0;
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw < 1) hw = 4;
    int workers = (n_threads > 0) ? std::min(n_threads, hw) : hw;
    workers = std::max(1, std::min(workers, static_cast<int>(n_tasks)));

    if (workers == 1) {
        for (int64_t i = 0; i < n_tasks; ++i) {
            out_results[i] = run_vm_i64_impl(code, code_len, const_i, const_f, tasks_args + i * stride, stride, 0, nullptr, true);
        }
        return 0;
    }

    std::atomic<int64_t> next_idx{0};
    const int64_t chunk = std::max<int64_t>(1, std::min<int64_t>(256, n_tasks / (workers * 8)));
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(workers));
    for (int w = 0; w < workers; ++w) {
        pool.emplace_back([&]() {
            while (true) {
                const int64_t st = next_idx.fetch_add(chunk, std::memory_order_relaxed);
                if (st >= n_tasks) break;
                const int64_t ed = std::min(st + chunk, n_tasks);
                for (int64_t i = st; i < ed; ++i) {
                    out_results[i] = run_vm_i64_impl(code, code_len, const_i, const_f, tasks_args + i * stride, stride, 0, nullptr, true);
                }
            }
        });
    }
    for (auto& t : pool) t.join();
    return 0;
}

AGIVM_API int32_t agi_vm_validate_bytecode(
    const Instr* code,
    int32_t code_len,
    int32_t n_const_i,
    int32_t n_const_f
) {
    return validate_bytecode_impl(code, code_len, n_const_i, n_const_f, true);
}

AGIVM_API void* agi_jit_compile_x64(
    const Instr* code,
    int32_t code_len,
    const int64_t* const_i,
    const double* const_f
) {
#if defined(__x86_64__) || defined(_M_X64)
    if (!code || code_len <= 0) return nullptr;
    return static_cast<void*>(compile_x64_module(code, code_len, const_i, 0, const_f, 0, false, nullptr));
#else
    (void)code; (void)code_len; (void)const_i; (void)const_f;
    return nullptr;
#endif
}

AGIVM_API void* agi_jit_compile_x64_checked(
    const Instr* code,
    int32_t code_len,
    const int64_t* const_i,
    int32_t n_const_i,
    const double* const_f,
    int32_t n_const_f,
    int32_t* out_fusion_count
) {
#if defined(__x86_64__) || defined(_M_X64)
    if (!code || code_len <= 0) return nullptr;
    return static_cast<void*>(compile_x64_module(code, code_len, const_i, n_const_i, const_f, n_const_f, true, out_fusion_count));
#else
    (void)code; (void)code_len; (void)const_i; (void)n_const_i; (void)const_f; (void)n_const_f; (void)out_fusion_count;
    return nullptr;
#endif
}

AGIVM_API void agi_jit_free_x64(void* handle) {
#if defined(__x86_64__) || defined(_M_X64)
    if (!handle) return;
    auto* mod = static_cast<JitModule*>(handle);
#ifdef _WIN32
    if (mod->mem) VirtualFree(mod->mem, 0, MEM_RELEASE);
#else
    if (mod->mem) munmap(mod->mem, mod->size);
#endif
    delete mod;
#else
    (void)handle;
#endif
}

AGIVM_API int64_t agi_jit_exec_x64(void* handle, const int64_t* args, int32_t n_args) {
#if defined(__x86_64__) || defined(_M_X64)
    if (!handle) return 0;
    auto* mod = static_cast<JitModule*>(handle);
    auto fn = reinterpret_cast<JitFnI64>(mod->mem);
    return fn(args, n_args);
#else
    (void)handle; (void)args; (void)n_args;
    return 0;
#endif
}

AGIVM_API int agi_jit_parallel_map_x64(
    void* handle,
    const int64_t* tasks_args,
    int64_t n_tasks,
    int32_t stride,
    int32_t n_threads,
    int64_t* out_results
) {
#if defined(__x86_64__) || defined(_M_X64)
    if (!handle || !tasks_args || !out_results || n_tasks < 0) return -1;
    if (n_tasks == 0) return 0;
    auto* mod = static_cast<JitModule*>(handle);
    auto fn = reinterpret_cast<JitFnI64>(mod->mem);
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw < 1) hw = 4;
    int workers = (n_threads > 0) ? std::min(n_threads, hw) : hw;
    workers = std::max(1, std::min(workers, static_cast<int>(n_tasks)));

    if (workers == 1) {
        for (int64_t i = 0; i < n_tasks; ++i) {
            out_results[i] = fn(tasks_args + i * stride, stride);
        }
        return 0;
    }

    std::atomic<int64_t> next_idx{0};
    const int64_t chunk = std::max<int64_t>(1, std::min<int64_t>(512, n_tasks / (workers * 8)));
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(workers));
    for (int w = 0; w < workers; ++w) {
        pool.emplace_back([&]() {
            while (true) {
                const int64_t st = next_idx.fetch_add(chunk, std::memory_order_relaxed);
                if (st >= n_tasks) break;
                const int64_t ed = std::min(st + chunk, n_tasks);
                for (int64_t i = st; i < ed; ++i) {
                    out_results[i] = fn(tasks_args + i * stride, stride);
                }
            }
        });
    }
    for (auto& t : pool) t.join();
    return 0;
#else
    (void)handle; (void)tasks_args; (void)n_tasks; (void)stride; (void)n_threads; (void)out_results;
    return -1;
#endif
}

}  // extern "C"
