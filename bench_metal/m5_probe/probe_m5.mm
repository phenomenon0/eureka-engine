// Apple M5 Pro Metal 4 Silicon Microbenchmark Suite (Wave 0: metal4-microbench)
// Build:
//   DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcrun metal -std=metal4.0 -O3 -c probe_m5.metal -o probe_m5.air
//   DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcrun metallib probe_m5.air -o probe_m5.metallib
//   DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcrun clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation probe_m5.mm -o probe_m5

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <tuple>
#include <unistd.h>
#include <vector>

static constexpr double PEAK_BW_GBS = 307.0; // Apple M5 Pro spec peak DRAM bandwidth
static constexpr int WARMUP_ITERS = 10;
static constexpr int BENCH_ITERS  = 55; // >= 50 GPU timed iterations

// ============================================================================
// FP16 / BF16 Host Conversion Helpers
// ============================================================================

static inline uint16_t float_to_fp16(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static inline float fp16_to_float(uint16_t u) {
    __fp16 h;
    memcpy(&h, &u, 2);
    return static_cast<float>(h);
}

static inline uint16_t float_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline float bf16_to_float(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// ============================================================================
// Quantized Block Layouts (must match probe_m5.metal bit-for-bit!)
// ============================================================================

struct __attribute__((packed)) block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K size");

struct __attribute__((packed)) block_q6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K size");

struct alignas(16) block_q4_m5_g64 {
    uint32_t qs[32];
    uint16_t sb[8]; // 4 x half2(scale, bias)
};
static_assert(sizeof(block_q4_m5_g64) == 144, "block_q4_m5_g64 size");

struct alignas(16) block_q4_m5_g64_u4 {
    uint32_t qs[32][4]; // 32 x uint4 (4 rows)
    uint16_t sb[16][2]; // 16 x half2
};
static_assert(sizeof(block_q4_m5_g64_u4) == 576, "block_q4_m5_g64_u4 size");

struct alignas(16) block_q4_m5_g32_u4 {
    uint32_t qs[32][4];
    uint16_t sb[32][2];
};
static_assert(sizeof(block_q4_m5_g32_u4) == 640, "block_q4_m5_g32_u4 size");

struct alignas(16) block_q4_m5_g128_u4 {
    uint32_t qs[32][4];
    uint16_t sb[8][2];
};
static_assert(sizeof(block_q4_m5_g128_u4) == 544, "block_q4_m5_g128_u4 size");

struct alignas(8) block_q3_m5_g64_u4 {
    uint16_t q2[32][4];
    uint8_t  q1[32][4];
    uint16_t sb[16][2];
};
static_assert(sizeof(block_q3_m5_g64_u4) == 448, "block_q3_m5_g64_u4 size");

struct alignas(8) block_q2_m5_g64_u4 {
    uint16_t qs[32][4];
    uint16_t sb[16][2];
};
static_assert(sizeof(block_q2_m5_g64_u4) == 320, "block_q2_m5_g64_u4 size");

struct alignas(16) block_q8_m5_g32 {
    int8_t   qs[256];
    uint16_t s[8];
};
static_assert(sizeof(block_q8_m5_g32) == 272, "block_q8_m5_g32 size");

struct alignas(8) block_q8_m5_g64 {
    int8_t   qs[256];
    uint16_t s[4];
};
static_assert(sizeof(block_q8_m5_g64) == 264, "block_q8_m5_g64 size");

struct GemvParams { uint32_t N; uint32_t K; };
struct GemmParams { uint32_t M; uint32_t N; uint32_t K; };

// ============================================================================
// Statistics & Timing Helpers
// ============================================================================

struct BenchStats {
    double med_us;
    double p10_us;
    double p90_us;
    double min_us;
};

static BenchStats compute_stats(std::vector<double>& times_sec) {
    std::sort(times_sec.begin(), times_sec.end());
    size_t n = times_sec.size();
    auto pct = [&](double p) {
        size_t idx = static_cast<size_t>(p * (n - 1));
        return times_sec[idx] * 1e6;
    };
    return { pct(0.50), pct(0.10), pct(0.90), times_sec[0] * 1e6 };
}

static inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name, bool allow_fail = false) {
    NSString* fnName = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [lib newFunctionWithName:fnName];
    if (!fn) {
        if (!allow_fail) {
            fprintf(stderr, "FATAL: Metal function '%s' not found!\n", name);
            exit(1);
        }
        return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        if (!allow_fail) {
            fprintf(stderr, "FATAL: Pipeline '%s' failed: %s\n", name, err ? err.localizedDescription.UTF8String : "unknown");
            exit(1);
        } else {
            printf("  [INFO] Pipeline '%s' unsupported at runtime: %s\n", name, err ? err.localizedDescription.UTF8String : "unknown");
        }
    }
    return pso;
}

// ============================================================================
// Deterministic Quant Block Generators & Exact CPU FP32 Reference Evaluators
// ============================================================================

static void fill_q4_k(block_q4_K* dst, size_t n_blocks, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> df(0.005f, 0.03f);
    for (size_t b = 0; b < n_blocks; ++b) {
        dst[b].d    = float_to_fp16(df(rng));
        dst[b].dmin = float_to_fp16(df(rng));
        for (int i = 0; i < 12; ++i) dst[b].scales[i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int i = 0; i < 128; ++i) dst[b].qs[i] = static_cast<uint8_t>(rng() & 0xFFu);
    }
}

static void ref_gemv_q4_k(const block_q4_K* W, const float* x, float* y, uint32_t N, uint32_t K) {
    uint32_t nb = K / 256;
    for (uint32_t r = 0; r < N; ++r) {
        double sum = 0.0;
        for (uint32_t b = 0; b < nb; ++b) {
            const block_q4_K& blk = W[r * nb + b];
            float d  = fp16_to_float(blk.d);
            float dm = fp16_to_float(blk.dmin);
            auto get_sm = [&](int j, float& sc, float& mn) {
                if (j < 4) {
                    sc = float(blk.scales[j] & 63);
                    mn = float(blk.scales[j + 4] & 63);
                } else {
                    sc = float((blk.scales[j + 4] & 0xF) | ((blk.scales[j - 4] >> 6) << 4));
                    mn = float((blk.scales[j + 4] >> 4)  | ((blk.scales[j]     >> 6) << 4));
                }
            };
            for (int g = 0; g < 4; ++g) {
                float sc0, mn0, sc1, mn1;
                get_sm(2 * g, sc0, mn0);
                get_sm(2 * g + 1, sc1, mn1);
                for (int i = 0; i < 32; ++i) {
                    uint8_t byte = blk.qs[g * 32 + i];
                    float wlo = d * sc0 * float(byte & 0xF) - dm * mn0;
                    float whi = d * sc1 * float(byte >> 4)  - dm * mn1;
                    sum += double(wlo) * double(x[b * 256 + g * 64 + i]);
                    sum += double(whi) * double(x[b * 256 + g * 64 + 32 + i]);
                }
            }
        }
        y[r] = float(sum);
    }
}

static void fill_q6_k(block_q6_K* dst, size_t n_blocks, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> df(0.002f, 0.015f);
    for (size_t b = 0; b < n_blocks; ++b) {
        for (int i = 0; i < 128; ++i) dst[b].ql[i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int i = 0; i < 64; ++i)  dst[b].qh[i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int i = 0; i < 16; ++i)  dst[b].scales[i] = static_cast<int8_t>((int)(rng() % 61) - 30);
        dst[b].d = float_to_fp16(df(rng));
    }
}

static void ref_gemv_q6_k(const block_q6_K* W, const float* x, float* y, uint32_t N, uint32_t K) {
    uint32_t nb = K / 256;
    for (uint32_t r = 0; r < N; ++r) {
        double sum = 0.0;
        for (uint32_t b = 0; b < nb; ++b) {
            const block_q6_K& blk = W[r * nb + b];
            float d = fp16_to_float(blk.d);
            for (int h = 0; h < 2; ++h) {
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    uint8_t ql0 = blk.ql[h * 64 + l];
                    uint8_t ql1 = blk.ql[h * 64 + l + 32];
                    uint8_t qh0 = blk.qh[h * 32 + l];
                    int q1 = ((ql0 & 0xF) | (((qh0 >> 0) & 3) << 4)) - 32;
                    int q2 = ((ql1 & 0xF) | (((qh0 >> 2) & 3) << 4)) - 32;
                    int q3 = ((ql0 >> 4)  | (((qh0 >> 4) & 3) << 4)) - 32;
                    int q4 = ((ql1 >> 4)  | (((qh0 >> 6) & 3) << 4)) - 32;
                    int base = b * 256 + h * 128 + l;
                    sum += double(d * blk.scales[h * 8 + is + 0] * q1) * x[base + 0];
                    sum += double(d * blk.scales[h * 8 + is + 2] * q2) * x[base + 32];
                    sum += double(d * blk.scales[h * 8 + is + 4] * q3) * x[base + 64];
                    sum += double(d * blk.scales[h * 8 + is + 6] * q4) * x[base + 96];
                }
            }
        }
        y[r] = float(sum);
    }
}

static void fill_q4_m5_g64(block_q4_m5_g64* dst, size_t n_blocks, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ds(0.02f, 0.12f);
    std::uniform_real_distribution<float> db(-0.8f, -0.1f);
    for (size_t b = 0; b < n_blocks; ++b) {
        for (int l = 0; l < 32; ++l) dst[b].qs[l] = rng();
        for (int g = 0; g < 4; ++g) {
            dst[b].sb[2 * g + 0] = float_to_fp16(ds(rng));
            dst[b].sb[2 * g + 1] = float_to_fp16(db(rng));
        }
    }
}

static void ref_gemv_q4_m5_g64(const block_q4_m5_g64* W, const float* x, float* y, uint32_t N, uint32_t K) {
    uint32_t nb = K / 256;
    for (uint32_t r = 0; r < N; ++r) {
        double sum = 0.0;
        for (uint32_t b = 0; b < nb; ++b) {
            const block_q4_m5_g64& blk = W[r * nb + b];
            for (int l = 0; l < 32; ++l) {
                int g = l / 8;
                float s = fp16_to_float(blk.sb[2 * g + 0]);
                float bi = fp16_to_float(blk.sb[2 * g + 1]);
                uint32_t word = blk.qs[l];
                for (int i = 0; i < 4; ++i) {
                    uint8_t byte = (word >> (i * 8)) & 0xFFu;
                    float wlo = s * float(byte & 0xF) + bi;
                    float whi = s * float(byte >> 4)  + bi;
                    sum += double(wlo) * x[b * 256 + l * 8 + i];
                    sum += double(whi) * x[b * 256 + l * 8 + 4 + i];
                }
            }
        }
        y[r] = float(sum);
    }
}

static void fill_q4_m5_g64_u4(block_q4_m5_g64_u4* dst, size_t n_tiles, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ds(0.02f, 0.12f);
    std::uniform_real_distribution<float> db(-0.8f, -0.1f);
    for (size_t t = 0; t < n_tiles; ++t) {
        for (int l = 0; l < 32; ++l)
            for (int r = 0; r < 4; ++r) dst[t].qs[l][r] = rng();
        for (int i = 0; i < 16; ++i) {
            dst[t].sb[i][0] = float_to_fp16(ds(rng));
            dst[t].sb[i][1] = float_to_fp16(db(rng));
        }
    }
}

static void ref_gemm_q4_m5_g64_u4(const float* A, const block_q4_m5_g64_u4* W, float* C, uint32_t M, uint32_t N, uint32_t K) {
    uint32_t nb = K / 256;
    for (uint32_t m = 0; m < M; ++m) {
        const float* am = A + m * K;
        for (uint32_t tr = 0; tr < N / 4; ++tr) {
            double acc[4] = {0, 0, 0, 0};
            for (uint32_t b = 0; b < nb; ++b) {
                const block_q4_m5_g64_u4& blk = W[tr * nb + b];
                for (int l = 0; l < 32; ++l) {
                    int g = l / 8;
                    for (int r = 0; r < 4; ++r) {
                        float s  = fp16_to_float(blk.sb[g * 4 + r][0]);
                        float bi = fp16_to_float(blk.sb[g * 4 + r][1]);
                        uint32_t word = blk.qs[l][r];
                        for (int i = 0; i < 4; ++i) {
                            uint8_t byte = (word >> (i * 8)) & 0xFFu;
                            float wlo = s * float(byte & 0xF) + bi;
                            float whi = s * float(byte >> 4)  + bi;
                            acc[r] += double(wlo) * am[b * 256 + l * 8 + i];
                            acc[r] += double(whi) * am[b * 256 + l * 8 + 4 + i];
                        }
                    }
                }
            }
            for (int r = 0; r < 4; ++r) C[m * N + tr * 4 + r] = float(acc[r]);
        }
    }
}

static void fill_q4_m5_g64_soa(uint8_t* qs, uint16_t* sb, uint32_t N, uint32_t K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ds(0.02f, 0.12f);
    std::uniform_real_distribution<float> db(-0.8f, -0.1f);
    for (size_t i = 0; i < size_t(N) * K / 2; ++i) qs[i] = static_cast<uint8_t>(rng() & 0xFFu);
    for (size_t i = 0; i < size_t(N) * (K / 64); ++i) {
        sb[2 * i + 0] = float_to_fp16(ds(rng));
        sb[2 * i + 1] = float_to_fp16(db(rng));
    }
}

static void ref_gemm_q4_m5_g64_soa(const float* A, const uint8_t* qs, const uint16_t* sb, float* C, uint32_t M, uint32_t N, uint32_t K) {
    uint32_t n_sb = K / 64;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                uint8_t byte = qs[(size_t(n) * K + k) / 2];
                uint8_t q = (k & 1u) ? (byte >> 4) : (byte & 0xFu);
                uint32_t g = k / 64;
                float s  = fp16_to_float(sb[(size_t(n) * n_sb + g) * 2 + 0]);
                float bi = fp16_to_float(sb[(size_t(n) * n_sb + g) * 2 + 1]);
                acc += double(s * float(q) + bi) * double(A[size_t(m) * K + k]);
            }
            C[size_t(m) * N + n] = float(acc);
        }
    }
}

static void fill_q4_m5_g32_u4(block_q4_m5_g32_u4* dst, size_t n_tiles, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ds(0.02f, 0.12f);
    std::uniform_real_distribution<float> db(-0.8f, -0.1f);
    for (size_t t = 0; t < n_tiles; ++t) {
        for (int l = 0; l < 32; ++l)
            for (int r = 0; r < 4; ++r) dst[t].qs[l][r] = rng();
        for (int i = 0; i < 32; ++i) {
            dst[t].sb[i][0] = float_to_fp16(ds(rng));
            dst[t].sb[i][1] = float_to_fp16(db(rng));
        }
    }
}

static void ref_gemv_q4_m5_g32_u4(const block_q4_m5_g32_u4* W, const float* x, float* y, uint32_t N, uint32_t K) {
    uint32_t nb = K / 256;
    for (uint32_t tr = 0; tr < N / 4; ++tr) {
        double acc[4] = {0, 0, 0, 0};
        for (uint32_t b = 0; b < nb; ++b) {
            const block_q4_m5_g32_u4& blk = W[tr * nb + b];
            for (int l = 0; l < 32; ++l) {
                int g = l / 4;
                for (int r = 0; r < 4; ++r) {
                    float s  = fp16_to_float(blk.sb[g * 4 + r][0]);
                    float bi = fp16_to_float(blk.sb[g * 4 + r][1]);
                    uint32_t word = blk.qs[l][r];
                    for (int i = 0; i < 4; ++i) {
                        uint8_t byte = (word >> (i * 8)) & 0xFFu;
                        acc[r] += double(s * float(byte & 0xF) + bi) * x[b * 256 + l * 8 + i];
                        acc[r] += double(s * float(byte >> 4)  + bi) * x[b * 256 + l * 8 + 4 + i];
                    }
                }
            }
        }
        for (int r = 0; r < 4; ++r) y[tr * 4 + r] = float(acc[r]);
    }
}

static void fill_q4_m5_g128_u4(block_q4_m5_g128_u4* dst, size_t n_tiles, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ds(0.02f, 0.12f);
    std::uniform_real_distribution<float> db(-0.8f, -0.1f);
    for (size_t t = 0; t < n_tiles; ++t) {
        for (int l = 0; l < 32; ++l)
            for (int r = 0; r < 4; ++r) dst[t].qs[l][r] = rng();
        for (int i = 0; i < 8; ++i) {
            dst[t].sb[i][0] = float_to_fp16(ds(rng));
            dst[t].sb[i][1] = float_to_fp16(db(rng));
        }
    }
}

static void ref_gemv_q4_m5_g128_u4(const block_q4_m5_g128_u4* W, const float* x, float* y, uint32_t N, uint32_t K) {
    uint32_t nb = K / 256;
    for (uint32_t tr = 0; tr < N / 4; ++tr) {
        double acc[4] = {0, 0, 0, 0};
        for (uint32_t b = 0; b < nb; ++b) {
            const block_q4_m5_g128_u4& blk = W[tr * nb + b];
            for (int l = 0; l < 32; ++l) {
                int g = l / 16;
                for (int r = 0; r < 4; ++r) {
                    float s  = fp16_to_float(blk.sb[g * 4 + r][0]);
                    float bi = fp16_to_float(blk.sb[g * 4 + r][1]);
                    uint32_t word = blk.qs[l][r];
                    for (int i = 0; i < 4; ++i) {
                        uint8_t byte = (word >> (i * 8)) & 0xFFu;
                        acc[r] += double(s * float(byte & 0xF) + bi) * x[b * 256 + l * 8 + i];
                        acc[r] += double(s * float(byte >> 4)  + bi) * x[b * 256 + l * 8 + 4 + i];
                    }
                }
            }
        }
        for (int r = 0; r < 4; ++r) y[tr * 4 + r] = float(acc[r]);
    }
}

static void fill_q3_m5_g64_u4(block_q3_m5_g64_u4* dst, size_t n_tiles, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ds(0.05f, 0.25f);
    std::uniform_real_distribution<float> db(-0.8f, -0.1f);
    for (size_t t = 0; t < n_tiles; ++t) {
        for (int l = 0; l < 32; ++l)
            for (int r = 0; r < 4; ++r) {
                dst[t].q2[l][r] = static_cast<uint16_t>(rng() & 0xFFFFu);
                dst[t].q1[l][r] = static_cast<uint8_t>(rng() & 0xFFu);
            }
        for (int i = 0; i < 16; ++i) {
            dst[t].sb[i][0] = float_to_fp16(ds(rng));
            dst[t].sb[i][1] = float_to_fp16(db(rng));
        }
    }
}

static void ref_gemv_q3_m5_g64_u4(const block_q3_m5_g64_u4* W, const float* x, float* y, uint32_t N, uint32_t K) {
    uint32_t nb = K / 256;
    for (uint32_t tr = 0; tr < N / 4; ++tr) {
        double acc[4] = {0, 0, 0, 0};
        for (uint32_t b = 0; b < nb; ++b) {
            const block_q3_m5_g64_u4& blk = W[tr * nb + b];
            for (int l = 0; l < 32; ++l) {
                int g = l / 8;
                for (int r = 0; r < 4; ++r) {
                    float s  = fp16_to_float(blk.sb[g * 4 + r][0]);
                    float bi = fp16_to_float(blk.sb[g * 4 + r][1]);
                    uint32_t l2 = blk.q2[l][r];
                    uint32_t h1 = blk.q1[l][r];
                    for (int i = 0; i < 8; ++i) {
                        uint32_t q = ((l2 >> (2 * i)) & 3u) | (((h1 >> i) & 1u) << 2u);
                        acc[r] += double(s * float(q) + bi) * x[b * 256 + l * 8 + i];
                    }
                }
            }
        }
        for (int r = 0; r < 4; ++r) y[tr * 4 + r] = float(acc[r]);
    }
}

static void fill_q2_m5_g64_u4(block_q2_m5_g64_u4* dst, size_t n_tiles, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ds(0.1f, 0.4f);
    std::uniform_real_distribution<float> db(-0.8f, -0.1f);
    for (size_t t = 0; t < n_tiles; ++t) {
        for (int l = 0; l < 32; ++l)
            for (int r = 0; r < 4; ++r) dst[t].qs[l][r] = static_cast<uint16_t>(rng() & 0xFFFFu);
        for (int i = 0; i < 16; ++i) {
            dst[t].sb[i][0] = float_to_fp16(ds(rng));
            dst[t].sb[i][1] = float_to_fp16(db(rng));
        }
    }
}

static void ref_gemv_q2_m5_g64_u4(const block_q2_m5_g64_u4* W, const float* x, float* y, uint32_t N, uint32_t K) {
    uint32_t nb = K / 256;
    for (uint32_t tr = 0; tr < N / 4; ++tr) {
        double acc[4] = {0, 0, 0, 0};
        for (uint32_t b = 0; b < nb; ++b) {
            const block_q2_m5_g64_u4& blk = W[tr * nb + b];
            for (int l = 0; l < 32; ++l) {
                int g = l / 8;
                for (int r = 0; r < 4; ++r) {
                    float s  = fp16_to_float(blk.sb[g * 4 + r][0]);
                    float bi = fp16_to_float(blk.sb[g * 4 + r][1]);
                    uint32_t l2 = blk.qs[l][r];
                    for (int i = 0; i < 8; ++i) {
                        uint32_t q = (l2 >> (2 * i)) & 3u;
                        acc[r] += double(s * float(q) + bi) * x[b * 256 + l * 8 + i];
                    }
                }
            }
        }
        for (int r = 0; r < 4; ++r) y[tr * 4 + r] = float(acc[r]);
    }
}

static void fill_q8_g32(block_q8_m5_g32* dst, size_t n_blocks, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ds(0.002f, 0.015f);
    for (size_t b = 0; b < n_blocks; ++b) {
        for (int i = 0; i < 256; ++i) dst[b].qs[i] = static_cast<int8_t>((int)(rng() % 255) - 127);
        for (int g = 0; g < 8; ++g) dst[b].s[g] = float_to_fp16(ds(rng));
    }
}

static void ref_gemv_q8_g32(const block_q8_m5_g32* W, const float* x, float* y, uint32_t N, uint32_t K) {
    uint32_t nb = K / 256;
    for (uint32_t r = 0; r < N; ++r) {
        double sum = 0.0;
        for (uint32_t b = 0; b < nb; ++b) {
            const block_q8_m5_g32& blk = W[r * nb + b];
            for (int i = 0; i < 256; ++i) {
                float s = fp16_to_float(blk.s[i / 32]);
                sum += double(s * float(blk.qs[i])) * x[b * 256 + i];
            }
        }
        y[r] = float(sum);
    }
}

static void fill_q8_g64(block_q8_m5_g64* dst, size_t n_blocks, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ds(0.002f, 0.015f);
    for (size_t b = 0; b < n_blocks; ++b) {
        for (int i = 0; i < 256; ++i) dst[b].qs[i] = static_cast<int8_t>((int)(rng() % 255) - 127);
        for (int g = 0; g < 4; ++g) dst[b].s[g] = float_to_fp16(ds(rng));
    }
}

static void ref_gemv_q8_g64(const block_q8_m5_g64* W, const float* x, float* y, uint32_t N, uint32_t K) {
    uint32_t nb = K / 256;
    for (uint32_t r = 0; r < N; ++r) {
        double sum = 0.0;
        for (uint32_t b = 0; b < nb; ++b) {
            const block_q8_m5_g64& blk = W[r * nb + b];
            for (int i = 0; i < 256; ++i) {
                float s = fp16_to_float(blk.s[i / 64]);
                sum += double(s * float(blk.qs[i])) * x[b * 256 + i];
            }
        }
        y[r] = float(sum);
    }
}

static void check_error(const char* label, const float* got, const float* ref, size_t n, float tol = 1e-2f) {
    double max_abs = 0.0, dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double g = got[i], r = ref[i];
        double e = std::fabs(g - r);
        if (e > max_abs) max_abs = e;
        dot += g * r;
        ng += g * g;
        nr += r * r;
    }
    double cos_sim = (ng > 0 && nr > 0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
    bool ok = (max_abs <= tol || cos_sim > 0.9999);
    printf("  [VERIFY] %-30s max_err=%.3e  cos=%.8f  %s\n", label, max_abs, cos_sim, ok ? "PASS" : "FAIL!!!");
    if (!ok) {
        fprintf(stderr, "ERROR: Numerical verification failed for %s!\n", label);
    }
}

// ============================================================================
// Pillar 1: Pure DRAM Bandwidth Roofline & Zero-Copy mmap
// ============================================================================

static void run_pillar1_bandwidth(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib) {
    printf("\n================================================================================\n");
    printf("PILLAR 1: PURE DRAM BANDWIDTH ROOFLINE & ZERO-COPY MMAP (384 MB, Peak=%.0f GB/s)\n", PEAK_BW_GBS);
    printf("================================================================================\n");

    const size_t BYTES = 384ULL * 1024 * 1024;
    const uint32_t n_f4 = static_cast<uint32_t>(BYTES / 16);
    const uint32_t n_h4 = static_cast<uint32_t>(BYTES / 8);
    const uint32_t n_u4 = static_cast<uint32_t>(BYTES / 16);
    const uint32_t TGS  = 2048;
    const uint32_t TPB  = 256;

    id<MTLComputePipelineState> pso_f4   = make_pso(dev, lib, "bw_read_float4");
    id<MTLComputePipelineState> pso_h4   = make_pso(dev, lib, "bw_read_half4");
    id<MTLComputePipelineState> pso_h4x2 = make_pso(dev, lib, "bw_read_half4x2");
    id<MTLComputePipelineState> pso_copy = make_pso(dev, lib, "bw_copy_float4");

    id<MTLBuffer> outBuf = [dev newBufferWithLength:TGS * sizeof(float) options:MTLResourceStorageModeShared];

    auto bench_read = [&](const char* name, id<MTLComputePipelineState> pso, id<MTLBuffer> buf, uint32_t count, double traffic_bytes) {
        std::vector<double> times;
        times.reserve(BENCH_ITERS);
        for (int it = 0; it < WARMUP_ITERS + BENCH_ITERS; ++it) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:buf offset:0 atIndex:0];
                [enc setBuffer:outBuf offset:0 atIndex:1];
                [enc setBytes:&count length:sizeof(count) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(TGS, 1, 1) threadsPerThreadgroup:MTLSizeMake(TPB, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (it >= WARMUP_ITERS) times.push_back(cb.GPUEndTime - cb.GPUStartTime);
            }
        }
        BenchStats st = compute_stats(times);
        double gbs = (traffic_bytes / 1e9) / (st.med_us * 1e-6);
        double gbs_p10 = (traffic_bytes / 1e9) / (st.p10_us * 1e-6);
        printf("  %-38s  med=%7.1f us (p10=%7.1f, p90=%7.1f)  BW=%6.2f GB/s (%5.1f%%) [p10=%6.2f]\n",
               name, st.med_us, st.p10_us, st.p90_us, gbs, 100.0 * gbs / PEAK_BW_GBS, gbs_p10);
    };

    @autoreleasepool {
        id<MTLBuffer> bufShared = [dev newBufferWithLength:BYTES options:MTLResourceStorageModeShared];
        float* ptr = (float*)bufShared.contents;
        for (size_t i = 0; i < BYTES / 4; i += 1024) ptr[i] = 1.0f;

        id<MTLBuffer> bufPriv = [dev newBufferWithLength:BYTES options:MTLResourceStorageModePrivate];
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:bufShared sourceOffset:0 toBuffer:bufPriv destinationOffset:0 size:BYTES];
            [bl endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        bench_read("Shared  384MB float4 read (16B)",     pso_f4,   bufShared, n_f4, double(BYTES));
        bench_read("Private 384MB float4 read (16B)",     pso_f4,   bufPriv,   n_f4, double(BYTES));
        bench_read("Shared  384MB half4  read (8B)",      pso_h4,   bufShared, n_h4, double(BYTES));
        bench_read("Shared  384MB half4x2 read (16B)",    pso_h4x2, bufShared, n_u4, double(BYTES));
        bench_read("Private 384MB half4x2 read (16B)",    pso_h4x2, bufPriv,   n_u4, double(BYTES));

        const size_t COPY_BYTES = 192ULL * 1024 * 1024;
        const uint32_t n_copy_f4 = static_cast<uint32_t>(COPY_BYTES / 16);
        id<MTLBuffer> dstBuf = [dev newBufferWithLength:COPY_BYTES options:MTLResourceStorageModePrivate];
        std::vector<double> times;
        for (int it = 0; it < WARMUP_ITERS + BENCH_ITERS; ++it) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_copy];
                [enc setBuffer:bufPriv offset:0 atIndex:0];
                [enc setBuffer:dstBuf offset:0 atIndex:1];
                [enc setBytes:&n_copy_f4 length:sizeof(n_copy_f4) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(TGS, 1, 1) threadsPerThreadgroup:MTLSizeMake(TPB, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (it >= WARMUP_ITERS) times.push_back(cb.GPUEndTime - cb.GPUStartTime);
            }
        }
        BenchStats st = compute_stats(times);
        double gbs = (double(COPY_BYTES * 2) / 1e9) / (st.med_us * 1e-6);
        printf("  %-38s  med=%7.1f us (p10=%7.1f, p90=%7.1f)  BW=%6.2f GB/s (%5.1f%%)\n",
               "Private 192+192MB float4 R+W copy", st.med_us, st.p10_us, st.p90_us, gbs, 100.0 * gbs / PEAK_BW_GBS);
    }

    @autoreleasepool {
        const char* tmpPath = "/Users/omen/eureka-engine/bench_metal/m5_probe/.tmp_mmap_384mb.bin";
        int fd = open(tmpPath, O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) { perror("open tmp mmap file"); return; }
        std::vector<float> chunk(1024 * 1024, 0.25f);
        for (size_t off = 0; off < BYTES; off += chunk.size() * sizeof(float)) {
            ssize_t w = write(fd, chunk.data(), chunk.size() * sizeof(float));
            if (w != (ssize_t)(chunk.size() * sizeof(float))) { perror("write"); break; }
        }
        int pageSz = getpagesize();

        void* pRO = mmap(nullptr, BYTES, PROT_READ, MAP_PRIVATE, fd, 0);
        if (pRO != MAP_FAILED) {
            madvise(pRO, BYTES, MADV_WILLNEED);
            volatile uint8_t sink = 0;
            for (size_t off = 0; off < BYTES; off += pageSz) sink ^= ((uint8_t*)pRO)[off];
            (void)sink;
            id<MTLBuffer> bufRO = [dev newBufferWithBytesNoCopy:pRO length:BYTES options:MTLResourceStorageModeShared deallocator:nil];
            printf("  [MMAP] page_size=%d align_ok=%s PROT_READ newBufferWithBytesNoCopy=%s\n",
                   pageSz, (((uintptr_t)pRO % pageSz) == 0 ? "YES" : "NO"), (bufRO ? "SUCCESS" : "NIL"));
            if (bufRO) bench_read("mmap(PROT_READ)  NoCopy 384MB float4", pso_f4, bufRO, n_f4, double(BYTES));
            bufRO = nil;
            munmap(pRO, BYTES);
        }

        void* pRW = mmap(nullptr, BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
        if (pRW != MAP_FAILED) {
            madvise(pRW, BYTES, MADV_WILLNEED);
            volatile uint8_t sink = 0;
            for (size_t off = 0; off < BYTES; off += pageSz) sink ^= ((uint8_t*)pRW)[off];
            (void)sink;
            id<MTLBuffer> bufRW = [dev newBufferWithBytesNoCopy:pRW length:BYTES options:MTLResourceStorageModeShared deallocator:nil];
            printf("  [MMAP] PROT_READ|PROT_WRITE MAP_PRIVATE newBufferWithBytesNoCopy=%s\n", (bufRW ? "SUCCESS" : "NIL"));
            if (bufRW) {
                bench_read("mmap(PROT_RW)    NoCopy 384MB float4", pso_f4,   bufRW, n_f4, double(BYTES));
                bench_read("mmap(PROT_RW)    NoCopy 384MB half4x2",pso_h4x2, bufRW, n_u4, double(BYTES));
            }
            bufRW = nil;
            munmap(pRW, BYTES);
        }
        close(fd);
        unlink(tmpPath);
    }
}

// ============================================================================
// Pillar 2: Quantized GEMV (M=1 Decode) — Steady-State Cold DRAM (Ring >= 288 MB)
// ============================================================================

static void verify_all_gemv(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib) {
    printf("\n--- Verifying Numerical Correctness of All 12 Quantized GEMV Kernels (N=256, K=2048 & K=256) ---\n");
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dx(-1.0f, 1.0f);

    for (uint32_t K : {2048u, 256u}) {
        const uint32_t N = 256;
        std::vector<float> hx(K), href(N), hgot(N);
        for (uint32_t i = 0; i < K; ++i) hx[i] = dx(rng);

        id<MTLBuffer> bx = [dev newBufferWithBytes:hx.data() length:K * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:N * sizeof(float) options:MTLResourceStorageModeShared];
        GemvParams gp = { N, K };

        auto run_check = [&](const char* kname, const char* tag, id<MTLBuffer> bW, const std::vector<float>& ref) {
            id<MTLComputePipelineState> pso = make_pso(dev, lib, kname);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bW offset:0 atIndex:0];
            [enc setBuffer:bx offset:0 atIndex:1];
            [enc setBuffer:by offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            uint32_t nsg = 4;
            uint32_t rows_per_tg = nsg * 4;
            [enc dispatchThreadgroups:MTLSizeMake((N + rows_per_tg - 1) / rows_per_tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(nsg * 32, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            memcpy(hgot.data(), by.contents, N * sizeof(float));
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "%s (K=%u)", tag, K);
            check_error(lbl, hgot.data(), ref.data(), N, 5e-2f);
        };

        uint32_t nb = K / 256;
        @autoreleasepool {
            std::vector<block_q4_K> w(N * nb);
            fill_q4_k(w.data(), w.size(), 100 + K);
            ref_gemv_q4_k(w.data(), hx.data(), href.data(), N, K);
            run_check("gemv_q4_k", "Q4_K", [dev newBufferWithBytes:w.data() length:w.size()*sizeof(block_q4_K) options:MTLResourceStorageModeShared], href);
        }
        @autoreleasepool {
            std::vector<block_q6_K> w(N * nb);
            fill_q6_k(w.data(), w.size(), 200 + K);
            ref_gemv_q6_k(w.data(), hx.data(), href.data(), N, K);
            run_check("gemv_q6_k", "Q6_K", [dev newBufferWithBytes:w.data() length:w.size()*sizeof(block_q6_K) options:MTLResourceStorageModeShared], href);
        }
        @autoreleasepool {
            std::vector<block_q4_m5_g64> w(N * nb);
            fill_q4_m5_g64(w.data(), w.size(), 300 + K);
            ref_gemv_q4_m5_g64(w.data(), hx.data(), href.data(), N, K);
            run_check("gemv_q4_m5_g64", "Q4_M5_G64", [dev newBufferWithBytes:w.data() length:w.size()*sizeof(block_q4_m5_g64) options:MTLResourceStorageModeShared], href);
        }
        @autoreleasepool {
            std::vector<block_q4_m5_g64_u4> w((N / 4) * nb);
            fill_q4_m5_g64_u4(w.data(), w.size(), 400 + K);
            ref_gemm_q4_m5_g64_u4(hx.data(), w.data(), href.data(), 1, N, K);
            id<MTLBuffer> bW = [dev newBufferWithBytes:w.data() length:w.size()*sizeof(block_q4_m5_g64_u4) options:MTLResourceStorageModeShared];
            run_check("gemv_q4_m5_g64_u4",    "Q4_M5_G64_U4 (f32)", bW, href);
            run_check("gemv_q4_m5_g64_u4_h4", "Q4_M5_G64_U4 (h4)",  bW, href);
        }
        @autoreleasepool {
            std::vector<uint8_t> qs(N * K / 2);
            std::vector<uint16_t> sb(N * (K / 64) * 2);
            fill_q4_m5_g64_soa(qs.data(), sb.data(), N, K, 450 + K);
            ref_gemm_q4_m5_g64_soa(hx.data(), qs.data(), sb.data(), href.data(), 1, N, K);
            id<MTLBuffer> bqs = [dev newBufferWithBytes:qs.data() length:qs.size() options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsb = [dev newBufferWithBytes:sb.data() length:sb.size()*2 options:MTLResourceStorageModeShared];
            id<MTLComputePipelineState> pso = make_pso(dev, lib, "gemv_q4_m5_g64_soa_h4");
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bqs offset:0 atIndex:0];
            [enc setBuffer:bsb offset:0 atIndex:1];
            [enc setBuffer:bx  offset:0 atIndex:2];
            [enc setBuffer:by  offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(N / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            memcpy(hgot.data(), by.contents, N * sizeof(float));
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "Q4_M5_G64_SOA (h4) (K=%u)", K);
            check_error(lbl, hgot.data(), href.data(), N, 5e-2f);
        }
        @autoreleasepool {
            std::vector<block_q4_m5_g32_u4> w((N / 4) * nb);
            fill_q4_m5_g32_u4(w.data(), w.size(), 500 + K);
            ref_gemv_q4_m5_g32_u4(w.data(), hx.data(), href.data(), N, K);
            run_check("gemv_q4_m5_g32_u4", "Q4_M5_G32_U4", [dev newBufferWithBytes:w.data() length:w.size()*sizeof(block_q4_m5_g32_u4) options:MTLResourceStorageModeShared], href);
        }
        @autoreleasepool {
            std::vector<block_q4_m5_g128_u4> w((N / 4) * nb);
            fill_q4_m5_g128_u4(w.data(), w.size(), 600 + K);
            ref_gemv_q4_m5_g128_u4(w.data(), hx.data(), href.data(), N, K);
            run_check("gemv_q4_m5_g128_u4", "Q4_M5_G128_U4", [dev newBufferWithBytes:w.data() length:w.size()*sizeof(block_q4_m5_g128_u4) options:MTLResourceStorageModeShared], href);
        }
        @autoreleasepool {
            std::vector<block_q3_m5_g64_u4> w((N / 4) * nb);
            fill_q3_m5_g64_u4(w.data(), w.size(), 700 + K);
            ref_gemv_q3_m5_g64_u4(w.data(), hx.data(), href.data(), N, K);
            run_check("gemv_q3_m5_g64_u4", "Q3_M5_G64_U4", [dev newBufferWithBytes:w.data() length:w.size()*sizeof(block_q3_m5_g64_u4) options:MTLResourceStorageModeShared], href);
        }
        @autoreleasepool {
            std::vector<block_q2_m5_g64_u4> w((N / 4) * nb);
            fill_q2_m5_g64_u4(w.data(), w.size(), 800 + K);
            ref_gemv_q2_m5_g64_u4(w.data(), hx.data(), href.data(), N, K);
            run_check("gemv_q2_m5_g64_u4", "Q2_M5_G64_U4", [dev newBufferWithBytes:w.data() length:w.size()*sizeof(block_q2_m5_g64_u4) options:MTLResourceStorageModeShared], href);
        }
        @autoreleasepool {
            std::vector<block_q8_m5_g32> w(N * nb);
            fill_q8_g32(w.data(), w.size(), 900 + K);
            ref_gemv_q8_g32(w.data(), hx.data(), href.data(), N, K);
            run_check("gemv_q8_m5_g32", "Q8_0_M5_G32", [dev newBufferWithBytes:w.data() length:w.size()*sizeof(block_q8_m5_g32) options:MTLResourceStorageModeShared], href);
        }
        @autoreleasepool {
            std::vector<block_q8_m5_g64> w(N * nb);
            fill_q8_g64(w.data(), w.size(), 1000 + K);
            ref_gemv_q8_g64(w.data(), hx.data(), href.data(), N, K);
            run_check("gemv_q8_m5_g64", "Q8_0_M5_G64", [dev newBufferWithBytes:w.data() length:w.size()*sizeof(block_q8_m5_g64) options:MTLResourceStorageModeShared], href);
        }
    }
}

static void run_pillar2_gemv(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib) {
    printf("\n================================================================================\n");
    printf("PILLAR 2: QUANTIZED GEMV (M=1 DECODE) — STEADY-STATE COLD DRAM (Ring >= 288 MB)\n");
    printf("  (Rotating multi-layer batches per CB eliminate CB-wake jitter while staying\n");
    printf("   100%% cold-DRAM, matching real 40-layer Qwen4 decode steady-state physics!)\n");
    printf("================================================================================\n");

    verify_all_gemv(dev, queue, lib);

    struct FormatSpec {
        const char* label;
        const char* kernel;
        double      bpw;
        size_t      bytes_per_256;
        bool        is_soa;
    };
    std::vector<FormatSpec> formats = {
        { "GGML Q4_K (4.50 bpw)",           "gemv_q4_k",            4.5000, 144, false },
        { "GGML Q6_K (6.56 bpw)",           "gemv_q6_k",            6.5625, 210, false },
        { "Q4_M5_G64 row-u32 (4.50 bpw)",   "gemv_q4_m5_g64",       4.5000, 144, false },
        { "Q4_M5_G64_U4 f32  (4.50 bpw)",   "gemv_q4_m5_g64_u4",    4.5000, 144, false },
        { "Q4_M5_G64_U4 h4   (4.50 bpw)",   "gemv_q4_m5_g64_u4_h4", 4.5000, 144, false },
        { "Q4_M5_G64_SOA h4  (4.50 bpw)",   "gemv_q4_m5_g64_soa_h4",4.5000, 144, true  },
        { "Q4_M5_G32_U4 swiz (5.00 bpw)",   "gemv_q4_m5_g32_u4",    5.0000, 160, false },
        { "Q4_M5_G128_U4 swz (4.25 bpw)",   "gemv_q4_m5_g128_u4",   4.2500, 136, false },
        { "Q3_M5_G64_U4 swiz (3.50 bpw)",   "gemv_q3_m5_g64_u4",    3.5000, 112, false },
        { "Q2_M5_G64_U4 swiz (2.50 bpw)",   "gemv_q2_m5_g64_u4",    2.5000,  80, false },
        { "Q8_0_M5_G64 (8.25 bpw)",         "gemv_q8_m5_g64",       8.2500, 264, false },
        { "Q8_0_M5_G32 (8.50 bpw)",         "gemv_q8_m5_g32",       8.5000, 272, false },
    };

    struct ShapeSpec {
        const char* name;
        uint32_t N;
        uint32_t K;
        int      batch_ops; // rotating cold-DRAM dispatches per CB to keep GPU at peak P-state
        bool     also_slc;
    };
    std::vector<ShapeSpec> shapes = {
        { "wqkvz   [N=12288,  K=2048]", 12288,  2048, 16, false },
        { "LM head [N=248320, K=2048]", 248320, 2048,  1, false },
        { "HC mix  [N=8192,   K=256 ]", 8192,   256,  64, true  },
    };

    for (const auto& sh : shapes) {
        printf("\n--- Shape: %s (batch=%d cold-DRAM ops/CB) ---\n", sh.name, sh.batch_ops);
        printf("  %-32s | %7s | %4s | %9s | %11s | %8s | %6s\n",
               "Format", "Size MB", "Ring", "Med (us)", "p10..p90", "BW GB/s", "%Peak");
        printf("  ---------------------------------+---------+------+-----------+-------------+----------+-------\n");

        id<MTLBuffer> bx = [dev newBufferWithLength:sh.K * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:sh.N * sizeof(float) options:MTLResourceStorageModeShared];
        float* px = (float*)bx.contents;
        for (uint32_t i = 0; i < sh.K; ++i) px[i] = 0.01f * float((i % 17) - 8);
        GemvParams gp = { sh.N, sh.K };

        for (const auto& fm : formats) {
            @autoreleasepool {
                const size_t wbytes = (size_t(sh.N) * sh.K / 256) * fm.bytes_per_256;
                const size_t MIN_RING_BYTES = 288ULL * 1024 * 1024;
                size_t ringN = std::max<size_t>(2, (MIN_RING_BYTES + wbytes - 1) / wbytes);
                if (wbytes >= 200ULL * 1024 * 1024) ringN = 2;

                // For SoA: separate qs (N*K/2) + sb (N*K/64*4) inside each slot
                const size_t qs_bytes = size_t(sh.N) * sh.K / 2;
                const size_t sb_off   = ((qs_bytes + 4095ULL) / 4096ULL) * 4096ULL;
                const size_t sb_bytes = size_t(sh.N) * (sh.K / 64) * 4;
                const size_t slot_raw = fm.is_soa ? (sb_off + sb_bytes) : wbytes;
                const size_t slot_stride = ((slot_raw + 16383ULL) / 16384ULL) * 16384ULL;
                const size_t total_bytes = slot_stride * ringN;

                id<MTLBuffer> ringBuf = [dev newBufferWithLength:total_bytes options:MTLResourceStorageModeShared];
                uint8_t* raw = (uint8_t*)ringBuf.contents;
                for (size_t off = 0; off < total_bytes; off += 4096) raw[off] = uint8_t((off >> 12) | 1u);

                id<MTLComputePipelineState> pso = make_pso(dev, lib, fm.kernel);

                BenchStats best_st = {1e18, 1e18, 1e18, 1e18};
                uint32_t best_nsg = 4;
                for (uint32_t nsg : {1u, 2u, 4u, 8u}) {
                    uint32_t rows_per_tg = nsg * 4;
                    MTLSize grid = MTLSizeMake((sh.N + rows_per_tg - 1) / rows_per_tg, 1, 1);
                    MTLSize tpb  = MTLSizeMake(nsg * 32, 1, 1);
                    std::vector<double> times;
                    times.reserve(BENCH_ITERS);
                    size_t cursor = 0;
                    for (int it = 0; it < WARMUP_ITERS + BENCH_ITERS; ++it) {
                        @autoreleasepool {
                            id<MTLCommandBuffer> cb = [queue commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:pso];
                            if (!fm.is_soa) {
                                [enc setBuffer:bx offset:0 atIndex:1];
                                [enc setBuffer:by offset:0 atIndex:2];
                                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                            } else {
                                [enc setBuffer:bx offset:0 atIndex:2];
                                [enc setBuffer:by offset:0 atIndex:3];
                                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                            }
                            for (int bo = 0; bo < sh.batch_ops; ++bo) {
                                size_t off = ((cursor++) % ringN) * slot_stride;
                                if (!fm.is_soa) {
                                    [enc setBuffer:ringBuf offset:off atIndex:0];
                                } else {
                                    [enc setBuffer:ringBuf offset:off atIndex:0];
                                    [enc setBuffer:ringBuf offset:off + sb_off atIndex:1];
                                }
                                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tpb];
                            }
                            [enc endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                            if (it >= WARMUP_ITERS) times.push_back((cb.GPUEndTime - cb.GPUStartTime) / double(sh.batch_ops));
                        }
                    }
                    BenchStats st = compute_stats(times);
                    if (st.med_us < best_st.med_us) {
                        best_st = st;
                        best_nsg = nsg;
                    }
                }

                double traffic = double(wbytes) + double(sh.K + sh.N) * 4.0;
                double gbs = (traffic / 1e9) / (best_st.med_us * 1e-6);
                printf("  %-32s | %7.2f | %4zu | %8.2f  | %5.1f..%-5.1f | %7.2f  | %5.1f%% (sg=%u)\n",
                       fm.label, double(wbytes) / (1024.0 * 1024.0), ringN,
                       best_st.med_us, best_st.p10_us, best_st.p90_us, gbs, 100.0 * gbs / PEAK_BW_GBS, best_nsg);

                if (sh.also_slc && (strcmp(fm.kernel, "gemv_q8_m5_g32") == 0 || strcmp(fm.kernel, "gemv_q4_m5_g64_u4_h4") == 0)) {
                    uint32_t rows_per_tg = best_nsg * 4;
                    MTLSize grid = MTLSizeMake((sh.N + rows_per_tg - 1) / rows_per_tg, 1, 1);
                    MTLSize tpb  = MTLSizeMake(best_nsg * 32, 1, 1);
                    std::vector<double> times;
                    for (int it = 0; it < WARMUP_ITERS + BENCH_ITERS; ++it) {
                        @autoreleasepool {
                            id<MTLCommandBuffer> cb = [queue commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:pso];
                            [enc setBuffer:ringBuf offset:0 atIndex:0];
                            [enc setBuffer:bx offset:0 atIndex:1];
                            [enc setBuffer:by offset:0 atIndex:2];
                            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                            for (int bo = 0; bo < sh.batch_ops; ++bo) {
                                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tpb];
                            }
                            [enc endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                            if (it >= WARMUP_ITERS) times.push_back((cb.GPUEndTime - cb.GPUStartTime) / double(sh.batch_ops));
                        }
                    }
                    BenchStats st = compute_stats(times);
                    double gbs_slc = (traffic / 1e9) / (st.med_us * 1e-6);
                    printf("    -> [SLC-HOT ring=1] %-20s       %8.2f us   EffBW=%7.2f GB/s\n",
                           fm.kernel, st.med_us, gbs_slc);
                }
            }
        }
    }
}

// ============================================================================
// Pillar 3: Metal 4 GPU Neural Accelerators (mpp::tensor_ops::matmul2d) + Crossover
// ============================================================================

static void verify_matmul_kernels(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib) {
    printf("\n--- Verifying Numerical Correctness of Metal 4 matmul2d, Native U4-HW, simdgroup_matrix & SIMD32 ---\n");
    const uint32_t M = 19, N = 256, K = 512;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> df(-0.5f, 0.5f);

    std::vector<float> hAf(M * K), hWf(N * K);
    std::vector<uint16_t> hAh(M * K), hWh(N * K), hAbf(M * K), hWbf(N * K);
    std::vector<int8_t> hAi8(M * K), hWi8(N * K);
    for (size_t i = 0; i < M * K; ++i) {
        float v = df(rng);
        hAh[i] = float_to_fp16(v);
        hAf[i] = fp16_to_float(hAh[i]);
        hAbf[i] = float_to_bf16(v);
        hAi8[i] = static_cast<int8_t>((int)(rng() % 21) - 10);
    }
    for (size_t i = 0; i < N * K; ++i) {
        float v = df(rng);
        hWh[i] = float_to_fp16(v);
        hWf[i] = fp16_to_float(hWh[i]);
        hWbf[i] = float_to_bf16(v);
        hWi8[i] = static_cast<int8_t>((int)(rng() % 21) - 10);
    }

    // 1. Dense FP16 / BF16 / INT8 / U4-HW checks
    @autoreleasepool {
        std::vector<float> ref(M * N, 0.0f);
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t n = 0; n < N; ++n) {
                double s = 0.0;
                for (uint32_t k = 0; k < K; ++k) s += double(hAf[m*K+k]) * double(hWf[n*K+k]);
                ref[m*N+n] = float(s);
            }
        id<MTLBuffer> bA = [dev newBufferWithBytes:hAh.data() length:hAh.size()*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW = [dev newBufferWithBytes:hWh.data() length:hWh.size()*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC = [dev newBufferWithLength:M*N*4 options:MTLResourceStorageModeShared];
        GemmParams gp = { M, N, K };
        for (auto [kname, bm, bn] : std::vector<std::tuple<const char*, uint32_t, uint32_t>>{
                {"mm_mpp_f16_8x64", 8, 64}, {"mm_mpp_f16_64x128", 64, 128}}) {
            id<MTLComputePipelineState> pso = make_pso(dev, lib, kname, true);
            if (!pso) continue;
            memset(bC.contents, 0, M*N*4);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bA offset:0 atIndex:0];
            [enc setBuffer:bW offset:0 atIndex:1];
            [enc setBuffer:bC offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + bn - 1)/bn, (M + bm - 1)/bm, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            check_error(kname, (const float*)bC.contents, ref.data(), M * N, 5e-2f);
        }
    }

    // 2. Quantized Q4_M5_G64_U4 (SIMD32, sg_mat, MPP dequant-to-TG incl. 64x128)
    @autoreleasepool {
        uint32_t nb = K / 256;
        std::vector<block_q4_m5_g64_u4> hW((N / 4) * nb);
        fill_q4_m5_g64_u4(hW.data(), hW.size(), 999);
        std::vector<float> ref(M * N, 0.0f);
        ref_gemm_q4_m5_g64_u4(hAf.data(), hW.data(), ref.data(), M, N, K);

        id<MTLBuffer> bA = [dev newBufferWithBytes:hAh.data() length:hAh.size()*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW = [dev newBufferWithBytes:hW.data() length:hW.size()*sizeof(block_q4_m5_g64_u4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC = [dev newBufferWithLength:M*N*4 options:MTLResourceStorageModeShared];
        GemmParams gp = { M, N, K };

        for (auto [kname, bm, bn] : std::vector<std::tuple<const char*, uint32_t, uint32_t>>{
                {"gemm_q4_m5_simd_m4", 4, 16},
                {"gemm_q4_m5_sgmat_32x64", 32, 64},
                {"gemm_q4_m5_mpp_16x64", 16, 64},
                {"gemm_q4_m5_mpp_64x64", 64, 64},
                {"gemm_q4_m5_mpp_64x128", 64, 128}}) {
            id<MTLComputePipelineState> pso = make_pso(dev, lib, kname, true);
            if (!pso) continue;
            memset(bC.contents, 0, M*N*4);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bA offset:0 atIndex:0];
            [enc setBuffer:bW offset:0 atIndex:1];
            [enc setBuffer:bC offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + bn - 1)/bn, (M + bm - 1)/bm, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            check_error(kname, (const float*)bC.contents, ref.data(), M * N, 5e-2f);
        }
    }

    // 3. Quantized Q4_M5_G64_SOA with NATIVE M5 HARDWARE uint4b_format matmul2d + per-64 coop scale/bias!
    @autoreleasepool {
        std::vector<uint8_t> qs(N * K / 2);
        std::vector<uint16_t> sb(N * (K / 64) * 2);
        fill_q4_m5_g64_soa(qs.data(), sb.data(), N, K, 1234);
        std::vector<float> ref(M * N, 0.0f);
        ref_gemm_q4_m5_g64_soa(hAf.data(), qs.data(), sb.data(), ref.data(), M, N, K);

        id<MTLBuffer> bA  = [dev newBufferWithBytes:hAh.data() length:hAh.size()*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bqs = [dev newBufferWithBytes:qs.data()  length:qs.size()    options:MTLResourceStorageModeShared];
        id<MTLBuffer> bsb = [dev newBufferWithBytes:sb.data()  length:sb.size()*2  options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC  = [dev newBufferWithLength:M*N*4 options:MTLResourceStorageModeShared];
        GemmParams gp = { M, N, K };

        for (auto [kname, bm, bn] : std::vector<std::tuple<const char*, uint32_t, uint32_t>>{
                {"gemm_q4_m5_mpp_u4hw_16x64",  16, 64},
                {"gemm_q4_m5_mpp_u4hw_32x64",  32, 64},
                {"gemm_q4_m5_mpp_u4hw_64x64",  64, 64},
                {"gemm_q4_m5_mpp_u4hw_64x128", 64, 128}}) {
            id<MTLComputePipelineState> pso = make_pso(dev, lib, kname, true);
            if (!pso) continue;
            memset(bC.contents, 0, M*N*4);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bA  offset:0 atIndex:0];
            [enc setBuffer:bqs offset:0 atIndex:1];
            [enc setBuffer:bsb offset:0 atIndex:2];
            [enc setBuffer:bC  offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + bn - 1)/bn, (M + bm - 1)/bm, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                printf("  [INFO] %s runtime error: %s\n", kname, cb.error.localizedDescription.UTF8String);
            } else {
                check_error(kname, (const float*)bC.contents, ref.data(), M * N, 5e-2f);
            }
        }
    }
}

static void run_pillar3_neural_accel(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib) {
    printf("\n================================================================================\n");
    printf("PILLAR 3: METAL 4 GPU NEURAL ACCELERATORS (mpp::tensor_ops::matmul2d) & CROSSOVER\n");
    printf("          Shape: [M, K=2048] x [N=12288, K=2048]^T -> [M, N=12288]\n");
    printf("================================================================================\n");

    verify_matmul_kernels(dev, queue, lib);

    const uint32_t N = 12288, K = 2048;

    // 3A. Raw Dense mpp::tensor_ops::matmul2d Roofline (FP16, BF16, INT8, Native U4-HW)
    printf("\n--- 3A. Raw Dense mpp::tensor_ops::matmul2d on [M, 2048] x [12288, 2048]^T (Cold DRAM Ring >= 288 MB) ---\n");
    printf("  %-26s | %4s | %9s | %11s | %9s | %8s | %s\n",
           "Precision / Tile", "M", "Med (us)", "p10..p90", "TFLOPS", "Eff GB/s", "Tile");
    printf("  ---------------------------+------+-----------+-------------+-----------+----------+--------\n");

    struct DenseConfig {
        const char* label;
        size_t      a_elem_bytes;
        size_t      w_bytes;
        size_t      c_elem_bytes;
        std::vector<std::tuple<const char*, uint32_t, uint32_t>> tiles;
    };
    std::vector<DenseConfig> dconfigs = {
        { "FP16 (half x half -> f32)", 2, size_t(N)*K*2, 4, {
            {"mm_mpp_f16_8x64", 8, 64}, {"mm_mpp_f16_16x64", 16, 64}, {"mm_mpp_f16_32x64", 32, 64},
            {"mm_mpp_f16_64x64", 64, 64}, {"mm_mpp_f16_64x128", 64, 128}
        }},
        { "BF16 (bfloat x bf -> f32)", 2, size_t(N)*K*2, 4, {
            {"mm_mpp_bf16_8x64", 8, 64}, {"mm_mpp_bf16_16x64", 16, 64},
            {"mm_mpp_bf16_64x64", 64, 64}, {"mm_mpp_bf16_64x128", 64, 128}
        }},
        { "INT8 (int8 x int8 -> i32)", 1, size_t(N)*K*1, 4, {
            {"mm_mpp_i8_8x64", 8, 64}, {"mm_mpp_i8_16x64", 16, 64},
            {"mm_mpp_i8_64x64", 64, 64}, {"mm_mpp_i8_64x128", 64, 128}
        }},
        { "U4-HW (half x uint4 -> f32)", 2, size_t(N)*K/2, 4, {
            {"mm_mpp_f16_u4_8x64", 8, 64}, {"mm_mpp_f16_u4_16x64", 16, 64}, {"mm_mpp_f16_u4_64x64", 64, 64}
        }},
    };

    const std::vector<uint32_t> M_dense_list = { 1, 4, 8, 16, 64, 512, 1024 };

    for (const auto& dc : dconfigs) {
        @autoreleasepool {
            id<MTLComputePipelineState> probe = make_pso(dev, lib, std::get<0>(dc.tiles[0]), true);
            if (!probe) continue;
            const size_t slot_stride = ((dc.w_bytes + 16383ULL) / 16384ULL) * 16384ULL;
            const size_t ringN = std::max<size_t>(2, (288ULL * 1024 * 1024 + dc.w_bytes - 1) / dc.w_bytes);
            id<MTLBuffer> ringW = [dev newBufferWithLength:slot_stride * ringN options:MTLResourceStorageModeShared];
            uint8_t* raw = (uint8_t*)ringW.contents;
            for (size_t off = 0; off < slot_stride * ringN; off += 4096) raw[off] = 1;

            id<MTLBuffer> bufA = [dev newBufferWithLength:1024ULL * K * dc.a_elem_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufC = [dev newBufferWithLength:1024ULL * N * dc.c_elem_bytes options:MTLResourceStorageModeShared];
            memset(bufA.contents, 1, 1024ULL * K * dc.a_elem_bytes);

            for (uint32_t M : M_dense_list) {
                GemmParams gp = { M, N, K };
                int batch_ops = (M <= 16) ? 8 : 1;
                BenchStats best_st = {1e18, 1e18, 1e18, 1e18};
                const char* best_tile = "";

                for (const auto& [kname, bm, bn] : dc.tiles) {
                    if (M <= 16 && bm > 32) continue;
                    if (M >= 64 && bm < 32) continue;
                    id<MTLComputePipelineState> pso = make_pso(dev, lib, kname, true);
                    if (!pso) continue;

                    MTLSize grid = MTLSizeMake((N + bn - 1) / bn, (M + bm - 1) / bm, 1);
                    MTLSize tpb  = MTLSizeMake(128, 1, 1);
                    std::vector<double> times;
                    times.reserve(BENCH_ITERS);
                    size_t cursor = 0;
                    for (int it = 0; it < WARMUP_ITERS + BENCH_ITERS; ++it) {
                        @autoreleasepool {
                            id<MTLCommandBuffer> cb = [queue commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:pso];
                            [enc setBuffer:bufA offset:0 atIndex:0];
                            [enc setBuffer:bufC offset:0 atIndex:2];
                            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                            for (int bo = 0; bo < batch_ops; ++bo) {
                                size_t off = ((cursor++) % ringN) * slot_stride;
                                [enc setBuffer:ringW offset:off atIndex:1];
                                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tpb];
                            }
                            [enc endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                            if (it >= WARMUP_ITERS) times.push_back((cb.GPUEndTime - cb.GPUStartTime) / double(batch_ops));
                        }
                    }
                    BenchStats st = compute_stats(times);
                    if (st.med_us < best_st.med_us) {
                        best_st = st;
                        best_tile = kname;
                    }
                }
                double flops = 2.0 * double(M) * double(N) * double(K);
                double tflops = (flops / 1e12) / (best_st.med_us * 1e-6);
                double bytes = double(dc.w_bytes) + double(M)*K*dc.a_elem_bytes + double(M)*N*dc.c_elem_bytes;
                double gbs = (bytes / 1e9) / (best_st.med_us * 1e-6);
                const char* short_tile = strrchr(best_tile, '_');
                printf("  %-26s | %4u | %8.1f  | %5.1f..%-5.1f | %8.2f  | %7.1f  | %s\n",
                       dc.label, M, best_st.med_us, best_st.p10_us, best_st.p90_us, tflops, gbs, short_tile ? short_tile + 1 : best_tile);
            }
        }
    }

    // 3B. Quantized Q4_M5_G64 4-Way Head-to-Head Crossover (Steady-state Cold DRAM >= 288 MB)
    printf("\n--- 3B. Q4_M5_G64 4-Way Crossover on [M, 2048] x [12288, 2048]^T (Cold DRAM 290 MB Ring) ---\n");
    printf("  %4s | %12s | %12s | %13s | %13s | %9s | %s\n",
           "M", "SIMD32 GEMV", "Metal3 sgMat", "MPP Deq->TG", "MPP U4-HW", "Best TF", "WINNER (vs 2nd)");
    printf("  -----+--------------+--------------+---------------+---------------+-----------+-------------------------\n");

    @autoreleasepool {
        const size_t wbytes = (size_t(N) * K / 256) * 144; // 14.16 MB
        const size_t slot_stride = ((wbytes + 16383ULL) / 16384ULL) * 16384ULL;
        const size_t ringN = 21; // 297 MB
        id<MTLBuffer> ringW = [dev newBufferWithLength:slot_stride * ringN options:MTLResourceStorageModeShared];
        uint8_t* raw = (uint8_t*)ringW.contents;
        for (size_t off = 0; off < slot_stride * ringN; off += 4096) raw[off] = 0x35;

        // SoA ring for U4-HW
        const size_t qs_bytes = size_t(N) * K / 2;
        const size_t sb_off   = ((qs_bytes + 4095ULL) / 4096ULL) * 4096ULL;
        const size_t sb_bytes = size_t(N) * (K / 64) * 4;
        const size_t soa_stride = ((sb_off + sb_bytes + 16383ULL) / 16384ULL) * 16384ULL;
        id<MTLBuffer> ringSoa = [dev newBufferWithLength:soa_stride * ringN options:MTLResourceStorageModeShared];
        uint8_t* rawSoa = (uint8_t*)ringSoa.contents;
        for (size_t off = 0; off < soa_stride * ringN; off += 4096) rawSoa[off] = 0x35;

        id<MTLBuffer> bufA = [dev newBufferWithLength:512ULL * K * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC = [dev newBufferWithLength:512ULL * N * 4 options:MTLResourceStorageModeShared];
        memset(bufA.contents, 0x3C, 512ULL * K * 2);

        auto bench_q_family = [&](uint32_t M, int batch_ops, bool is_soa,
                                  const std::vector<std::tuple<const char*, uint32_t, uint32_t>>& candidates,
                                  std::string& best_name) -> double {
            GemmParams gp = { M, N, K };
            double best_us = 1e18;
            for (const auto& [kname, bm, bn] : candidates) {
                id<MTLComputePipelineState> pso = make_pso(dev, lib, kname, true);
                if (!pso) continue;
                MTLSize grid = MTLSizeMake((N + bn - 1) / bn, (M + bm - 1) / bm, 1);
                MTLSize tpb  = MTLSizeMake(128, 1, 1);
                std::vector<double> times;
                times.reserve(BENCH_ITERS);
                size_t cursor = 0;
                for (int it = 0; it < WARMUP_ITERS + BENCH_ITERS; ++it) {
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:bufA offset:0 atIndex:0];
                        if (!is_soa) {
                            [enc setBuffer:bufC offset:0 atIndex:2];
                            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                        } else {
                            [enc setBuffer:bufC offset:0 atIndex:3];
                            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                        }
                        for (int bo = 0; bo < batch_ops; ++bo) {
                            if (!is_soa) {
                                size_t off = ((cursor++) % ringN) * slot_stride;
                                [enc setBuffer:ringW offset:off atIndex:1];
                            } else {
                                size_t off = ((cursor++) % ringN) * soa_stride;
                                [enc setBuffer:ringSoa offset:off atIndex:1];
                                [enc setBuffer:ringSoa offset:off + sb_off atIndex:2];
                            }
                            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tpb];
                        }
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        if (it >= WARMUP_ITERS) times.push_back((cb.GPUEndTime - cb.GPUStartTime) / double(batch_ops));
                    }
                }
                BenchStats st = compute_stats(times);
                if (st.med_us < best_us) {
                    best_us = st.med_us;
                    best_name = kname;
                }
            }
            return best_us;
        };

        for (uint32_t M : {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u, 512u}) {
            int batch_ops = (M <= 16) ? 10 : ((M <= 64) ? 4 : 1);
            std::string s_simd, s_sg, s_mpp, s_u4;

            std::vector<std::tuple<const char*, uint32_t, uint32_t>> c_simd;
            if (M == 1)      c_simd = {{"gemm_q4_m5_simd_m1", 1, 16}};
            else if (M == 2) c_simd = {{"gemm_q4_m5_simd_m2", 2, 16}};
            else if (M == 4) c_simd = {{"gemm_q4_m5_simd_m4", 4, 16}};
            else             c_simd = {{"gemm_q4_m5_simd_m4", 4, 16}, {"gemm_q4_m5_simd_m8", 8, 16}};

            std::vector<std::tuple<const char*, uint32_t, uint32_t>> c_sg;
            if (M <= 16) c_sg = {{"gemm_q4_m5_sgmat_16x64", 16, 64}};
            else         c_sg = {{"gemm_q4_m5_sgmat_16x64", 16, 64}, {"gemm_q4_m5_sgmat_32x64", 32, 64}};

            std::vector<std::tuple<const char*, uint32_t, uint32_t>> c_mpp;
            if (M <= 8)       c_mpp = {{"gemm_q4_m5_mpp_8x64", 8, 64}, {"gemm_q4_m5_mpp_16x64", 16, 64}};
            else if (M <= 16) c_mpp = {{"gemm_q4_m5_mpp_16x64", 16, 64}};
            else if (M <= 32) c_mpp = {{"gemm_q4_m5_mpp_16x64", 16, 64}, {"gemm_q4_m5_mpp_32x64", 32, 64}};
            else              c_mpp = {{"gemm_q4_m5_mpp_32x64", 32, 64}, {"gemm_q4_m5_mpp_64x64", 64, 64}, {"gemm_q4_m5_mpp_64x128", 64, 128}};

            std::vector<std::tuple<const char*, uint32_t, uint32_t>> c_u4;
            if (M <= 16)      c_u4 = {{"gemm_q4_m5_mpp_u4hw_16x64", 16, 64}};
            else if (M <= 32) c_u4 = {{"gemm_q4_m5_mpp_u4hw_16x64", 16, 64}, {"gemm_q4_m5_mpp_u4hw_32x64", 32, 64}};
            else              c_u4 = {{"gemm_q4_m5_mpp_u4hw_32x64", 32, 64}, {"gemm_q4_m5_mpp_u4hw_64x64", 64, 64}, {"gemm_q4_m5_mpp_u4hw_64x128", 64, 128}};

            double t_simd = bench_q_family(M, batch_ops, false, c_simd, s_simd);
            double t_sg   = bench_q_family(M, batch_ops, false, c_sg,   s_sg);
            double t_mpp  = bench_q_family(M, batch_ops, false, c_mpp,  s_mpp);
            double t_u4   = bench_q_family(M, batch_ops, true,  c_u4,   s_u4);

            std::vector<std::tuple<double, const char*, std::string>> ranked = {
                {t_simd, "SIMD32",  s_simd},
                {t_sg,   "sgMat",   s_sg},
                {t_mpp,  "MPP-TG",  s_mpp},
                {t_u4,   "MPP-U4",  s_u4},
            };
            std::sort(ranked.begin(), ranked.end());
            double best_t = std::get<0>(ranked[0]);
            double sec_t  = std::get<0>(ranked[1]);
            const char* winner = std::get<1>(ranked[0]);
            const char* suf = strrchr(std::get<2>(ranked[0]).c_str(), '_');

            double flops = 2.0 * double(M) * double(N) * double(K);
            double tflops = (flops / 1e12) / (best_t * 1e-6);

            printf("  %4u | %9.1f us | %9.1f us | %10.1f us | %10.1f us | %6.2f TF | %-6s (%s, %.2fx)\n",
                   M, t_simd, t_sg, t_mpp, t_u4, tflops, winner, suf ? suf + 1 : "", sec_t / best_t);
        }
    }
}

// ============================================================================
// Pillar 4: GDN Linear Attention Recurrence (32 x 128 x 128 FP32 = 2 MB/layer)
// ============================================================================

static void run_pillar4_gdn(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib) {
    printf("\n================================================================================\n");
    printf("PILLAR 4: GDN LINEAR ATTENTION RECURRENCE (32 heads x 128 x 128 FP32 = 2 MB/layer)\n");
    printf("================================================================================\n");

    constexpr uint32_t H = 32, D = 128;
    constexpr size_t S_ELEMS = size_t(H) * D * D;
    constexpr size_t S_BYTES = S_ELEMS * sizeof(float); // 2,097,152 bytes

    printf("\n--- Verifying GDN Recurrence Numerical Accuracy (B=1 & B=4, r2, r4 & r8) ---\n");
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> df(-0.25f, 0.25f);
    std::uniform_real_distribution<float> dd(0.70f, 0.99f);
    std::uniform_real_distribution<float> db(0.05f, 0.50f);

    for (uint32_t B : {1u, 4u}) {
        std::vector<float> S0(S_ELEMS), Sref(S_ELEMS);
        std::vector<float> q(B*H*D), k(B*H*D), v(B*H*D), dec(B*H), bet(B*H), oref(B*H*D);
        for (float& x : S0) x = df(rng);
        for (float& x : q)  x = df(rng);
        for (float& x : k)  x = df(rng);
        for (float& x : v)  x = df(rng);
        for (float& x : dec) x = dd(rng);
        for (float& x : bet) x = db(rng);

        Sref = S0;
        for (uint32_t t = 0; t < B; ++t) {
            for (uint32_t h = 0; h < H; ++h) {
                float dt = dec[t * H + h];
                float bt = bet[t * H + h];
                for (uint32_t i = 0; i < D; ++i) {
                    float* srow = &Sref[(h * D + i) * D];
                    double kv = 0.0;
                    for (uint32_t j = 0; j < D; ++j) {
                        srow[j] *= dt;
                        kv += double(srow[j]) * double(k[(t * H + h) * D + j]);
                    }
                    float delta = bt * (v[(t * H + h) * D + i] - float(kv));
                    double o = 0.0;
                    for (uint32_t j = 0; j < D; ++j) {
                        srow[j] += delta * k[(t * H + h) * D + j];
                        o += double(srow[j]) * double(q[(t * H + h) * D + j]);
                    }
                    oref[(t * H + h) * D + i] = float(o);
                }
            }
        }

        id<MTLBuffer> bq   = [dev newBufferWithBytes:q.data()   length:q.size()*4   options:MTLResourceStorageModeShared];
        id<MTLBuffer> bk   = [dev newBufferWithBytes:k.data()   length:k.size()*4   options:MTLResourceStorageModeShared];
        id<MTLBuffer> bv   = [dev newBufferWithBytes:v.data()   length:v.size()*4   options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdec = [dev newBufferWithBytes:dec.data() length:dec.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bbet = [dev newBufferWithBytes:bet.data() length:bet.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bout = [dev newBufferWithLength:oref.size()*4 options:MTLResourceStorageModeShared];

        for (auto [rows_sg, gy] : std::vector<std::pair<uint32_t, uint32_t>>{{2, 16}, {4, 8}, {8, 4}}) {
            char kname[32];
            snprintf(kname, sizeof(kname), "gdn_b%u_r%u", B, rows_sg);
            id<MTLComputePipelineState> pso = make_pso(dev, lib, kname);
            id<MTLBuffer> bS = [dev newBufferWithBytes:S0.data() length:S_BYTES options:MTLResourceStorageModeShared];

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bS   offset:0 atIndex:0];
            [enc setBuffer:bq   offset:0 atIndex:1];
            [enc setBuffer:bk   offset:0 atIndex:2];
            [enc setBuffer:bv   offset:0 atIndex:3];
            [enc setBuffer:bdec offset:0 atIndex:4];
            [enc setBuffer:bbet offset:0 atIndex:5];
            [enc setBuffer:bout offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(H, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            char lbl1[64], lbl2[64];
            snprintf(lbl1, sizeof(lbl1), "%s (out)", kname);
            snprintf(lbl2, sizeof(lbl2), "%s (S_state)", kname);
            check_error(lbl1, (const float*)bout.contents, oref.data(), oref.size(), 1e-4f);
            check_error(lbl2, (const float*)bS.contents,   Sref.data(), S_ELEMS,     1e-4f);
        }
    }

    printf("\n--- GDN Recurrence Benchmark (State R+W = 4.19 MB/layer, 30 layers = 125.8 MB R+W) ---\n");
    printf("  %-42s | %9s | %11s | %8s | %6s\n", "Config / Cache Regime", "us/layer", "30-layer ms", "BW GB/s", "%Peak");
    printf("  -------------------------------------------+-----------+-------------+----------+-------\n");

    @autoreleasepool {
        constexpr size_t MAX_LAYERS = 128; // 256 MB
        id<MTLBuffer> bSring = [dev newBufferWithLength:MAX_LAYERS * S_BYTES options:MTLResourceStorageModeShared];
        memset(bSring.contents, 0, MAX_LAYERS * S_BYTES);

        std::vector<float> hq(4*H*D, 0.01f), hk(4*H*D, 0.01f), hv(4*H*D, 0.01f), hdec(4*H, 0.9f), hbet(4*H, 0.1f);
        id<MTLBuffer> bq   = [dev newBufferWithBytes:hq.data()   length:hq.size()*4   options:MTLResourceStorageModeShared];
        id<MTLBuffer> bk   = [dev newBufferWithBytes:hk.data()   length:hk.size()*4   options:MTLResourceStorageModeShared];
        id<MTLBuffer> bv   = [dev newBufferWithBytes:hv.data()   length:hv.size()*4   options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdec = [dev newBufferWithBytes:hdec.data() length:hdec.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bbet = [dev newBufferWithBytes:hbet.data() length:hbet.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bout = [dev newBufferWithLength:4*H*D*4 options:MTLResourceStorageModeShared];

        struct Regime { const char* name; size_t ring_layers; };
        std::vector<Regime> regimes = {
            { "Cold DRAM (128L=256MB)", 128 },
            { "Qwen4-35B (30L=60MB)",    30 },
            { "Hot SLC   (1L=2MB)",       1 },
        };

        for (uint32_t B : {1u, 4u}) {
            for (auto [rows_sg, gy] : std::vector<std::pair<uint32_t, uint32_t>>{{2, 16}, {4, 8}, {8, 4}}) {
                char kname[32];
                snprintf(kname, sizeof(kname), "gdn_b%u_r%u", B, rows_sg);
                id<MTLComputePipelineState> pso = make_pso(dev, lib, kname);

                for (const auto& rg : regimes) {
                    constexpr int BATCH_LAYERS = 30;
                    std::vector<double> times;
                    times.reserve(BENCH_ITERS);
                    size_t cursor = 0;
                    for (int it = 0; it < WARMUP_ITERS + BENCH_ITERS; ++it) {
                        @autoreleasepool {
                            id<MTLCommandBuffer> cb = [queue commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:pso];
                            [enc setBuffer:bq   offset:0 atIndex:1];
                            [enc setBuffer:bk   offset:0 atIndex:2];
                            [enc setBuffer:bv   offset:0 atIndex:3];
                            [enc setBuffer:bdec offset:0 atIndex:4];
                            [enc setBuffer:bbet offset:0 atIndex:5];
                            [enc setBuffer:bout offset:0 atIndex:6];
                            for (int l = 0; l < BATCH_LAYERS; ++l) {
                                size_t slot = (cursor++) % rg.ring_layers;
                                [enc setBuffer:bSring offset:slot * S_BYTES atIndex:0];
                                [enc dispatchThreadgroups:MTLSizeMake(H, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                            [enc endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                            if (it >= WARMUP_ITERS) times.push_back((cb.GPUEndTime - cb.GPUStartTime) / double(BATCH_LAYERS));
                        }
                    }
                    BenchStats st = compute_stats(times);
                    double traffic = double(S_BYTES) * 2.0 + double(B * H * D * 4) * 4.0;
                    double gbs = (traffic / 1e9) / (st.med_us * 1e-6);
                    char lbl[64];
                    snprintf(lbl, sizeof(lbl), "B=%u r=%u (%3u TGs) | %s", B, rows_sg, H * gy, rg.name);
                    printf("  %-42s | %8.2f  | %10.3f  | %7.2f  | %5.1f%%\n",
                           lbl, st.med_us, st.med_us * 30.0 / 1000.0, gbs, 100.0 * gbs / PEAK_BW_GBS);
                }
            }
        }
    }
}

// ============================================================================
// Pillar 5: Command Encoding Overhead (500 Dispatches) — Classic Metal vs Metal 4
// ============================================================================

static void run_pillar5_encoding(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib) {
    printf("\n================================================================================\n");
    printf("PILLAR 5: COMMAND ENCODING OVERHEAD (500 Dispatches) — Classic Metal vs Metal 4\n");
    printf("================================================================================\n");

    constexpr int N_DISP = 500;
    id<MTLComputePipelineState> pso = make_pso(dev, lib, "noop_touch");
    id<MTLBuffer> buf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    memset(buf.contents, 0, 4096);

    printf("  %-48s | %8s | %8s | %8s | %10s | %10s\n",
           "Dispatch Mode (500 dispatches)", "CPU (us)", "GPU (us)", "Wall(us)", "CPU ns/op", "GPU ns/op");
    printf("  -------------------------------------------------+----------+----------+----------+------------+-----------\n");

    auto report = [&](const char* label, std::vector<double>& cpu_t, std::vector<double>& gpu_t, std::vector<double>& wall_t) {
        BenchStats cs = compute_stats(cpu_t);
        BenchStats gs = compute_stats(gpu_t);
        BenchStats ws = compute_stats(wall_t);
        printf("  %-48s | %8.1f | %8.1f | %8.1f | %9.1f  | %9.1f\n",
               label, cs.med_us, gs.med_us, ws.med_us, cs.med_us * 1000.0 / N_DISP, gs.med_us * 1000.0 / N_DISP);
    };

    // 5a. Classic MTLCommandBuffer + 1 Serial MTLComputeCommandEncoder
    for (bool rebind : {false, true}) {
        std::vector<double> t_cpu, t_gpu, t_wall;
        for (int it = 0; it < WARMUP_ITERS + BENCH_ITERS; ++it) {
            @autoreleasepool {
                double t0 = now_sec();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                if (!rebind) [enc setBuffer:buf offset:0 atIndex:0];
                for (int d = 0; d < N_DISP; ++d) {
                    if (rebind) [enc setBuffer:buf offset:(d & 15) * 256 atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                [enc endEncoding];
                double t1 = now_sec();
                [cb commit];
                [cb waitUntilCompleted];
                double t2 = now_sec();
                if (it >= WARMUP_ITERS) {
                    t_cpu.push_back(t1 - t0);
                    t_gpu.push_back(cb.GPUEndTime - cb.GPUStartTime);
                    t_wall.push_back(t2 - t0);
                }
            }
        }
        report(rebind ? "MTL3: 1 CB + 1 Serial Enc (rebind/op)" : "MTL3: 1 CB + 1 Serial Enc (same buf)", t_cpu, t_gpu, t_wall);
    }

    // 5b. Classic MTLCommandBuffer + 500 Separate MTLComputeCommandEncoders
    {
        std::vector<double> t_cpu, t_gpu, t_wall;
        for (int it = 0; it < WARMUP_ITERS + BENCH_ITERS; ++it) {
            @autoreleasepool {
                double t0 = now_sec();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                for (int d = 0; d < N_DISP; ++d) {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:buf offset:0 atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc endEncoding];
                }
                double t1 = now_sec();
                [cb commit];
                [cb waitUntilCompleted];
                double t2 = now_sec();
                if (it >= WARMUP_ITERS) {
                    t_cpu.push_back(t1 - t0);
                    t_gpu.push_back(cb.GPUEndTime - cb.GPUStartTime);
                    t_wall.push_back(t2 - t0);
                }
            }
        }
        report("MTL3: 1 CB + 500 Separate Encoders", t_cpu, t_gpu, t_wall);
    }

    // 5c. Classic MTLCommandBuffer + 1 Concurrent Encoder (no barrier, barrier/4ops, barrier/op)
    for (int bstride : {0, 4, 1}) {
        std::vector<double> t_cpu, t_gpu, t_wall;
        for (int it = 0; it < WARMUP_ITERS + BENCH_ITERS; ++it) {
            @autoreleasepool {
                double t0 = now_sec();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [enc setComputePipelineState:pso];
                [enc setBuffer:buf offset:0 atIndex:0];
                for (int d = 0; d < N_DISP; ++d) {
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    if (bstride > 0 && ((d + 1) % bstride == 0)) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [enc endEncoding];
                double t1 = now_sec();
                [cb commit];
                [cb waitUntilCompleted];
                double t2 = now_sec();
                if (it >= WARMUP_ITERS) {
                    t_cpu.push_back(t1 - t0);
                    t_gpu.push_back(cb.GPUEndTime - cb.GPUStartTime);
                    t_wall.push_back(t2 - t0);
                }
            }
        }
        const char* lbl = (bstride == 0) ? "MTL3: 1 CB + 1 Concurrent Enc (no barrier)"
                        : (bstride == 4) ? "MTL3: 1 CB + 1 Concurrent Enc (barrier/4 ops)"
                                         : "MTL3: 1 CB + 1 Concurrent Enc (barrier/op)";
        report(lbl, t_cpu, t_gpu, t_wall);
    }

    // 5d. Metal 4 MTL4CommandBuffer + MTL4ComputeCommandEncoder + MTL4ArgumentTable
    if (@available(macOS 26.0, *)) {
        NSError* err = nil;
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];

        MTL4ArgumentTableDescriptor* atDesc = [[MTL4ArgumentTableDescriptor alloc] init];
        atDesc.maxBufferBindCount = 4;
        id<MTL4ArgumentTable> argTable = [dev newArgumentTableWithDescriptor:atDesc error:&err];

        MTLResidencySetDescriptor* rsDesc = [[MTLResidencySetDescriptor alloc] init];
        rsDesc.initialCapacity = 4;
        id<MTLResidencySet> resSet = [dev newResidencySetWithDescriptor:rsDesc error:&err];
        if (q4 && alloc && cb4 && argTable && resSet) {
            [resSet addAllocation:buf];
            [resSet commit];
            [q4 addResidencySet:resSet];

            struct M4Mode {
                const char* label;
                int  bstride; // 0=none, 4=every 4 ops, 1=every op
                bool vis_device;
                bool rebind;
            };
            std::vector<M4Mode> modes = {
                { "MTL4: 1 CB + 1 Enc (no barrier, concur)",         0, false, false },
                { "MTL4: 1 CB + 1 Enc (exec-barrier None/op)",       1, false, false },
                { "MTL4: 1 CB + 1 Enc (Dev-barrier / 4 ops)",        4, true,  false },
                { "MTL4: 1 CB + 1 Enc (Dev-barrier / op)",           1, true,  false },
                { "MTL4: 1 CB + 1 Enc (rebind + Dev-barrier / op)",  1, true,  true  },
            };

            for (const auto& m : modes) {
                std::vector<double> t_cpu, t_gpu, t_wall;
                for (int it = 0; it < WARMUP_ITERS + BENCH_ITERS; ++it) {
                    @autoreleasepool {
                        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
                        __block double gpu_dur = 0.0;
                        MTL4CommitOptions* opts = [[MTL4CommitOptions alloc] init];
                        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                            gpu_dur = fb.GPUEndTime - fb.GPUStartTime;
                            dispatch_semaphore_signal(sem);
                        }];

                        double t0 = now_sec();
                        [alloc reset];
                        [cb4 beginCommandBufferWithAllocator:alloc];
                        id<MTL4ComputeCommandEncoder> enc4 = [cb4 computeCommandEncoder];
                        [enc4 setComputePipelineState:pso];
                        [argTable setAddress:buf.gpuAddress atIndex:0];
                        [enc4 setArgumentTable:argTable];
                        for (int d = 0; d < N_DISP; ++d) {
                            if (m.rebind) {
                                [argTable setAddress:buf.gpuAddress + (d & 15) * 256 atIndex:0];
                                [enc4 setArgumentTable:argTable];
                            }
                            [enc4 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            if (m.bstride > 0 && ((d + 1) % m.bstride == 0)) {
                                [enc4 barrierAfterEncoderStages:MTLStageDispatch
                                            beforeEncoderStages:MTLStageDispatch
                                              visibilityOptions:(m.vis_device ? MTL4VisibilityOptionDevice : MTL4VisibilityOptionNone)];
                            }
                        }
                        [enc4 endEncoding];
                        [cb4 endCommandBuffer];
                        double t1 = now_sec();

                        id<MTL4CommandBuffer> cbs[1] = { cb4 };
                        [q4 commit:cbs count:1 options:opts];
                        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
                        double t2 = now_sec();

                        if (it >= WARMUP_ITERS) {
                            t_cpu.push_back(t1 - t0);
                            t_gpu.push_back(gpu_dur);
                            t_wall.push_back(t2 - t0);
                        }
                    }
                }
                report(m.label, t_cpu, t_gpu, t_wall);
            }
        }
    }
}

// ============================================================================
// Main Entry Point
// ============================================================================

int main(int argc, const char** argv) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "FATAL: No Metal device found!\n");
            return 1;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        printf("================================================================================\n");
        printf("APPLE M5 PRO METAL 4 SILICON MICROBENCHMARK SUITE (Wave 0: metal4-microbench)\n");
        printf("================================================================================\n");
        printf("Device:                   %s\n", dev.name.UTF8String);
        printf("Unified Memory:           %s\n", dev.hasUnifiedMemory ? "YES" : "NO");
        printf("Max Working Set:          %.2f GB\n", double(dev.recommendedMaxWorkingSetSize) / (1024.0 * 1024.0 * 1024.0));
        printf("Max Buffer Length:        %.2f GB\n", double(dev.maxBufferLength) / (1024.0 * 1024.0 * 1024.0));
        printf("Max Threadgroup Memory:   %lu bytes (%.1f KB)\n", (unsigned long)dev.maxThreadgroupMemoryLength, double(dev.maxThreadgroupMemoryLength) / 1024.0);
        printf("Max Threads/TG:           (%lu, %lu, %lu)\n", (unsigned long)dev.maxThreadsPerThreadgroup.width, (unsigned long)dev.maxThreadsPerThreadgroup.height, (unsigned long)dev.maxThreadsPerThreadgroup.depth);
        printf("Supports Metal 3:         %s\n", [dev supportsFamily:MTLGPUFamilyMetal3] ? "YES" : "NO");
        if (@available(macOS 26.0, *)) {
            printf("Supports Metal 4:         %s\n", [dev supportsFamily:MTLGPUFamilyMetal4] ? "YES" : "NO");
        }
        printf("Supports Apple9:          %s\n", [dev supportsFamily:MTLGPUFamilyApple9] ? "YES" : "NO");
        printf("OS Page Size:             %d bytes\n", getpagesize());

        NSString* dir = @"/Users/omen/eureka-engine/bench_metal/m5_probe";
        NSString* libPath = [dir stringByAppendingPathComponent:@"probe_m5.metallib"];
        NSError* err = nil;
        double t0 = now_sec();
        id<MTLLibrary> offlineLib = [dev newLibraryWithURL:[NSURL fileURLWithPath:libPath] error:&err];
        double t1 = now_sec();
        if (!offlineLib) {
            fprintf(stderr, "FATAL: Failed to load offline metallib %s: %s\n", libPath.UTF8String, err.localizedDescription.UTF8String);
            return 1;
        }
        printf("Offline Metal 4.0 Lib:    SUCCESS (loaded %s in %.2f ms, %lu functions)\n",
               libPath.UTF8String, (t1 - t0) * 1e3, (unsigned long)offlineLib.functionNames.count);

        NSString* srcPath = [dir stringByAppendingPathComponent:@"probe_m5.metal"];
        NSString* srcStr = [NSString stringWithContentsOfFile:srcPath encoding:NSUTF8StringEncoding error:&err];
        if (srcStr) {
            MTLCompileOptions* copts = [[MTLCompileOptions alloc] init];
            if (@available(macOS 26.0, *)) {
                copts.languageVersion = MTLLanguageVersion4_0;
            }
            copts.mathMode = MTLMathModeFast;
            double rt0 = now_sec();
            id<MTLLibrary> rtLib = [dev newLibraryWithSource:srcStr options:copts error:&err];
            double rt1 = now_sec();
            if (rtLib) {
                printf("Runtime Metal 4.0 Compile:SUCCESS (compiled probe_m5.metal w/ MPP in %.1f ms, %lu functions)\n",
                       (rt1 - rt0) * 1e3, (unsigned long)rtLib.functionNames.count);
            } else {
                printf("Runtime Metal 4.0 Compile:FAILED (%.1f ms): %s\n",
                       (rt1 - rt0) * 1e3, err ? err.localizedDescription.UTF8String : "unknown");
            }
        }

        run_pillar1_bandwidth(dev, queue, offlineLib);
        run_pillar2_gemv(dev, queue, offlineLib);
        run_pillar3_neural_accel(dev, queue, offlineLib);
        run_pillar4_gdn(dev, queue, offlineLib);
        run_pillar5_encoding(dev, queue, offlineLib);

        printf("\n================================================================================\n");
        printf("ALL 5 BENCHMARK PILLARS COMPLETED SUCCESSFULLY.\n");
        printf("================================================================================\n");
    }
    return 0;
}
