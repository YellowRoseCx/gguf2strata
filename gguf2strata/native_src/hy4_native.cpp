// hy4_native.cpp - Fast OpenMP C++17 GGML dequantizer & Strata v1.0 (.strata) S_K / Engram encoder
// Built into libhy4_native.so for gguf2strata's hy_v4_flash GGUF -> .strata converter.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "strata/quant/fp16.hpp"
#include "strata/quant/types.hpp"

// Include Strata's own exact GGML dequantization tables and kernels
#include "dequant.cpp"

namespace {

// Exact IEEE-754 round-to-nearest-even FP32 -> FP16
static inline uint16_t f32_to_f16_rne(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127;
    uint32_t mant = x & 0x007FFFFFu;

    if (exp == 128) {
        // Inf or NaN
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    int32_t hexp = exp + 15;
    if (hexp >= 31) {
        return (uint16_t)(sign | 0x7BFFu);  // clamp max finite fp16 (65504.0)
    }
    if (hexp <= 0) {
        if (hexp < -10) return (uint16_t)sign;
        uint32_t m = mant | 0x00800000u;
        int shift = 14 - hexp;
        uint32_t half_bit = 1u << (shift - 1);
        uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t q = m >> shift;
        if (rem > half_bit || (rem == half_bit && (q & 1u))) q++;
        return (uint16_t)(sign | q);
    }
    uint32_t rem = mant & 0x1FFFu;
    uint32_t q = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        q++;
        if (q == 0x400u) {
            q = 0;
            hexp++;
            if (hexp >= 31) return (uint16_t)(sign | 0x7BFFu);
        }
    }
    return (uint16_t)(sign | ((uint32_t)hexp << 10) | q);
}

static inline float f16_to_f32_exact(uint16_t h) {
    return strata::quant::fp16_to_fp32(h);
}

// Exact OCP FP8 E4M3 (bias=7, no Inf, 0x7F/0xFF = NaN -> 0.0f) lookup table
struct Fp8E4M3Lut {
    float v[256];
    Fp8E4M3Lut() {
        for (int b = 0; b < 256; ++b) {
            float sign = (b & 0x80) ? -1.0f : 1.0f;
            int e = (b >> 3) & 0xF;
            int m = b & 0x7;
            if (e == 15 && m == 7) {
                v[b] = 0.0f;
            } else if (e == 0) {
                v[b] = sign * ((float)m / 512.0f);
            } else {
                v[b] = sign * (1.0f + (float)m / 8.0f) * std::ldexp(1.0f, e - 7);
            }
        }
    }
};
static const Fp8E4M3Lut g_fp8_lut;

// Exact 64-wide normalized Walsh-Hadamard transform (in-place on 64 floats, / 8.0f)
static inline void fwht64_vec(float* v) {
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    constexpr float inv8 = 0.125f;
    for (int i = 0; i < 64; ++i) v[i] *= inv8;
}

static inline int32_t ggml_block_elems(int ggml_type) {
    switch (ggml_type) {
        case 0: return 1;    // F32
        case 1: return 1;    // F16
        case 30: return 1;   // BF16
        case 43: return 1;   // F8_E4M3
        case 2: case 3: case 6: case 7: case 8: case 20: case 39: return 32;
        case 42: case 40: return 64;
        case 10: case 11: case 12: case 13: case 14:
        case 16: case 17: case 18: case 19: case 21: case 22: case 23: case 29: return 256;
        default: return 0;
    }
}

static inline int32_t ggml_block_bytes(int ggml_type) {
    switch (ggml_type) {
        case 0: return 4;
        case 1: return 2;
        case 30: return 2;
        case 43: return 1;
        case 2: return 18;   // Q4_0
        case 3: return 20;   // Q4_1
        case 6: return 22;   // Q5_0
        case 7: return 24;   // Q5_1
        case 8: return 34;   // Q8_0
        case 10: return 84;  // Q2_K
        case 11: return 110; // Q3_K
        case 12: return 144; // Q4_K
        case 13: return 176; // Q5_K
        case 14: return 210; // Q6_K
        case 16: return 66;  // IQ2_XXS
        case 17: return 74;  // IQ2_XS
        case 18: return 98;  // IQ3_XXS
        case 19: return 50;  // IQ1_S
        case 20: return 18;  // IQ4_NL
        case 21: return 110; // IQ3_S
        case 22: return 82;  // IQ2_S
        case 23: return 136; // IQ4_XS
        case 29: return 56;  // IQ1_M
        case 39: return 17;  // MXFP4
        case 40: return 36;  // NVFP4
        case 42: return 18;  // Q2_0
        default: return 0;
    }
}

static inline bool dequant_slice(int ggml_type, const uint8_t* src, float* dst, int64_t n) {
    if (ggml_type == 0) {
        std::memcpy(dst, src, (size_t)n * 4);
        return true;
    }
    if (ggml_type == 1) {
        const uint16_t* s = (const uint16_t*)src;
        for (int64_t i = 0; i < n; ++i) dst[i] = f16_to_f32_exact(s[i]);
        return true;
    }
    if (ggml_type == 30) {
        const uint16_t* s = (const uint16_t*)src;
        for (int64_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t)s[i] << 16;
            std::memcpy(&dst[i], &u, 4);
        }
        return true;
    }
    if (ggml_type == 43) {
        for (int64_t i = 0; i < n; ++i) dst[i] = g_fp8_lut.v[src[i]];
        return true;
    }
    return strata::quant::dequant_row(static_cast<strata::quant::Type>(ggml_type), src, dst, n);
}

static inline int sk_sb_bytes(int code_id) {
    switch (code_id) {
        case 2: return 70;   // S2_K
        case 3: return 102;  // S3_K
        case 4: return 134;  // S4_K
        case 5: return 166;  // S5_K
        case 6: return 198;  // S6_K
        case 8: return 262;  // S8_K
        default: return 0;
    }
}

// Encode ONE superblock of 256 float32 weights into exact .strata v1.0 S_K bytes (matches codecs.py bit-for-bit)
static inline void encode_sk_one_sb(const float* w, int code_id, uint8_t* out) {
    float amax_sub[4];
    for (int g = 0; g < 4; ++g) {
        const float* wg = w + g * 64;
        float am = 0.0f;
        for (int i = 0; i < 64; ++i) {
            float a = std::fabs(wg[i]);
            if (a > am) am = a;
        }
        amax_sub[g] = am;
    }

    if (code_id == 8) {
        // S8_K: symmetric int8 in [-127, 127], no clipping grid
        float amax_sb = std::max(std::max(amax_sub[0], amax_sub[1]), std::max(amax_sub[2], amax_sub[3]));
        uint16_t d_f16 = f32_to_f16_rne(amax_sb / 127.0f);
        float d_eff = f16_to_f32_exact(d_f16);
        std::memcpy(out, &d_f16, 2);
        float denom = (amax_sb > 0.0f) ? amax_sb : 1.0f;
        int8_t* pl = (int8_t*)(out + 6);
        for (int g = 0; g < 4; ++g) {
            int ui = (int)std::lrintf((amax_sub[g] / denom) * 255.0f);
            if (ui < 0) ui = 0;
            if (ui > 255) ui = 255;
            if (amax_sub[g] > 0.0f && ui == 0) ui = 1;
            out[2 + g] = (uint8_t)ui;
            float eff = d_eff * ((float)ui / 255.0f);
            float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
            const float* wg = w + g * 64;
            int8_t* qg = pl + g * 64;
            for (int i = 0; i < 64; ++i) {
                int q = (int)std::lrintf(wg[i] * inv);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                qg[i] = (int8_t)q;
            }
        }
        return;
    }

    // S2_K..S6_K: half-integer symmetric with exact codecs.py MSE clipping grid
    const int bits = code_id;
    const int levels = 1 << bits;
    const float half = 0.5f * (float)(levels - 1);

    static const float grid2[] = {0.48f, 0.56f, 0.64f, 0.72f, 0.80f, 0.88f, 1.00f};
    static const float grid3[] = {0.64f, 0.72f, 0.80f, 0.88f, 0.94f, 1.00f};
    static const float grid4[] = {0.78f, 0.86f, 0.93f, 1.00f};
    static const float grid56[] = {0.90f, 0.96f, 1.00f};

    const float* grid = grid56;
    int grid_n = 3;
    if (bits == 2) { grid = grid2; grid_n = 7; }
    else if (bits == 3) { grid = grid3; grid_n = 6; }
    else if (bits == 4) { grid = grid4; grid_n = 4; }

    for (int g = 0; g < 4; ++g) {
        if (amax_sub[g] <= 0.0f) continue;
        const float* wg = w + g * 64;
        float best_clip = amax_sub[g];
        float best_err = 1e38f;
        for (int gi = 0; gi < grid_n; ++gi) {
            float cand = amax_sub[g] * grid[gi];
            float s = cand / half;
            float inv = half / cand;
            float err = 0.0f;
            for (int i = 0; i < 64; ++i) {
                int qi = (int)std::floor(wg[i] * inv + half + 0.5f);
                if (qi < 0) qi = 0;
                if (qi > levels - 1) qi = levels - 1;
                float diff = wg[i] - ((float)qi - half) * s;
                err += diff * diff;
            }
            if (err < best_err) {
                best_err = err;
                best_clip = cand;
            }
        }
        amax_sub[g] = best_clip;
    }

    float amax_sb = std::max(std::max(amax_sub[0], amax_sub[1]), std::max(amax_sub[2], amax_sub[3]));
    uint16_t d_f16 = f32_to_f16_rne(amax_sb / half);
    float d_eff = f16_to_f32_exact(d_f16);
    std::memcpy(out, &d_f16, 2);
    float denom = (amax_sb > 0.0f) ? amax_sb : 1.0f;

    uint8_t q[256];
    for (int g = 0; g < 4; ++g) {
        int ui = (int)std::lrintf((amax_sub[g] / denom) * 255.0f);
        if (ui < 0) ui = 0;
        if (ui > 255) ui = 255;
        if (amax_sub[g] > 0.0f && ui == 0) ui = 1;
        out[2 + g] = (uint8_t)ui;
        float eff = d_eff * ((float)ui / 255.0f);
        float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
        const float* wg = w + g * 64;
        uint8_t* qg = q + g * 64;
        for (int i = 0; i < 64; ++i) {
            int qi = (int)std::floor(wg[i] * inv + half + 0.5f);
            if (qi < 0) qi = 0;
            if (qi > levels - 1) qi = levels - 1;
            qg[i] = (uint8_t)qi;
        }
    }

    uint8_t* pl = out + 6;
    if (bits == 2) {
        for (int i = 0; i < 64; ++i) {
            pl[i] = (uint8_t)(q[4*i] | (q[4*i+1] << 2) | (q[4*i+2] << 4) | (q[4*i+3] << 6));
        }
    } else if (bits == 3) {
        for (int i = 0; i < 64; ++i) {
            pl[i] = (uint8_t)((q[4*i] & 3) | ((q[4*i+1] & 3) << 2) | ((q[4*i+2] & 3) << 4) | ((q[4*i+3] & 3) << 6));
        }
        uint8_t* hi = pl + 64;
        for (int i = 0; i < 32; ++i) {
            uint8_t b = 0;
            for (int k = 0; k < 8; ++k) b |= (uint8_t)(((q[8*i + k] >> 2) & 1) << k);
            hi[i] = b;
        }
    } else if (bits == 4) {
        for (int i = 0; i < 128; ++i) {
            pl[i] = (uint8_t)(q[2*i] | (q[2*i+1] << 4));
        }
    } else if (bits == 5) {
        for (int i = 0; i < 128; ++i) {
            pl[i] = (uint8_t)((q[2*i] & 0xF) | ((q[2*i+1] & 0xF) << 4));
        }
        uint8_t* hi = pl + 128;
        for (int i = 0; i < 32; ++i) {
            uint8_t b = 0;
            for (int k = 0; k < 8; ++k) b |= (uint8_t)(((q[8*i + k] >> 4) & 1) << k);
            hi[i] = b;
        }
    } else if (bits == 6) {
        for (int i = 0; i < 128; ++i) {
            pl[i] = (uint8_t)((q[2*i] & 0xF) | ((q[2*i+1] & 0xF) << 4));
        }
        uint8_t* hi = pl + 128;
        for (int i = 0; i < 64; ++i) {
            hi[i] = (uint8_t)(((q[4*i] >> 4) & 3) | (((q[4*i+1] >> 4) & 3) << 2) |
                              (((q[4*i+2] >> 4) & 3) << 4) | (((q[4*i+3] >> 4) & 3) << 6));
        }
    }
}

}  // namespace

extern "C" {

int hy4_dequant_f32(int ggml_type, const uint8_t* src, float* dst, int64_t n_elems) {
    int32_t blck = ggml_block_elems(ggml_type);
    int32_t bsz = ggml_block_bytes(ggml_type);
    if (blck <= 0 || bsz <= 0 || (n_elems % blck) != 0) return -1;
    int64_t n_blocks = n_elems / blck;
    int64_t chunk_blocks = (n_blocks >= 4096) ? 256 : n_blocks;
    int64_t n_chunks = (n_blocks + chunk_blocks - 1) / chunk_blocks;
    int err = 0;
    #pragma omp parallel for schedule(static) reduction(|:err)
    for (int64_t c = 0; c < n_chunks; ++c) {
        int64_t b0 = c * chunk_blocks;
        int64_t b1 = std::min(b0 + chunk_blocks, n_blocks);
        int64_t elems = (b1 - b0) * blck;
        if (!dequant_slice(ggml_type, src + b0 * bsz, dst + b0 * blck, elems)) err = 1;
    }
    return err ? -2 : 0;
}

void hy4_fwht64_rows(float* data, int64_t n_rows, int64_t cols) {
    int64_t groups = cols / 64;
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < n_rows; ++r) {
        float* row = data + r * cols;
        for (int64_t g = 0; g < groups; ++g) {
            fwht64_vec(row + g * 64);
        }
    }
}

// Apply H64 along the FIRST axis (blocks of 64 rows): data [rows, cols] where rows % 64 == 0
void hy4_fwht64_cols(float* data, int64_t rows, int64_t cols) {
    int64_t row_groups = rows / 64;
    #pragma omp parallel for schedule(static)
    for (int64_t rg = 0; rg < row_groups; ++rg) {
        float tmp[64];
        for (int64_t c = 0; c < cols; ++c) {
            for (int i = 0; i < 64; ++i) tmp[i] = data[(rg * 64 + i) * cols + c];
            fwht64_vec(tmp);
            for (int i = 0; i < 64; ++i) data[(rg * 64 + i) * cols + c] = tmp[i];
        }
    }
}

int hy4_encode_sk(const float* w, int64_t n_elems, int code_id, uint8_t* out) {
    int sb_b = sk_sb_bytes(code_id);
    if (sb_b <= 0 || (n_elems % 256) != 0) return -1;
    int64_t n_sb = n_elems / 256;
    #pragma omp parallel for schedule(static)
    for (int64_t sb = 0; sb < n_sb; ++sb) {
        encode_sk_one_sb(w + sb * 256, code_id, out + sb * sb_b);
    }
    return 0;
}

void hy4_encode_q8_row(const float* w, int64_t rows, int64_t cols, uint8_t* out) {
    float* scales = (float*)out;
    int8_t* qs = (int8_t*)(out + rows * 4);
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < rows; ++r) {
        const float* wr = w + r * cols;
        float am = 0.0f;
        for (int64_t c = 0; c < cols; ++c) {
            float a = std::fabs(wr[c]);
            if (a > am) am = a;
        }
        float sc = std::max(am / 127.0f, 1e-12f);
        scales[r] = sc;
        float inv = 1.0f / sc;
        int8_t* qr = qs + r * cols;
        for (int64_t c = 0; c < cols; ++c) {
            int q = (int)std::lrintf(wr[c] * inv);
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            qr[c] = (int8_t)q;
        }
    }
}

// Fused batch converter for MoE experts of one layer:
//   gate_src, up_src, down_src: raw GGUF bytes for `n_experts` contiguous experts (each 1536x1536)
//   out_bodies: preallocated buffer of size n_experts * body_stride (4 KiB aligned)
//   Each expert body: 3072 B fp16 sq_xd_dn (= 1.0f) + gu (3072x1536 -> gu_code_id, with optional H64 on cols) + dn (1536x1536 -> dn_code_id) + zero pad
int hy4_convert_experts_batch(
    int gate_type, const uint8_t* gate_src,
    int up_type,   const uint8_t* up_src,
    int down_type, const uint8_t* down_src,
    int n_experts,
    int gu_code_id,
    int dn_code_id,
    int apply_h64_gu,
    uint8_t* out_bodies,
    uint64_t body_stride,
    uint32_t dn_offset
) {
    constexpr int64_t D = 1536;
    constexpr int64_t N_MAT = D * D;            // 2,359,296 floats per [1536, 1536] matrix
    constexpr int64_t SB_HALF = N_MAT / 256;    // 9,216 superblocks
    const int gu_sb = sk_sb_bytes(gu_code_id);
    const int dn_sb = sk_sb_bytes(dn_code_id);
    const int g_blck = ggml_block_elems(gate_type), g_bsz = ggml_block_bytes(gate_type);
    const int u_blck = ggml_block_elems(up_type),   u_bsz = ggml_block_bytes(up_type);
    const int d_blck = ggml_block_elems(down_type), d_bsz = ggml_block_bytes(down_type);
    if (gu_sb <= 0 || dn_sb <= 0 || g_blck <= 0 || u_blck <= 0 || d_blck <= 0) return -1;

    const size_t gate_exp_bytes = (size_t)(N_MAT / g_blck) * (size_t)g_bsz;
    const size_t up_exp_bytes   = (size_t)(N_MAT / u_blck) * (size_t)u_bsz;
    const size_t down_exp_bytes = (size_t)(N_MAT / d_blck) * (size_t)d_bsz;
    const size_t raw_used = (size_t)dn_offset + (size_t)SB_HALF * (size_t)dn_sb;
    if (raw_used > body_stride) return -2;

    int err = 0;
    #pragma omp parallel reduction(|:err)
    {
        std::vector<float> buf(N_MAT);
        #pragma omp for schedule(dynamic, 1)
        for (int e = 0; e < n_experts; ++e) {
            uint8_t* dst = out_bodies + (size_t)e * (size_t)body_stride;
            // 1. sq_xd_dn: 1536 x fp16(1.0) = 0x3C00
            uint16_t* sdn = (uint16_t*)dst;
            for (int i = 0; i < D; ++i) sdn[i] = 0x3C00u;

            // 2. Gate rows 0..1535 -> dst + 3072
            if (!dequant_slice(gate_type, gate_src + (size_t)e * gate_exp_bytes, buf.data(), N_MAT)) { err = 1; continue; }
            if (apply_h64_gu) {
                for (int64_t r = 0; r < D; ++r) {
                    float* row = buf.data() + r * D;
                    for (int g = 0; g < D / 64; ++g) fwht64_vec(row + g * 64);
                }
            }
            uint8_t* gu_out = dst + 3072;
            for (int64_t sb = 0; sb < SB_HALF; ++sb) {
                encode_sk_one_sb(buf.data() + sb * 256, gu_code_id, gu_out + sb * gu_sb);
            }

            // 3. Up rows 1536..3071 -> dst + 3072 + 9216 * gu_sb
            if (!dequant_slice(up_type, up_src + (size_t)e * up_exp_bytes, buf.data(), N_MAT)) { err = 1; continue; }
            if (apply_h64_gu) {
                for (int64_t r = 0; r < D; ++r) {
                    float* row = buf.data() + r * D;
                    for (int g = 0; g < D / 64; ++g) fwht64_vec(row + g * 64);
                }
            }
            uint8_t* up_out = gu_out + (size_t)SB_HALF * (size_t)gu_sb;
            for (int64_t sb = 0; sb < SB_HALF; ++sb) {
                encode_sk_one_sb(buf.data() + sb * 256, gu_code_id, up_out + sb * gu_sb);
            }

            // 4. Down rows 0..1535 -> dst + dn_offset (NO Hadamard!)
            if (!dequant_slice(down_type, down_src + (size_t)e * down_exp_bytes, buf.data(), N_MAT)) { err = 1; continue; }
            uint8_t* dn_out = dst + dn_offset;
            for (int64_t sb = 0; sb < SB_HALF; ++sb) {
                encode_sk_one_sb(buf.data() + sb * 256, dn_code_id, dn_out + sb * dn_sb);
            }

            // 5. Zero-pad tail to 4 KiB alignment
            if (body_stride > raw_used) {
                std::memset(dst + raw_used, 0, body_stride - raw_used);
            }
        }
    }
    return err ? -3 : 0;
}

// Convert M rows of F8_E4M3 [M, 96] -> 4K-paged Engram Q8 pages (40 rows/4K page, 100B/row: 4B f32 scale + 96B int8, 96B zero pad)
// Input n_rows MUST be a multiple of 40 (except final call where n_pages = (n_rows + 39) / 40).
void hy4_pack_engram_fp8_to_pages(const uint8_t* fp8_src, int64_t n_rows, uint8_t* out_pages) {
    constexpr int64_t RPP = 40;
    const int64_t n_pages = (n_rows + RPP - 1) / RPP;
    #pragma omp parallel for schedule(static)
    for (int64_t p = 0; p < n_pages; ++p) {
        uint8_t* pg = out_pages + p * 4096;
        int64_t r0 = p * RPP;
        int64_t r_end = std::min(r0 + RPP, n_rows);
        int64_t count = r_end - r0;
        for (int64_t k = 0; k < count; ++k) {
            const uint8_t* s = fp8_src + (r0 + k) * 96;
            uint8_t* dst = pg + k * 100;
            float vals[96];
            float am = 0.0f;
            for (int i = 0; i < 96; ++i) {
                float v = g_fp8_lut.v[s[i]];
                vals[i] = v;
                float a = std::fabs(v);
                if (a > am) am = a;
            }
            float sc = std::max(am / 127.0f, 1e-12f);
            std::memcpy(dst, &sc, 4);
            float inv = 1.0f / sc;
            int8_t* q = (int8_t*)(dst + 4);
            for (int i = 0; i < 96; ++i) {
                int qi = (int)std::lrintf(vals[i] * inv);
                if (qi < -127) qi = -127;
                if (qi > 127) qi = 127;
                q[i] = (int8_t)qi;
            }
        }
        // Zero-fill unused rows + trailing 96-byte page padding
        size_t filled = (size_t)count * 100;
        if (filled < 4096) std::memset(pg + filled, 0, 4096 - filled);
    }
}

}  // extern "C"
