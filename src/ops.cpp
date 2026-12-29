#include "fuseir/ops.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(_OPENMP)
#include <omp.h>
#endif
using namespace std;
namespace fuseir::ops {
namespace {
constexpr int64_t kTileM = 64;
constexpr int64_t kTileN = 64;
constexpr int64_t kTileK = 64;
Strides broadcast_strides(const Shape& in_shape, const Strides& in_strides, const Shape& out_shape) {
    const size_t out_rank = out_shape.size(), in_rank = in_shape.size();
    Strides b_strides(out_rank, 0);
    for (size_t i = 0; i < in_rank; ++i) {
        const size_t in_idx = in_rank - 1 - i, out_idx = out_rank - 1 - i;
        b_strides[out_idx] = (in_shape[in_idx] == out_shape[out_idx]) ? in_strides[in_idx] : 0;
    }
    return b_strides;
}
inline float eval_sub_op(const FusedSubOp& sub, const float* reg) {
    switch (sub.op) {
        case OpType::Add: return reg[sub.inputs[0]] + reg[sub.inputs[1]];
        case OpType::Sub: return reg[sub.inputs[0]] - reg[sub.inputs[1]];
        case OpType::Mul: return reg[sub.inputs[0]] * reg[sub.inputs[1]];
        case OpType::Div: return reg[sub.inputs[0]] / reg[sub.inputs[1]];
        case OpType::SiLU: { float v = reg[sub.inputs[0]]; return v / (1.0f + expf(-v)); }
        case OpType::Pow: { float v = reg[sub.inputs[0]]; return sub.exponent == 2.0f ? v * v : powf(v, sub.exponent); }
        case OpType::Rsqrt: return 1.0f / sqrtf(reg[sub.inputs[0]]);
        default: throw logic_error("Unsupported sub-op in fused kernel: " + op_type_to_string(sub.op));
    }
}
inline int64_t flat_to_broadcast_index(int64_t flat, const Strides& out_strides, const Strides& b_strides) {
    int64_t rem = flat, idx = 0;
    for (size_t d = 0; d < out_strides.size(); ++d) { int64_t coord = rem / out_strides[d]; rem %= out_strides[d]; idx += coord * b_strides[d]; }
    return idx;
}
#if defined(__AVX2__)
inline __m256 avx2_exp_ps(__m256 x) {
    const __m256 hi = _mm256_set1_ps(88.3762626647949f);
    const __m256 lo = _mm256_set1_ps(-88.3762626647949f);
    x = _mm256_max_ps(_mm256_min_ps(x, hi), lo);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    __m256 r = _mm256_fnmadd_ps(kf, ln2_hi, x);
    r = _mm256_fnmadd_ps(kf, ln2_lo, r);
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(0.0013888889f), r, _mm256_set1_ps(0.0083333338f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.0416666679f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.1666666716f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, one);
    p = _mm256_fmadd_ps(p, r, one);
    __m256i ki = _mm256_cvtps_epi32(kf);
    __m256 pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23));
    return _mm256_mul_ps(p, pow2k);
}
inline __m256 avx2_silu_ps(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
    return _mm256_div_ps(x, _mm256_add_ps(one, avx2_exp_ps(neg_x)));
}
inline float avx2_hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}
inline float avx2_hmax_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}
inline bool can_vectorize_sub_ops(const vector<FusedSubOp>& ops) {
    for (const auto& s : ops) if (s.op == OpType::Pow && s.exponent != 2.0f) return false;
    return true;
}
inline __m256 eval_sub_op_avx2(const FusedSubOp& sub, const __m256* reg) {
    switch (sub.op) {
        case OpType::Add: return _mm256_add_ps(reg[sub.inputs[0]], reg[sub.inputs[1]]);
        case OpType::Sub: return _mm256_sub_ps(reg[sub.inputs[0]], reg[sub.inputs[1]]);
        case OpType::Mul: return _mm256_mul_ps(reg[sub.inputs[0]], reg[sub.inputs[1]]);
        case OpType::Div: return _mm256_div_ps(reg[sub.inputs[0]], reg[sub.inputs[1]]);
        case OpType::SiLU: return avx2_silu_ps(reg[sub.inputs[0]]);
        case OpType::Pow: return _mm256_mul_ps(reg[sub.inputs[0]], reg[sub.inputs[0]]);
        case OpType::Rsqrt: return _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_sqrt_ps(reg[sub.inputs[0]]));
        default: throw logic_error("Unsupported AVX2 sub-op");
    }
}
void pack_b_panel(const float* B, int64_t ldb, int64_t kb, int64_t nb, float* packed) {
    int64_t j = 0;
    for (; j + 16 <= nb; j += 16) {
        for (int64_t k = 0; k < kb; ++k) { memcpy(packed, B + k * ldb + j, 16 * sizeof(float)); packed += 16; }
    }
    for (; j + 8 <= nb; j += 8) {
        for (int64_t k = 0; k < kb; ++k) { memcpy(packed, B + k * ldb + j, 8 * sizeof(float)); packed += 8; }
    }
    if (j < nb) {
        const int64_t rem = nb - j;
        for (int64_t k = 0; k < kb; ++k) { memcpy(packed, B + k * ldb + j, static_cast<size_t>(rem) * sizeof(float)); packed += rem; }
    }
}
void gemm_tile_avx2(const float* A, int64_t lda, const float* packed_B, float* C, int64_t ldc, int64_t mb, int64_t nb, int64_t kb, bool first_k) {
    const float* bp_col = packed_B;
    int64_t j = 0;
    for (; j + 16 <= nb; j += 16) {
        int64_t i = 0;
        for (; i + 4 <= mb; i += 4) {
            __m256 c00, c01, c10, c11, c20, c21, c30, c31;
            if (first_k) {
                c00 = _mm256_setzero_ps(); c01 = _mm256_setzero_ps();
                c10 = _mm256_setzero_ps(); c11 = _mm256_setzero_ps();
                c20 = _mm256_setzero_ps(); c21 = _mm256_setzero_ps();
                c30 = _mm256_setzero_ps(); c31 = _mm256_setzero_ps();
            } else {
                c00 = _mm256_loadu_ps(C + (i + 0) * ldc + j); c01 = _mm256_loadu_ps(C + (i + 0) * ldc + j + 8);
                c10 = _mm256_loadu_ps(C + (i + 1) * ldc + j); c11 = _mm256_loadu_ps(C + (i + 1) * ldc + j + 8);
                c20 = _mm256_loadu_ps(C + (i + 2) * ldc + j); c21 = _mm256_loadu_ps(C + (i + 2) * ldc + j + 8);
                c30 = _mm256_loadu_ps(C + (i + 3) * ldc + j); c31 = _mm256_loadu_ps(C + (i + 3) * ldc + j + 8);
            }
            const float* bp = bp_col;
            const float* a0 = A + (i + 0) * lda;
            const float* a1 = A + (i + 1) * lda;
            const float* a2 = A + (i + 2) * lda;
            const float* a3 = A + (i + 3) * lda;
            for (int64_t k = 0; k < kb; ++k) {
                __m256 b0 = _mm256_load_ps(bp);
                __m256 b1 = _mm256_load_ps(bp + 8);
                __m256 va0 = _mm256_set1_ps(a0[k]); c00 = _mm256_fmadd_ps(va0, b0, c00); c01 = _mm256_fmadd_ps(va0, b1, c01);
                __m256 va1 = _mm256_set1_ps(a1[k]); c10 = _mm256_fmadd_ps(va1, b0, c10); c11 = _mm256_fmadd_ps(va1, b1, c11);
                __m256 va2 = _mm256_set1_ps(a2[k]); c20 = _mm256_fmadd_ps(va2, b0, c20); c21 = _mm256_fmadd_ps(va2, b1, c21);
                __m256 va3 = _mm256_set1_ps(a3[k]); c30 = _mm256_fmadd_ps(va3, b0, c30); c31 = _mm256_fmadd_ps(va3, b1, c31);
                bp += 16;
            }
            _mm256_storeu_ps(C + (i + 0) * ldc + j, c00); _mm256_storeu_ps(C + (i + 0) * ldc + j + 8, c01);
            _mm256_storeu_ps(C + (i + 1) * ldc + j, c10); _mm256_storeu_ps(C + (i + 1) * ldc + j + 8, c11);
            _mm256_storeu_ps(C + (i + 2) * ldc + j, c20); _mm256_storeu_ps(C + (i + 2) * ldc + j + 8, c21);
            _mm256_storeu_ps(C + (i + 3) * ldc + j, c30); _mm256_storeu_ps(C + (i + 3) * ldc + j + 8, c31);
        }
        for (; i < mb; ++i) {
            __m256 c0 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(C + i * ldc + j);
            __m256 c1 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(C + i * ldc + j + 8);
            const float* bp = bp_col;
            const float* ai = A + i * lda;
            for (int64_t k = 0; k < kb; ++k) {
                __m256 va = _mm256_set1_ps(ai[k]);
                c0 = _mm256_fmadd_ps(va, _mm256_load_ps(bp), c0);
                c1 = _mm256_fmadd_ps(va, _mm256_load_ps(bp + 8), c1);
                bp += 16;
            }
            _mm256_storeu_ps(C + i * ldc + j, c0);
            _mm256_storeu_ps(C + i * ldc + j + 8, c1);
        }
        bp_col += kb * 16;
    }
    for (; j + 8 <= nb; j += 8) {
        for (int64_t i = 0; i < mb; ++i) {
            __m256 c0 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(C + i * ldc + j);
            const float* bp = bp_col;
            const float* ai = A + i * lda;
            for (int64_t k = 0; k < kb; ++k) { c0 = _mm256_fmadd_ps(_mm256_set1_ps(ai[k]), _mm256_loadu_ps(bp), c0); bp += 8; }
            _mm256_storeu_ps(C + i * ldc + j, c0);
        }
        bp_col += kb * 8;
    }
    if (j < nb) {
        const int64_t rem = nb - j;
        for (int64_t i = 0; i < mb; ++i) {
            if (first_k) for (int64_t jj = 0; jj < rem; ++jj) C[i * ldc + j + jj] = 0.0f;
            const float* bp = bp_col;
            const float* ai = A + i * lda;
            for (int64_t k = 0; k < kb; ++k) {
                const float av = ai[k];
                for (int64_t jj = 0; jj < rem; ++jj) C[i * ldc + j + jj] += av * bp[jj];
                bp += rem;
            }
        }
    }
}
#endif
void gemm_2d_blocked(const float* A, const float* B, float* C, int64_t M, int64_t K, int64_t N) {
#if defined(__AVX2__)
    const int64_t n_tiles = (N + kTileN - 1) / kTileN;
    #pragma omp parallel for schedule(static) if(n_tiles >= 2 && M * K * N >= 262144)
    for (int64_t jt = 0; jt < n_tiles; ++jt) {
        alignas(64) float pack_b[kTileK * kTileN];
        const int64_t jc = jt * kTileN;
        const int64_t nb = min(kTileN, N - jc);
        for (int64_t pc = 0; pc < K; pc += kTileK) {
            const int64_t kb = min(kTileK, K - pc);
            pack_b_panel(B + pc * N + jc, N, kb, nb, pack_b);
            for (int64_t ic = 0; ic < M; ic += kTileM) {
                const int64_t mb = min(kTileM, M - ic);
                gemm_tile_avx2(A + ic * K + pc, K, pack_b, C + ic * N + jc, N, mb, nb, kb, pc == 0);
            }
        }
    }
#else
    memset(C, 0, static_cast<size_t>(M * N) * sizeof(float));
    #pragma omp parallel for schedule(static) if(M * K * N >= 262144)
    for (int64_t ic = 0; ic < M; ic += kTileM) {
        const int64_t i_end = min(M, ic + kTileM);
        for (int64_t pc = 0; pc < K; pc += kTileK) {
            const int64_t k_end = min(K, pc + kTileK);
            for (int64_t jc = 0; jc < N; jc += kTileN) {
                const int64_t j_end = min(N, jc + kTileN);
                for (int64_t i = ic; i < i_end; ++i) {
                    for (int64_t k = pc; k < k_end; ++k) {
                        const float av = A[i * K + k];
                        for (int64_t j = jc; j < j_end; ++j) C[i * N + j] += av * B[k * N + j];
                    }
                }
            }
        }
    }
#endif
}
void softmax_last_dim_scaled_inplace(const float* src, float* dst, int64_t rows, int64_t D, float scale) {
    #pragma omp parallel for schedule(static) if(rows >= 32 && rows * D >= 8192)
    for (int64_t r = 0; r < rows; ++r) {
        const float* in_r = src + r * D;
        float* out_r = dst + r * D;
        float max_val = -numeric_limits<float>::infinity();
        int64_t c = 0;
#if defined(__AVX2__)
        if (D >= 8) {
            const __m256 vscale = _mm256_set1_ps(scale);
            __m256 vmax = _mm256_set1_ps(-numeric_limits<float>::infinity());
            for (; c + 8 <= D; c += 8) vmax = _mm256_max_ps(vmax, _mm256_mul_ps(_mm256_loadu_ps(in_r + c), vscale));
            max_val = avx2_hmax_ps(vmax);
        }
#endif
        for (; c < D; ++c) max_val = max(max_val, in_r[c] * scale);
        double sum = 0.0;
        c = 0;
#if defined(__AVX2__)
        if (D >= 8) {
            const __m256 vscale = _mm256_set1_ps(scale);
            const __m256 vmax = _mm256_set1_ps(max_val);
            __m256 vsum = _mm256_setzero_ps();
            for (; c + 8 <= D; c += 8) {
                __m256 ve = avx2_exp_ps(_mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(in_r + c), vscale), vmax));
                _mm256_storeu_ps(out_r + c, ve);
                vsum = _mm256_add_ps(vsum, ve);
            }
            sum = static_cast<double>(avx2_hsum_ps(vsum));
        }
#endif
        for (; c < D; ++c) { float e = expf(in_r[c] * scale - max_val); out_r[c] = e; sum += static_cast<double>(e); }
        const float inv_sum = static_cast<float>(1.0 / sum);
        c = 0;
#if defined(__AVX2__)
        const __m256 vinv = _mm256_set1_ps(inv_sum);
        for (; c + 8 <= D; c += 8) _mm256_storeu_ps(out_r + c, _mm256_mul_ps(_mm256_loadu_ps(out_r + c), vinv));
#endif
        for (; c < D; ++c) out_r[c] *= inv_sum;
    }
}
template <typename BinaryFn>
void binary_op_into(const Tensor& a, const Tensor& b, Tensor& out, BinaryFn fn) {
    const Shape& out_shape = out.shape();
    const int64_t total = out.numel();
    const float* pa = a.data();
    const float* pb = b.data();
    float* po = out.data();
    if (a.shape() == b.shape()) { for (int64_t i = 0; i < total; ++i) po[i] = fn(pa[i], pb[i]); return; }
    if (b.numel() == 1) { const float bv = pb[0]; for (int64_t i = 0; i < total; ++i) po[i] = fn(pa[i], bv); return; }
    if (a.numel() == 1) { const float av = pa[0]; for (int64_t i = 0; i < total; ++i) po[i] = fn(av, pb[i]); return; }
    const Strides sa = broadcast_strides(a.shape(), a.strides(), out_shape);
    const Strides sb = broadcast_strides(b.shape(), b.strides(), out_shape);
    const Strides& so = out.strides();
    const size_t rank = out_shape.size();
    for (int64_t flat = 0; flat < total; ++flat) {
        int64_t rem = flat, idx_a = 0, idx_b = 0;
        for (size_t d = 0; d < rank; ++d) { const int64_t coord = rem / so[d]; rem %= so[d]; idx_a += coord * sa[d]; idx_b += coord * sb[d]; }
        po[flat] = fn(pa[idx_a], pb[idx_b]);
    }
}
}
void add_into(const Tensor& a, const Tensor& b, Tensor& out) { binary_op_into(a, b, out, [](float x, float y) { return x + y; }); }
void sub_into(const Tensor& a, const Tensor& b, Tensor& out) { binary_op_into(a, b, out, [](float x, float y) { return x - y; }); }
void mul_into(const Tensor& a, const Tensor& b, Tensor& out) { binary_op_into(a, b, out, [](float x, float y) { return x * y; }); }
void div_into(const Tensor& a, const Tensor& b, Tensor& out) { binary_op_into(a, b, out, [](float x, float y) { return x / y; }); }
void silu_into(const Tensor& x, Tensor& out) {
    const float* px = x.data();
    float* po = out.data();
    const int64_t n = x.numel();
    int64_t i = 0;
#if defined(__AVX2__)
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(po + i, avx2_silu_ps(_mm256_loadu_ps(px + i)));
#endif
    for (; i < n; ++i) { const float v = px[i]; po[i] = v / (1.0f + expf(-v)); }
}
void pow_into(const Tensor& x, float exponent, Tensor& out) {
    const float* px = x.data();
    float* po = out.data();
    const int64_t n = x.numel();
    if (exponent == 2.0f) {
        int64_t i = 0;
#if defined(__AVX2__)
        for (; i + 8 <= n; i += 8) { __m256 v = _mm256_loadu_ps(px + i); _mm256_storeu_ps(po + i, _mm256_mul_ps(v, v)); }
#endif
        for (; i < n; ++i) po[i] = px[i] * px[i];
    } else {
        for (int64_t i = 0; i < n; ++i) po[i] = powf(px[i], exponent);
    }
}
void rsqrt_into(const Tensor& x, Tensor& out) {
    const float* px = x.data();
    float* po = out.data();
    const int64_t n = x.numel();
    int64_t i = 0;
#if defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(po + i, _mm256_div_ps(one, _mm256_sqrt_ps(_mm256_loadu_ps(px + i))));
#endif
    for (; i < n; ++i) po[i] = 1.0f / sqrtf(px[i]);
}
void mean_into(const Tensor& x, int64_t axis, bool keep_dims, Tensor& out) {
    (void)keep_dims;
    const int64_t rank = x.ndim();
    if (rank == 0) throw invalid_argument("Cannot compute mean on 0D scalar tensor");
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) throw invalid_argument("Mean axis out of bounds");
    const Shape& in_shape = x.shape();
    int64_t outer = 1, reduce_dim = in_shape[axis], inner = 1;
    for (int64_t d = 0; d < axis; ++d) outer *= in_shape[d];
    for (int64_t d = axis + 1; d < rank; ++d) inner *= in_shape[d];
    const float* px = x.data();
    float* po = out.data();
    const double inv_n = 1.0 / static_cast<double>(reduce_dim);
    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t in = 0; in < inner; ++in) {
            double acc = 0.0;
            const int64_t base = o * reduce_dim * inner + in;
            for (int64_t r = 0; r < reduce_dim; ++r) acc += static_cast<double>(px[base + r * inner]);
            po[o * inner + in] = static_cast<float>(acc * inv_n);
        }
    }
}
void softmax_into(const Tensor& x, int64_t axis, Tensor& out) {
    const int64_t rank = x.ndim();
    if (rank == 0) throw invalid_argument("softmax cannot operate on 0D scalar");
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) throw invalid_argument("softmax axis out of bounds");
    if (axis == rank - 1) {
        const int64_t D = x.shape().back();
        softmax_last_dim_scaled_inplace(x.data(), out.data(), x.numel() / D, D, 1.0f);
        return;
    }
    const Shape& s = x.shape();
    int64_t outer = 1, reduce_dim = s[axis], inner = 1;
    for (int64_t d = 0; d < axis; ++d) outer *= s[d];
    for (int64_t d = axis + 1; d < rank; ++d) inner *= s[d];
    const float* px = x.data();
    float* po = out.data();
    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t in = 0; in < inner; ++in) {
            const int64_t base = o * reduce_dim * inner + in;
            float mx = -numeric_limits<float>::infinity();
            for (int64_t r = 0; r < reduce_dim; ++r) mx = max(mx, px[base + r * inner]);
            double sum = 0.0;
            for (int64_t r = 0; r < reduce_dim; ++r) { float e = expf(px[base + r * inner] - mx); po[base + r * inner] = e; sum += static_cast<double>(e); }
            float inv = static_cast<float>(1.0 / sum);
            for (int64_t r = 0; r < reduce_dim; ++r) po[base + r * inner] *= inv;
        }
    }
}
void matmul_into(const Tensor& a, const Tensor& b, Tensor& out) {
    const Shape& sa = a.shape(), sb = b.shape();
    if ((sa.size() == 2 && sb.size() == 2) || (sa.size() == 3 && sb.size() == 2)) {
        const int64_t K = sb[0], N = sb[1], M = out.numel() / N;
        if (sa.back() != K) throw invalid_argument("MatMul inner dim mismatch");
        gemm_2d_blocked(a.data(), b.data(), out.data(), M, K, N);
        return;
    }
    if (sa.size() == 3 && sb.size() == 3) {
        const int64_t B = sa[0], M = sa[1], K = sa[2], N = sb[2];
        if (sb[0] != B || sb[1] != K) throw invalid_argument("Batched MatMul mismatch");
        for (int64_t batch = 0; batch < B; ++batch) gemm_2d_blocked(a.data() + batch * M * K, b.data() + batch * K * N, out.data() + batch * M * N, M, K, N);
        return;
    }
    throw invalid_argument("Unsupported MatMul ranks: " + shape_to_string(sa) + " @ " + shape_to_string(sb));
}
void fused_rmsnorm_into(const Tensor& x, const Tensor& w_norm, float eps, Tensor& out) {
    if (x.ndim() == 0 || w_norm.ndim() != 1 || x.shape().back() != w_norm.shape()[0]) throw invalid_argument("fused_rmsnorm shape mismatch");
    const int64_t H = x.shape().back(), rows = x.numel() / H;
    const float* px = x.data();
    const float* pw = w_norm.data();
    float* po = out.data();
    const double inv_h = 1.0 / static_cast<double>(H);
    #pragma omp parallel for schedule(static) if(rows >= 32 && rows * H >= 16384)
    for (int64_t r = 0; r < rows; ++r) {
        const float* xr = px + r * H;
        float* orow = po + r * H;
        double sum_sq = 0.0;
        int64_t c = 0;
#if defined(__AVX2__)
        __m256 vsum = _mm256_setzero_ps();
        for (; c + 8 <= H; c += 8) { __m256 vx = _mm256_loadu_ps(xr + c); vsum = _mm256_fmadd_ps(vx, vx, vsum); }
        sum_sq = static_cast<double>(avx2_hsum_ps(vsum));
#endif
        for (; c < H; ++c) { double v = static_cast<double>(xr[c]); sum_sq += v * v; }
        const float inv_rms = 1.0f / sqrtf(static_cast<float>(sum_sq * inv_h) + eps);
        int64_t j = 0;
#if defined(__AVX2__)
        const __m256 vinv = _mm256_set1_ps(inv_rms);
        for (; j + 8 <= H; j += 8) {
            __m256 vx = _mm256_loadu_ps(xr + j);
            __m256 vw = _mm256_loadu_ps(pw + j);
            _mm256_storeu_ps(orow + j, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
        }
#endif
        for (; j < H; ++j) orow[j] = xr[j] * inv_rms * pw[j];
    }
}
void fused_elementwise_into(const vector<Tensor>& inputs, const vector<FusedSubOp>& fused_ops, Tensor& out) {
    const Shape& out_shape = out.shape();
    const int64_t total = out.numel();
    const size_t n_in = inputs.size(), n_ops = fused_ops.size(), n_reg = n_in + n_ops;
    const float* ptrs[32];
    uint8_t mode[32];
    vector<const float*> dyn_ptrs;
    vector<uint8_t> dyn_mode;
    const float** p_arr = (n_in <= 32) ? ptrs : (dyn_ptrs.resize(n_in), dyn_ptrs.data());
    uint8_t* m_arr = (n_in <= 32) ? mode : (dyn_mode.resize(n_in), dyn_mode.data());
    vector<Strides> b_strides;
    bool fast_all = true;
    for (size_t i = 0; i < n_in; ++i) {
        p_arr[i] = inputs[i].data();
        if (inputs[i].shape() == out_shape) m_arr[i] = 0;
        else if (inputs[i].numel() == 1) m_arr[i] = 1;
        else { m_arr[i] = 2; fast_all = false; if (b_strides.empty()) b_strides.resize(n_in); b_strides[i] = broadcast_strides(inputs[i].shape(), inputs[i].strides(), out_shape); }
    }
    float* po = out.data();
    if (fast_all) {
#if defined(__AVX2__)
        if (n_reg <= 32 && can_vectorize_sub_ops(fused_ops)) {
            const int64_t vec_end = (total / 8) * 8;
            #pragma omp parallel for schedule(static) if(total >= 32768)
            for (int64_t flat = 0; flat < vec_end; flat += 8) {
                alignas(32) __m256 vreg[32];
                for (size_t i = 0; i < n_in; ++i) vreg[i] = (m_arr[i] == 0) ? _mm256_loadu_ps(p_arr[i] + flat) : _mm256_set1_ps(p_arr[i][0]);
                for (size_t op_i = 0; op_i < n_ops; ++op_i) vreg[n_in + op_i] = eval_sub_op_avx2(fused_ops[op_i], vreg);
                _mm256_storeu_ps(po + flat, vreg[n_reg - 1]);
            }
            float reg[32];
            for (int64_t flat = vec_end; flat < total; ++flat) {
                for (size_t i = 0; i < n_in; ++i) reg[i] = (m_arr[i] == 0) ? p_arr[i][flat] : p_arr[i][0];
                for (size_t op_i = 0; op_i < n_ops; ++op_i) reg[n_in + op_i] = eval_sub_op(fused_ops[op_i], reg);
                po[flat] = reg[n_reg - 1];
            }
            return;
        }
#endif
        float sreg_buf[64];
        vector<float> dyn_reg;
        float* reg = (n_reg <= 64) ? sreg_buf : (dyn_reg.resize(n_reg), dyn_reg.data());
        for (int64_t flat = 0; flat < total; ++flat) {
            for (size_t i = 0; i < n_in; ++i) reg[i] = (m_arr[i] == 0) ? p_arr[i][flat] : p_arr[i][0];
            for (size_t op_i = 0; op_i < n_ops; ++op_i) reg[n_in + op_i] = eval_sub_op(fused_ops[op_i], reg);
            po[flat] = reg[n_reg - 1];
        }
        return;
    }
    float sreg_buf[64];
    vector<float> dyn_reg;
    float* reg = (n_reg <= 64) ? sreg_buf : (dyn_reg.resize(n_reg), dyn_reg.data());
    const Strides& so = out.strides();
    for (int64_t flat = 0; flat < total; ++flat) {
        for (size_t i = 0; i < n_in; ++i) {
            if (m_arr[i] == 0) reg[i] = p_arr[i][flat];
            else if (m_arr[i] == 1) reg[i] = p_arr[i][0];
            else reg[i] = p_arr[i][flat_to_broadcast_index(flat, so, b_strides[i])];
        }
        for (size_t op_i = 0; op_i < n_ops; ++op_i) reg[n_in + op_i] = eval_sub_op(fused_ops[op_i], reg);
        po[flat] = reg[n_reg - 1];
    }
}
void fused_matmul_epilogue_into(const Tensor& a, const Tensor& b, const vector<Tensor>& extras, const vector<FusedSubOp>& fused_ops, Tensor& out) {
    matmul_into(a, b, out);
    const Shape& out_shape = out.shape();
    const int64_t total = out.numel(), N = out_shape.back();
    const size_t n_ext = extras.size(), n_in = 1 + n_ext, n_ops = fused_ops.size(), n_reg = n_in + n_ops;
    const float* e_ptrs[32];
    uint8_t e_mode[32];
    vector<const float*> dyn_ptrs;
    vector<uint8_t> dyn_mode;
    const float** ep = (n_ext <= 32) ? e_ptrs : (dyn_ptrs.resize(n_ext), dyn_ptrs.data());
    uint8_t* em = (n_ext <= 32) ? e_mode : (dyn_mode.resize(n_ext), dyn_mode.data());
    vector<Strides> e_strides;
    bool simd_fast = true;
    for (size_t i = 0; i < n_ext; ++i) {
        ep[i] = extras[i].data();
        if (extras[i].shape() == out_shape) em[i] = 0;
        else if (extras[i].numel() == 1) em[i] = 1;
        else if (extras[i].ndim() == 1 && extras[i].shape()[0] == N) em[i] = 2;
        else { em[i] = 3; simd_fast = false; if (e_strides.empty()) e_strides.resize(n_ext); e_strides[i] = broadcast_strides(extras[i].shape(), extras[i].strides(), out_shape); }
    }
    float* po = out.data();
    const int64_t rows = total / N;
    if (simd_fast) {
#if defined(__AVX2__)
        if (n_reg <= 32 && can_vectorize_sub_ops(fused_ops)) {
            #pragma omp parallel for schedule(static) if(rows >= 16 && total >= 32768)
            for (int64_t r = 0; r < rows; ++r) {
                alignas(32) __m256 vreg[32];
                float reg[32];
                const int64_t row_off = r * N;
                int64_t j = 0;
                for (; j + 8 <= N; j += 8) {
                    const int64_t flat = row_off + j;
                    vreg[0] = _mm256_loadu_ps(po + flat);
                    for (size_t i = 0; i < n_ext; ++i) {
                        if (em[i] == 0) vreg[1 + i] = _mm256_loadu_ps(ep[i] + flat);
                        else if (em[i] == 1) vreg[1 + i] = _mm256_set1_ps(ep[i][0]);
                        else vreg[1 + i] = _mm256_loadu_ps(ep[i] + j);
                    }
                    for (size_t op_i = 0; op_i < n_ops; ++op_i) vreg[n_in + op_i] = eval_sub_op_avx2(fused_ops[op_i], vreg);
                    _mm256_storeu_ps(po + flat, vreg[n_reg - 1]);
                }
                for (; j < N; ++j) {
                    const int64_t flat = row_off + j;
                    reg[0] = po[flat];
                    for (size_t i = 0; i < n_ext; ++i) reg[1 + i] = (em[i] == 0) ? ep[i][flat] : (em[i] == 1 ? ep[i][0] : ep[i][j]);
                    for (size_t op_i = 0; op_i < n_ops; ++op_i) reg[n_in + op_i] = eval_sub_op(fused_ops[op_i], reg);
                    po[flat] = reg[n_reg - 1];
                }
            }
            return;
        }
#endif
        float sreg_buf[64];
        vector<float> dyn_reg;
        float* reg = (n_reg <= 64) ? sreg_buf : (dyn_reg.resize(n_reg), dyn_reg.data());
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t row_off = r * N;
            for (int64_t j = 0; j < N; ++j) {
                const int64_t flat = row_off + j;
                reg[0] = po[flat];
                for (size_t i = 0; i < n_ext; ++i) reg[1 + i] = (em[i] == 0) ? ep[i][flat] : (em[i] == 1 ? ep[i][0] : ep[i][j]);
                for (size_t op_i = 0; op_i < n_ops; ++op_i) reg[n_in + op_i] = eval_sub_op(fused_ops[op_i], reg);
                po[flat] = reg[n_reg - 1];
            }
        }
        return;
    }
    float sreg_buf[64];
    vector<float> dyn_reg;
    float* reg = (n_reg <= 64) ? sreg_buf : (dyn_reg.resize(n_reg), dyn_reg.data());
    const Strides& so = out.strides();
    for (int64_t flat = 0; flat < total; ++flat) {
        reg[0] = po[flat];
        for (size_t i = 0; i < n_ext; ++i) {
            if (em[i] == 0) reg[1 + i] = ep[i][flat];
            else if (em[i] == 1) reg[1 + i] = ep[i][0];
            else if (em[i] == 2) reg[1 + i] = ep[i][flat % N];
            else reg[1 + i] = ep[i][flat_to_broadcast_index(flat, so, e_strides[i])];
        }
        for (size_t op_i = 0; op_i < n_ops; ++op_i) reg[n_in + op_i] = eval_sub_op(fused_ops[op_i], reg);
        po[flat] = reg[n_reg - 1];
    }
}
void fused_attention_score_into(const Tensor& q, const Tensor& kt, float scale, Tensor& out) {
    matmul_into(q, kt, out);
    const int64_t D = out.shape().back();
    softmax_last_dim_scaled_inplace(out.data(), out.data(), out.numel() / D, D, scale);
}
Tensor add(const Tensor& a, const Tensor& b) { Tensor out(broadcast_shapes(a.shape(), b.shape())); add_into(a, b, out); return out; }
Tensor sub(const Tensor& a, const Tensor& b) { Tensor out(broadcast_shapes(a.shape(), b.shape())); sub_into(a, b, out); return out; }
Tensor mul(const Tensor& a, const Tensor& b) { Tensor out(broadcast_shapes(a.shape(), b.shape())); mul_into(a, b, out); return out; }
Tensor div(const Tensor& a, const Tensor& b) { Tensor out(broadcast_shapes(a.shape(), b.shape())); div_into(a, b, out); return out; }
Tensor silu(const Tensor& x) { Tensor out(x.shape()); silu_into(x, out); return out; }
Tensor pow(const Tensor& x, float exponent) { Tensor out(x.shape()); pow_into(x, exponent, out); return out; }
Tensor rsqrt(const Tensor& x) { Tensor out(x.shape()); rsqrt_into(x, out); return out; }
Tensor mean(const Tensor& x, int64_t axis, bool keep_dims) {
    OpAttrs attrs; attrs.axis = axis; attrs.keep_dims = keep_dims;
    Tensor out(infer_op_output_shape(OpType::Mean, {x.shape()}, attrs));
    mean_into(x, axis, keep_dims, out);
    return out;
}
Tensor softmax(const Tensor& x, int64_t axis) { Tensor out(x.shape()); softmax_into(x, axis, out); return out; }
Tensor matmul(const Tensor& a, const Tensor& b) {
    Tensor out(infer_op_output_shape(OpType::MatMul, {a.shape(), b.shape()}, {}));
    matmul_into(a, b, out);
    return out;
}
Tensor fused_rmsnorm(const Tensor& x, const Tensor& w_norm, float eps) { Tensor out(x.shape()); fused_rmsnorm_into(x, w_norm, eps, out); return out; }
Tensor fused_elementwise(const vector<Tensor>& inputs, const vector<FusedSubOp>& fused_ops, const Shape& out_shape) {
    Tensor out(out_shape);
    fused_elementwise_into(inputs, fused_ops, out);
    return out;
}
Tensor fused_matmul_epilogue(const Tensor& a, const Tensor& b, const vector<Tensor>& extras, const vector<FusedSubOp>& fused_ops) {
    Tensor out(infer_op_output_shape(OpType::MatMul, {a.shape(), b.shape()}, {}));
    fused_matmul_epilogue_into(a, b, extras, fused_ops, out);
    return out;
}
Tensor fused_attention_score(const Tensor& q, const Tensor& kt, float scale) {
    Tensor out(infer_op_output_shape(OpType::FusedAttentionScore, {q.shape(), kt.shape()}, {}));
    fused_attention_score_into(q, kt, scale, out);
    return out;
}
}