#include "fuseir/ops.hpp"
#include <cmath>
#include <stdexcept>
#include <vector>
using namespace std;
namespace fuseir::ops {
namespace {
Strides broadcast_strides(const Shape& in_shape, const Strides& in_strides, const Shape& out_shape) {
    const size_t out_rank = out_shape.size(), in_rank = in_shape.size();
    Strides b_strides(out_rank, 0);
    for (size_t i = 0; i < in_rank; ++i) {
        const size_t in_idx = in_rank - 1 - i, out_idx = out_rank - 1 - i;
        b_strides[out_idx] = (in_shape[in_idx] == out_shape[out_idx]) ? in_strides[in_idx] : 0;
    }
    return b_strides;
}
template <typename BinaryFn>
Tensor binary_op(const Tensor& a, const Tensor& b, BinaryFn fn) {
    const Shape out_shape = broadcast_shapes(a.shape(), b.shape());
    Tensor out(out_shape);
    const int64_t total = out.numel();
    const float* pa = a.data();
    const float* pb = b.data();
    float* po = out.data();
    if (a.shape() == b.shape()) { for (int64_t i = 0; i < total; ++i) po[i] = fn(pa[i], pb[i]); return out; }
    if (b.numel() == 1) { const float bv = pb[0]; for (int64_t i = 0; i < total; ++i) po[i] = fn(pa[i], bv); return out; }
    if (a.numel() == 1) { const float av = pa[0]; for (int64_t i = 0; i < total; ++i) po[i] = fn(av, pb[i]); return out; }
    const Strides sa = broadcast_strides(a.shape(), a.strides(), out_shape);
    const Strides sb = broadcast_strides(b.shape(), b.strides(), out_shape);
    const Strides& so = out.strides();
    const size_t rank = out_shape.size();
    for (int64_t flat = 0; flat < total; ++flat) {
        int64_t rem = flat, idx_a = 0, idx_b = 0;
        for (size_t d = 0; d < rank; ++d) { const int64_t coord = rem / so[d]; rem %= so[d]; idx_a += coord * sa[d]; idx_b += coord * sb[d]; }
        po[flat] = fn(pa[idx_a], pb[idx_b]);
    }
    return out;
}
}
Tensor add(const Tensor& a, const Tensor& b) { return binary_op(a, b, [](float x, float y) { return x + y; }); }
Tensor sub(const Tensor& a, const Tensor& b) { return binary_op(a, b, [](float x, float y) { return x - y; }); }
Tensor mul(const Tensor& a, const Tensor& b) { return binary_op(a, b, [](float x, float y) { return x * y; }); }
Tensor div(const Tensor& a, const Tensor& b) { return binary_op(a, b, [](float x, float y) { return x / y; }); }
Tensor silu(const Tensor& x) {
    Tensor out(x.shape());
    const float* px = x.data();
    float* po = out.data();
    for (int64_t i = 0; i < x.numel(); ++i) { const float v = px[i]; po[i] = v / (1.0f + expf(-v)); }
    return out;
}
Tensor pow(const Tensor& x, float exponent) {
    Tensor out(x.shape());
    const float* px = x.data();
    float* po = out.data();
    const int64_t n = x.numel();
    if (exponent == 2.0f) { for (int64_t i = 0; i < n; ++i) po[i] = px[i] * px[i]; }
    else { for (int64_t i = 0; i < n; ++i) po[i] = powf(px[i], exponent); }
    return out;
}
Tensor rsqrt(const Tensor& x) {
    Tensor out(x.shape());
    const float* px = x.data();
    float* po = out.data();
    for (int64_t i = 0; i < x.numel(); ++i) po[i] = 1.0f / sqrtf(px[i]);
    return out;
}
Tensor mean(const Tensor& x, int64_t axis, bool keep_dims) {
    const int64_t rank = x.ndim();
    if (rank == 0) throw invalid_argument("Cannot compute mean on 0D scalar tensor");
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) throw invalid_argument("Mean axis out of bounds");
    const Shape& in_shape = x.shape();
    Shape out_shape;
    out_shape.reserve(rank);
    for (int64_t d = 0; d < rank; ++d) { if (d == axis) { if (keep_dims) out_shape.push_back(1); } else out_shape.push_back(in_shape[d]); }
    int64_t outer = 1, reduce_dim = in_shape[axis], inner = 1;
    for (int64_t d = 0; d < axis; ++d) outer *= in_shape[d];
    for (int64_t d = axis + 1; d < rank; ++d) inner *= in_shape[d];
    Tensor out(out_shape);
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
    return out;
}
Tensor matmul(const Tensor& a, const Tensor& b) {
    const Shape& sa = a.shape(), sb = b.shape();
    if (sa.size() == 2 && sb.size() == 2) {
        const int64_t M = sa[0], K = sa[1], N = sb[1];
        if (sb[0] != K) throw invalid_argument("MatMul inner dim mismatch: " + shape_to_string(sa) + " @ " + shape_to_string(sb));
        Tensor out({M, N});
        const float* pa = a.data();
        const float* pb = b.data();
        float* po = out.data();
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                float acc = 0.0f;
                for (int64_t k = 0; k < K; ++k) acc += pa[i * K + k] * pb[k * N + j];
                po[i * N + j] = acc;
            }
        }
        return out;
    }
    if (sa.size() == 3 && sb.size() == 2) {
        const int64_t B = sa[0], S = sa[1], K = sa[2], N = sb[1], M = B * S;
        if (sb[0] != K) throw invalid_argument("MatMul inner dim mismatch: " + shape_to_string(sa) + " @ " + shape_to_string(sb));
        Tensor out({B, S, N});
        const float* pa = a.data();
        const float* pb = b.data();
        float* po = out.data();
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                float acc = 0.0f;
                for (int64_t k = 0; k < K; ++k) acc += pa[i * K + k] * pb[k * N + j];
                po[i * N + j] = acc;
            }
        }
        return out;
    }
    if (sa.size() == 3 && sb.size() == 3) {
        const int64_t B = sa[0], M = sa[1], K = sa[2], N = sb[2];
        if (sb[0] != B || sb[1] != K) throw invalid_argument("Batched MatMul mismatch: " + shape_to_string(sa) + " @ " + shape_to_string(sb));
        Tensor out({B, M, N});
        const float* pa = a.data();
        const float* pb = b.data();
        float* po = out.data();
        for (int64_t batch = 0; batch < B; ++batch) {
            const float* a_b = pa + batch * M * K;
            const float* b_b = pb + batch * K * N;
            float* o_b = po + batch * M * N;
            for (int64_t i = 0; i < M; ++i) {
                for (int64_t j = 0; j < N; ++j) {
                    float acc = 0.0f;
                    for (int64_t k = 0; k < K; ++k) acc += a_b[i * K + k] * b_b[k * N + j];
                    o_b[i * N + j] = acc;
                }
            }
        }
        return out;
    }
    throw invalid_argument("Unsupported MatMul ranks: " + shape_to_string(sa) + " @ " + shape_to_string(sb));
}
}