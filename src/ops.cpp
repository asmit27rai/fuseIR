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
Tensor fused_rmsnorm(const Tensor& x, const Tensor& w_norm, float eps) {
    if (x.ndim() == 0 || w_norm.ndim() != 1 || x.shape().back() != w_norm.shape()[0]) throw invalid_argument("fused_rmsnorm shape mismatch");
    const int64_t H = x.shape().back();
    const int64_t rows = x.numel() / H;
    Tensor out(x.shape());
    const float* px = x.data();
    const float* pw = w_norm.data();
    float* po = out.data();
    const double inv_h = 1.0 / static_cast<double>(H);
    for (int64_t r = 0; r < rows; ++r) {
        const float* xr = px + r * H;
        float* orow = po + r * H;
        double sum_sq = 0.0;
        for (int64_t c = 0; c < H; ++c) { double v = static_cast<double>(xr[c]); sum_sq += v * v; }
        const float inv_rms = 1.0f / sqrtf(static_cast<float>(sum_sq * inv_h) + eps);
        for (int64_t c = 0; c < H; ++c) orow[c] = xr[c] * inv_rms * pw[c];
    }
    return out;
}
Tensor fused_elementwise(const vector<Tensor>& inputs, const vector<FusedSubOp>& fused_ops, const Shape& out_shape) {
    Tensor out(out_shape);
    const int64_t total = out.numel();
    const size_t n_in = inputs.size(), n_ops = fused_ops.size();
    vector<float> reg(n_in + n_ops, 0.0f);
    vector<const float*> ptrs(n_in);
    vector<uint8_t> mode(n_in, 0);
    vector<Strides> b_strides(n_in);
    bool fast_all = true;
    for (size_t i = 0; i < n_in; ++i) {
        ptrs[i] = inputs[i].data();
        if (inputs[i].shape() == out_shape) mode[i] = 0;
        else if (inputs[i].numel() == 1) mode[i] = 1;
        else { mode[i] = 2; fast_all = false; b_strides[i] = broadcast_strides(inputs[i].shape(), inputs[i].strides(), out_shape); }
    }
    float* po = out.data();
    if (fast_all) {
        for (int64_t flat = 0; flat < total; ++flat) {
            for (size_t i = 0; i < n_in; ++i) reg[i] = (mode[i] == 0) ? ptrs[i][flat] : ptrs[i][0];
            for (size_t op_i = 0; op_i < n_ops; ++op_i) reg[n_in + op_i] = eval_sub_op(fused_ops[op_i], reg.data());
            po[flat] = reg[n_in + n_ops - 1];
        }
        return out;
    }
    const Strides& so = out.strides();
    for (int64_t flat = 0; flat < total; ++flat) {
        for (size_t i = 0; i < n_in; ++i) {
            if (mode[i] == 0) reg[i] = ptrs[i][flat];
            else if (mode[i] == 1) reg[i] = ptrs[i][0];
            else reg[i] = ptrs[i][flat_to_broadcast_index(flat, so, b_strides[i])];
        }
        for (size_t op_i = 0; op_i < n_ops; ++op_i) reg[n_in + op_i] = eval_sub_op(fused_ops[op_i], reg.data());
        po[flat] = reg[n_in + n_ops - 1];
    }
    return out;
}
Tensor fused_matmul_epilogue(const Tensor& a, const Tensor& b, const vector<Tensor>& extras, const vector<FusedSubOp>& fused_ops) {
    const Shape& sa = a.shape(), sb = b.shape();
    Shape out_shape = infer_op_output_shape(OpType::MatMul, {sa, sb}, {});
    Tensor out(out_shape);
    const size_t n_ext = extras.size(), n_in = 1 + n_ext, n_ops = fused_ops.size();
    vector<float> reg(n_in + n_ops, 0.0f);
    vector<const float*> e_ptrs(n_ext);
    vector<uint8_t> e_mode(n_ext, 0);
    vector<Strides> e_strides(n_ext);
    const int64_t N = out_shape.back();
    for (size_t i = 0; i < n_ext; ++i) {
        e_ptrs[i] = extras[i].data();
        if (extras[i].shape() == out_shape) e_mode[i] = 0;
        else if (extras[i].numel() == 1) e_mode[i] = 1;
        else if (extras[i].ndim() == 1 && extras[i].shape()[0] == N) e_mode[i] = 2;
        else { e_mode[i] = 3; e_strides[i] = broadcast_strides(extras[i].shape(), extras[i].strides(), out_shape); }
    }
    const Strides& so = out.strides();
    auto apply_epilogue = [&](float acc, int64_t flat, int64_t j) -> float {
        reg[0] = acc;
        for (size_t i = 0; i < n_ext; ++i) {
            if (e_mode[i] == 0) reg[1 + i] = e_ptrs[i][flat];
            else if (e_mode[i] == 1) reg[1 + i] = e_ptrs[i][0];
            else if (e_mode[i] == 2) reg[1 + i] = e_ptrs[i][j];
            else reg[1 + i] = e_ptrs[i][flat_to_broadcast_index(flat, so, e_strides[i])];
        }
        for (size_t op_i = 0; op_i < n_ops; ++op_i) reg[n_in + op_i] = eval_sub_op(fused_ops[op_i], reg.data());
        return reg[n_in + n_ops - 1];
    };
    const float* pa = a.data();
    const float* pb = b.data();
    float* po = out.data();
    if ((sa.size() == 2 && sb.size() == 2) || (sa.size() == 3 && sb.size() == 2)) {
        const int64_t K = sb[0], M = out.numel() / N;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                float acc = 0.0f;
                for (int64_t k = 0; k < K; ++k) acc += pa[i * K + k] * pb[k * N + j];
                const int64_t flat = i * N + j;
                po[flat] = apply_epilogue(acc, flat, j);
            }
        }
        return out;
    }
    const int64_t B = sa[0], M = sa[1], K = sa[2];
    for (int64_t batch = 0; batch < B; ++batch) {
        const float* a_b = pa + batch * M * K;
        const float* b_b = pb + batch * K * N;
        const int64_t batch_off = batch * M * N;
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                float acc = 0.0f;
                for (int64_t k = 0; k < K; ++k) acc += a_b[i * K + k] * b_b[k * N + j];
                const int64_t flat = batch_off + i * N + j;
                po[flat] = apply_epilogue(acc, flat, j);
            }
        }
    }
    return out;
}
}