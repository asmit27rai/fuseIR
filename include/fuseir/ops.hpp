#pragma once
#include <vector>
#include "fuseir/ir.hpp"
#include "fuseir/tensor.hpp"
using namespace std;
namespace fuseir::ops {
void add_into(const Tensor& a, const Tensor& b, Tensor& out);
void sub_into(const Tensor& a, const Tensor& b, Tensor& out);
void mul_into(const Tensor& a, const Tensor& b, Tensor& out);
void div_into(const Tensor& a, const Tensor& b, Tensor& out);
void silu_into(const Tensor& x, Tensor& out);
void pow_into(const Tensor& x, float exponent, Tensor& out);
void rsqrt_into(const Tensor& x, Tensor& out);
void mean_into(const Tensor& x, int64_t axis, bool keep_dims, Tensor& out);
void softmax_into(const Tensor& x, int64_t axis, Tensor& out);
void matmul_into(const Tensor& a, const Tensor& b, Tensor& out);
void fused_rmsnorm_into(const Tensor& x, const Tensor& w_norm, float eps, Tensor& out);
void fused_elementwise_into(const vector<Tensor>& inputs, const vector<FusedSubOp>& fused_ops, Tensor& out);
void fused_matmul_epilogue_into(const Tensor& a, const Tensor& b, const vector<Tensor>& extras, const vector<FusedSubOp>& fused_ops, Tensor& out);
void fused_attention_score_into(const Tensor& q, const Tensor& kt, float scale, Tensor& out);
Tensor add(const Tensor& a, const Tensor& b);
Tensor sub(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);
Tensor div(const Tensor& a, const Tensor& b);
Tensor silu(const Tensor& x);
Tensor pow(const Tensor& x, float exponent);
Tensor rsqrt(const Tensor& x);
Tensor mean(const Tensor& x, int64_t axis, bool keep_dims = true);
Tensor softmax(const Tensor& x, int64_t axis = -1);
Tensor matmul(const Tensor& a, const Tensor& b);
Tensor fused_rmsnorm(const Tensor& x, const Tensor& w_norm, float eps);
Tensor fused_elementwise(const vector<Tensor>& inputs, const vector<FusedSubOp>& fused_ops, const Shape& out_shape);
Tensor fused_matmul_epilogue(const Tensor& a, const Tensor& b, const vector<Tensor>& extras, const vector<FusedSubOp>& fused_ops);
Tensor fused_attention_score(const Tensor& q, const Tensor& kt, float scale);
}