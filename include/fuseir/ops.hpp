#pragma once
#include <vector>
#include "fuseir/ir.hpp"
#include "fuseir/tensor.hpp"
using namespace std;
namespace fuseir::ops
{
    Tensor add(const Tensor &a, const Tensor &b);
    Tensor sub(const Tensor &a, const Tensor &b);
    Tensor mul(const Tensor &a, const Tensor &b);
    Tensor div(const Tensor &a, const Tensor &b);
    Tensor silu(const Tensor &x);
    Tensor pow(const Tensor &x, float exponent);
    Tensor rsqrt(const Tensor &x);
    Tensor mean(const Tensor &x, int64_t axis, bool keep_dims = true);
    Tensor matmul(const Tensor &a, const Tensor &b);
    Tensor fused_rmsnorm(const Tensor &x, const Tensor &w_norm, float eps);
    Tensor fused_elementwise(const vector<Tensor> &inputs, const vector<FusedSubOp> &fused_ops, const Shape &out_shape);
    Tensor fused_matmul_epilogue(const Tensor &a, const Tensor &b, const vector<Tensor> &extras, const vector<FusedSubOp> &fused_ops);
}