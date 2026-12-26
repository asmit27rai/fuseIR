#pragma once
#include "fuseir/tensor.hpp"
using namespace std;
namespace fuseir::ops {
Tensor add(const Tensor& a, const Tensor& b);
Tensor sub(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);
Tensor div(const Tensor& a, const Tensor& b);
Tensor silu(const Tensor& x);
Tensor pow(const Tensor& x, float exponent);
Tensor rsqrt(const Tensor& x);
Tensor mean(const Tensor& x, int64_t axis, bool keep_dims = true);
Tensor matmul(const Tensor& a, const Tensor& b);
}