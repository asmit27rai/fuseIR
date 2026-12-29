#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
using namespace std;
namespace fuseir {
enum class DType { FP32 };
using Shape = vector<int64_t>;
using Strides = vector<int64_t>;
constexpr size_t kCacheLineAlignment = 64;
Strides compute_strides(const Shape& shape);
int64_t compute_numel(const Shape& shape);
Shape broadcast_shapes(const Shape& a, const Shape& b);
string shape_to_string(const Shape& shape);
string dtype_to_string(DType dtype);
class Tensor {
public:
    Tensor() = default;
    explicit Tensor(Shape shape, DType dtype = DType::FP32);
    Tensor(Shape shape, const vector<float>& values);
    static Tensor view_arena(Shape shape, const shared_ptr<void>& owner, float* ptr, DType dtype = DType::FP32);
    static Tensor zeros(const Shape& shape);
    static Tensor full(const Shape& shape, float value);
    static Tensor randn(const Shape& shape, uint64_t seed = 42, float stddev = 0.02f);
    static Tensor load_raw_f32(const string& path, const Shape& shape);
    void save_raw_f32(const string& path) const;
    Tensor clone() const;
    const Shape& shape() const { return shape_; }
    const Strides& strides() const { return strides_; }
    DType dtype() const { return dtype_; }
    int64_t ndim() const { return static_cast<int64_t>(shape_.size()); }
    int64_t numel() const { return numel_; }
    size_t nbytes() const { return static_cast<size_t>(numel_) * sizeof(float); }
    float* data() { return data_.get(); }
    const float* data() const { return data_.get(); }
    bool empty() const { return data_ == nullptr; }
    bool is_aligned(size_t alignment = kCacheLineAlignment) const;
    float& operator[](int64_t flat_idx) { return data_.get()[flat_idx]; }
    const float& operator[](int64_t flat_idx) const { return data_.get()[flat_idx]; }
private:
    static shared_ptr<float> allocate_aligned(int64_t numel);
    Shape shape_;
    Strides strides_;
    DType dtype_ = DType::FP32;
    int64_t numel_ = 0;
    shared_ptr<float> data_;
};
}