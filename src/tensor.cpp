#include "fuseir/tensor.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
using namespace std;
namespace fuseir {
Strides compute_strides(const Shape& shape) {
    Strides strides(shape.size(), 1);
    if (shape.empty()) return strides;
    int64_t running = 1;
    for (int64_t i = static_cast<int64_t>(shape.size()) - 1; i >= 0; --i) {
        if (shape[i] < 0) throw invalid_argument("Negative dimension in tensor shape: " + shape_to_string(shape));
        strides[i] = running;
        running *= shape[i];
    }
    return strides;
}
int64_t compute_numel(const Shape& shape) {
    int64_t n = 1;
    for (int64_t d : shape) {
        if (d < 0) throw invalid_argument("Negative dimension in tensor shape: " + shape_to_string(shape));
        n *= d;
    }
    return n;
}
Shape broadcast_shapes(const Shape& a, const Shape& b) {
    const size_t rank = max(a.size(), b.size());
    Shape out(rank, 1);
    for (size_t i = 0; i < rank; ++i) {
        const int64_t da = (i < a.size()) ? a[a.size() - 1 - i] : 1;
        const int64_t db = (i < b.size()) ? b[b.size() - 1 - i] : 1;
        if (da == db) out[rank - 1 - i] = da;
        else if (da == 1) out[rank - 1 - i] = db;
        else if (db == 1) out[rank - 1 - i] = da;
        else throw invalid_argument("Incompatible shapes for broadcasting: " + shape_to_string(a) + " and " + shape_to_string(b));
    }
    return out;
}
string shape_to_string(const Shape& shape) {
    ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < shape.size(); ++i) { if (i > 0) oss << ", "; oss << shape[i]; }
    oss << "]";
    return oss.str();
}
string dtype_to_string(DType dtype) {
    switch (dtype) { case DType::FP32: return "f32"; }
    return "unknown";
}
shared_ptr<float> Tensor::allocate_aligned(int64_t numel) {
    const size_t raw_bytes = static_cast<size_t>(max<int64_t>(numel, 1)) * sizeof(float);
    const size_t padded_bytes = ((raw_bytes + kCacheLineAlignment - 1) / kCacheLineAlignment) * kCacheLineAlignment;
    void* ptr = aligned_alloc(kCacheLineAlignment, padded_bytes);
    if (!ptr) throw bad_alloc();
    memset(ptr, 0, padded_bytes);
    return shared_ptr<float>(static_cast<float*>(ptr), [](float* p) { free(p); });
}
Tensor::Tensor(Shape shape, DType dtype) : shape_(move(shape)), strides_(compute_strides(shape_)), dtype_(dtype), numel_(compute_numel(shape_)), data_(allocate_aligned(numel_)) {}
Tensor::Tensor(Shape shape, const vector<float>& values) : Tensor(move(shape), DType::FP32) {
    if (static_cast<int64_t>(values.size()) != numel_) throw invalid_argument("Tensor data size (" + to_string(values.size()) + ") does not match shape numel (" + to_string(numel_) + ")");
    if (numel_ > 0) memcpy(data_.get(), values.data(), nbytes());
}
Tensor Tensor::view_arena(Shape shape, const shared_ptr<void>& owner, float* ptr, DType dtype) {
    Tensor t;
    t.shape_ = move(shape);
    t.strides_ = compute_strides(t.shape_);
    t.dtype_ = dtype;
    t.numel_ = compute_numel(t.shape_);
    t.data_ = shared_ptr<float>(owner, ptr);
    return t;
}
Tensor Tensor::zeros(const Shape& shape) { return Tensor(shape, DType::FP32); }
Tensor Tensor::full(const Shape& shape, float value) {
    Tensor t(shape, DType::FP32);
    fill_n(t.data(), t.numel(), value);
    return t;
}
Tensor Tensor::randn(const Shape& shape, uint64_t seed, float stddev) {
    Tensor t(shape, DType::FP32);
    mt19937_64 rng(seed);
    normal_distribution<float> dist(0.0f, stddev);
    float* ptr = t.data();
    for (int64_t i = 0; i < t.numel(); ++i) ptr[i] = dist(rng);
    return t;
}
Tensor Tensor::load_raw_f32(const string& path, const Shape& shape) {
    Tensor t(shape, DType::FP32);
    ifstream ifs(path, ios::binary);
    if (!ifs) throw runtime_error("Failed to open raw tensor file: " + path);
    ifs.read(reinterpret_cast<char*>(t.data()), static_cast<streamsize>(t.nbytes()));
    if (!ifs || static_cast<size_t>(ifs.gcount()) != t.nbytes()) throw runtime_error("Unexpected EOF while reading raw tensor file: " + path);
    return t;
}
void Tensor::save_raw_f32(const string& path) const {
    ofstream ofs(path, ios::binary);
    if (!ofs) throw runtime_error("Failed to open raw tensor file for writing: " + path);
    ofs.write(reinterpret_cast<const char*>(data()), static_cast<streamsize>(nbytes()));
    if (!ofs) throw runtime_error("Failed writing raw tensor file: " + path);
}
Tensor Tensor::clone() const {
    Tensor copy(shape_, dtype_);
    if (numel_ > 0) memcpy(copy.data(), data(), nbytes());
    return copy;
}
bool Tensor::is_aligned(size_t alignment) const { return data_ && (reinterpret_cast<uintptr_t>(data_.get()) % alignment) == 0; }
}