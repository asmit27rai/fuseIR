#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include "fuseir/ir.hpp"
#include "fuseir/liveness.hpp"
using namespace std;
namespace fuseir {
struct MemoryPlan {
    size_t arena_bytes = 0;
    size_t naive_bytes = 0;
    unordered_map<ValueId, size_t> offsets;
    vector<LiveInterval> intervals;
};
class MemoryArena {
public:
    MemoryArena() = default;
    explicit MemoryArena(size_t size_bytes);
    size_t size_bytes() const { return size_bytes_; }
    float* ptr_at(size_t offset) const { return reinterpret_cast<float*>(buffer_.get() + offset); }
    const shared_ptr<void>& owner() const { return owner_; }
private:
    size_t size_bytes_ = 0;
    shared_ptr<uint8_t> buffer_;
    shared_ptr<void> owner_;
};
MemoryPlan plan_static_memory(const IRGraph& graph);
string format_memory_plan(const IRGraph& graph, const MemoryPlan& plan);
}