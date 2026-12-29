#include "fuseir/memory_planner.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>
using namespace std;
namespace fuseir {
namespace {
struct ActiveBlock { size_t offset; size_t size; size_t death_step; };
struct FreeBlock { size_t offset; size_t size; };
void coalesce_free_blocks(vector<FreeBlock>& free_blocks) {
    if (free_blocks.size() < 2) return;
    sort(free_blocks.begin(), free_blocks.end(), [](const FreeBlock& a, const FreeBlock& b) { return a.offset < b.offset; });
    size_t w = 0;
    for (size_t i = 1; i < free_blocks.size(); ++i) {
        if (free_blocks[w].offset + free_blocks[w].size == free_blocks[i].offset) free_blocks[w].size += free_blocks[i].size;
        else free_blocks[++w] = free_blocks[i];
    }
    free_blocks.resize(w + 1);
}
}
MemoryArena::MemoryArena(size_t size_bytes) : size_bytes_(size_bytes) {
    const size_t alloc_sz = ((max<size_t>(size_bytes, kCacheLineAlignment) + kCacheLineAlignment - 1) / kCacheLineAlignment) * kCacheLineAlignment;
    void* ptr = aligned_alloc(kCacheLineAlignment, alloc_sz);
    if (!ptr) throw bad_alloc();
    memset(ptr, 0, alloc_sz);
    buffer_ = shared_ptr<uint8_t>(static_cast<uint8_t*>(ptr), [](uint8_t* p) { free(p); });
    owner_ = buffer_;
}
MemoryPlan plan_static_memory(const IRGraph& graph) {
    LivenessInfo live = analyze_liveness(graph);
    MemoryPlan plan;
    plan.naive_bytes = live.total_unshared_bytes;
    plan.intervals = live.intervals;
    vector<LiveInterval> sorted = live.intervals;
    sort(sorted.begin(), sorted.end(), [](const LiveInterval& a, const LiveInterval& b) {
        if (a.birth_step != b.birth_step) return a.birth_step < b.birth_step;
        return a.size_bytes > b.size_bytes;
    });
    vector<ActiveBlock> active;
    vector<FreeBlock> free_blocks;
    for (const auto& iv : sorted) {
        for (size_t i = 0; i < active.size();) {
            if (active[i].death_step < iv.birth_step) {
                free_blocks.push_back(FreeBlock{active[i].offset, active[i].size});
                active[i] = active.back();
                active.pop_back();
            } else ++i;
        }
        coalesce_free_blocks(free_blocks);
        size_t best_idx = free_blocks.size();
        for (size_t i = 0; i < free_blocks.size(); ++i) {
            if (free_blocks[i].size >= iv.size_bytes && (best_idx == free_blocks.size() || free_blocks[i].size < free_blocks[best_idx].size)) best_idx = i;
        }
        size_t assigned_offset = 0;
        if (best_idx < free_blocks.size()) {
            assigned_offset = free_blocks[best_idx].offset;
            if (free_blocks[best_idx].size == iv.size_bytes) free_blocks.erase(free_blocks.begin() + static_cast<ptrdiff_t>(best_idx));
            else { free_blocks[best_idx].offset += iv.size_bytes; free_blocks[best_idx].size -= iv.size_bytes; }
        } else {
            assigned_offset = plan.arena_bytes;
            plan.arena_bytes += iv.size_bytes;
        }
        plan.offsets[iv.value_id] = assigned_offset;
        active.push_back(ActiveBlock{assigned_offset, iv.size_bytes, iv.death_step});
    }
    return plan;
}
string format_memory_plan(const IRGraph& graph, const MemoryPlan& plan) {
    ostringstream oss;
    double saved_pct = plan.naive_bytes > 0 ? 100.0 * (1.0 - static_cast<double>(plan.arena_bytes) / static_cast<double>(plan.naive_bytes)) : 0.0;
    oss << fixed << setprecision(1) << "arena_bytes=" << plan.arena_bytes << " naive_bytes=" << plan.naive_bytes << " saved_pct=" << saved_pct << "%\n";
    for (const auto& iv : plan.intervals) {
        const auto& v = graph.value(iv.value_id);
        size_t off = plan.offsets.at(iv.value_id);
        oss << "  %" << iv.value_id << " " << shape_to_string(v.shape) << " offset=" << off << " size=" << iv.size_bytes << " live=[" << iv.birth_step << "," << iv.death_step << "]\n";
    }
    return oss.str();
}
}