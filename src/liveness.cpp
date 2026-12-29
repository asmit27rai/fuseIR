#include "fuseir/liveness.hpp"
#include <algorithm>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
using namespace std;
namespace fuseir {
namespace {
size_t align_up(size_t bytes, size_t alignment) { return ((max<size_t>(bytes, sizeof(float)) + alignment - 1) / alignment) * alignment; }
}
LivenessInfo analyze_liveness(const IRGraph& graph) {
    LivenessInfo info;
    const auto& nodes = graph.nodes();
    unordered_set<ValueId> out_set(graph.outputs().begin(), graph.outputs().end());
    unordered_map<ValueId, size_t> val_to_idx;
    size_t step = 0;
    for (const auto& node : nodes) {
        if (node.op == OpType::Input || node.op == OpType::Constant) continue;
        for (ValueId in_id : node.inputs) {
            auto it = val_to_idx.find(in_id);
            if (it != val_to_idx.end()) info.intervals[it->second].death_step = max(info.intervals[it->second].death_step, step);
        }
        const auto& v = graph.value(node.output);
        size_t sz = align_up(static_cast<size_t>(compute_numel(v.shape)) * sizeof(float), kCacheLineAlignment);
        bool is_out = out_set.count(node.output) > 0;
        val_to_idx[node.output] = info.intervals.size();
        info.intervals.push_back(LiveInterval{node.output, step, step, sz, is_out});
        info.total_unshared_bytes += sz;
        ++step;
    }
    for (auto& iv : info.intervals) if (iv.is_output) iv.death_step = step;
    return info;
}
string format_liveness(const IRGraph& graph, const LivenessInfo& info) {
    ostringstream oss;
    for (const auto& iv : info.intervals) {
        const auto& v = graph.value(iv.value_id);
        oss << "%" << iv.value_id << " " << shape_to_string(v.shape) << " [" << iv.birth_step << ", " << iv.death_step << "] bytes=" << iv.size_bytes << (iv.is_output ? " (out)" : "") << "\n";
    }
    return oss.str();
}
}