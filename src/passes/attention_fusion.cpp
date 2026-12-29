#include "fuseir/passes/attention_fusion.hpp"
#include <algorithm>
#include <unordered_set>
#include "fuseir/fusion_analysis.hpp"
using namespace std;
namespace fuseir {
namespace {
optional<float> get_scalar_const(const IRGraph& graph, ValueId id) {
    auto it = graph.constants().find(id);
    if (it == graph.constants().end() || it->second.numel() != 1) return nullopt;
    return it->second[0];
}
}
bool AttentionFusionPass::run(IRGraph& graph) {
    bool any_changed = false;
    while (true) {
        FusionAnalyzer fa(graph);
        auto& nodes = graph.mutable_nodes();
        bool matched = false;
        for (size_t i_sm = 0; i_sm < nodes.size(); ++i_sm) {
            const OpNode& n_sm = nodes[i_sm];
            if (n_sm.op != OpType::Softmax) continue;
            const Shape& sm_shape = graph.value(n_sm.output).shape;
            int64_t rank = static_cast<int64_t>(sm_shape.size());
            int64_t axis = n_sm.attrs.axis < 0 ? n_sm.attrs.axis + rank : n_sm.attrs.axis;
            if (axis != rank - 1) continue;
            ValueId sm_in = n_sm.inputs[0];
            auto p_mul = fa.producer_index(sm_in);
            if (!p_mul || fa.use_count(sm_in) != 1) continue;
            const OpNode& n_mul = nodes[*p_mul];
            if (n_mul.op == OpType::Mul) {
                for (int swap = 0; swap < 2 && !matched; ++swap) {
                    ValueId qk_id = n_mul.inputs[swap];
                    ValueId sc_id = n_mul.inputs[1 - swap];
                    auto scale_val = get_scalar_const(graph, sc_id);
                    if (!scale_val) continue;
                    auto p_mm = fa.producer_index(qk_id);
                    if (!p_mm || fa.use_count(qk_id) != 1 || nodes[*p_mm].op != OpType::MatMul) continue;
                    vector<size_t> group = {*p_mm, *p_mul, i_sm};
                    if (fa.would_create_cycle(group)) continue;
                    ValueId q_id = nodes[*p_mm].inputs[0], kt_id = nodes[*p_mm].inputs[1];
                    OpNode& target = nodes[i_sm];
                    target.op = OpType::FusedAttentionScore;
                    target.inputs = {q_id, kt_id};
                    target.attrs = OpAttrs{};
                    target.attrs.scale = *scale_val;
                    target.name = "fused_attention_score";
                    unordered_set<ValueId> drop = {qk_id, sm_in};
                    nodes.erase(remove_if(nodes.begin(), nodes.end(), [&](const OpNode& n) { return drop.count(n.output) > 0; }), nodes.end());
                    graph.topological_sort();
                    matched = true;
                    any_changed = true;
                }
            }
            if (matched) break;
        }
        if (!matched) break;
    }
    return any_changed;
}
}