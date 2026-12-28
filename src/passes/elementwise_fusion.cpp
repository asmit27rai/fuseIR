#include "fuseir/passes/elementwise_fusion.hpp"
#include <algorithm>
#include <unordered_map>
#include "fuseir/fusion_analysis.hpp"
using namespace std;
namespace fuseir
{
    namespace
    {
        vector<FusedSubOp> to_sub_ops(const OpNode &n)
        {
            if (n.op == OpType::FusedElementwise)
                return n.attrs.fused_ops;
            FusedSubOp sub;
            sub.op = n.op;
            sub.exponent = n.attrs.exponent;
            for (uint32_t i = 0; i < static_cast<uint32_t>(n.inputs.size()); ++i)
                sub.inputs.push_back(i);
            return {sub};
        }
    }
    bool ElementwiseFusionPass::run(IRGraph &graph)
    {
        bool any_changed = false;
        while (true)
        {
            FusionAnalyzer fa(graph);
            auto &nodes = graph.mutable_nodes();
            bool fused_one = false;
            for (size_t c = 0; c < nodes.size() && !fused_one; ++c)
            {
                if (classify_op(nodes[c].op) != OpCategory::Elementwise)
                    continue;
                for (ValueId in_id : nodes[c].inputs)
                {
                    auto pid = fa.producer_index(in_id);
                    if (!pid)
                        continue;
                    if (classify_op(nodes[*pid].op) != OpCategory::Elementwise)
                        continue;
                    if (!fa.can_fuse_pair(*pid, c).legal)
                        continue;
                    const OpNode prod = nodes[*pid];
                    const OpNode cons = nodes[c];
                    vector<FusedSubOp> p_ops = to_sub_ops(prod);
                    vector<FusedSubOp> c_ops = to_sub_ops(cons);
                    vector<ValueId> merged_inputs;
                    unordered_map<ValueId, uint32_t> ext_idx;
                    auto add_ext = [&](ValueId id) -> uint32_t
                    {
                        auto it = ext_idx.find(id);
                        if (it != ext_idx.end())
                            return it->second;
                        uint32_t idx = static_cast<uint32_t>(merged_inputs.size());
                        merged_inputs.push_back(id);
                        ext_idx[id] = idx;
                        return idx;
                    };
                    for (ValueId id : prod.inputs)
                        add_ext(id);
                    for (ValueId id : cons.inputs)
                        if (id != prod.output)
                            add_ext(id);
                    const uint32_t M = static_cast<uint32_t>(merged_inputs.size());
                    const uint32_t P_in = static_cast<uint32_t>(prod.inputs.size());
                    const uint32_t P_ops = static_cast<uint32_t>(p_ops.size());
                    const uint32_t C_in = static_cast<uint32_t>(cons.inputs.size());
                    vector<FusedSubOp> merged_ops;
                    merged_ops.reserve(p_ops.size() + c_ops.size());
                    for (auto sub : p_ops)
                    {
                        for (uint32_t &idx : sub.inputs)
                            idx = (idx < P_in) ? ext_idx[prod.inputs[idx]] : (M + (idx - P_in));
                        merged_ops.push_back(move(sub));
                    }
                    const uint32_t prod_out_local = M + P_ops - 1;
                    for (auto sub : c_ops)
                    {
                        for (uint32_t &idx : sub.inputs)
                        {
                            if (idx < C_in)
                            {
                                ValueId orig = cons.inputs[idx];
                                idx = (orig == prod.output) ? prod_out_local : ext_idx[orig];
                            }
                            else
                            {
                                idx = M + P_ops + (idx - C_in);
                            }
                        }
                        merged_ops.push_back(move(sub));
                    }
                    nodes[c].op = OpType::FusedElementwise;
                    nodes[c].inputs = move(merged_inputs);
                    nodes[c].attrs = OpAttrs{};
                    nodes[c].attrs.fused_ops = move(merged_ops);
                    nodes[c].name = "fused_elem";
                    nodes.erase(nodes.begin() + static_cast<ptrdiff_t>(*pid));
                    graph.topological_sort();
                    fused_one = true;
                    any_changed = true;
                    break;
                }
            }
            if (!fused_one)
                break;
        }
        return any_changed;
    }
}