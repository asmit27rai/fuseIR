#include "fuseir/passes/matmul_epilogue_fusion.hpp"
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
    bool MatMulEpilogueFusionPass::run(IRGraph &graph)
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
                    if (!pid || nodes[*pid].op != OpType::MatMul)
                        continue;
                    if (!fa.can_fuse_pair(*pid, c).legal)
                        continue;
                    if (graph.value(nodes[c].output).shape != graph.value(nodes[*pid].output).shape)
                        continue;
                    const OpNode mm = nodes[*pid];
                    const OpNode cons = nodes[c];
                    vector<FusedSubOp> c_ops = to_sub_ops(cons);
                    vector<ValueId> merged_inputs = {mm.inputs[0], mm.inputs[1]};
                    unordered_map<ValueId, uint32_t> extra_local;
                    for (ValueId id : cons.inputs)
                    {
                        if (id == mm.output || extra_local.count(id))
                            continue;
                        extra_local[id] = static_cast<uint32_t>(1 + (merged_inputs.size() - 2));
                        merged_inputs.push_back(id);
                    }
                    const uint32_t n_local_in = static_cast<uint32_t>(1 + (merged_inputs.size() - 2));
                    const uint32_t C_in = static_cast<uint32_t>(cons.inputs.size());
                    for (auto &sub : c_ops)
                    {
                        for (uint32_t &idx : sub.inputs)
                        {
                            if (idx < C_in)
                            {
                                ValueId orig = cons.inputs[idx];
                                idx = (orig == mm.output) ? 0u : extra_local[orig];
                            }
                            else
                            {
                                idx = n_local_in + (idx - C_in);
                            }
                        }
                    }
                    nodes[c].op = OpType::FusedMatMulEpilogue;
                    nodes[c].inputs = move(merged_inputs);
                    nodes[c].attrs = OpAttrs{};
                    nodes[c].attrs.fused_ops = move(c_ops);
                    nodes[c].name = "fused_matmul_epilogue";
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