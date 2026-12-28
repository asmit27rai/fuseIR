#include "fuseir/passes/rmsnorm_fusion.hpp"
#include <algorithm>
#include <unordered_set>
#include "fuseir/fusion_analysis.hpp"
using namespace std;
namespace fuseir
{
    namespace
    {
        optional<float> get_scalar_const(const IRGraph &graph, ValueId id)
        {
            auto it = graph.constants().find(id);
            if (it == graph.constants().end() || it->second.numel() != 1)
                return nullopt;
            return it->second[0];
        }
    }
    bool RMSNormFusionPass::run(IRGraph &graph)
    {
        bool any_changed = false;
        while (true)
        {
            FusionAnalyzer fa(graph);
            auto &nodes = graph.mutable_nodes();
            bool matched = false;
            for (size_t i_out = 0; i_out < nodes.size(); ++i_out)
            {
                const OpNode &n_out = nodes[i_out];
                if (n_out.op != OpType::Mul)
                    continue;
                for (int swap_out = 0; swap_out < 2 && !matched; ++swap_out)
                {
                    ValueId normed_id = n_out.inputs[swap_out];
                    ValueId w_norm_id = n_out.inputs[1 - swap_out];
                    auto p_normed = fa.producer_index(normed_id);
                    if (!p_normed || fa.use_count(normed_id) != 1)
                        continue;
                    const OpNode &n_normed = nodes[*p_normed];
                    if (n_normed.op != OpType::Mul)
                        continue;
                    for (int swap_n = 0; swap_n < 2 && !matched; ++swap_n)
                    {
                        ValueId x_id = n_normed.inputs[swap_n];
                        ValueId inv_id = n_normed.inputs[1 - swap_n];
                        auto p_inv = fa.producer_index(inv_id);
                        if (!p_inv || fa.use_count(inv_id) != 1)
                            continue;
                        const OpNode &n_inv = nodes[*p_inv];
                        if (n_inv.op != OpType::Rsqrt)
                            continue;
                        ValueId var_id = n_inv.inputs[0];
                        auto p_var = fa.producer_index(var_id);
                        if (!p_var || fa.use_count(var_id) != 1)
                            continue;
                        const OpNode &n_var = nodes[*p_var];
                        if (n_var.op != OpType::Add)
                            continue;
                        for (int swap_a = 0; swap_a < 2 && !matched; ++swap_a)
                        {
                            ValueId mean_id = n_var.inputs[swap_a];
                            ValueId eps_id = n_var.inputs[1 - swap_a];
                            auto eps_val = get_scalar_const(graph, eps_id);
                            if (!eps_val)
                                continue;
                            auto p_mean = fa.producer_index(mean_id);
                            if (!p_mean || fa.use_count(mean_id) != 1)
                                continue;
                            const OpNode &n_mean = nodes[*p_mean];
                            if (n_mean.op != OpType::Mean || !n_mean.attrs.keep_dims)
                                continue;
                            const Shape &x_shape = graph.value(x_id).shape;
                            const Shape &w_shape = graph.value(w_norm_id).shape;
                            if (x_shape.empty() || w_shape.size() != 1 || x_shape.back() != w_shape[0])
                                continue;
                            int64_t norm_axis = n_mean.attrs.axis < 0 ? n_mean.attrs.axis + static_cast<int64_t>(x_shape.size()) : n_mean.attrs.axis;
                            if (norm_axis != static_cast<int64_t>(x_shape.size()) - 1)
                                continue;
                            ValueId sq_id = n_mean.inputs[0];
                            auto p_sq = fa.producer_index(sq_id);
                            if (!p_sq || fa.use_count(sq_id) != 1)
                                continue;
                            const OpNode &n_sq = nodes[*p_sq];
                            bool is_sq = (n_sq.op == OpType::Pow && n_sq.inputs[0] == x_id && n_sq.attrs.exponent == 2.0f) ||
                                         (n_sq.op == OpType::Mul && n_sq.inputs[0] == x_id && n_sq.inputs[1] == x_id);
                            if (!is_sq)
                                continue;
                            vector<size_t> group = {*p_sq, *p_mean, *p_var, *p_inv, *p_normed, i_out};
                            if (fa.would_create_cycle(group))
                                continue;
                            OpNode &target = nodes[i_out];
                            target.op = OpType::FusedRMSNorm;
                            target.inputs = {x_id, w_norm_id};
                            target.attrs = OpAttrs{};
                            target.attrs.eps = *eps_val;
                            target.name = "fused_rmsnorm";
                            unordered_set<ValueId> drop = {sq_id, mean_id, var_id, inv_id, normed_id};
                            nodes.erase(remove_if(nodes.begin(), nodes.end(), [&](const OpNode &n)
                                                  { return drop.count(n.output) > 0; }),
                                        nodes.end());
                            graph.topological_sort();
                            matched = true;
                            any_changed = true;
                        }
                    }
                }
                if (matched)
                    break;
            }
            if (!matched)
                break;
        }
        return any_changed;
    }
}