#include "fuseir/passes/algebraic_simplify.hpp"
#include <algorithm>
#include <cmath>
#include <unordered_set>
using namespace std;
namespace fuseir {
namespace {
bool is_const_all_eq(const IRGraph& graph, ValueId id, float target) {
    auto it = graph.constants().find(id);
    if (it == graph.constants().end()) return false;
    const Tensor& t = it->second;
    const float* p = t.data();
    for (int64_t i = 0; i < t.numel(); ++i) if (p[i] != target) return false;
    return t.numel() > 0;
}
void replace_all_uses(IRGraph& graph, ValueId old_id, ValueId new_id) {
    for (auto& n : graph.mutable_nodes()) for (ValueId& in_id : n.inputs) if (in_id == old_id) in_id = new_id;
    for (ValueId& out_id : graph.mutable_outputs()) if (out_id == old_id) out_id = new_id;
}
void turn_into_filled_constant(IRGraph& graph, OpNode& node, float val) {
    const Shape& out_shape = graph.value(node.output).shape;
    Tensor t = Tensor::full(out_shape, val);
    bool is_scalar = out_shape.empty();
    graph.set_constant(node.output, move(t));
    node.op = OpType::Constant;
    node.inputs.clear();
    node.attrs = OpAttrs{};
    node.attrs.has_scalar_value = is_scalar;
    node.attrs.scalar_value = val;
}
}
bool AlgebraicSimplifyPass::run(IRGraph& graph) {
    bool changed = false;
    unordered_set<ValueId> bypassed;
    auto& nodes = graph.mutable_nodes();
    for (auto& node : nodes) {
        if (node.op == OpType::Input || node.op == OpType::Constant) continue;
        const Shape& out_shape = graph.value(node.output).shape;
        auto same_shape = [&](ValueId id) { return graph.value(id).shape == out_shape; };
        optional<ValueId> replacement;
        if (node.op == OpType::Add) {
            if (is_const_all_eq(graph, node.inputs[1], 0.0f) && same_shape(node.inputs[0])) replacement = node.inputs[0];
            else if (is_const_all_eq(graph, node.inputs[0], 0.0f) && same_shape(node.inputs[1])) replacement = node.inputs[1];
        } else if (node.op == OpType::Sub) {
            if (is_const_all_eq(graph, node.inputs[1], 0.0f) && same_shape(node.inputs[0])) replacement = node.inputs[0];
            else if (node.inputs[0] == node.inputs[1]) { turn_into_filled_constant(graph, node, 0.0f); changed = true; continue; }
        } else if (node.op == OpType::Mul) {
            if (is_const_all_eq(graph, node.inputs[1], 1.0f) && same_shape(node.inputs[0])) replacement = node.inputs[0];
            else if (is_const_all_eq(graph, node.inputs[0], 1.0f) && same_shape(node.inputs[1])) replacement = node.inputs[1];
            else if (is_const_all_eq(graph, node.inputs[1], 0.0f) || is_const_all_eq(graph, node.inputs[0], 0.0f)) { turn_into_filled_constant(graph, node, 0.0f); changed = true; continue; }
        } else if (node.op == OpType::Div) {
            if (is_const_all_eq(graph, node.inputs[1], 1.0f) && same_shape(node.inputs[0])) replacement = node.inputs[0];
        } else if (node.op == OpType::Pow) {
            if (node.attrs.exponent == 1.0f) replacement = node.inputs[0];
            else if (node.attrs.exponent == 0.0f) { turn_into_filled_constant(graph, node, 1.0f); changed = true; continue; }
        }
        if (replacement.has_value()) {
            replace_all_uses(graph, node.output, *replacement);
            bypassed.insert(node.output);
            changed = true;
        }
    }
    if (!bypassed.empty()) nodes.erase(remove_if(nodes.begin(), nodes.end(), [&](const OpNode& n) { return bypassed.count(n.output) > 0; }), nodes.end());
    return changed;
}
}