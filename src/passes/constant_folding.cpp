#include "fuseir/passes/constant_folding.hpp"
#include "fuseir/ops.hpp"
using namespace std;
namespace fuseir {
bool ConstantFoldingPass::run(IRGraph& graph) {
    bool changed = false;
    auto& nodes = graph.mutable_nodes();
    for (auto& node : nodes) {
        if (node.op == OpType::Input || node.op == OpType::Constant) continue;
        const auto& consts = graph.constants();
        bool all_const = !node.inputs.empty();
        for (ValueId in_id : node.inputs) { if (!consts.count(in_id)) { all_const = false; break; } }
        if (!all_const) continue;
        Tensor folded;
        switch (node.op) {
            case OpType::Add: folded = ops::add(consts.at(node.inputs[0]), consts.at(node.inputs[1])); break;
            case OpType::Sub: folded = ops::sub(consts.at(node.inputs[0]), consts.at(node.inputs[1])); break;
            case OpType::Mul: folded = ops::mul(consts.at(node.inputs[0]), consts.at(node.inputs[1])); break;
            case OpType::Div: folded = ops::div(consts.at(node.inputs[0]), consts.at(node.inputs[1])); break;
            case OpType::SiLU: folded = ops::silu(consts.at(node.inputs[0])); break;
            case OpType::Pow: folded = ops::pow(consts.at(node.inputs[0]), node.attrs.exponent); break;
            case OpType::Rsqrt: folded = ops::rsqrt(consts.at(node.inputs[0])); break;
            case OpType::Mean: folded = ops::mean(consts.at(node.inputs[0]), node.attrs.axis, node.attrs.keep_dims); break;
            case OpType::MatMul: folded = ops::matmul(consts.at(node.inputs[0]), consts.at(node.inputs[1])); break;
            case OpType::Softmax: folded = ops::softmax(consts.at(node.inputs[0]), node.attrs.axis); break;
            case OpType::Input: case OpType::Constant: case OpType::FusedElementwise: case OpType::FusedRMSNorm: case OpType::FusedMatMulEpilogue: case OpType::FusedAttentionScore: continue;
        }
        bool is_scalar = folded.shape().empty() && folded.numel() == 1;
        float scalar_val = is_scalar ? folded[0] : 0.0f;
        graph.set_constant(node.output, move(folded));
        node.op = OpType::Constant;
        node.inputs.clear();
        node.attrs = OpAttrs{};
        node.attrs.has_scalar_value = is_scalar;
        node.attrs.scalar_value = scalar_val;
        changed = true;
    }
    return changed;
}
}