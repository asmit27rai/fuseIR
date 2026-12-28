#include "fuseir/ir_verifier.hpp"
#include <sstream>
#include <stdexcept>
#include <unordered_set>
using namespace std;
namespace fuseir
{
    string VerificationResult::summary() const
    {
        if (ok)
            return "ok";
        ostringstream oss;
        oss << "IR verification failed (" << errors.size() << "):\n";
        for (const auto &e : errors)
            oss << "  - " << e << "\n";
        return oss.str();
    }
    VerificationResult verify_ir(const IRGraph &graph)
    {
        VerificationResult res;
        auto fail = [&](const string &msg)
        { res.ok = false; res.errors.push_back(msg); };
        unordered_set<ValueId> defined;
        for (size_t idx = 0; idx < graph.nodes().size(); ++idx)
        {
            const auto &node = graph.nodes()[idx];
            if (!graph.has_value(node.output))
            {
                fail("Node #" + to_string(idx) + " produces out-of-range ValueId %" + to_string(node.output));
                continue;
            }
            bool arity_ok = true;
            switch (node.op)
            {
            case OpType::Input:
            case OpType::Constant:
                arity_ok = (node.inputs.size() == 0);
                break;
            case OpType::SiLU:
            case OpType::Pow:
            case OpType::Rsqrt:
            case OpType::Mean:
                arity_ok = (node.inputs.size() == 1);
                break;
            case OpType::Add:
            case OpType::Sub:
            case OpType::Mul:
            case OpType::Div:
            case OpType::MatMul:
            case OpType::FusedRMSNorm:
                arity_ok = (node.inputs.size() == 2);
                break;
            case OpType::FusedElementwise:
                arity_ok = (!node.inputs.empty() && !node.attrs.fused_ops.empty());
                break;
            case OpType::FusedMatMulEpilogue:
                arity_ok = (node.inputs.size() >= 2 && !node.attrs.fused_ops.empty());
                break;
            }
            if (!arity_ok)
                fail("Op '" + op_type_to_string(node.op) + "' producing %" + to_string(node.output) + " has invalid arity (" + to_string(node.inputs.size()) + ")");
            bool inputs_ok = true;
            vector<Shape> input_shapes;
            input_shapes.reserve(node.inputs.size());
            for (ValueId in_id : node.inputs)
            {
                if (!graph.has_value(in_id))
                {
                    fail("Op producing %" + to_string(node.output) + " references out-of-range ValueId %" + to_string(in_id));
                    inputs_ok = false;
                    continue;
                }
                if (!defined.count(in_id))
                {
                    fail("SSA dominance / cycle error: op producing %" + to_string(node.output) + " uses %" + to_string(in_id) + " before its definition");
                    inputs_ok = false;
                    continue;
                }
                const auto &v = graph.value(in_id);
                if (!v.shape_known)
                {
                    fail("Input %" + to_string(in_id) + " to op %" + to_string(node.output) + " has unknown shape");
                    inputs_ok = false;
                }
                else
                    input_shapes.push_back(v.shape);
            }
            if (defined.count(node.output))
                fail("SSA violation: ValueId %" + to_string(node.output) + " defined more than once");
            defined.insert(node.output);
            const auto &out_v = graph.value(node.output);
            if (!out_v.shape_known)
                fail("Output %" + to_string(node.output) + " has unknown shape");
            else if (node.op == OpType::Constant)
            {
                if (!graph.constants().count(node.output))
                    fail("Constant node %" + to_string(node.output) + " has no bound Tensor data");
                else if (graph.constants().at(node.output).shape() != out_v.shape)
                    fail("Constant %" + to_string(node.output) + " tensor shape mismatch");
            }
            else if (node.op != OpType::Input && inputs_ok && arity_ok)
            {
                try
                {
                    Shape expected = infer_op_output_shape(node.op, input_shapes, node.attrs);
                    if (expected != out_v.shape)
                        fail("Shape mismatch on %" + to_string(node.output) + " (" + op_type_to_string(node.op) + "): expected " + shape_to_string(expected) + ", got " + shape_to_string(out_v.shape));
                }
                catch (const exception &e)
                {
                    fail("Invalid op %" + to_string(node.output) + " (" + op_type_to_string(node.op) + "): " + e.what());
                }
            }
        }
        for (ValueId in_id : graph.inputs())
            if (!defined.count(in_id))
                fail("Graph input %" + to_string(in_id) + " has no Input node");
        if (graph.outputs().empty())
            fail("Graph has no outputs marked");
        for (ValueId out_id : graph.outputs())
            if (!defined.count(out_id))
                fail("Graph output %" + to_string(out_id) + " is not defined by any node");
        return res;
    }
    void verify_ir_or_throw(const IRGraph &graph)
    {
        auto res = verify_ir(graph);
        if (!res.ok)
            throw runtime_error(res.summary());
    }
}