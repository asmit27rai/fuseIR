#include "fuseir/ir_printer.hpp"
#include <sstream>
using namespace std;
namespace fuseir
{
    namespace
    {
        string format_type(const ValueInfo &v)
        {
            if (!v.shape_known)
                return "tensor<?>";
            return "tensor<" + shape_to_string(v.shape) + ", " + dtype_to_string(v.dtype) + ">";
        }
        string format_fused_ops(const vector<FusedSubOp> &ops)
        {
            ostringstream oss;
            oss << "[";
            for (size_t i = 0; i < ops.size(); ++i)
            {
                if (i > 0)
                    oss << " -> ";
                oss << op_type_to_string(ops[i].op);
            }
            oss << "]";
            return oss.str();
        }
    }
    string print_ir(const IRGraph &graph)
    {
        ostringstream oss;
        oss << "func @" << graph.name() << "(";
        const auto &inputs = graph.inputs();
        for (size_t i = 0; i < inputs.size(); ++i)
        {
            if (i > 0)
                oss << ", ";
            const auto &v = graph.value(inputs[i]);
            oss << "%" << v.id << ": " << format_type(v);
            if (!v.name.empty())
                oss << " (" << v.name << ")";
        }
        oss << ") -> (";
        const auto &outputs = graph.outputs();
        for (size_t i = 0; i < outputs.size(); ++i)
        {
            if (i > 0)
                oss << ", ";
            const auto &v = graph.value(outputs[i]);
            oss << "%" << v.id << ": " << format_type(v);
        }
        oss << ") {\n";
        for (const auto &node : graph.nodes())
        {
            if (node.op == OpType::Input)
                continue;
            const auto &out_v = graph.value(node.output);
            oss << "  %" << node.output << " = " << op_type_to_string(node.op) << "(";
            bool first_arg = true;
            for (ValueId in_id : node.inputs)
            {
                if (!first_arg)
                    oss << ", ";
                oss << "%" << in_id;
                first_arg = false;
            }
            if (node.op == OpType::Constant)
                oss << (node.attrs.has_scalar_value ? to_string(node.attrs.scalar_value) : "dense_tensor");
            else if (node.op == OpType::Pow)
            {
                if (!first_arg)
                    oss << ", ";
                oss << "exponent=" << node.attrs.exponent;
            }
            else if (node.op == OpType::Mean)
            {
                if (!first_arg)
                    oss << ", ";
                oss << "axis=" << node.attrs.axis << ", keep_dims=" << (node.attrs.keep_dims ? "true" : "false");
            }
            else if (node.op == OpType::FusedRMSNorm)
            {
                if (!first_arg)
                    oss << ", ";
                oss << "eps=" << node.attrs.eps;
            }
            else if (node.op == OpType::FusedElementwise || node.op == OpType::FusedMatMulEpilogue)
            {
                if (!first_arg)
                    oss << ", ";
                oss << "ops=" << format_fused_ops(node.attrs.fused_ops);
            }
            oss << ") -> " << format_type(out_v) << "\n";
        }
        oss << "  return ";
        for (size_t i = 0; i < outputs.size(); ++i)
        {
            if (i > 0)
                oss << ", ";
            oss << "%" << outputs[i];
        }
        oss << "\n}\n";
        return oss.str();
    }
}