#include "fuseir/ir.hpp"
#include <queue>
#include <stdexcept>
#include <unordered_map>
using namespace std;
namespace fuseir
{
    string op_type_to_string(OpType op)
    {
        switch (op)
        {
        case OpType::Input:
            return "input";
        case OpType::Constant:
            return "constant";
        case OpType::Add:
            return "add";
        case OpType::Sub:
            return "sub";
        case OpType::Mul:
            return "mul";
        case OpType::Div:
            return "div";
        case OpType::SiLU:
            return "silu";
        case OpType::Pow:
            return "pow";
        case OpType::Rsqrt:
            return "rsqrt";
        case OpType::Mean:
            return "mean";
        case OpType::MatMul:
            return "matmul";
        case OpType::FusedElementwise:
            return "fused_elementwise";
        case OpType::FusedRMSNorm:
            return "fused_rmsnorm";
        case OpType::FusedMatMulEpilogue:
            return "fused_matmul_epilogue";
        }
        return "unknown";
    }
    OpType op_type_from_string(const string &name)
    {
        if (name == "input")
            return OpType::Input;
        if (name == "constant")
            return OpType::Constant;
        if (name == "add")
            return OpType::Add;
        if (name == "sub")
            return OpType::Sub;
        if (name == "mul")
            return OpType::Mul;
        if (name == "div")
            return OpType::Div;
        if (name == "silu")
            return OpType::SiLU;
        if (name == "pow")
            return OpType::Pow;
        if (name == "rsqrt")
            return OpType::Rsqrt;
        if (name == "mean")
            return OpType::Mean;
        if (name == "matmul")
            return OpType::MatMul;
        if (name == "fused_elementwise")
            return OpType::FusedElementwise;
        if (name == "fused_rmsnorm")
            return OpType::FusedRMSNorm;
        if (name == "fused_matmul_epilogue")
            return OpType::FusedMatMulEpilogue;
        throw invalid_argument("Unknown OpType string: " + name);
    }
    Shape infer_op_output_shape(OpType op, const vector<Shape> &input_shapes, const OpAttrs &attrs)
    {
        switch (op)
        {
        case OpType::Add:
        case OpType::Sub:
        case OpType::Mul:
        case OpType::Div:
        {
            if (input_shapes.size() != 2)
                throw invalid_argument(op_type_to_string(op) + " expects 2 inputs");
            return broadcast_shapes(input_shapes[0], input_shapes[1]);
        }
        case OpType::SiLU:
        case OpType::Pow:
        case OpType::Rsqrt:
        {
            if (input_shapes.size() != 1)
                throw invalid_argument(op_type_to_string(op) + " expects 1 input");
            return input_shapes[0];
        }
        case OpType::Mean:
        {
            if (input_shapes.size() != 1)
                throw invalid_argument("mean expects 1 input");
            const Shape &in = input_shapes[0];
            const int64_t rank = static_cast<int64_t>(in.size());
            if (rank == 0)
                throw invalid_argument("mean cannot reduce 0D scalar");
            int64_t axis = attrs.axis;
            if (axis < 0)
                axis += rank;
            if (axis < 0 || axis >= rank)
                throw invalid_argument("mean axis out of bounds");
            Shape out;
            out.reserve(in.size());
            for (int64_t d = 0; d < rank; ++d)
            {
                if (d == axis)
                {
                    if (attrs.keep_dims)
                        out.push_back(1);
                }
                else
                    out.push_back(in[d]);
            }
            return out;
        }
        case OpType::MatMul:
        {
            if (input_shapes.size() != 2)
                throw invalid_argument("matmul expects 2 inputs");
            const Shape &a = input_shapes[0], b = input_shapes[1];
            if (a.size() == 2 && b.size() == 2)
            {
                if (a[1] != b[0])
                    throw invalid_argument("MatMul shape mismatch: " + shape_to_string(a) + " @ " + shape_to_string(b));
                return {a[0], b[1]};
            }
            if (a.size() == 3 && b.size() == 2)
            {
                if (a[2] != b[0])
                    throw invalid_argument("MatMul shape mismatch: " + shape_to_string(a) + " @ " + shape_to_string(b));
                return {a[0], a[1], b[1]};
            }
            if (a.size() == 3 && b.size() == 3)
            {
                if (a[0] != b[0] || a[2] != b[1])
                    throw invalid_argument("Batched MatMul shape mismatch: " + shape_to_string(a) + " @ " + shape_to_string(b));
                return {a[0], a[1], b[2]};
            }
            throw invalid_argument("Unsupported MatMul ranks: " + shape_to_string(a) + " @ " + shape_to_string(b));
        }
        case OpType::FusedElementwise:
        {
            if (input_shapes.empty() || attrs.fused_ops.empty())
                throw invalid_argument("fused_elementwise requires inputs and fused_ops");
            vector<Shape> local_shapes = input_shapes;
            for (const auto &sub : attrs.fused_ops)
            {
                vector<Shape> sub_in;
                sub_in.reserve(sub.inputs.size());
                for (uint32_t idx : sub.inputs)
                {
                    if (idx >= local_shapes.size())
                        throw invalid_argument("fused_elementwise sub-op input out of range");
                    sub_in.push_back(local_shapes[idx]);
                }
                OpAttrs sub_attrs;
                sub_attrs.exponent = sub.exponent;
                local_shapes.push_back(infer_op_output_shape(sub.op, sub_in, sub_attrs));
            }
            return local_shapes.back();
        }
        case OpType::FusedRMSNorm:
        {
            if (input_shapes.size() != 2)
                throw invalid_argument("fused_rmsnorm expects 2 inputs (x, weight)");
            const Shape &x = input_shapes[0], w = input_shapes[1];
            if (x.empty() || w.size() != 1 || x.back() != w[0])
                throw invalid_argument("fused_rmsnorm shape mismatch: " + shape_to_string(x) + " and " + shape_to_string(w));
            return x;
        }
        case OpType::FusedMatMulEpilogue:
        {
            if (input_shapes.size() < 2 || attrs.fused_ops.empty())
                throw invalid_argument("fused_matmul_epilogue expects >=2 inputs and fused_ops");
            Shape mm_out = infer_op_output_shape(OpType::MatMul, {input_shapes[0], input_shapes[1]}, {});
            vector<Shape> local_shapes;
            local_shapes.push_back(mm_out);
            for (size_t i = 2; i < input_shapes.size(); ++i)
                local_shapes.push_back(input_shapes[i]);
            for (const auto &sub : attrs.fused_ops)
            {
                vector<Shape> sub_in;
                sub_in.reserve(sub.inputs.size());
                for (uint32_t idx : sub.inputs)
                {
                    if (idx >= local_shapes.size())
                        throw invalid_argument("fused_matmul_epilogue sub-op input out of range");
                    sub_in.push_back(local_shapes[idx]);
                }
                OpAttrs sub_attrs;
                sub_attrs.exponent = sub.exponent;
                local_shapes.push_back(infer_op_output_shape(sub.op, sub_in, sub_attrs));
            }
            if (local_shapes.back() != mm_out)
                throw invalid_argument("fused_matmul_epilogue output shape must match matmul output shape");
            return mm_out;
        }
        case OpType::Input:
        case OpType::Constant:
            throw logic_error("infer_op_output_shape should not be called on Input/Constant");
        }
        throw logic_error("Unhandled OpType in infer_op_output_shape");
    }
    ValueId IRGraph::create_value(const string &name, const optional<Shape> &shape, DType dtype)
    {
        const ValueId id = static_cast<ValueId>(values_.size());
        ValueInfo info{id, name, {}, dtype, false};
        if (shape.has_value())
        {
            info.shape = *shape;
            info.shape_known = true;
        }
        values_.push_back(move(info));
        return id;
    }
    void IRGraph::add_node(OpNode node) { nodes_.push_back(move(node)); }
    void IRGraph::mark_input(ValueId id) { input_ids_.push_back(id); }
    void IRGraph::mark_output(ValueId id) { output_ids_.push_back(id); }
    void IRGraph::set_constant(ValueId id, Tensor tensor)
    {
        if (!has_value(id))
            throw out_of_range("Invalid ValueId for constant");
        values_[id].shape = tensor.shape();
        values_[id].dtype = tensor.dtype();
        values_[id].shape_known = true;
        constants_[id] = move(tensor);
    }
    const ValueInfo &IRGraph::value(ValueId id) const
    {
        if (id >= values_.size())
            throw out_of_range("Invalid ValueId: " + to_string(id));
        return values_[id];
    }
    ValueInfo &IRGraph::mutable_value(ValueId id)
    {
        if (id >= values_.size())
            throw out_of_range("Invalid ValueId: " + to_string(id));
        return values_[id];
    }
    optional<ValueId> IRGraph::find_value_by_name(const string &name) const
    {
        for (const auto &v : values_)
            if (v.name == name)
                return v.id;
        return nullopt;
    }
    void IRGraph::infer_shapes()
    {
        for (const auto &node : nodes_)
        {
            if (node.op == OpType::Input || node.op == OpType::Constant)
            {
                if (!value(node.output).shape_known)
                    throw runtime_error("Input/Constant value %" + to_string(node.output) + " has unknown shape");
                continue;
            }
            vector<Shape> in_shapes;
            in_shapes.reserve(node.inputs.size());
            for (ValueId in_id : node.inputs)
            {
                const auto &v = value(in_id);
                if (!v.shape_known)
                    throw runtime_error("Cannot infer shape: input %" + to_string(in_id) + " has unknown shape");
                in_shapes.push_back(v.shape);
            }
            ValueInfo &out_v = mutable_value(node.output);
            out_v.shape = infer_op_output_shape(node.op, in_shapes, node.attrs);
            out_v.shape_known = true;
        }
    }
    void IRGraph::topological_sort()
    {
        const size_t n = nodes_.size();
        unordered_map<ValueId, size_t> producer_of;
        producer_of.reserve(n);
        for (size_t i = 0; i < n; ++i)
        {
            if (!producer_of.emplace(nodes_[i].output, i).second)
                throw runtime_error("SSA violation: duplicate definition of %" + to_string(nodes_[i].output));
        }
        vector<vector<size_t>> adj(n);
        vector<size_t> indegree(n, 0);
        for (size_t i = 0; i < n; ++i)
        {
            for (ValueId in_id : nodes_[i].inputs)
            {
                auto it = producer_of.find(in_id);
                if (it != producer_of.end())
                {
                    adj[it->second].push_back(i);
                    indegree[i]++;
                }
            }
        }
        queue<size_t> q;
        for (size_t i = 0; i < n; ++i)
            if (indegree[i] == 0)
                q.push(i);
        vector<OpNode> sorted;
        sorted.reserve(n);
        while (!q.empty())
        {
            const size_t u = q.front();
            q.pop();
            sorted.push_back(move(nodes_[u]));
            for (size_t v : adj[u])
                if (--indegree[v] == 0)
                    q.push(v);
        }
        if (sorted.size() != n)
            throw runtime_error("Cycle detected in IRGraph during topological sort");
        nodes_ = move(sorted);
    }
}