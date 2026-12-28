#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>
#include "fuseir/tensor.hpp"
using namespace std;
namespace fuseir
{
    using ValueId = uint32_t;
    enum class OpType
    {
        Input,
        Constant,
        Add,
        Sub,
        Mul,
        Div,
        SiLU,
        Pow,
        Rsqrt,
        Mean,
        MatMul,
        FusedElementwise,
        FusedRMSNorm,
        FusedMatMulEpilogue
    };
    string op_type_to_string(OpType op);
    OpType op_type_from_string(const string &name);
    struct FusedSubOp
    {
        OpType op = OpType::Add;
        vector<uint32_t> inputs;
        float exponent = 2.0f;
    };
    struct OpAttrs
    {
        float exponent = 2.0f;
        int64_t axis = -1;
        bool keep_dims = true;
        bool has_scalar_value = false;
        float scalar_value = 0.0f;
        float eps = 1e-6f;
        vector<FusedSubOp> fused_ops;
    };
    struct ValueInfo
    {
        ValueId id = 0;
        string name;
        Shape shape;
        DType dtype = DType::FP32;
        bool shape_known = false;
    };
    struct OpNode
    {
        OpType op = OpType::Input;
        vector<ValueId> inputs;
        ValueId output = 0;
        OpAttrs attrs;
        string name;
    };
    Shape infer_op_output_shape(OpType op, const vector<Shape> &input_shapes, const OpAttrs &attrs);
    class IRGraph
    {
    public:
        explicit IRGraph(string name = "main") : name_(move(name)) {}
        const string &name() const { return name_; }
        void set_name(string name) { name_ = move(name); }
        ValueId create_value(const string &name = "", const optional<Shape> &shape = nullopt, DType dtype = DType::FP32);
        void add_node(OpNode node);
        void mark_input(ValueId id);
        void mark_output(ValueId id);
        void set_constant(ValueId id, Tensor tensor);
        void infer_shapes();
        void topological_sort();
        bool has_value(ValueId id) const { return id < values_.size(); }
        const ValueInfo &value(ValueId id) const;
        ValueInfo &mutable_value(ValueId id);
        const vector<ValueInfo> &values() const { return values_; }
        const vector<OpNode> &nodes() const { return nodes_; }
        vector<OpNode> &mutable_nodes() { return nodes_; }
        const vector<ValueId> &inputs() const { return input_ids_; }
        const vector<ValueId> &outputs() const { return output_ids_; }
        vector<ValueId> &mutable_outputs() { return output_ids_; }
        const unordered_map<ValueId, Tensor> &constants() const { return constants_; }
        unordered_map<ValueId, Tensor> &mutable_constants() { return constants_; }
        optional<ValueId> find_value_by_name(const string &name) const;

    private:
        string name_;
        vector<ValueInfo> values_;
        vector<OpNode> nodes_;
        vector<ValueId> input_ids_;
        vector<ValueId> output_ids_;
        unordered_map<ValueId, Tensor> constants_;
    };
}