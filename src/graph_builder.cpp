#include "fuseir/graph_builder.hpp"
#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include "fuseir/ir_verifier.hpp"
using namespace std;
namespace fuseir {
using json = nlohmann::json;
GraphBuilder::GraphBuilder(string name) : graph_(move(name)) {}
ValueId GraphBuilder::input(const string& name, const Shape& shape, DType dtype) {
    ValueId id = graph_.create_value(name, shape, dtype);
    graph_.add_node(OpNode{OpType::Input, {}, id, {}, name});
    graph_.mark_input(id);
    return id;
}
ValueId GraphBuilder::scalar_constant(const string& name, float value) {
    ValueId id = graph_.create_value(name, Shape{}, DType::FP32);
    graph_.set_constant(id, Tensor::full({}, value));
    OpAttrs attrs;
    attrs.has_scalar_value = true;
    attrs.scalar_value = value;
    graph_.add_node(OpNode{OpType::Constant, {}, id, attrs, name});
    return id;
}
ValueId GraphBuilder::tensor_constant(const string& name, Tensor tensor) {
    Shape s = tensor.shape();
    DType dt = tensor.dtype();
    ValueId id = graph_.create_value(name, s, dt);
    graph_.set_constant(id, move(tensor));
    graph_.add_node(OpNode{OpType::Constant, {}, id, {}, name});
    return id;
}
ValueId GraphBuilder::add(ValueId a, ValueId b, const string& name) { ValueId out = graph_.create_value(name); graph_.add_node(OpNode{OpType::Add, {a, b}, out, {}, name}); return out; }
ValueId GraphBuilder::sub(ValueId a, ValueId b, const string& name) { ValueId out = graph_.create_value(name); graph_.add_node(OpNode{OpType::Sub, {a, b}, out, {}, name}); return out; }
ValueId GraphBuilder::mul(ValueId a, ValueId b, const string& name) { ValueId out = graph_.create_value(name); graph_.add_node(OpNode{OpType::Mul, {a, b}, out, {}, name}); return out; }
ValueId GraphBuilder::div(ValueId a, ValueId b, const string& name) { ValueId out = graph_.create_value(name); graph_.add_node(OpNode{OpType::Div, {a, b}, out, {}, name}); return out; }
ValueId GraphBuilder::silu(ValueId x, const string& name) { ValueId out = graph_.create_value(name); graph_.add_node(OpNode{OpType::SiLU, {x}, out, {}, name}); return out; }
ValueId GraphBuilder::pow(ValueId x, float exponent, const string& name) { ValueId out = graph_.create_value(name); OpAttrs attrs; attrs.exponent = exponent; graph_.add_node(OpNode{OpType::Pow, {x}, out, attrs, name}); return out; }
ValueId GraphBuilder::rsqrt(ValueId x, const string& name) { ValueId out = graph_.create_value(name); graph_.add_node(OpNode{OpType::Rsqrt, {x}, out, {}, name}); return out; }
ValueId GraphBuilder::mean(ValueId x, int64_t axis, bool keep_dims, const string& name) { ValueId out = graph_.create_value(name); OpAttrs attrs; attrs.axis = axis; attrs.keep_dims = keep_dims; graph_.add_node(OpNode{OpType::Mean, {x}, out, attrs, name}); return out; }
ValueId GraphBuilder::softmax(ValueId x, int64_t axis, const string& name) { ValueId out = graph_.create_value(name); OpAttrs attrs; attrs.axis = axis; graph_.add_node(OpNode{OpType::Softmax, {x}, out, attrs, name}); return out; }
ValueId GraphBuilder::matmul(ValueId a, ValueId b, const string& name) { ValueId out = graph_.create_value(name); graph_.add_node(OpNode{OpType::MatMul, {a, b}, out, {}, name}); return out; }
void GraphBuilder::mark_output(ValueId id) { graph_.mark_output(id); }
IRGraph GraphBuilder::build() {
    graph_.topological_sort();
    graph_.infer_shapes();
    verify_ir_or_throw(graph_);
    return move(graph_);
}
IRGraph build_llama_mlp_graph(int64_t batch_size, int64_t seq_len, int64_t hidden_dim, int64_t intermediate_dim, float rms_eps) {
    GraphBuilder g("llama_swiglu_mlp");
    ValueId x = g.input("x", {batch_size, seq_len, hidden_dim});
    ValueId w_norm = g.input("w_norm", {hidden_dim});
    ValueId w_gate = g.input("w_gate", {hidden_dim, intermediate_dim});
    ValueId w_up = g.input("w_up", {hidden_dim, intermediate_dim});
    ValueId w_down = g.input("w_down", {intermediate_dim, hidden_dim});
    ValueId eps = g.scalar_constant("eps", rms_eps);
    ValueId x_sq = g.pow(x, 2.0f, "rms_x_sq");
    ValueId mean_sq = g.mean(x_sq, -1, true, "rms_mean_sq");
    ValueId var_eps = g.add(mean_sq, eps, "rms_var_eps");
    ValueId inv_rms = g.rsqrt(var_eps, "rms_inv");
    ValueId x_normed = g.mul(x, inv_rms, "rms_normed");
    ValueId h = g.mul(x_normed, w_norm, "rms_out");
    ValueId gate = g.matmul(h, w_gate, "gate_proj");
    ValueId gate_act = g.silu(gate, "gate_silu");
    ValueId up = g.matmul(h, w_up, "up_proj");
    ValueId swiglu = g.mul(gate_act, up, "swiglu_mul");
    ValueId out = g.matmul(swiglu, w_down, "down_proj");
    g.mark_output(out);
    return g.build();
}
string save_graph_to_json_string(const IRGraph& graph) {
    json j;
    j["name"] = graph.name();
    j["inputs"] = json::array();
    for (ValueId in_id : graph.inputs()) {
        const auto& v = graph.value(in_id);
        j["inputs"].push_back({{"name", v.name}, {"shape", v.shape}, {"dtype", dtype_to_string(v.dtype)}});
    }
    j["nodes"] = json::array();
    for (const auto& node : graph.nodes()) {
        if (node.op == OpType::Input) continue;
        const auto& out_v = graph.value(node.output);
        string out_name = out_v.name.empty() ? ("v" + to_string(out_v.id)) : out_v.name;
        json jnode;
        jnode["op"] = op_type_to_string(node.op);
        jnode["output"] = out_name;
        jnode["inputs"] = json::array();
        for (ValueId in_id : node.inputs) {
            const auto& iv = graph.value(in_id);
            jnode["inputs"].push_back(iv.name.empty() ? ("v" + to_string(iv.id)) : iv.name);
        }
        json attrs = json::object();
        if (node.op == OpType::Constant && node.attrs.has_scalar_value) attrs["scalar_value"] = node.attrs.scalar_value;
        else if (node.op == OpType::Pow) attrs["exponent"] = node.attrs.exponent;
        else if (node.op == OpType::Mean) { attrs["axis"] = node.attrs.axis; attrs["keep_dims"] = node.attrs.keep_dims; }
        if (!attrs.empty()) jnode["attrs"] = attrs;
        j["nodes"].push_back(move(jnode));
    }
    j["outputs"] = json::array();
    for (ValueId out_id : graph.outputs()) {
        const auto& v = graph.value(out_id);
        j["outputs"].push_back(v.name.empty() ? ("v" + to_string(v.id)) : v.name);
    }
    return j.dump(2);
}
void save_graph_to_json_file(const IRGraph& graph, const string& path) {
    ofstream ofs(path);
    if (!ofs) throw runtime_error("Failed to open file for writing JSON graph: " + path);
    ofs << save_graph_to_json_string(graph) << "\n";
}
IRGraph load_graph_from_json_string(const string& json_text) {
    json j = json::parse(json_text);
    GraphBuilder builder(j.value("name", "imported_graph"));
    unordered_map<string, ValueId> name_to_id;
    for (const auto& jin : j.at("inputs")) {
        const string name = jin.at("name").get<string>();
        name_to_id[name] = builder.input(name, jin.at("shape").get<Shape>(), DType::FP32);
    }
    auto resolve = [&](const string& sym) -> ValueId {
        auto it = name_to_id.find(sym);
        if (it == name_to_id.end()) throw runtime_error("Unknown tensor symbol in JSON graph: '" + sym + "'");
        return it->second;
    };
    for (const auto& jnode : j.at("nodes")) {
        const OpType op = op_type_from_string(jnode.at("op").get<string>());
        const string out_name = jnode.at("output").get<string>();
        const auto& jinputs = jnode.contains("inputs") ? jnode.at("inputs") : json::array();
        const auto& jattrs = jnode.contains("attrs") ? jnode.at("attrs") : json::object();
        ValueId out_id = 0;
        switch (op) {
            case OpType::Constant: {
                if (jattrs.contains("scalar_value")) out_id = builder.scalar_constant(out_name, jattrs.at("scalar_value").get<float>());
                else if (jattrs.contains("values") && jattrs.contains("shape")) out_id = builder.tensor_constant(out_name, Tensor(jattrs.at("shape").get<Shape>(), jattrs.at("values").get<vector<float>>()));
                else throw runtime_error("Constant node '" + out_name + "' missing scalar_value or values+shape");
                break;
            }
            case OpType::Add: out_id = builder.add(resolve(jinputs.at(0)), resolve(jinputs.at(1)), out_name); break;
            case OpType::Sub: out_id = builder.sub(resolve(jinputs.at(0)), resolve(jinputs.at(1)), out_name); break;
            case OpType::Mul: out_id = builder.mul(resolve(jinputs.at(0)), resolve(jinputs.at(1)), out_name); break;
            case OpType::Div: out_id = builder.div(resolve(jinputs.at(0)), resolve(jinputs.at(1)), out_name); break;
            case OpType::SiLU: out_id = builder.silu(resolve(jinputs.at(0)), out_name); break;
            case OpType::Pow: out_id = builder.pow(resolve(jinputs.at(0)), jattrs.value("exponent", 2.0f), out_name); break;
            case OpType::Rsqrt: out_id = builder.rsqrt(resolve(jinputs.at(0)), out_name); break;
            case OpType::Mean: out_id = builder.mean(resolve(jinputs.at(0)), jattrs.value("axis", -1), jattrs.value("keep_dims", true), out_name); break;
            case OpType::Softmax: out_id = builder.softmax(resolve(jinputs.at(0)), jattrs.value("axis", -1), out_name); break;
            case OpType::MatMul: out_id = builder.matmul(resolve(jinputs.at(0)), resolve(jinputs.at(1)), out_name); break;
            case OpType::Input: case OpType::FusedElementwise: case OpType::FusedRMSNorm: case OpType::FusedMatMulEpilogue: case OpType::FusedAttentionScore: throw runtime_error("Unsupported op in JSON loader: " + op_type_to_string(op));
        }
        if (name_to_id.count(out_name)) throw runtime_error("Duplicate output name in JSON graph: '" + out_name + "'");
        name_to_id[out_name] = out_id;
    }
    for (const auto& jout : j.at("outputs")) builder.mark_output(resolve(jout.get<string>()));
    return builder.build();
}
IRGraph load_graph_from_json_file(const string& path) {
    ifstream ifs(path);
    if (!ifs) throw runtime_error("Failed to open JSON graph file: " + path);
    ostringstream oss;
    oss << ifs.rdbuf();
    return load_graph_from_json_string(oss.str());
}
}