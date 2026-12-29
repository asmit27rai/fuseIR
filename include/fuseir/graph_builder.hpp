#pragma once
#include <cstdint>
#include <string>
#include "fuseir/ir.hpp"
using namespace std;
namespace fuseir {
class GraphBuilder {
public:
    explicit GraphBuilder(string name = "main");
    ValueId input(const string& name, const Shape& shape, DType dtype = DType::FP32);
    ValueId scalar_constant(const string& name, float value);
    ValueId tensor_constant(const string& name, Tensor tensor);
    ValueId add(ValueId a, ValueId b, const string& name = "");
    ValueId sub(ValueId a, ValueId b, const string& name = "");
    ValueId mul(ValueId a, ValueId b, const string& name = "");
    ValueId div(ValueId a, ValueId b, const string& name = "");
    ValueId silu(ValueId x, const string& name = "");
    ValueId pow(ValueId x, float exponent, const string& name = "");
    ValueId rsqrt(ValueId x, const string& name = "");
    ValueId mean(ValueId x, int64_t axis = -1, bool keep_dims = true, const string& name = "");
    ValueId softmax(ValueId x, int64_t axis = -1, const string& name = "");
    ValueId matmul(ValueId a, ValueId b, const string& name = "");
    void mark_output(ValueId id);
    IRGraph build();
private:
    IRGraph graph_;
};
IRGraph build_llama_mlp_graph(int64_t batch_size, int64_t seq_len, int64_t hidden_dim, int64_t intermediate_dim, float rms_eps = 1e-6f);
string save_graph_to_json_string(const IRGraph& graph);
void save_graph_to_json_file(const IRGraph& graph, const string& path);
IRGraph load_graph_from_json_string(const string& json_text);
IRGraph load_graph_from_json_file(const string& path);
}