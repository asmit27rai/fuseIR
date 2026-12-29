#include "fuseir/dot_exporter.hpp"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_set>
#include "fuseir/fusion_analysis.hpp"
using namespace std;
namespace fuseir
{
    namespace
    {
        bool is_fused_op(OpType op) { return op == OpType::FusedElementwise || op == OpType::FusedRMSNorm || op == OpType::FusedMatMulEpilogue || op == OpType::FusedAttentionScore; }
        string node_color(OpType op)
        {
            if (is_fused_op(op))
                return "#c8f7c5";
            switch (classify_op(op))
            {
            case OpCategory::Source:
                return "#e8ecef";
            case OpCategory::Elementwise:
                return "#d6eaf8";
            case OpCategory::Reduction:
                return "#fcf3cf";
            case OpCategory::Contraction:
                return "#fadbd8";
            }
            return "#ffffff";
        }
        string sub_ops_label(const vector<FusedSubOp> &ops)
        {
            ostringstream oss;
            for (size_t i = 0; i < ops.size(); ++i)
            {
                if (i > 0)
                    oss << " -> ";
                oss << op_type_to_string(ops[i].op);
            }
            return oss.str();
        }
    }
    string export_graph_to_dot(const IRGraph &graph)
    {
        ostringstream oss;
        oss << "digraph \"" << graph.name() << "\" {\n";
        oss << "  rankdir=TB;\n";
        oss << "  node [shape=box, style=\"rounded,filled\", fontname=\"Helvetica\", fontsize=10];\n";
        unordered_set<ValueId> out_set(graph.outputs().begin(), graph.outputs().end());
        for (const auto &node : graph.nodes())
        {
            const auto &v = graph.value(node.output);
            oss << "  v" << node.output << " [label=\"%" << node.output << " " << op_type_to_string(node.op);
            if (!v.name.empty() && node.op == OpType::Input)
                oss << " (" << v.name << ")";
            if (node.op == OpType::FusedElementwise || node.op == OpType::FusedMatMulEpilogue)
                oss << "\\n[" << sub_ops_label(node.attrs.fused_ops) << "]";
            if (v.shape_known)
                oss << "\\n"
                    << shape_to_string(v.shape);
            oss << "\", fillcolor=\"" << node_color(node.op) << "\"";
            if (is_fused_op(node.op))
                oss << ", penwidth=2.2, color=\"#1e8449\"";
            else if (out_set.count(node.output))
                oss << ", penwidth=2.0, color=\"#2c3e50\"";
            oss << "];\n";
        }
        for (const auto &node : graph.nodes())
        {
            for (ValueId in_id : node.inputs)
            {
                const auto &iv = graph.value(in_id);
                oss << "  v" << in_id << " -> v" << node.output;
                if (iv.shape_known)
                    oss << " [label=\"" << shape_to_string(iv.shape) << "\", fontsize=8]";
                oss << ";\n";
            }
        }
        oss << "}\n";
        return oss.str();
    }
    void save_graph_to_dot_file(const IRGraph &graph, const string &path)
    {
        ofstream ofs(path);
        if (!ofs)
            throw runtime_error("Failed to open DOT file for writing: " + path);
        ofs << export_graph_to_dot(graph);
    }
}