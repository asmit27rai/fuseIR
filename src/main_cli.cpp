#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include "fuseir/executor.hpp"
#include "fuseir/fusion_analysis.hpp"
#include "fuseir/graph_builder.hpp"
#include "fuseir/ir_printer.hpp"
#include "fuseir/pass.hpp"
#include "fuseir/passes/algebraic_simplify.hpp"
#include "fuseir/passes/constant_folding.hpp"
#include "fuseir/passes/dce.hpp"
using namespace std;
int main(int argc, char** argv) {
    string graph_path, inputs_dir, output_path;
    bool dump_ir = false, print_stats = false, run_opt = false, analyze_fusion = false;
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--graph" && i + 1 < argc) graph_path = argv[++i];
        else if (arg == "--inputs-dir" && i + 1 < argc) inputs_dir = argv[++i];
        else if (arg == "--output" && i + 1 < argc) output_path = argv[++i];
        else if (arg == "--dump-ir") dump_ir = true;
        else if (arg == "--stats") print_stats = true;
        else if (arg == "--opt") run_opt = true;
        else if (arg == "--analyze-fusion") analyze_fusion = true;
        else return 2;
    }
    if (graph_path.empty()) return 2;
    try {
        fuseir::IRGraph graph = fuseir::load_graph_from_json_file(graph_path);
        if (run_opt) {
            fuseir::PassManager pm;
            pm.add_pass(make_unique<fuseir::ConstantFoldingPass>());
            pm.add_pass(make_unique<fuseir::AlgebraicSimplifyPass>());
            pm.add_pass(make_unique<fuseir::DeadCodeEliminationPass>());
            pm.run(graph);
        }
        if (dump_ir) cout << fuseir::print_ir(graph);
        if (analyze_fusion) cout << fuseir::FusionAnalyzer(graph).format_report();
        if (!inputs_dir.empty()) {
            unordered_map<string, fuseir::Tensor> inputs;
            for (fuseir::ValueId in_id : graph.inputs()) {
                const auto& v = graph.value(in_id);
                inputs[v.name] = fuseir::Tensor::load_raw_f32((filesystem::path(inputs_dir) / (v.name + ".f32")).string(), v.shape);
            }
            fuseir::UnfusedExecutor exec;
            auto res = exec.run(graph, inputs);
            if (!output_path.empty() && !res.outputs.empty()) res.outputs[0].save_raw_f32(output_path);
            if (print_stats) cout << fixed << setprecision(2) << "time_ms=" << res.stats.total_time_us / 1000.0 << " allocs=" << res.stats.num_allocations << " peak_mb=" << static_cast<double>(res.stats.peak_intermediate_bytes) / (1024.0 * 1024.0) << " traffic_mb=" << static_cast<double>(res.stats.total_bytes_traffic) / (1024.0 * 1024.0) << "\n";
        }
    } catch (const exception& e) {
        cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}