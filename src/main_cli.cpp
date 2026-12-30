#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#if defined(_OPENMP)
#include <omp.h>
#endif
#include "fuseir/dot_exporter.hpp"
#include "fuseir/executor.hpp"
#include "fuseir/fusion_analysis.hpp"
#include "fuseir/graph_builder.hpp"
#include "fuseir/ir_printer.hpp"
#include "fuseir/jit_codegen.hpp"
#include "fuseir/liveness.hpp"
#include "fuseir/memory_planner.hpp"
#include "fuseir/pass.hpp"
#include "fuseir/passes/algebraic_simplify.hpp"
#include "fuseir/passes/attention_fusion.hpp"
#include "fuseir/passes/constant_folding.hpp"
#include "fuseir/passes/dce.hpp"
#include "fuseir/passes/elementwise_fusion.hpp"
#include "fuseir/passes/matmul_epilogue_fusion.hpp"
#include "fuseir/passes/rmsnorm_fusion.hpp"
#include "fuseir/profiler.hpp"
using namespace std;
int main(int argc, char** argv) {
    string graph_path, inputs_dir, output_path, dot_path, trace_path;
    bool dump_ir = false, print_stats = false, run_opt = false, run_fuse = false, analyze_fusion = false, dump_liveness = false, dump_memplan = false, use_arena = false, use_jit = false;
    int threads = 0, bench_iters = 0;
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--graph" && i + 1 < argc) graph_path = argv[++i];
        else if (arg == "--inputs-dir" && i + 1 < argc) inputs_dir = argv[++i];
        else if (arg == "--output" && i + 1 < argc) output_path = argv[++i];
        else if (arg == "--dump-dot" && i + 1 < argc) dot_path = argv[++i];
        else if (arg == "--trace" && i + 1 < argc) trace_path = argv[++i];
        else if (arg == "--threads" && i + 1 < argc) threads = stoi(argv[++i]);
        else if (arg == "--bench" && i + 1 < argc) bench_iters = stoi(argv[++i]);
        else if (arg == "--dump-ir") dump_ir = true;
        else if (arg == "--stats") print_stats = true;
        else if (arg == "--opt") run_opt = true;
        else if (arg == "--fuse") run_fuse = true;
        else if (arg == "--analyze-fusion") analyze_fusion = true;
        else if (arg == "--dump-liveness") dump_liveness = true;
        else if (arg == "--dump-memplan") dump_memplan = true;
        else if (arg == "--arena") use_arena = true;
        else if (arg == "--jit") { use_jit = true; use_arena = true; }
        else return 2;
    }
    if (graph_path.empty()) return 2;
#if defined(_OPENMP)
    if (threads > 0) omp_set_num_threads(threads);
#else
    (void)threads;
#endif
    try {
        fuseir::IRGraph graph = fuseir::load_graph_from_json_file(graph_path);
        if (run_opt || run_fuse) {
            fuseir::PassManager pm;
            pm.add_pass(make_unique<fuseir::ConstantFoldingPass>());
            pm.add_pass(make_unique<fuseir::AlgebraicSimplifyPass>());
            pm.add_pass(make_unique<fuseir::DeadCodeEliminationPass>());
            if (run_fuse) {
                pm.add_pass(make_unique<fuseir::RMSNormFusionPass>());
                pm.add_pass(make_unique<fuseir::AttentionFusionPass>());
                pm.add_pass(make_unique<fuseir::ElementwiseFusionPass>());
                pm.add_pass(make_unique<fuseir::MatMulEpilogueFusionPass>());
                pm.add_pass(make_unique<fuseir::DeadCodeEliminationPass>());
            }
            pm.run(graph);
        }
        if (dump_ir) cout << fuseir::print_ir(graph);
        if (!dot_path.empty()) fuseir::save_graph_to_dot_file(graph, dot_path);
        if (analyze_fusion) cout << fuseir::FusionAnalyzer(graph).format_report();
        if (dump_liveness) cout << fuseir::format_liveness(graph, fuseir::analyze_liveness(graph));
        if (dump_memplan) cout << fuseir::format_memory_plan(graph, fuseir::plan_static_memory(graph));
        if (!inputs_dir.empty()) {
            unordered_map<string, fuseir::Tensor> inputs;
            for (fuseir::ValueId in_id : graph.inputs()) {
                const auto& v = graph.value(in_id);
                inputs[v.name] = fuseir::Tensor::load_raw_f32((filesystem::path(inputs_dir) / (v.name + ".f32")).string(), v.shape);
            }
            fuseir::ExecutionResult res;
            int runs = bench_iters > 0 ? bench_iters : 1;
            vector<double> times_ms;
            times_ms.reserve(static_cast<size_t>(runs));
            if (use_arena) {
                fuseir::ArenaExecutor exec(graph, true, use_jit);
                if (bench_iters > 0) (void)exec.run(inputs);
                for (int r = 0; r < runs; ++r) { res = exec.run(inputs); times_ms.push_back(res.stats.total_time_us / 1000.0); }
            } else {
                fuseir::UnfusedExecutor exec;
                if (bench_iters > 0) (void)exec.run(graph, inputs, false);
                for (int r = 0; r < runs; ++r) { res = exec.run(graph, inputs, r == 0); times_ms.push_back(res.stats.total_time_us / 1000.0); }
            }
            if (!output_path.empty() && !res.outputs.empty()) res.outputs[0].save_raw_f32(output_path);
            if (!trace_path.empty()) fuseir::save_chrome_trace_file(res.stats, trace_path, graph.name());
            if (print_stats || bench_iters > 0) {
                sort(times_ms.begin(), times_ms.end());
                double med_ms = times_ms[times_ms.size() / 2];
                const auto& js = fuseir::JitCompiler::instance().stats();
                cout << fixed << setprecision(2) << "time_ms=" << med_ms << " min_ms=" << times_ms.front() << " allocs=" << res.stats.num_allocations << " peak_mb=" << static_cast<double>(res.stats.peak_intermediate_bytes) / (1024.0 * 1024.0) << " traffic_mb=" << static_cast<double>(res.stats.total_bytes_traffic) / (1024.0 * 1024.0);
                if (use_jit) cout << " jit_compiles=" << js.compiles << " jit_disk_hits=" << js.disk_hits << " jit_mem_hits=" << js.mem_hits;
                cout << "\n";
            }
        }
    } catch (const exception& e) {
        cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}