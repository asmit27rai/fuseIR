#include "fuseir/c_api.h"
#include <chrono>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(_OPENMP)
#include <omp.h>
#endif
#include "fuseir/executor.hpp"
#include "fuseir/graph_builder.hpp"
#include "fuseir/pass.hpp"
#include "fuseir/passes/algebraic_simplify.hpp"
#include "fuseir/passes/attention_fusion.hpp"
#include "fuseir/passes/constant_folding.hpp"
#include "fuseir/passes/dce.hpp"
#include "fuseir/passes/elementwise_fusion.hpp"
#include "fuseir/passes/matmul_epilogue_fusion.hpp"
#include "fuseir/passes/rmsnorm_fusion.hpp"
using namespace std;
namespace {
struct CompiledSession {
    fuseir::IRGraph graph;
    unique_ptr<fuseir::ArenaExecutor> exec;
    fuseir::ExecutionStats last_stats;
    int threads = 0;
};
}
extern "C" {
fuseir_handle_t fuseir_compile_json(const char* json_str, int fuse, int jit, int threads) {
    if (!json_str) return nullptr;
    try {
#if defined(_OPENMP)
        if (threads > 0) omp_set_num_threads(threads);
#endif
        auto* s = new CompiledSession();
        s->threads = threads;
        s->graph = fuseir::load_graph_from_json_string(json_str);
        if (fuse) {
            fuseir::PassManager pm;
            pm.add_pass(make_unique<fuseir::ConstantFoldingPass>());
            pm.add_pass(make_unique<fuseir::AlgebraicSimplifyPass>());
            pm.add_pass(make_unique<fuseir::DeadCodeEliminationPass>());
            pm.add_pass(make_unique<fuseir::RMSNormFusionPass>());
            pm.add_pass(make_unique<fuseir::AttentionFusionPass>());
            pm.add_pass(make_unique<fuseir::ElementwiseFusionPass>());
            pm.add_pass(make_unique<fuseir::MatMulEpilogueFusionPass>());
            pm.add_pass(make_unique<fuseir::DeadCodeEliminationPass>());
            pm.run(s->graph);
        }
        s->exec = make_unique<fuseir::ArenaExecutor>(s->graph, true, jit != 0);
        return reinterpret_cast<fuseir_handle_t>(s);
    } catch (...) {
        return nullptr;
    }
}
int64_t fuseir_output_numel(fuseir_handle_t handle) {
    if (!handle) return -1;
    auto* s = reinterpret_cast<CompiledSession*>(handle);
    if (s->graph.outputs().empty()) return 0;
    return fuseir::compute_numel(s->graph.value(s->graph.outputs()[0]).shape);
}
int fuseir_run(fuseir_handle_t handle, int num_inputs, const char** names, const float** data_ptrs, const int64_t* numels, float* out_ptr, int64_t out_numel) {
    if (!handle || !out_ptr) return -1;
    try {
        auto* s = reinterpret_cast<CompiledSession*>(handle);
#if defined(_OPENMP)
        if (s->threads > 0) omp_set_num_threads(s->threads);
#endif
        unordered_map<string, fuseir::Tensor> inputs;
        shared_ptr<void> no_owner(nullptr, [](void*) {});
        for (int i = 0; i < num_inputs; ++i) {
            string nm = names[i];
            auto vid = s->graph.find_value_by_name(nm);
            if (!vid) return -2;
            const auto& shp = s->graph.value(*vid).shape;
            if (fuseir::compute_numel(shp) != numels[i]) return -3;
            inputs[nm] = fuseir::Tensor::view_arena(shp, no_owner, const_cast<float*>(data_ptrs[i]));
        }
        auto res = s->exec->run(inputs);
        if (res.outputs.empty() || res.outputs[0].numel() != out_numel) return -4;
        memcpy(out_ptr, res.outputs[0].data(), res.outputs[0].nbytes());
        s->last_stats = move(res.stats);
        return 0;
    } catch (...) {
        return -5;
    }
}
int fuseir_last_stats(fuseir_handle_t handle, double* time_ms, size_t* allocs, size_t* peak_bytes, size_t* traffic_bytes) {
    if (!handle) return -1;
    auto* s = reinterpret_cast<CompiledSession*>(handle);
    if (time_ms) *time_ms = s->last_stats.total_time_us / 1000.0;
    if (allocs) *allocs = s->last_stats.num_allocations;
    if (peak_bytes) *peak_bytes = s->last_stats.peak_intermediate_bytes;
    if (traffic_bytes) *traffic_bytes = s->last_stats.total_bytes_traffic;
    return 0;
}
void fuseir_measure_ceilings(int threads, double* peak_gflops, double* peak_gb_per_s) {
#if defined(_OPENMP)
    if (threads > 0) omp_set_num_threads(threads);
#else
    (void)threads;
#endif
    using Clock = chrono::steady_clock;
    const size_t n_stream = 16 * 1024 * 1024;
    fuseir::Tensor a({static_cast<int64_t>(n_stream)}), b({static_cast<int64_t>(n_stream)});
    float* pa = a.data();
    float* pb = b.data();
    for (size_t i = 0; i < n_stream; ++i) pa[i] = 1.0f;
    double best_bw = 0.0;
    for (int rep = 0; rep < 5; ++rep) {
        auto t0 = Clock::now();
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(n_stream); ++i) pb[i] = pa[i];
        double sec = chrono::duration<double>(Clock::now() - t0).count();
        double bw = (2.0 * static_cast<double>(n_stream) * sizeof(float)) / (sec * 1e9);
        if (bw > best_bw) best_bw = bw;
    }
    if (peak_gb_per_s) *peak_gb_per_s = best_bw;
    const int64_t iters = 20000000;
    volatile float sink = 0.0f;
    double best_gf = 0.0;
    for (int rep = 0; rep < 3; ++rep) {
        auto t0 = Clock::now();
        int nthreads = 1;
        #pragma omp parallel
        {
#if defined(_OPENMP)
            #pragma omp single
            nthreads = omp_get_num_threads();
#endif
#if defined(__AVX2__)
            __m256 v0 = _mm256_set1_ps(1.0001f), v1 = _mm256_set1_ps(1.0002f), v2 = _mm256_set1_ps(1.0003f), v3 = _mm256_set1_ps(1.0004f);
            __m256 v4 = _mm256_set1_ps(1.0005f), v5 = _mm256_set1_ps(1.0006f), v6 = _mm256_set1_ps(1.0007f), v7 = _mm256_set1_ps(1.0008f);
            __m256 m = _mm256_set1_ps(0.999999f), c = _mm256_set1_ps(1e-6f);
            for (int64_t i = 0; i < iters; ++i) {
                v0 = _mm256_fmadd_ps(v0, m, c); v1 = _mm256_fmadd_ps(v1, m, c);
                v2 = _mm256_fmadd_ps(v2, m, c); v3 = _mm256_fmadd_ps(v3, m, c);
                v4 = _mm256_fmadd_ps(v4, m, c); v5 = _mm256_fmadd_ps(v5, m, c);
                v6 = _mm256_fmadd_ps(v6, m, c); v7 = _mm256_fmadd_ps(v7, m, c);
            }
            __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3)), _mm256_add_ps(_mm256_add_ps(v4, v5), _mm256_add_ps(v6, v7)));
            #pragma omp critical
            sink = sink + reinterpret_cast<float*>(&s)[0];
#else
            float v0 = 1.0f, v1 = 1.0f, v2 = 1.0f, v3 = 1.0f;
            for (int64_t i = 0; i < iters; ++i) { v0 = v0 * 0.999999f + 1e-6f; v1 = v1 * 0.999999f + 1e-6f; v2 = v2 * 0.999999f + 1e-6f; v3 = v3 * 0.999999f + 1e-6f; }
            #pragma omp critical
            sink = sink + v0 + v1 + v2 + v3;
#endif
        }
        double sec = chrono::duration<double>(Clock::now() - t0).count();
#if defined(__AVX2__)
        double total_flops = static_cast<double>(nthreads) * static_cast<double>(iters) * 8.0 * 16.0;
#else
        double total_flops = static_cast<double>(nthreads) * static_cast<double>(iters) * 8.0;
#endif
        double gf = total_flops / (sec * 1e9);
        if (gf > best_gf) best_gf = gf;
    }
    if (peak_gflops) *peak_gflops = best_gf;
}
void fuseir_destroy(fuseir_handle_t handle) {
    if (handle) delete reinterpret_cast<CompiledSession*>(handle);
}
}