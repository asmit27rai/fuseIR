#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>
#include "fuseir/executor.hpp"
#include "fuseir/graph_builder.hpp"
#include "fuseir/ir_verifier.hpp"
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
float max_abs_diff(const fuseir::Tensor& a, const fuseir::Tensor& b) {
    if (a.shape() != b.shape()) return 1e9f;
    float mx = 0.0f;
    for (int64_t i = 0; i < a.numel(); ++i) {
        float d = fabsf(a[i] - b[i]);
        if (isnan(d) || isinf(d)) return 1e9f;
        if (d > mx) mx = d;
    }
    return mx;
}
void run_full_fusion_pipeline(fuseir::IRGraph& g) {
    fuseir::PassManager pm;
    pm.add_pass(make_unique<fuseir::ConstantFoldingPass>());
    pm.add_pass(make_unique<fuseir::AlgebraicSimplifyPass>());
    pm.add_pass(make_unique<fuseir::DeadCodeEliminationPass>());
    pm.add_pass(make_unique<fuseir::RMSNormFusionPass>());
    pm.add_pass(make_unique<fuseir::AttentionFusionPass>());
    pm.add_pass(make_unique<fuseir::ElementwiseFusionPass>());
    pm.add_pass(make_unique<fuseir::MatMulEpilogueFusionPass>());
    pm.add_pass(make_unique<fuseir::DeadCodeEliminationPass>());
    pm.run(g, true);
}
pair<fuseir::IRGraph, unordered_map<string, fuseir::Tensor>> build_random_dag(mt19937_64& rng, int idx) {
    int mode = idx % 5;
    unordered_map<string, fuseir::Tensor> inputs;
    if (mode == 0) {
        int64_t B = (rng() % 2) + 1, S = (rng() % 12) + 1, H = (rng() % 40) + 4, I = (rng() % 64) + 8;
        auto g = fuseir::build_llama_mlp_graph(B, S, H, I, 1e-6f);
        inputs["x"] = fuseir::Tensor::randn({B, S, H}, rng(), 0.4f);
        inputs["w_norm"] = fuseir::Tensor::randn({H}, rng(), 0.8f);
        inputs["w_gate"] = fuseir::Tensor::randn({H, I}, rng(), 1.0f / sqrtf(static_cast<float>(H)));
        inputs["w_up"] = fuseir::Tensor::randn({H, I}, rng(), 1.0f / sqrtf(static_cast<float>(H)));
        inputs["w_down"] = fuseir::Tensor::randn({I, H}, rng(), 1.0f / sqrtf(static_cast<float>(I)));
        return {move(g), move(inputs)};
    }
    if (mode == 1) {
        int64_t B = (rng() % 2) + 1, S = (rng() % 16) + 2, D = (rng() % 32) + 4;
        fuseir::GraphBuilder gb("rand_attn_" + to_string(idx));
        auto q = gb.input("q", {B, S, D});
        auto kt = gb.input("kt", {B, D, S});
        auto sc = gb.scalar_constant("sc", 1.0f / sqrtf(static_cast<float>(D)));
        auto probs = gb.softmax(gb.mul(gb.matmul(q, kt), sc), -1);
        auto v = gb.input("v", {B, S, D});
        gb.mark_output(gb.matmul(probs, v));
        inputs["q"] = fuseir::Tensor::randn({B, S, D}, rng(), 0.4f);
        inputs["kt"] = fuseir::Tensor::randn({B, D, S}, rng(), 0.4f);
        inputs["v"] = fuseir::Tensor::randn({B, S, D}, rng(), 0.4f);
        return {gb.build(), move(inputs)};
    }
    int64_t M = (rng() % 20) + 1, K = (rng() % 24) + 4, N = (rng() % 32) + 4;
    fuseir::GraphBuilder gb("rand_dag_" + to_string(idx));
    auto x = gb.input("x", {M, K});
    auto w = gb.input("w", {K, N});
    auto bias = gb.input("b", {N});
    auto z0 = gb.scalar_constant("z0", 0.0f);
    auto o1 = gb.scalar_constant("o1", 1.0f);
    auto c2 = gb.scalar_constant("c2", 2.0f);
    auto c3 = gb.scalar_constant("c3", 3.0f);
    auto folded = gb.add(c2, c3);
    auto dead = gb.silu(gb.add(x, folded));
    (void)dead;
    auto base = gb.add(gb.matmul(gb.mul(gb.add(x, z0), o1), w), bias);
    vector<fuseir::ValueId> pool = {base};
    int depth = static_cast<int>((rng() % 6) + 2);
    for (int step = 0; step < depth; ++step) {
        int op_pick = static_cast<int>(rng() % 7);
        fuseir::ValueId a = pool[rng() % pool.size()];
        fuseir::ValueId b = pool[rng() % pool.size()];
        fuseir::ValueId cur = a;
        if (op_pick == 0) cur = gb.add(a, b);
        else if (op_pick == 1) cur = gb.sub(a, b);
        else if (op_pick == 2) cur = gb.mul(a, b);
        else if (op_pick == 3) cur = gb.silu(a);
        else if (op_pick == 4) cur = gb.pow(a, 2.0f);
        else if (op_pick == 5) cur = gb.add(a, bias);
        else cur = gb.rsqrt(gb.add(gb.pow(a, 2.0f), o1));
        pool.push_back(cur);
    }
    gb.mark_output(pool.back());
    inputs["x"] = fuseir::Tensor::randn({M, K}, rng(), 0.25f);
    inputs["w"] = fuseir::Tensor::randn({K, N}, rng(), 0.25f);
    inputs["b"] = fuseir::Tensor::randn({N}, rng(), 0.2f);
    return {gb.build(), move(inputs)};
}
}
int main(int argc, char** argv) {
    int count = 1000;
    uint64_t seed = 2026;
    bool test_jit = false;
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--count" && i + 1 < argc) count = stoi(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) seed = stoull(argv[++i]);
        else if (arg == "--jit") test_jit = true;
    }
    mt19937_64 rng(seed);
    fuseir::UnfusedExecutor ref_exec;
    float worst_diff = 0.0f;
    int passed = 0;
    for (int i = 0; i < count; ++i) {
        auto [raw_g, inputs] = build_random_dag(rng, i);
        fuseir::IRGraph fused_g = raw_g;
        auto ref_res = ref_exec.run(raw_g, inputs, true);
        run_full_fusion_pipeline(fused_g);
        bool use_jit = test_jit && (i < 10);
        fuseir::ArenaExecutor arena_exec(fused_g, true, use_jit);
        auto fused_res = arena_exec.run(inputs);
        float d = max_abs_diff(ref_res.outputs[0], fused_res.outputs[0]);
        if (d > worst_diff) worst_diff = d;
        if (d >= 1e-4f || fused_res.stats.num_allocations != 0) {
            cerr << "FAIL graph #" << i << " diff=" << d << " allocs=" << fused_res.stats.num_allocations << "\n";
            return 1;
        }
        ++passed;
    }
    cout << "PASS fuzzer graphs=" << passed << "/" << count << " worst_diff=" << worst_diff << "\n";
    return 0;
}