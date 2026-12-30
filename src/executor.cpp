#include "fuseir/executor.hpp"
#include <chrono>
#include <stdexcept>
#include <vector>
#include "fuseir/ir_verifier.hpp"
#include "fuseir/ops.hpp"
using namespace std;
namespace fuseir {
namespace {
void dispatch_node_into(const OpNode& node, const vector<Tensor>& env, Tensor& out, vector<Tensor>& arg_buf) {
    switch (node.op) {
        case OpType::Add: ops::add_into(env[node.inputs[0]], env[node.inputs[1]], out); break;
        case OpType::Sub: ops::sub_into(env[node.inputs[0]], env[node.inputs[1]], out); break;
        case OpType::Mul: ops::mul_into(env[node.inputs[0]], env[node.inputs[1]], out); break;
        case OpType::Div: ops::div_into(env[node.inputs[0]], env[node.inputs[1]], out); break;
        case OpType::SiLU: ops::silu_into(env[node.inputs[0]], out); break;
        case OpType::Pow: ops::pow_into(env[node.inputs[0]], node.attrs.exponent, out); break;
        case OpType::Rsqrt: ops::rsqrt_into(env[node.inputs[0]], out); break;
        case OpType::Mean: ops::mean_into(env[node.inputs[0]], node.attrs.axis, node.attrs.keep_dims, out); break;
        case OpType::Softmax: ops::softmax_into(env[node.inputs[0]], node.attrs.axis, out); break;
        case OpType::MatMul: ops::matmul_into(env[node.inputs[0]], env[node.inputs[1]], out); break;
        case OpType::FusedRMSNorm: ops::fused_rmsnorm_into(env[node.inputs[0]], env[node.inputs[1]], node.attrs.eps, out); break;
        case OpType::FusedAttentionScore: ops::fused_attention_score_into(env[node.inputs[0]], env[node.inputs[1]], node.attrs.scale, out); break;
        case OpType::FusedElementwise: {
            arg_buf.clear();
            for (ValueId id : node.inputs) arg_buf.push_back(env[id]);
            ops::fused_elementwise_into(arg_buf, node.attrs.fused_ops, out);
            break;
        }
        case OpType::FusedMatMulEpilogue: {
            arg_buf.clear();
            for (size_t i = 2; i < node.inputs.size(); ++i) arg_buf.push_back(env[node.inputs[i]]);
            ops::fused_matmul_epilogue_into(env[node.inputs[0]], env[node.inputs[1]], arg_buf, node.attrs.fused_ops, out);
            break;
        }
        case OpType::Input: case OpType::Constant: break;
    }
}
}
ExecutionResult UnfusedExecutor::run(const IRGraph& graph, const unordered_map<string, Tensor>& named_inputs, bool verify_before_run) const {
    if (verify_before_run) verify_ir_or_throw(graph);
    using Clock = chrono::steady_clock;
    const auto total_start = Clock::now();
    vector<Tensor> env(graph.values().size());
    for (ValueId in_id : graph.inputs()) {
        const auto& v = graph.value(in_id);
        auto it = named_inputs.find(v.name);
        if (it == named_inputs.end()) throw invalid_argument("Missing required graph input: '" + v.name + "'");
        if (it->second.shape() != v.shape) throw invalid_argument("Input '" + v.name + "' shape mismatch: expected " + shape_to_string(v.shape) + ", got " + shape_to_string(it->second.shape()));
        env[in_id] = it->second;
    }
    for (const auto& [cid, ctensor] : graph.constants()) env[cid] = ctensor;
    ExecutionResult result;
    vector<Tensor> arg_buf;
    size_t current_intermediate_bytes = 0;
    for (const auto& node : graph.nodes()) {
        if (node.op == OpType::Input || node.op == OpType::Constant) continue;
        const auto op_start = Clock::now();
        Tensor out(graph.value(node.output).shape);
        dispatch_node_into(node, env, out, arg_buf);
        const auto op_end = Clock::now();
        size_t bytes_read = 0;
        for (ValueId in_id : node.inputs) bytes_read += env[in_id].nbytes();
        const size_t bytes_written = out.nbytes();
        OpProfile prof{node.output, node.op, node.name.empty() ? op_type_to_string(node.op) : node.name, chrono::duration<double, micro>(op_start - total_start).count(), chrono::duration<double, micro>(op_end - op_start).count(), bytes_written, bytes_read, bytes_written};
        result.stats.num_allocations += 1;
        result.stats.total_bytes_allocated += bytes_written;
        current_intermediate_bytes += bytes_written;
        if (current_intermediate_bytes > result.stats.peak_intermediate_bytes) result.stats.peak_intermediate_bytes = current_intermediate_bytes;
        result.stats.total_bytes_traffic += (bytes_read + bytes_written);
        result.stats.op_profiles.push_back(move(prof));
        env[node.output] = move(out);
    }
    result.outputs.reserve(graph.outputs().size());
    for (ValueId out_id : graph.outputs()) result.outputs.push_back(env[out_id]);
    result.stats.total_time_us = chrono::duration<double, micro>(Clock::now() - total_start).count();
    return result;
}
ArenaExecutor::ArenaExecutor(const IRGraph& graph, bool verify_before_plan, bool use_jit) : graph_(graph), use_jit_(use_jit) {
    if (verify_before_plan) verify_ir_or_throw(graph_);
    plan_ = plan_static_memory(graph_);
    arena_ = MemoryArena(plan_.arena_bytes);
    env_.resize(graph_.values().size());
    for (const auto& [cid, ctensor] : graph_.constants()) env_[cid] = ctensor;
    for (const auto& [vid, offset] : plan_.offsets) {
        const auto& v = graph_.value(vid);
        env_[vid] = Tensor::view_arena(v.shape, arena_.owner(), arena_.ptr_at(offset), v.dtype);
    }
    arg_buf_.reserve(16);
    ptr_buf_.reserve(16);
    if (use_jit_) {
        auto& jit = JitCompiler::instance();
        for (const auto& node : graph_.nodes()) {
            const Shape& out_shape = graph_.value(node.output).shape;
            if (node.op == OpType::FusedElementwise) {
                vector<JitInputMode> modes;
                bool ok = true;
                for (ValueId id : node.inputs) {
                    const Shape& s = graph_.value(id).shape;
                    if (s == out_shape) modes.push_back(JitInputMode::Contiguous);
                    else if (compute_numel(s) == 1) modes.push_back(JitInputMode::Scalar);
                    else { ok = false; break; }
                }
                if (ok) jit_elem_fns_[node.output] = jit.compile_elementwise(node.attrs.fused_ops, modes);
            } else if (node.op == OpType::FusedMatMulEpilogue) {
                vector<JitInputMode> modes;
                bool ok = true;
                const int64_t N = out_shape.back();
                for (size_t i = 2; i < node.inputs.size(); ++i) {
                    const Shape& s = graph_.value(node.inputs[i]).shape;
                    if (s == out_shape) modes.push_back(JitInputMode::Contiguous);
                    else if (compute_numel(s) == 1) modes.push_back(JitInputMode::Scalar);
                    else if (s.size() == 1 && s[0] == N) modes.push_back(JitInputMode::BroadcastLastDim);
                    else { ok = false; break; }
                }
                if (ok) jit_epil_fns_[node.output] = jit.compile_epilogue(node.attrs.fused_ops, modes);
            }
        }
    }
}
ExecutionResult ArenaExecutor::run(const unordered_map<string, Tensor>& named_inputs) {
    using Clock = chrono::steady_clock;
    const auto total_start = Clock::now();
    for (ValueId in_id : graph_.inputs()) {
        const auto& v = graph_.value(in_id);
        auto it = named_inputs.find(v.name);
        if (it == named_inputs.end()) throw invalid_argument("Missing required graph input: '" + v.name + "'");
        if (it->second.shape() != v.shape) throw invalid_argument("Input '" + v.name + "' shape mismatch: expected " + shape_to_string(v.shape) + ", got " + shape_to_string(it->second.shape()));
        env_[in_id] = it->second;
    }
    ExecutionResult result;
    result.stats.num_allocations = 0;
    result.stats.total_bytes_allocated = 0;
    result.stats.peak_intermediate_bytes = plan_.arena_bytes;
    result.stats.op_profiles.reserve(graph_.nodes().size());
    for (const auto& node : graph_.nodes()) {
        if (node.op == OpType::Input || node.op == OpType::Constant) continue;
        const auto op_start = Clock::now();
        Tensor& out = env_[node.output];
        if (use_jit_ && node.op == OpType::FusedElementwise && jit_elem_fns_.count(node.output)) {
            ptr_buf_.clear();
            for (ValueId id : node.inputs) ptr_buf_.push_back(env_[id].data());
            jit_elem_fns_[node.output](ptr_buf_.data(), out.data(), out.numel());
        } else if (use_jit_ && node.op == OpType::FusedMatMulEpilogue && jit_epil_fns_.count(node.output)) {
            ops::matmul_into(env_[node.inputs[0]], env_[node.inputs[1]], out);
            ptr_buf_.clear();
            for (size_t i = 2; i < node.inputs.size(); ++i) ptr_buf_.push_back(env_[node.inputs[i]].data());
            const int64_t N = out.shape().back();
            jit_epil_fns_[node.output](out.data(), ptr_buf_.data(), out.numel() / N, N);
        } else {
            dispatch_node_into(node, env_, out, arg_buf_);
        }
        const auto op_end = Clock::now();
        size_t bytes_read = 0;
        for (ValueId in_id : node.inputs) bytes_read += env_[in_id].nbytes();
        const size_t bytes_written = out.nbytes();
        result.stats.total_bytes_traffic += (bytes_read + bytes_written);
        result.stats.op_profiles.push_back(OpProfile{node.output, node.op, node.name.empty() ? op_type_to_string(node.op) : node.name, chrono::duration<double, micro>(op_start - total_start).count(), chrono::duration<double, micro>(op_end - op_start).count(), 0, bytes_read, bytes_written});
    }
    result.outputs.reserve(graph_.outputs().size());
    for (ValueId out_id : graph_.outputs()) result.outputs.push_back(env_[out_id]);
    result.stats.total_time_us = chrono::duration<double, micro>(Clock::now() - total_start).count();
    return result;
}
}