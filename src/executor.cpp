#include "fuseir/executor.hpp"
#include <chrono>
#include <stdexcept>
#include <vector>
#include "fuseir/ir_verifier.hpp"
#include "fuseir/ops.hpp"
using namespace std;
namespace fuseir
{
    ExecutionResult UnfusedExecutor::run(const IRGraph &graph, const unordered_map<string, Tensor> &named_inputs, bool verify_before_run) const
    {
        if (verify_before_run)
            verify_ir_or_throw(graph);
        using Clock = chrono::steady_clock;
        const auto total_start = Clock::now();
        vector<Tensor> env(graph.values().size());
        for (ValueId in_id : graph.inputs())
        {
            const auto &v = graph.value(in_id);
            auto it = named_inputs.find(v.name);
            if (it == named_inputs.end())
                throw invalid_argument("Missing required graph input: '" + v.name + "'");
            if (it->second.shape() != v.shape)
                throw invalid_argument("Input '" + v.name + "' shape mismatch: expected " + shape_to_string(v.shape) + ", got " + shape_to_string(it->second.shape()));
            env[in_id] = it->second;
        }
        for (const auto &[cid, ctensor] : graph.constants())
            env[cid] = ctensor;
        ExecutionResult result;
        size_t current_intermediate_bytes = 0;
        for (const auto &node : graph.nodes())
        {
            if (node.op == OpType::Input || node.op == OpType::Constant)
                continue;
            const auto op_start = Clock::now();
            Tensor out;
            switch (node.op)
            {
            case OpType::Add:
                out = ops::add(env[node.inputs[0]], env[node.inputs[1]]);
                break;
            case OpType::Sub:
                out = ops::sub(env[node.inputs[0]], env[node.inputs[1]]);
                break;
            case OpType::Mul:
                out = ops::mul(env[node.inputs[0]], env[node.inputs[1]]);
                break;
            case OpType::Div:
                out = ops::div(env[node.inputs[0]], env[node.inputs[1]]);
                break;
            case OpType::SiLU:
                out = ops::silu(env[node.inputs[0]]);
                break;
            case OpType::Pow:
                out = ops::pow(env[node.inputs[0]], node.attrs.exponent);
                break;
            case OpType::Rsqrt:
                out = ops::rsqrt(env[node.inputs[0]]);
                break;
            case OpType::Mean:
                out = ops::mean(env[node.inputs[0]], node.attrs.axis, node.attrs.keep_dims);
                break;
            case OpType::MatMul:
                out = ops::matmul(env[node.inputs[0]], env[node.inputs[1]]);
                break;
            case OpType::FusedRMSNorm:
                out = ops::fused_rmsnorm(env[node.inputs[0]], env[node.inputs[1]], node.attrs.eps);
                break;
            case OpType::FusedElementwise:
            {
                vector<Tensor> ins;
                ins.reserve(node.inputs.size());
                for (ValueId id : node.inputs)
                    ins.push_back(env[id]);
                out = ops::fused_elementwise(ins, node.attrs.fused_ops, graph.value(node.output).shape);
                break;
            }
            case OpType::FusedMatMulEpilogue:
            {
                vector<Tensor> extras;
                extras.reserve(node.inputs.size() - 2);
                for (size_t i = 2; i < node.inputs.size(); ++i)
                    extras.push_back(env[node.inputs[i]]);
                out = ops::fused_matmul_epilogue(env[node.inputs[0]], env[node.inputs[1]], extras, node.attrs.fused_ops);
                break;
            }
            case OpType::Input:
            case OpType::Constant:
                break;
            }
            const auto op_end = Clock::now();
            size_t bytes_read = 0;
            for (ValueId in_id : node.inputs)
                bytes_read += env[in_id].nbytes();
            const size_t bytes_written = out.nbytes();
            OpProfile prof{node.output, node.op, node.name.empty() ? op_type_to_string(node.op) : node.name, chrono::duration<double, micro>(op_end - op_start).count(), bytes_written, bytes_read, bytes_written};
            result.stats.num_allocations += 1;
            result.stats.total_bytes_allocated += bytes_written;
            current_intermediate_bytes += bytes_written;
            if (current_intermediate_bytes > result.stats.peak_intermediate_bytes)
                result.stats.peak_intermediate_bytes = current_intermediate_bytes;
            result.stats.total_bytes_traffic += (bytes_read + bytes_written);
            result.stats.op_profiles.push_back(move(prof));
            env[node.output] = move(out);
        }
        result.outputs.reserve(graph.outputs().size());
        for (ValueId out_id : graph.outputs())
            result.outputs.push_back(env[out_id]);
        result.stats.total_time_us = chrono::duration<double, micro>(Clock::now() - total_start).count();
        return result;
    }
}