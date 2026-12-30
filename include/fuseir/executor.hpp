#pragma once
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>
#include "fuseir/ir.hpp"
#include "fuseir/jit_codegen.hpp"
#include "fuseir/memory_planner.hpp"
#include "fuseir/tensor.hpp"
using namespace std;
namespace fuseir {
struct OpProfile {
    ValueId output_id = 0;
    OpType op = OpType::Input;
    string name;
    double start_us = 0.0;
    double duration_us = 0.0;
    size_t bytes_allocated = 0;
    size_t bytes_read = 0;
    size_t bytes_written = 0;
};
struct ExecutionStats {
    double total_time_us = 0.0;
    size_t num_allocations = 0;
    size_t total_bytes_allocated = 0;
    size_t peak_intermediate_bytes = 0;
    size_t total_bytes_traffic = 0;
    vector<OpProfile> op_profiles;
};
struct ExecutionResult {
    vector<Tensor> outputs;
    ExecutionStats stats;
};
class UnfusedExecutor {
public:
    ExecutionResult run(const IRGraph& graph, const unordered_map<string, Tensor>& named_inputs, bool verify_before_run = true) const;
};
class ArenaExecutor {
public:
    explicit ArenaExecutor(const IRGraph& graph, bool verify_before_plan = true, bool use_jit = false);
    ExecutionResult run(const unordered_map<string, Tensor>& named_inputs);
    const MemoryPlan& memory_plan() const { return plan_; }
private:
    const IRGraph& graph_;
    bool use_jit_ = false;
    MemoryPlan plan_;
    MemoryArena arena_;
    vector<Tensor> env_;
    vector<Tensor> arg_buf_;
    vector<const float*> ptr_buf_;
    unordered_map<ValueId, JitElemFn> jit_elem_fns_;
    unordered_map<ValueId, JitEpilogueFn> jit_epil_fns_;
};
}