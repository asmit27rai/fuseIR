#pragma once
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>
#include "fuseir/ir.hpp"
#include "fuseir/tensor.hpp"
using namespace std;
namespace fuseir {
struct OpProfile {
    ValueId output_id = 0;
    OpType op = OpType::Input;
    string name;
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
}