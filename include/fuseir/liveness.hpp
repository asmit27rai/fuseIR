#pragma once
#include <cstddef>
#include <string>
#include <vector>
#include "fuseir/ir.hpp"
using namespace std;
namespace fuseir {
struct LiveInterval {
    ValueId value_id = 0;
    size_t birth_step = 0;
    size_t death_step = 0;
    size_t size_bytes = 0;
    bool is_output = false;
};
struct LivenessInfo {
    vector<LiveInterval> intervals;
    size_t total_unshared_bytes = 0;
};
LivenessInfo analyze_liveness(const IRGraph& graph);
string format_liveness(const IRGraph& graph, const LivenessInfo& info);
}