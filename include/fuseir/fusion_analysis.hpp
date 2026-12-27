#pragma once
#include <cstddef>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "fuseir/ir.hpp"
using namespace std;
namespace fuseir {
enum class OpCategory { Source, Elementwise, Reduction, Contraction };
OpCategory classify_op(OpType op);
string op_category_to_string(OpCategory cat);
struct FusionDecision {
    bool legal = false;
    string reason;
};
struct FusionEdgeReport {
    size_t producer_idx = 0;
    size_t consumer_idx = 0;
    ValueId edge_value = 0;
    FusionDecision decision;
};
class FusionAnalyzer {
public:
    explicit FusionAnalyzer(const IRGraph& graph);
    size_t use_count(ValueId id) const;
    bool is_graph_output(ValueId id) const { return graph_outputs_.count(id) > 0; }
    const vector<size_t>& consumers_of(ValueId id) const;
    optional<size_t> producer_index(ValueId id) const;
    bool would_create_cycle(const vector<size_t>& group) const;
    bool would_create_cycle(size_t producer_idx, size_t consumer_idx) const;
    FusionDecision can_fuse_pair(size_t producer_idx, size_t consumer_idx, bool allow_multi_output = false) const;
    FusionDecision can_fuse_group(const vector<size_t>& group, bool allow_multi_output = false) const;
    vector<FusionEdgeReport> analyze_all_edges(bool allow_multi_output = false) const;
    string format_report(bool allow_multi_output = false) const;
private:
    const IRGraph& graph_;
    unordered_map<ValueId, size_t> producer_of_;
    unordered_map<ValueId, vector<size_t>> consumers_of_;
    unordered_set<ValueId> graph_outputs_;
    static const vector<size_t> kEmptyConsumers;
};
}