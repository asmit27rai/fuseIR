#include "fuseir/fusion_analysis.hpp"
#include <queue>
#include <sstream>
using namespace std;
namespace fuseir {
const vector<size_t> FusionAnalyzer::kEmptyConsumers{};
OpCategory classify_op(OpType op) {
    switch (op) {
        case OpType::Input: case OpType::Constant: return OpCategory::Source;
        case OpType::Add: case OpType::Sub: case OpType::Mul: case OpType::Div:
        case OpType::SiLU: case OpType::Pow: case OpType::Rsqrt: case OpType::FusedElementwise: return OpCategory::Elementwise;
        case OpType::Mean: case OpType::Softmax: case OpType::FusedRMSNorm: return OpCategory::Reduction;
        case OpType::MatMul: case OpType::FusedMatMulEpilogue: case OpType::FusedAttentionScore: return OpCategory::Contraction;
    }
    return OpCategory::Source;
}
string op_category_to_string(OpCategory cat) {
    switch (cat) {
        case OpCategory::Source: return "source";
        case OpCategory::Elementwise: return "elementwise";
        case OpCategory::Reduction: return "reduction";
        case OpCategory::Contraction: return "contraction";
    }
    return "unknown";
}
FusionAnalyzer::FusionAnalyzer(const IRGraph& graph) : graph_(graph) {
    const auto& nodes = graph.nodes();
    for (size_t i = 0; i < nodes.size(); ++i) producer_of_[nodes[i].output] = i;
    for (size_t i = 0; i < nodes.size(); ++i) for (ValueId in_id : nodes[i].inputs) consumers_of_[in_id].push_back(i);
    for (ValueId out_id : graph.outputs()) graph_outputs_.insert(out_id);
}
size_t FusionAnalyzer::use_count(ValueId id) const {
    auto it = consumers_of_.find(id);
    return (it == consumers_of_.end() ? 0 : it->second.size()) + (graph_outputs_.count(id) ? 1 : 0);
}
const vector<size_t>& FusionAnalyzer::consumers_of(ValueId id) const {
    auto it = consumers_of_.find(id);
    return it == consumers_of_.end() ? kEmptyConsumers : it->second;
}
optional<size_t> FusionAnalyzer::producer_index(ValueId id) const {
    auto it = producer_of_.find(id);
    if (it == producer_of_.end()) return nullopt;
    return it->second;
}
bool FusionAnalyzer::would_create_cycle(const vector<size_t>& group) const {
    const auto& nodes = graph_.nodes();
    unordered_set<size_t> in_group(group.begin(), group.end());
    unordered_set<size_t> visited;
    queue<size_t> q;
    for (size_t u : group) {
        for (size_t c : consumers_of(nodes[u].output)) {
            if (!in_group.count(c) && visited.insert(c).second) q.push(c);
        }
    }
    while (!q.empty()) {
        size_t cur = q.front();
        q.pop();
        for (size_t nxt : consumers_of(nodes[cur].output)) {
            if (in_group.count(nxt)) return true;
            if (visited.insert(nxt).second) q.push(nxt);
        }
    }
    return false;
}
bool FusionAnalyzer::would_create_cycle(size_t producer_idx, size_t consumer_idx) const {
    return would_create_cycle(vector<size_t>{producer_idx, consumer_idx});
}
namespace {
bool is_legal_category_pair(OpCategory prod, OpCategory cons) {
    if (prod == OpCategory::Elementwise && cons == OpCategory::Elementwise) return true;
    if (prod == OpCategory::Elementwise && cons == OpCategory::Reduction) return true;
    if (prod == OpCategory::Reduction && cons == OpCategory::Elementwise) return true;
    if (prod == OpCategory::Contraction && cons == OpCategory::Elementwise) return true;
    return false;
}
}
FusionDecision FusionAnalyzer::can_fuse_pair(size_t producer_idx, size_t consumer_idx, bool allow_multi_output) const {
    const auto& nodes = graph_.nodes();
    if (producer_idx >= nodes.size() || consumer_idx >= nodes.size() || producer_idx == consumer_idx) return {false, "invalid_node_index"};
    const OpNode& prod = nodes[producer_idx];
    const OpNode& cons = nodes[consumer_idx];
    OpCategory pcat = classify_op(prod.op);
    OpCategory ccat = classify_op(cons.op);
    if (pcat == OpCategory::Source || ccat == OpCategory::Source) return {false, "source_op"};
    bool direct_edge = false;
    for (ValueId in_id : cons.inputs) if (in_id == prod.output) { direct_edge = true; break; }
    if (!direct_edge) return {false, "not_connected"};
    if (!is_legal_category_pair(pcat, ccat)) return {false, "unsupported_category_pair"};
    if (would_create_cycle(producer_idx, consumer_idx)) return {false, "cycle_detected"};
    if (!allow_multi_output) {
        if (is_graph_output(prod.output)) return {false, "escaping_graph_output"};
        for (size_t c : consumers_of(prod.output)) if (c != consumer_idx) return {false, "escaping_intermediate"};
    }
    return {true, "ok"};
}
FusionDecision FusionAnalyzer::can_fuse_group(const vector<size_t>& group, bool allow_multi_output) const {
    const auto& nodes = graph_.nodes();
    if (group.size() < 2) return {false, "group_too_small"};
    unordered_set<size_t> in_group(group.begin(), group.end());
    size_t contractions = 0, reductions = 0;
    for (size_t idx : group) {
        if (idx >= nodes.size()) return {false, "invalid_node_index"};
        OpCategory cat = classify_op(nodes[idx].op);
        if (cat == OpCategory::Source) return {false, "source_op"};
        if (cat == OpCategory::Contraction) contractions++;
        if (cat == OpCategory::Reduction) reductions++;
    }
    if (contractions > 1) return {false, "multiple_contractions"};
    if (reductions > 1) return {false, "multiple_reductions"};
    if (contractions > 0 && reductions > 0) return {false, "contraction_with_reduction"};
    unordered_set<size_t> reached;
    queue<size_t> q;
    reached.insert(group[0]);
    q.push(group[0]);
    while (!q.empty()) {
        size_t u = q.front();
        q.pop();
        for (ValueId in_id : nodes[u].inputs) {
            auto pid = producer_index(in_id);
            if (pid && in_group.count(*pid) && reached.insert(*pid).second) q.push(*pid);
        }
        for (size_t c : consumers_of(nodes[u].output)) if (in_group.count(c) && reached.insert(c).second) q.push(c);
    }
    if (reached.size() != in_group.size()) return {false, "not_connected"};
    if (would_create_cycle(group)) return {false, "cycle_detected"};
    if (!allow_multi_output) {
        size_t external_outputs = 0;
        for (size_t idx : group) {
            ValueId out_id = nodes[idx].output;
            bool escapes = is_graph_output(out_id);
            for (size_t c : consumers_of(out_id)) if (!in_group.count(c)) { escapes = true; break; }
            if (escapes) external_outputs++;
        }
        if (external_outputs > 1) return {false, "escaping_intermediate"};
    }
    return {true, "ok"};
}
vector<FusionEdgeReport> FusionAnalyzer::analyze_all_edges(bool allow_multi_output) const {
    const auto& nodes = graph_.nodes();
    vector<FusionEdgeReport> reports;
    for (size_t c = 0; c < nodes.size(); ++c) {
        if (classify_op(nodes[c].op) == OpCategory::Source) continue;
        unordered_set<size_t> seen_prods;
        for (ValueId in_id : nodes[c].inputs) {
            auto pid = producer_index(in_id);
            if (!pid || !seen_prods.insert(*pid).second) continue;
            if (classify_op(nodes[*pid].op) == OpCategory::Source) continue;
            reports.push_back(FusionEdgeReport{*pid, c, in_id, can_fuse_pair(*pid, c, allow_multi_output)});
        }
    }
    return reports;
}
string FusionAnalyzer::format_report(bool allow_multi_output) const {
    const auto& nodes = graph_.nodes();
    ostringstream oss;
    for (const auto& r : analyze_all_edges(allow_multi_output)) {
        const auto& p = nodes[r.producer_idx];
        const auto& c = nodes[r.consumer_idx];
        oss << "%" << p.output << "(" << op_type_to_string(p.op) << ":" << op_category_to_string(classify_op(p.op)) << ")"
            << " -> %" << c.output << "(" << op_type_to_string(c.op) << ":" << op_category_to_string(classify_op(c.op)) << ")"
            << " : " << (r.decision.legal ? "FUSE" : "SKIP") << " (" << r.decision.reason << ")\n";
    }
    return oss.str();
}
}