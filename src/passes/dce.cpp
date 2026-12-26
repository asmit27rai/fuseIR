#include "fuseir/passes/dce.hpp"
#include <algorithm>
#include <queue>
#include <unordered_map>
#include <unordered_set>
using namespace std;
namespace fuseir {
bool DeadCodeEliminationPass::run(IRGraph& graph) {
    auto& nodes = graph.mutable_nodes();
    unordered_map<ValueId, size_t> producer_of;
    producer_of.reserve(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) producer_of[nodes[i].output] = i;
    unordered_set<ValueId> live;
    queue<ValueId> worklist;
    for (ValueId out_id : graph.outputs()) if (live.insert(out_id).second) worklist.push(out_id);
    while (!worklist.empty()) {
        ValueId cur = worklist.front();
        worklist.pop();
        auto it = producer_of.find(cur);
        if (it == producer_of.end()) continue;
        for (ValueId in_id : nodes[it->second].inputs) if (live.insert(in_id).second) worklist.push(in_id);
    }
    for (ValueId in_id : graph.inputs()) live.insert(in_id);
    const size_t before = nodes.size();
    nodes.erase(remove_if(nodes.begin(), nodes.end(), [&](const OpNode& n) { return n.op != OpType::Input && !live.count(n.output); }), nodes.end());
    auto& consts = graph.mutable_constants();
    for (auto it = consts.begin(); it != consts.end();) {
        if (!live.count(it->first)) it = consts.erase(it);
        else ++it;
    }
    return nodes.size() != before;
}
}