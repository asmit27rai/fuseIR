#include "fuseir/pass.hpp"
#include "fuseir/ir_verifier.hpp"
using namespace std;
namespace fuseir {
void PassManager::add_pass(unique_ptr<Pass> pass) { passes_.push_back(move(pass)); }
bool PassManager::run(IRGraph& graph, bool verify_after_each) const {
    bool any_changed = false;
    for (const auto& pass : passes_) {
        bool changed = pass->run(graph);
        if (changed) any_changed = true;
        if (verify_after_each) verify_ir_or_throw(graph);
    }
    return any_changed;
}
}