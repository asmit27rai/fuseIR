#pragma once
#include "fuseir/pass.hpp"
using namespace std;
namespace fuseir {
class DeadCodeEliminationPass : public Pass {
public:
    string name() const override { return "dce"; }
    bool run(IRGraph& graph) override;
};
}